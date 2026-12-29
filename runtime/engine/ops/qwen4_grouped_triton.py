"""Process a tile of routes per NVFP4 expert. Preserve per-slot dot and combine order."""
import torch
import triton as tr
import triton.language as tl
from .moe_w4a16 import _decode
from .qwen4_grouped import group_routes


@tr.jit
def _short_plan(IDS, OWNERS, SLOTS, JOBS:tl.constexpr):
    # The top eight experts are distinct within each token. Collapse
    # repeats across rows; leave the redundant thread blocks empty.
    j=tl.program_id(0)
    e=tl.load(IDS+j)
    i=tl.arange(0,128)
    routes=tl.load(IDS+i,i<JOBS,-1)
    first=tl.min(tl.where(routes==e,i,128),0)
    slot=tl.max(tl.reshape(tl.where(routes==e,i,-1),(16,8)),1)
    tl.store(OWNERS+j,tl.where(j==first,e,-1))
    tl.store(SLOTS+j*16+tl.arange(0,16),slot)


@tr.jit
def _project(X, E, SLOTS, W, S, G, OUT, UP:tl.constexpr, H:tl.constexpr,
             I:tl.constexpr, TOP:tl.constexpr, BN:tl.constexpr, BK:tl.constexpr, BM:tl.constexpr):
    j=tl.program_id(0)
    e=tl.load(E+j).to(tl.int64)
    if e<0:
        return
    r=tl.arange(0,BM)
    slots=tl.load(SLOTS+j*BM+r)
    n=tl.program_id(1)*BN+tl.arange(0,BN)
    K:tl.constexpr=H if UP else I
    N:tl.constexpr=2*I if UP else H
    K2:tl.constexpr=K//2
    KS:tl.constexpr=K//16
    wb=W+e*(N*K2)
    sb=S+e*(N*KS)
    rows=slots//TOP if UP else slots
    a=tl.zeros((BM,BN),tl.float32)
    if UP:
        b=tl.zeros((BM,BN),tl.float32)
    for kb in range(0,K,BK):
        k=kb+tl.arange(0,BK)
        x=tl.load(X+rows[:,None]*K+k[None,:],slots[:,None]>=0,0.)
        a+=tl.dot(x,tl.trans(_decode(wb,sb,n,kb,BN,BK,K2,KS)))
        if UP:
            b+=tl.dot(x,tl.trans(_decode(wb,sb,I+n,kb,BN,BK,K2,KS)))
    if UP:
        gate=(b*tl.load(G+2*e+1)).to(tl.bfloat16).to(tl.float32)
        up=(a*tl.load(G+2*e)).to(tl.bfloat16).to(tl.float32)
        value=(gate/(1.0+tl.exp(-gate))).to(tl.bfloat16).to(tl.float32)*up
        tl.store(OUT+slots[:,None]*I+n[None,:],value.to(tl.bfloat16),slots[:,None]>=0)
    else:
        value=(a*tl.load(G+e)).to(tl.bfloat16)
        tl.store(OUT+slots[:,None]*H+n[None,:],value,slots[:,None]>=0)


@tr.jit
def _weighted_sum(P, WT, OUT, TOP:tl.constexpr, H:tl.constexpr, B:tl.constexpr):
    # Keep partial projections in the original BF16 rounding domain. Apply
    # each route's FP32 weight only when reducing in the original slot order.
    row=tl.program_id(0)
    n=tl.program_id(1)*B+tl.arange(0,B)
    acc=tl.zeros((B,),tl.float32)
    for s in tl.static_range(TOP):
        j=row*TOP+s
        acc+=tl.load(P+j*H+n).to(tl.float32)*tl.load(WT+j)
    tl.store(OUT+row*H+n,acc.to(tl.bfloat16))


def grouped(x,ids,weights,bank,*,tile=16,stages=3):
    m,h=x.shape
    e,n,_=bank.w13.shape
    inter=n//2
    top=ids.shape[1]
    jobs=m*top
    if (top,h,inter,e)!=(8,2048,512,256) or not m or x.dtype!=torch.bfloat16:
        raise ValueError('Expected Qwen4 Local BF16 Top-8 routing')
    if m<=16 and tile==16:
        owners=torch.empty(jobs,device=x.device,dtype=torch.int32)
        slots=torch.empty((jobs,16),device=x.device,dtype=torch.int32)
        _short_plan[(jobs,)](ids.contiguous(),owners,slots,jobs,num_warps=1)
    else:
        owners,slots=group_routes(ids,e,tile)
    hidden=x.new_empty((jobs,inter))
    values=x.new_empty((jobs,h))
    out=torch.empty_like(x,memory_format=torch.contiguous_format)
    wt=weights.float().contiguous()
    _project[(len(owners),inter//64)](x.contiguous(),owners,slots,bank.w13,bank.s13,bank.g13,
                                      hidden,True,h,inter,top,64,128,tile,num_warps=4,num_stages=stages)
    _project[(len(owners),h//64)](hidden,owners,slots,bank.w2,bank.s2,bank.g2,
                                  values,False,h,inter,top,64,128,tile,num_warps=4,num_stages=stages)
    _weighted_sum[(m,h//512)](values,wt,out,top,h,512,num_warps=4,enable_fp_fusion=False)
    return out
