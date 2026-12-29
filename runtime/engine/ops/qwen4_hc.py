"""GB10 Qwen4 HC with the pinned PyTorch reduction and BF16 rounding order.

The reference reduces the 2048 FP32 squares as four independent accumulators
per thread. Its single-token path uses 128 lanes, while a full prefill uses
32. Keep them separate to avoid an occasional BF16 midpoint change.
"""
from functools import lru_cache
import torch
import triton as tr
import triton.language as tl

@tr.jit
def _split(x,D:tl.constexpr):
    return tl.split(tl.permute(tl.reshape(x,(2,D)),(1,0)))

@tr.jit
def _part4(x,carry):
    a,b=_split(x,256)
    c,d=_split(a,128)
    e,f=_split(b,128)
    return (((carry+c)+d)+e)+f

@tr.jit
def _norm(X,BLOCK,INJ,W,Y,OUT,MEAN,EPS:tl.constexpr,SINGLE:tl.constexpr):
    row=tl.program_id(0)
    k=tl.arange(0,2048)
    i=row*2048+k
    x=tl.load(X+i).to(tl.float32)
    if BLOCK is not None:
        delta=tl.load(BLOCK+row//4*2048+k).to(tl.float32)
        gain=tl.load(INJ+row).to(tl.float32)
        product=(delta*gain).to(tl.bfloat16).to(tl.float32)
        x=(x+product).to(tl.bfloat16).to(tl.float32)
        tl.store(Y+i,x)
    squares=x*x
    lo,hi=_split(squares,1024)
    a,b=_split(lo,512)
    c,d=_split(hi,512)
    if SINGLE:
        summed=((a+b)+c)+d
        hi0,hi1=tl.split(tl.reshape(summed,(128,2,2)))
        v0,v2=tl.split(hi0)
        v1,v3=tl.split(hi1)
        raw=((v0+v1)+v2)+v3
        a64,b64=_split(raw,64)
        a32,b32=_split(a64+b64,32)
        warp=a32+b32
    else:
        carry=tl.zeros((128,),tl.float32)
        carry1=_part4(a,carry)
        carry2=_part4(b,carry1)
        carry3=_part4(c,carry2)
        summed=_part4(d,carry3)
        hi0,hi1=tl.split(tl.reshape(summed,(32,2,2)))
        v0,v2=tl.split(hi0)
        v1,v3=tl.split(hi1)
        warp=((v0+v1)+v2)+v3
    mean=tl.sum(warp,axis=0)*(1./2048.)
    if MEAN is not None:
        tl.store(MEAN+row,mean)
    inv=tl.rsqrt(mean+EPS)
    w=1.+tl.load(W+(row%4)*2048+k).to(tl.float32)
    tl.store(OUT+i,(x*inv)*w)

def normalize(module,hidden,block=None,injection=None,*,single_rows=False,trace=None):
    """Combine an optional residual update with the per-stream RMS calculation."""
    m=len(hidden)
    if (hidden.shape!=(m,8192) or hidden.dtype!=torch.bfloat16
            or module.norm_weight.numel()!=8192 or not module.norm_weight.is_contiguous()
            or (block is None)!=(injection is None)):
        raise ValueError('Expected a BF16 Qwen4 HC matrix and an optional injected block')
    if not single_rows and m<32:
        raise ValueError('Use the single-row reduction for verification')
    hidden=hidden.contiguous()
    if block is not None:
        if (block.shape!=(m,2048) or injection.shape!=(m,4)
                or block.dtype!=hidden.dtype or injection.dtype!=hidden.dtype):
            raise ValueError('Invalid Qwen4 HC injection')
        block,injection=block.contiguous(),injection.contiguous()
        residual=torch.empty_like(hidden)
    else:
        residual=hidden
    xn=torch.empty_like(hidden)
    _norm[(len(hidden)*4,)](hidden,block,injection,module.norm_weight,residual,xn,trace,module.eps,single_rows,
                            num_warps=4 if single_rows else 1,enable_fp_fusion=False)
    return residual,xn

@tr.jit
def _gate(G,X,SIG,Y,B:tl.constexpr):
    row=tl.program_id(0)
    h=tl.program_id(1)*B+tl.arange(0,B)
    accum=tl.zeros((B,),tl.float32)
    for stream in tl.static_range(4):
        i=row*8192+stream*2048+h
        code=tl.load(G+i).to(tl.uint16,bitcast=True).to(tl.int32)
        gain=tl.load(SIG+code).to(tl.float32)
        x=tl.load(X+i).to(tl.float32)
        product=(gain*x).to(tl.bfloat16).to(tl.float32)
        accum=accum+product
    tl.store(Y+row*2048+h,accum*.25)

def gate(g,x,sig):
    """Round the sigmoid, then its product, before summing streams in order."""
    if (g.shape!=x.shape or x.shape[1]!=8192 or g.dtype!=torch.bfloat16
            or x.dtype!=g.dtype or g.device!=x.device or sig.device!=x.device):
        raise ValueError('Expected matching Qwen4 HC gate rows')
    y=x.new_empty(len(g),2048)
    _gate[(len(g),4)](g.contiguous(),x.contiguous(),sig,y,512,num_warps=4,enable_fp_fusion=False)
    return y


@tr.jit
def _merge_down(P,OUT,M:tl.constexpr):
    n=tl.program_id(0)*32+tl.arange(0,32)
    r=tl.program_id(1)
    value=tl.zeros((32,),tl.float32)
    # An unordered reduction differs on some large-dynamic-range inputs.
    for j in tl.static_range(43):
        value+=tl.load(P+(j*M+r)*256+n).to(tl.float32)
    tl.store(OUT+r*256+n,value)


def down(x,weight):
    """Share the 256 x 8192 projection, including cuBLAS's BF16 partials.

    On the pinned GB10 image, cancellation probes place each boundary at
    192 input columns. The last of the 43 tiles has 128 live columns.
    """
    from .hc_projection import _partial
    m=len(x)
    if (not 2<=m<=8 or x.shape!=(m,8192) or weight.shape!=(256,8192)
            or x.dtype!=torch.bfloat16 or weight.dtype!=x.dtype
            or not x.is_contiguous() or not weight.is_contiguous()):
        raise ValueError('Invalid Qwen4 HC down projection')
    p=x.new_empty(43,m,256)
    out=x.new_empty(m,256)
    _partial[(16,43)](x,weight,p,8192,256,43,192,16,64,m,num_warps=2,num_stages=2)
    _merge_down[(8,m)](p,out,m,num_warps=1)
    return out


@lru_cache(maxsize=2)
def checked_sigmoid(device):
    """Build once before graph capture. Detect incompatible reduction orders."""
    from types import SimpleNamespace
    # Every BF16 bit pattern indexes its own Torch sigmoid. This table is
    # independent of model data and never contains checkpoint parameters.
    sig=torch.arange(65536,dtype=torch.int32,device=device).to(torch.int16).view(torch.bfloat16).sigmoid()
    rng=torch.Generator(device=device).manual_seed(812)
    def rand(*shape):
        return torch.randn(*shape,device=device,dtype=torch.bfloat16,generator=rng)
    module=SimpleNamespace(norm_weight=rand(8192),eps=1e-6)
    w=rand(256,8192)
    for m in (2,3,4,6,8):
        x=rand(m,8192)
        ref=torch.cat([torch.nn.functional.linear(row,w) for row in x.split(1)])
        if not torch.equal(down(x,w),ref):
            raise RuntimeError('Unsupported HC split order, disable SPARK_QWEN4_FUSED_HC')
    for m in (2,37):
        h,block,inj=rand(m,8192),rand(m,2048),rand(m,4)
        r=h+(block[:,None,:]*inj[:,:,None]).flatten(1)
        v=r.float().view(m,4,2048)
        squares=v.square()
        ref=(torch.cat([x.mean(-1) for x in squares.split(1)]) if m==2 else squares.mean(-1))
        affine=1+module.norm_weight.float().view(4,2048)
        xn=(v*torch.rsqrt(ref[...,None]+module.eps)*affine).bfloat16().flatten(1)
        means=torch.empty_like(ref)
        residual,actual=normalize(module,h,block,inj,single_rows=m==2,trace=means)
        g=rand(m,8192)
        if not (torch.equal(r,residual) and torch.equal(ref,means) and torch.equal(xn,actual)
                and torch.equal(gate(g,xn,sig),(g.sigmoid()*xn).view(m,4,-1).mean(1))):
            raise RuntimeError('Unsupported HC arithmetic, disable SPARK_QWEN4_FUSED_HC')
    return sig
