"""Sparse single-sequence GQA over Qwen4's unquantized KV history."""

import torch
import triton
import triton.language as tl
from .kv_cache import PagedBF16KV


@triton.jit(do_not_specialize=['START'])
def _attention(Q, KV, IDS, OUT, START, WIDTH:tl.constexpr,
               KV_HEADS:tl.constexpr, GROUP:tl.constexpr, DIM:tl.constexpr,
               BT:tl.constexpr, BH:tl.constexpr, PAGE:tl.constexpr, DYNAMIC:tl.constexpr=False):
    row=tl.program_id(0)
    group=tl.program_id(1)
    heads=tl.arange(0,BH)
    dim=tl.arange(0,DIM)
    slots=tl.arange(0,BT)
    qbase=(row*KV_HEADS*GROUP+group*GROUP+heads[:,None])*DIM
    query=tl.load(Q+qbase+dim[None,:],heads[:,None]<GROUP,0)
    best=tl.full((BH,),float('-inf'),tl.float32)
    normalizer=tl.full((BH,),0,tl.float32)
    result=tl.full((BH,DIM),0,tl.float32)
    if DYNAMIC:
        position=tl.load(START+row).to(tl.int32)
    else:
        position=START+row
    limit=tl.minimum(WIDTH,position+1)
    for block in range(tl.cdiv(limit,BT)):
        i=block*BT+slots
        if IDS is None:
            tokens=i
            valid=i<limit
        else:
            tokens=tl.load(IDS+row*WIDTH+i,i<limit,-1)
            valid=(i<limit)&(tokens>=0)&(tokens<=position)
        if PAGE:
            base=tl.load(KV+tokens//PAGE,valid,0).to(tl.pointer_type(tl.bfloat16))
            row_offset=(tokens%PAGE*KV_HEADS+group)*(2*DIM)
            address=base[:,None]+row_offset[:,None]+dim[None,:]
        else:
            offset=(tokens[:,None]*KV_HEADS+group)*(2*DIM)+dim[None,:]
            address=KV+offset
        key=tl.load(address,valid[:,None],0)
        value=tl.load(address+DIM,valid[:,None],0)
        scores=tl.dot(query,tl.trans(key)).to(tl.float32)*(DIM**-0.5)
        scores=tl.where(valid[None,:],scores,float('-inf'))
        current=tl.maximum(best,tl.max(scores,axis=1))
        decay=tl.exp(best-current)
        probabilities=tl.exp(scores-current[:,None])
        result=result*decay[:,None]+tl.dot(probabilities.to(tl.bfloat16),value)
        normalizer=normalizer*decay+tl.sum(probabilities,axis=1)
        best=current
    tl.store(OUT+qbase+dim[None,:],result/normalizer[:,None],heads[:,None]<GROUP)


def sparse_attention(query,history,indices,start):
    rows,heads,dim=query.shape
    kv_heads=history.shape[1]
    if query.dtype!=torch.bfloat16 or history.dtype!=torch.bfloat16 or heads%kv_heads or dim!=256:
        raise ValueError('Unsupported BF16 QSA geometry')
    query=query.contiguous()
    result=torch.empty_like(query)
    paged=isinstance(history,PagedBF16KV)
    table=history.block_table if paged else history
    _attention[(rows,kv_heads)](query,table,indices.contiguous(),result,start,
        indices.shape[1],kv_heads,heads//kv_heads,dim,64,16,history.block_size if paged else 0,num_warps=4)
    return result


def graph_attention(query, history, positions, indices=None):
    """Replay against a static KV arena, with dense or explicitly selected keys."""
    rows, heads, dim = query.shape
    capacity, kv_heads, width = history.shape
    if (query.dtype != torch.bfloat16 or history.dtype != query.dtype or dim != 256
            or heads != 16 or kv_heads != 2 or width != 512 or not history.is_contiguous()
            or positions.shape != (rows,) or positions.dtype != torch.int64
            or not positions.is_contiguous()):
        raise ValueError('Invalid Qwen4 static attention layout')
    result = torch.empty_like(query, memory_format=torch.contiguous_format)
    if indices is not None:
        if indices.shape != (rows,2051) or indices.dtype!=torch.int32 or not indices.is_contiguous():
            raise ValueError('Invalid Qwen4 graph indices')
        capacity = indices.shape[1]
    _attention[(rows,kv_heads)](query.contiguous(),history,indices,result,positions,
        capacity,kv_heads,heads//kv_heads,dim,64,16,0,True,num_warps=4,num_stages=1)
    return result
