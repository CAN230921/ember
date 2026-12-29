"""Read the original MXFP8 output matrix once for multiple BF16 logit rows."""
import torch
import triton as tr
import triton.language as tl
from .row_gemv import _halve


@tr.jit
def _head(X, W, S, Y, M:tl.constexpr, BM:tl.constexpr, BN:tl.constexpr, U:tl.constexpr, PAIRED:tl.constexpr=False):
    n=tl.program_id(0)*BN + tl.arange(0,BN)
    m=tl.arange(0,BM)
    lane=tl.arange(0,16)
    acc=tl.zeros((BM,BN,16),tl.float32)
    # cuBLAS M=1 on this shape uses 16 ascending lanes, then halves.
    # Block widths are 32, covering two consecutive steps of the same lane.
    for g in range(0,64,U):
        for j in tl.static_range(U):
            sc=tl.load(S+n*64+g+j).to(tl.uint32)
            factor=(sc << 23).to(tl.float32,bitcast=True)
            if PAIRED:
                k=(g+j)*32+tl.arange(0,32)
                w=tl.load(W+n[:,None]*2048+k[None,:]).to(tl.float8e4nv,bitcast=True).to(tl.float32)
                x=tl.load(X+m[:,None]*2048+k[None,:],m[:,None]<M,0).to(tl.float32)
                x0,x1=tl.split(tl.permute(tl.reshape(x,(BM,2,16)),(0,2,1)))
                w0,w1=tl.split(tl.permute(tl.reshape(w*factor[:,None],(BN,2,16)),(0,2,1)))
                acc=acc+x0[:,None,:]*w0[None,:,:]
                acc=acc+x1[:,None,:]*w1[None,:,:]
            else:
                for part in tl.static_range(2):
                    k=(g+j)*32+part*16+lane
                    b=tl.load(W+n[:,None]*2048+k[None,:])
                    w=b.to(tl.float8e4nv,bitcast=True).to(tl.float32)*factor[:,None]
                    x=tl.load(X+m[:,None]*2048+k[None,:],m[:,None]<M,0).to(tl.float32)
                    acc=acc+x[:,None,:]*w[None,:,:]
    acc=_halve(acc,BM,BN,8)
    acc=_halve(acc,BM,BN,4)
    acc=_halve(acc,BM,BN,2)
    acc=_halve(acc,BM,BN,1)
    out=tl.reshape(acc,(BM,BN))
    tl.store(Y+m[:,None]*248320+n[None,:],out,m[:,None]<M)


class MXHead:
    def __init__(self,store):
        w=store.get('lm_head.weight')
        s=store.get('lm_head.weight_scale')
        if (w.dtype!=torch.float8_e4m3fn or w.shape!=(248320,2048)
                or s.dtype!=torch.uint8 or s.shape!=(248320,64)
                or not w.is_contiguous() or not s.is_contiguous()
                or not w.is_cuda or w.device!=s.device):
            raise ValueError('Expected native packed FP4-Local MXFP8 head')
        # This fast path requires normal FP32 power-of-two scales and BF16 results.
        low,high=torch.aminmax(s)
        if int(low)<16 or int(high)>237:
            raise ValueError('Output head scaling outside exact native range')
        self.weight=w.view(torch.uint8)
        self.scales=s
        self.scale_range=(int(low),int(high))

    def __call__(self,x,*,bn=8,warps=None,stages=2,unroll=4,paired=None):
        if (x.ndim!=2 or not 1<=len(x)<=8 or x.shape[1]!=2048 or x.device!=self.weight.device
                or x.dtype!=torch.bfloat16 or bn not in (4,8,16,32) or unroll not in (1,2,4,8)):
            raise ValueError('Unsupported Qwen4 head input')
        if paired is None:
            paired=len(x)==2
        if warps is None:
            warps=4 if paired else 8
        out=x.new_empty((len(x),248320))
        _head[(248320//bn,)](x.contiguous(),self.weight,self.scales,out,len(x),
            tr.next_power_of_2(len(x)),bn,unroll,paired,num_warps=warps,num_stages=stages)
        return out.float()


class DraftMXHead:
    """Alternate projection for MTP proposals only. Target logits stay canonical."""
    def __init__(self,store):
        from .qwen4_weights import dense_bundle
        self.weight,self.scales=dense_bundle(store,['lm_head'],native_mxfp8=True)
        if self.scales is None:
            raise ValueError('Expected an MXFP8 output head')

    def __call__(self,x):
        from .qwen4_weights import dense_linear
        return dense_linear(x,self.weight,self.scales).float()
