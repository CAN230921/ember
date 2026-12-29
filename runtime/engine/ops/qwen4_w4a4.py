"""Pack ModelOpt NVFP4 expert banks for Ember's SM121 grouped GEMMs."""

import math
from typing import NamedTuple

import torch
from torch import nn


class PackedExperts(NamedTuple):
    w13: torch.Tensor
    w13_swizzled: torch.Tensor
    w13_alpha: torch.Tensor
    w2: torch.Tensor
    w2_swizzled: torch.Tensor
    w2_alpha: torch.Tensor
    a13_multiplier: torch.Tensor
    a2_multiplier: torch.Tensor


def swizzle_expert_scales(scales):
    """Convert row-major E4M3 bytes to [row tile, column tile, 32, 4, 4]."""
    experts, rows, columns = scales.shape
    if scales.dtype != torch.uint8 or rows % 128 or columns % 4:
        raise ValueError('Expected an aligned NVFP4 scale bank of raw E4M3 bytes')
    return (scales.reshape(experts,rows//128,4,32,columns//4,4)
            .permute(0,1,4,3,2,5).contiguous().reshape_as(scales))


def pack_nvfp4_experts(get, prefix, experts, hidden, intermediate):
    """Preserve each projection's FP4 data and FP32 global weight scale."""
    if experts <= 0 or hidden <= 0 or intermediate <= 0 or hidden % 128 or intermediate % 128:
        raise ValueError('Qwen4 W4A4 requires nonempty 128-aligned expert banks')
    w13 = torch.empty((experts,2*intermediate,hidden//2),dtype=torch.uint8)
    w2 = torch.empty((experts,hidden,intermediate//2),dtype=torch.uint8)
    s13 = torch.empty((experts,2*intermediate,hidden//16),dtype=torch.uint8)
    s2 = torch.empty((experts,hidden,intermediate//16),dtype=torch.uint8)
    g13 = torch.empty((experts,2),dtype=torch.float32)
    g2 = torch.empty(experts,dtype=torch.float32)
    activation = [None,None]

    def scalar(name):
        value = get(name)
        if value.dtype != torch.float32 or value.numel() != 1:
            raise ValueError(f'Expected an FP32 scalar at {name}')
        value = value.item()
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f'Expected a finite positive scale at {name}')
        return value

    for expert in range(experts):
        for slot,projection in enumerate(('up_proj','gate_proj','down_proj')):
            name = f'{prefix}{expert}.{projection}'
            weights = get(name+'.weight')
            scales = get(name+'.weight_scale')
            weight_global = scalar(name+'.weight_scale_2')
            input_scale = scalar(name+'.input_scale')
            phase = int(slot==2)
            if activation[phase] is None:
                activation[phase] = input_scale
            elif activation[phase] != input_scale:
                raise ValueError(f'Qwen4 W4A4 needs a shared activation scale per GEMM at {name}')
            if phase:
                packed,block = w2[expert],s2[expert]
                g2[expert] = weight_global
            else:
                rows = slice(slot*intermediate,(slot+1)*intermediate)
                packed,block = w13[expert,rows],s13[expert,rows]
                g13[expert,slot] = weight_global
            if (weights.dtype != torch.uint8 or weights.shape != packed.shape
                    or scales.dtype != torch.float8_e4m3fn or scales.shape != block.shape):
                raise ValueError(f'Unexpected ModelOpt NVFP4 tensors at {name}')
            packed.copy_(weights)
            block.copy_(scales.view(torch.uint8))

    a13,a2 = (torch.tensor([scale],dtype=torch.float32) for scale in activation)
    return PackedExperts(w13,swizzle_expert_scales(s13),g13*a13,
                         w2,swizzle_expert_scales(s2),g2*a2,a13.reciprocal(),a2.reciprocal())


class Qwen4W4A4(nn.Module):
    def __init__(self, store, prefix, experts, hidden, intermediate):
        super().__init__()
        from moe_upfirst import allocate_workspace, run_moe_w4a4
        self.run_kernel = run_moe_w4a4
        self.allocate_workspace = allocate_workspace
        self._workspace = None
        bank = pack_nvfp4_experts(store.get_cpu,prefix,experts,hidden,intermediate)
        for name,value in bank._asdict().items():
            self.register_buffer(name,value.to(store.device),persistent=False)

    def forward(self, x, ids, weights):
        key = (len(x),torch.cuda.current_stream(x.device).cuda_stream)
        capturing = torch.cuda.is_current_stream_capturing()
        if capturing or self._workspace is None or self._workspace[0]!=key:
            experts,rows,_ = self.w13.shape
            scratch = self.allocate_workspace(len(x),x.shape[1],rows//2,experts,ids.shape[1],
                                              True,x.device,split_w13_scales=True)
            if not capturing:
                self._workspace = (key,scratch)
        else:
            scratch = self._workspace[1]
        # Captured launches own their scratch through the graph allocator.
        # An eager call can replace its cache while several graph layouts live.
        return self.run_kernel(
            x.contiguous(),ids.to(torch.int32).contiguous(),weights.float().contiguous(),
            self.w13,self.w13_swizzled,self.w13_alpha,
            self.w2,self.w2_swizzled,self.w2_alpha,
            self.a13_multiplier,self.a2_multiplier,torch.empty_like(x,memory_format=torch.contiguous_format),
            scratch,
        )
