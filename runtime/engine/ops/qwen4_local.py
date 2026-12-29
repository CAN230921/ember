"""Read-only ModelOpt FP4-Local paths. No requantization or checkpoint writes."""
import math
import os
import torch
from torch import nn
from torch.nn import functional as F


def decode_nvfp4(packed, scales, global_scale):
    """E2M1 low nibble first. Scale by E4M3 per 16, then FP32 per matrix."""
    if (packed.dtype != torch.uint8 or packed.shape[-1] % 8 or
            scales.dtype not in (torch.uint8, torch.float8_e4m3fn) or
            scales.shape != (*packed.shape[:-1], packed.shape[-1] // 8) or
            global_scale.dtype != torch.float32 or global_scale.numel() != 1):
        raise ValueError('Invalid ModelOpt NVFP4 group layout')
    # Decode the sign, two exponent bits (bias 1), and mantissa independently.
    codes = torch.stack((packed & 15, packed >> 4), -1).flatten(-2)
    exp = (codes >> 1) & 3
    mantissa = (codes & 1).float() * 0.5
    mag = torch.where(exp == 0, mantissa, (1 + mantissa) * (1 << (exp.clamp_min(1)-1)).float())
    values = torch.where(codes >= 8, -mag, mag).unflatten(-1, (-1, 16))
    factors = scales.view(torch.float8_e4m3fn).float() * global_scale.reshape(())
    return (values * factors.unsqueeze(-1)).flatten(-2).bfloat16()


def pack_bank(get, prefix, experts, hidden, inter):
    """Keep original nibble and scale bytes; the two projections need distinct globals."""
    if hidden % 16 or inter % 16:
        raise ValueError('NVFP4 expert widths must be divisible by 16')
    w13 = torch.empty(experts, 2*inter, hidden//2, dtype=torch.uint8)
    s13 = torch.empty(experts, 2*inter, hidden//16, dtype=torch.uint8)
    g13 = torch.empty(experts, 2, dtype=torch.float32)
    w2 = torch.empty(experts, hidden, inter//2, dtype=torch.uint8)
    s2 = torch.empty(experts, hidden, inter//16, dtype=torch.uint8)
    g2 = torch.empty(experts, dtype=torch.float32)
    for e in range(experts):
        for slot, proj in enumerate(('up_proj', 'gate_proj', 'down_proj')):
            name = f'{prefix}{e}.{proj}'
            w, s, g = (get(name + suffix) for suffix in ('.weight', '.weight_scale', '.weight_scale_2'))
            if slot == 2:
                dst, blocks = w2[e], s2[e]
            else:
                rows = slice(slot*inter, (slot+1)*inter)
                dst, blocks = w13[e, rows], s13[e, rows]
            if (w.dtype != torch.uint8 or w.shape != dst.shape or
                    s.dtype != torch.float8_e4m3fn or s.shape != blocks.shape or
                    g.dtype != torch.float32 or g.numel() != 1 or
                    not math.isfinite(g.item()) or g.item() <= 0):
                raise ValueError(f'Invalid W4A16 expert at {name}')
            dst.copy_(w)
            blocks.copy_(s.view(torch.uint8))
            if slot == 2:
                g2[e] = g.item()
            else:
                g13[e, slot] = g.item()
    return dict(w13=w13, s13=s13, g13=g13, w2=w2, s2=s2, g2=g2)


class PackedExperts(nn.Module):
    """Direct BF16-activation dispatch for both target and MTP routed experts."""
    def __init__(self, store, prefix, experts, hidden, inter):
        super().__init__()
        if torch.device(store.device).type == 'cuda' and (hidden % 512 or inter % 128):
            raise ValueError('Unsupported CUDA W4A16 expert geometry')
        self.grouped = os.environ.get('SPARK_QWEN4_GROUPED','0')=='1'
        for name, tensor in pack_bank(store.get_cpu, prefix, experts, hidden, inter).items():
            self.register_buffer(name, tensor.to(store.device), persistent=False)

    def forward(self, x, ids, weights):
        if x.is_cuda:
            if (self.grouped and (2<=len(x)<=8 or len(x)>=32)
                    and ids.shape[1]==8 and self.w13.shape==(256,1024,1024)):
                from .qwen4_grouped_triton import grouped
                if len(x)>=384:
                    return grouped(x,ids,weights,self,tile=32,stages=2)
                return grouped(x,ids,weights,self)
            from .mtp_moe_fp4 import routed
            return routed(x, weights, ids, self.w13, self.s13, self.g13, self.w2, self.s2, self.g2)
        output = torch.zeros_like(x, dtype=torch.float32)
        for expert in ids.unique().tolist():
            rows, slots = torch.where(ids == expert)
            up, gate = (F.linear(x[rows], decode_nvfp4(w, s, g))
                        for w, s, g in zip(self.w13[expert].chunk(2), self.s13[expert].chunk(2),
                                           self.g13[expert].unbind()))
            down = decode_nvfp4(self.w2[expert], self.s2[expert], self.g2[expert])
            y = F.linear(F.silu(gate) * up, down)
            output.index_add_(0, rows, y.float() * weights[rows, slots, None].float())
        return output.to(x.dtype)
