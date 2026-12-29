"""Weight-only decoding for the Qwen4 reference runtime."""

import torch


def mxfp8_dequant(weight, scale):
    """Decode row-local groups of 32 using the E8M0 exponent bytes."""
    if weight.ndim != 2 or weight.dtype != torch.float8_e4m3fn:
        raise ValueError('Expected a two-dimensional E4M3 MXFP8 weight')
    rows, columns = weight.shape
    scale_dtypes = (torch.uint8, getattr(torch, 'float8_e8m0fnu', None))
    if (columns % 32 or scale.shape != (rows, columns//32)
            or scale.dtype not in scale_dtypes):
        raise ValueError('MXFP8 requires one E8M0 scale for every 32 input columns')
    encoded = scale.view(torch.uint8)
    if (encoded == 255).any():
        raise ValueError('MXFP8 scale contains the E8M0 NaN encoding')
    exponent = encoded.to(torch.int32) - 127
    groups = weight.float().reshape(rows, columns//32, 32)
    return torch.ldexp(groups, exponent.unsqueeze(-1)).reshape(rows, columns).bfloat16()


def dense_weight(store, name):
    """Load a BF16 weight or widen a ModelOpt MXFP8 weight to BF16 once."""
    weight = store.get(name+'.weight')
    scale = name+'.weight_scale'
    if scale in store.weight_map:
        blocks = store.get(scale)
        if weight.shape[0] <= 8192:
            return mxfp8_dequant(weight, blocks)
        # Bound staging memory for a 248320 x 2048 output head.
        if blocks.shape != (weight.shape[0], weight.shape[1]//32):
            raise ValueError(f'MXFP8 scale shape mismatch at {name}')
        result = torch.empty_like(weight, dtype=torch.bfloat16)
        for start in range(0, len(weight), 4096):
            part = slice(start, start+4096)
            result[part] = mxfp8_dequant(weight[part], blocks[part])
        return result
    if weight.dtype != torch.bfloat16:
        raise ValueError(f'Expected BF16 or MXFP8 dense weight at {name}')
    return weight


def dense_bundle(store, names, native_mxfp8=False):
    """Preserve MXFP8 checkpoint bytes when the whole fused projection agrees."""
    scaled = [name+'.weight_scale' in store.weight_map for name in names]
    if native_mxfp8 and all(scaled):
        from .qwen4_w4a4 import swizzle_expert_scales
        weights, scales = [], []
        for name in names:
            weight = store.get(name+'.weight')
            scale = store.get(name+'.weight_scale')
            if (weight.ndim!=2 or weight.dtype!=torch.float8_e4m3fn
                    or weight.shape[1]%128 or weight.shape[0]%128
                    or scale.shape!=(weight.shape[0],weight.shape[1]//32)
                    or scale.dtype not in (torch.uint8,getattr(torch,'float8_e8m0fnu',None))):
                raise ValueError(f'Unexpected native MXFP8 projection at {name}')
            if (scale.view(torch.uint8)==255).any():
                raise ValueError(f'Invalid E8M0 scale at {name}')
            weights.append(weight)
            scales.append(scale.view(torch.uint8))
        weight = weights[0] if len(weights)==1 else torch.cat(weights)
        scales = torch.cat(scales).unsqueeze(0)
        return weight,swizzle_expert_scales(scales).flatten()
    parts = [dense_weight(store,name) for name in names]
    return (parts[0] if len(parts)==1 else torch.cat(parts)),None


def dense_linear(x, weight, scales=None):
    if scales is None:
        return torch.nn.functional.linear(x,weight)
    from flashinfer.gemm import mm_mxfp8
    from flashinfer.quantization import mxfp8_quantize
    quantized,decales = mxfp8_quantize(x.contiguous(),is_sf_swizzled_layout=True)
    return mm_mxfp8(quantized,weight.T,decales.flatten(),scales,out_dtype=x.dtype)
