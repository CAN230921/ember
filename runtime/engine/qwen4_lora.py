"""One immutable PEFT adapter per Qwen4 engine and prefix-cache namespace.

Weights are never merged. Only the three language projections used by
caglios trial25 are supported. Unknown keys fail before any layer is changed.
"""
import json
import math
from pathlib import Path
import re

import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load_file
from .limits import per_row


_KEY = re.compile(
    r'base_model\.model\.model\.language_model\.layers\.(0|[1-9][0-9]*)\.'
    r'(linear_attn\.out_proj|self_attn\.o_proj|mlp\.shared_expert\.down_proj)\.lora_([AB])\.weight'
)


class LowRankDelta(nn.Module):
    def __init__(self, a, b, scale, device):
        super().__init__()
        self.register_buffer('a', a.to(device=device, dtype=torch.bfloat16), persistent=False)
        self.register_buffer('b', b.to(device=device, dtype=torch.bfloat16), persistent=False)
        self.scale = scale

    def forward(self, x, base):
        # A multi-row GEMM can round differently from the single-token GEMV.
        if per_row(len(x)):
            delta = torch.cat([F.linear(F.linear(row, self.a), self.b) for row in x.split(1)])
        else:
            delta = F.linear(F.linear(x, self.a), self.b)
        return torch.add(base, delta, alpha=self.scale)


def attach_adapter(engine, directory):
    """Call once during construction, prior to graph capture and any prefill."""
    if engine.config.get('model_type') != 'qwen4_moe_text':
        raise ValueError('LoRA requires a Qwen4 text model')
    if getattr(engine, 'qwen4_adapter', False) or engine._decode_graphs or engine._verify_graphs:
        raise ValueError('Cannot replace an adapter or change captured graphs')
    root = Path(directory)
    cfg = json.loads((root/'adapter_config.json').read_text())
    rank = cfg.get('r')
    alpha = cfg.get('lora_alpha')
    if (cfg.get('base_model_name_or_path') != 'Qwen/Qwen4-35B-A3B'
            or cfg.get('peft_type') != 'LORA' or cfg.get('bias','none') != 'none'
            or type(rank) is not int or not 1 <= rank <= 256
            or type(alpha) not in (int, float) or not math.isfinite(alpha) or alpha <= 0
            or any(cfg.get(k) for k in ('rank_pattern','alpha_pattern','use_dora','use_rslora',
                                         'modules_to_save','fan_in_fan_out','lora_bias','target_parameters',
                                         'alora_invocation_tokens','use_qalora','use_bdlora'))):
        raise ValueError('Unsupported Qwen4 PEFT configuration')
    pairs = {}
    for key, tensor in load_file(str(root/'adapter_model.safetensors'), device='cpu').items():
        match = _KEY.fullmatch(key)
        if not match:
            raise ValueError(f'Unexpected adapter tensor {key}')
        index, name, side = match.groups()
        if tensor.dtype not in (torch.float32,torch.bfloat16,torch.float16) or not tensor.isfinite().all():
            raise ValueError(f'Invalid LoRA weight at {key}')
        pairs.setdefault((int(index),name), {})[side] = tensor
    if not pairs:
        raise ValueError('Empty LoRA')
    pending = []
    for (index, name), pair in pairs.items():
        if index >= len(engine.layers) or set(pair) != {'A','B'}:
            raise ValueError(f'Invalid or incomplete LoRA pair at {index}.{name}')
        layer = engine.layers[index]
        if name == 'mlp.shared_expert.down_proj':
            target = layer.moe
            weight = target.shared_down
        else:
            target = layer.attention
            if (layer.layer_type == 'linear_attention') != name.startswith('linear_attn.'):
                raise ValueError(f'Wrong attention type at {index}.{name}')
            weight = target.out
        if pair['A'].shape != (rank,weight.shape[1]) or pair['B'].shape != (weight.shape[0],rank):
            raise ValueError(f'Wrong LoRA shape at {index}.{name}')
        # Trial25 carries zero tensors for inactive projections. Skip their GEMMs.
        if pair['A'].count_nonzero() and pair['B'].count_nonzero():
            pending.append((target,LowRankDelta(pair['A'],pair['B'],alpha/rank,weight.device)))
    if not pending:
        raise ValueError('Adapter has no active projections')
    for target, delta in pending:
        target.output_delta = delta
    engine.qwen4_adapter = dict(rank=rank, projections=len(pairs), active=len(pending))
    return engine.qwen4_adapter
