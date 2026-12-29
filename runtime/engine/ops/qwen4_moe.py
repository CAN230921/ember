"""Reference routed and shared experts for Qwen4 checkpoints."""

import torch
from torch import nn
from torch.nn import functional as F
from .m0_refs import fp8_blockwise_dequant, nvfp4_dequant
from .qwen4_weights import dense_bundle, dense_linear, dense_weight


class Qwen4MoE(nn.Module):
    def __init__(self, store, prefix, config, expert_backend='torch', native_mxfp8=False):
        super().__init__()
        self.top_k = config['num_experts_per_tok']
        self.normalize = config.get('norm_topk_prob', True)
        experts = config['num_experts']
        hidden = config['hidden_size']
        intermediate = config['moe_intermediate_size']
        self.store = store
        self.expert_prefix = prefix+'.experts.'
        gate_up_name = self.expert_prefix+'gate_up_proj'
        self.fused = gate_up_name in store.weight_map
        self.nvfp4 = self.expert_prefix+'0.gate_proj.weight_scale_2' in store.weight_map
        local = config.get('ember_expert_format') == 'w4a16'
        if local and expert_backend == 'w4a4':
            raise ValueError('FP4-Local requires BF16 activations, use w4a16 or torch')
        if expert_backend == 'w4a16' and (not self.nvfp4 or self.fused or not local):
            raise ValueError('W4A16 requires a ModelOpt W4A16_NVFP4 checkpoint')
        if expert_backend not in ('torch','w4a4','w4a16'):
            raise ValueError('Unknown Qwen4 expert backend')
        if expert_backend=='w4a4' and (
            not self.nvfp4 or self.fused or (experts,hidden,intermediate,self.top_k)!=(256,2048,512,8)
        ):
            raise ValueError('Qwen4 W4A4 needs ModelOpt NVFP4 experts at geometry 256/2048/512/Top-8')
        if self.fused:
            self.gate_up = store.cpu_slice(gate_up_name)
            self.down = store.cpu_slice(self.expert_prefix+'down_proj')
            for bank, shape in (
                (self.gate_up, [experts,2*intermediate,hidden]),
                (self.down, [experts,hidden,intermediate]),
            ):
                if bank.get_dtype() != 'BF16' or bank.get_shape() != shape:
                    raise ValueError(f'Unexpected Qwen4 BF16 expert bank layout at {prefix}')
        else:
            suffixes = ('.weight','.weight_scale','.weight_scale_2','.input_scale') if self.nvfp4 else (
                '.weight','.weight_scale_inv'
            )
            if self.nvfp4 and local:
                suffixes = suffixes[:-1]  # input_scale is not used for BF16 activations
            for expert in range(experts):
                for projection in ('gate_proj','up_proj','down_proj'):
                    name = f'{self.expert_prefix}{expert}.{projection}'
                    for suffix in suffixes:
                        if name+suffix not in store.weight_map:
                            raise ValueError(f'Missing Qwen4 expert tensor {name+suffix}')
        self.register_buffer('router',dense_weight(store,prefix+'.gate'))
        self.register_buffer('shared_gate',dense_weight(store,prefix+'.shared_expert_gate'))
        shared=prefix+'.shared_expert.'
        self.fuse_shared = native_mxfp8
        if native_mxfp8:
            up,scale=dense_bundle(store,(shared+'gate_proj',shared+'up_proj'),True)
            self.register_buffer('shared_up',up)
            self.register_buffer('shared_up_scale',scale)
        else:
            self.register_buffer('shared_gate_proj',dense_weight(store,shared+'gate_proj'))
            self.register_buffer('shared_up',dense_weight(store,shared+'up_proj'))
        down,scale=dense_bundle(store,(shared+'down_proj',),native_mxfp8)
        self.register_buffer('shared_down',down)
        self.register_buffer('shared_down_scale',scale)
        self.w4a16 = None
        if expert_backend == 'w4a16':
            from .qwen4_local import PackedExperts
            self.w4a16 = PackedExperts(store,self.expert_prefix,experts,hidden,intermediate)
        self.w4a4 = None
        if expert_backend=='w4a4':
            from .qwen4_w4a4 import Qwen4W4A4
            self.w4a4 = Qwen4W4A4(store,self.expert_prefix,experts,hidden,intermediate)

    def expert(self, expert, like):
        if self.fused:
            return self.gate_up[expert].to(like.device),self.down[expert].to(like.device)
        names = (f'{self.expert_prefix}{expert}.{projection}'
                 for projection in ('gate_proj','up_proj','down_proj'))
        matrices = []
        for name in names:
            values = self.store.get(name+'.weight')
            if self.nvfp4:
                scales = self.store.get(name+'.weight_scale')
                global_scale = self.store.get(name+'.weight_scale_2')
                if (values.dtype != torch.uint8 or scales.dtype != torch.float8_e4m3fn
                        or scales.shape != (values.shape[0], values.shape[1]//8)
                        or global_scale.numel() != 1):
                    raise ValueError(f'Invalid ModelOpt NVFP4 expert at {name}')
                matrix = nvfp4_dequant(values,scales,global_scale)
            else:
                scales = self.store.get(name+'.weight_scale_inv')
                if values.dtype != torch.float8_e4m3fn:
                    raise ValueError(f'Expected an E4M3 expert tensor at {name}')
                matrix = fp8_blockwise_dequant(values,scales)
            matrices.append(matrix.to(like.dtype))
        gate,up,down = matrices
        return torch.cat((gate,up)),down

    def forward(self, x, preserve_rows=False, batch_verify=False):
        if preserve_rows and len(x)>1:
            return torch.cat([self(row) for row in x.split(1)])
        if batch_verify:
            from .row_linear import per_row_linear
            logits=per_row_linear(x,self.router)
            shared_logits=per_row_linear(x,self.shared_gate)
        else:
            logits=F.linear(x,self.router)
            shared_logits=F.linear(x,self.shared_gate)
        weights, ids = logits.float().softmax(dim=-1).topk(self.top_k)
        if self.normalize:
            weights = weights / weights.sum(dim=-1,keepdim=True)
        weights = weights.to(logits.dtype)
        if self.w4a16 is not None:
            routed = self.w4a16(x,ids,weights)
        elif self.w4a4 is not None:
            routed = self.w4a4(x,ids,weights)
        else:
            routed = torch.zeros_like(x)
            for expert in ids.unique(sorted=True).tolist():
                rows, slots = (ids==expert).nonzero(as_tuple=True)
                gate_up,down = self.expert(expert,x)
                gate, up = F.linear(x[rows],gate_up).chunk(2,dim=-1)
                values = F.linear(F.silu(gate)*up,down) * weights[rows,slots,None]
                routed.index_add_(0,rows,values)
        if self.fuse_shared:
            gate,up=dense_linear(x,self.shared_up,self.shared_up_scale).chunk(2,-1)
        else:
            gate,up=F.linear(x,self.shared_gate_proj),F.linear(x,self.shared_up)
        activated = F.silu(gate)*up
        shared = dense_linear(activated,self.shared_down,self.shared_down_scale)
        if hasattr(self,'output_delta'):
            shared = self.output_delta(activated,shared)
        return routed + shared * shared_logits.sigmoid()
