"""Checkpoint layout and independent Transformers oracle for Qwen4 text."""

from copy import deepcopy
import json

import pytest
import torch
from safetensors.torch import save_file

from engine.model import GreedyEngineRef
from engine.run_qwen4 import generate, load_config
from engine.weights import WeightStore


@pytest.fixture(scope='module')
def reference():
    upstream = pytest.importorskip('transformers.models.qwen4_moe.modeling_qwen4_moe')
    torch.manual_seed(42)
    config = upstream.Qwen4MoeTextConfig(
        vocab_size=160,hidden_size=128,num_hidden_layers=3,
        layer_types=['linear_attention','linear_attention','full_attention'],
        linear_num_key_heads=2,linear_num_value_heads=4,
        linear_key_head_dim=8,linear_value_head_dim=8,
        num_attention_heads=4,num_key_value_heads=2,head_dim=16,
        rope_parameters={'rope_type':'default','rope_theta':10_000_000.0,'partial_rotary_factor':0.5,
                         'mrope_section':[2,1,1]},
        indexer_n_heads=2,indexer_kv_heads=1,indexer_head_dim=16,indexer_budget=8,indexer_compress_ratio=4,
        num_experts=4,num_experts_per_tok=2,moe_intermediate_size=128,shared_expert_intermediate_size=32,
        hc_count=4,hc_lowrank=16,ple_layer_ids=[2],ple_embed_dim=32,heads_per_ngram=2,
        ngram_vocab_size_base=257,make_ngram_vocab_size_divisible_by=16,split_ngram_parts=2,
        output_gate_type='sigmoid',initializer_range=0.06,
        bos_token_id=1,eos_token_id=1,max_position_embeddings=256,tie_word_embeddings=False,
        attn_implementation='eager',
    )
    model = upstream.Qwen4MoeForCausalLM(config).eval().to(torch.bfloat16)
    # Exercise nonzero PLE convolution and n-gram projections.
    with torch.no_grad():
        model.model.layers[1].ple.conv1d.weight.normal_(std=0.06)
    return model


def save_fixture(root, reference, precision):
    tensors = {}
    quantized_layers = {}
    for name,parameter in reference.state_dict().items():
        tensor = parameter.detach().clone().contiguous()
        if name.startswith('model.'):
            name = 'model.language_model.'+name.removeprefix('model.')
        if name.endswith('ngram_embedding.weight'):
            base = name.removesuffix('.weight')
            if precision!='bf16':
                scale = torch.tensor(0.0157,dtype=torch.bfloat16)
                tensor = (tensor.float()/scale).to(torch.float8_e4m3fn)
                parameter.copy_((tensor.float()*scale).bfloat16())
                tensors[base+'.weight_scale'] = scale
                quantized_layers[base] = {'quant_algo':'FP8'}
            for i,shard in enumerate(tensor.chunk(2)):
                tensors[f'{base}.shard_{i}.weight'] = shard.contiguous()
        elif precision!='bf16' and name.endswith(('.experts.gate_up_proj','.experts.down_proj')):
            base,bank = name.rsplit('.',1)
            quantized_layers[base] = {'quant_algo':'NVFP4','group_size':16}
            dequantized = []
            for expert,weights in enumerate(tensor):
                projections = (('down_proj',weights),) if bank=='down_proj' else zip(
                    ('gate_proj','up_proj'),weights.chunk(2)
                )
                parts = []
                for projection,weight in projections:
                    prefix = f'{base}.{expert}.{projection}'
                    if precision=='mixed':
                        block = 0.5
                        global_scale = {'gate_proj':0.061,'up_proj':0.092,'down_proj':0.079}[projection]
                        levels = torch.tensor([0.0,0.5,1.0,1.5,2.0,3.0,4.0,6.0])
                        magnitude = (weight.float().abs().unsqueeze(-1)-levels*block*global_scale).abs().argmin(-1)
                        codes = (magnitude+8*(weight<0)).to(torch.uint8)
                        tensors[prefix+'.weight'] = codes[:,0::2] | (codes[:,1::2]<<4)
                        tensors[prefix+'.weight_scale'] = torch.full((128,8),block).to(torch.float8_e4m3fn)
                        tensors[prefix+'.weight_scale_2'] = torch.tensor(global_scale)
                        tensors[prefix+'.input_scale'] = torch.tensor(0.9)
                        decoded = levels[magnitude]*block*global_scale
                        parts.append(torch.where(weight<0,-decoded,decoded).bfloat16())
                    else:
                        scale = (expert+1)/128
                        quantized = (weight.float()/scale).to(torch.float8_e4m3fn)
                        tensors[prefix+'.weight'] = quantized
                        tensors[prefix+'.weight_scale_inv'] = torch.full((1,1),scale)
                        parts.append((quantized.float()*scale).bfloat16())
                dequantized.append(torch.cat(parts))
            parameter.copy_(torch.stack(dequantized))
        elif precision=='mixed' and tensor.ndim==2 and tensor.shape[1]%32==0 and any(
            name.endswith(suffix) for suffix in (
                'linear_attn.in_proj_qkv.weight','linear_attn.in_proj_z.weight',
                'linear_attn.out_proj.weight','self_attn.q_proj.weight',
                'self_attn.k_proj.weight','self_attn.v_proj.weight','self_attn.o_proj.weight',
                'shared_expert.gate_proj.weight','shared_expert.up_proj.weight',
            )
        ):
            base = name.removesuffix('.weight')
            rows,columns = tensor.shape
            scales = torch.full((rows,columns//32),2.0**-8)
            scales[:,1::2] *= 2
            repeated = scales.repeat_interleave(32,dim=1)
            quantized = (tensor.float()/repeated).to(torch.float8_e4m3fn)
            tensors[name] = quantized
            tensors[base+'.weight_scale'] = (scales.log2().int()+127).byte()
            quantized_layers[base] = {'quant_algo':'MXFP8','group_size':32}
            parameter.copy_((quantized.float()*repeated).bfloat16())
        else:
            tensors[name] = tensor
    filename = 'fixture.safetensors'
    save_file(tensors,root/filename)
    config = {'model_type':'qwen4_moe','text_config':{**reference.config.to_dict(),'dtype':'bfloat16'}}
    if precision=='fp8':
        config['quantization_config'] = {'quant_method':'fp8','weight_block_size':[128,128],
                                         'weight_per_tensor':False}
    elif precision=='mixed':
        config['quantization_config'] = {'quant_method':'modelopt','quant_algo':'MIXED_PRECISION',
                                         'quantized_layers':quantized_layers}
    (root/'config.json').write_text(json.dumps(config))
    (root/'model.safetensors.index.json').write_text(json.dumps({'weight_map':dict.fromkeys(tensors,filename)}))


@pytest.mark.parametrize('precision',['bf16','fp8','mixed'])
@torch.no_grad()
def test_qwen4_checkpoint_prefill_and_decode(tmp_path, reference, precision):
    if precision!='bf16':
        reference = deepcopy(reference)
    save_fixture(tmp_path,reference,precision)
    config = load_config(tmp_path)
    store = WeightStore(str(tmp_path),'cpu')
    with pytest.raises(ValueError,match='torch reference path'):
        GreedyEngineRef(store,config)
    engine = GreedyEngineRef(store,config,activation_backend='torch',hc_backend='torch',gdn_backend='torch')
    ids = [14,91,1,60,2,6,13,8,10,127,41,7,15,21,97,42,78]
    logits,state = engine.prefill(ids,chunk_size=64)
    assert state.layers[0].attention.recurrent.shape == (1,4,8,8)
    assert state.layers[0].attention.recurrent.dtype == torch.float32
    assert state.layers[1].ple is not None
    assert state.layers[2].attention.packed.dtype == torch.bfloat16
    assert state.layers[2].attention.length == len(ids)
    oracle = reference(torch.tensor([ids]),use_cache=True,logits_to_keep=1)
    torch.testing.assert_close(logits,oracle.logits[0].float(),atol=0.012,rtol=0)
    logits,state = engine([37],state)
    oracle = reference(torch.tensor([[37]]),cache=oracle.past_key_values,use_cache=True,logits_to_keep=1)
    assert state.layers[2].attention.length == len(ids)+1
    torch.testing.assert_close(logits,oracle.logits[0].float(),atol=0.012,rtol=0)
    first = generate(engine,ids,set(),1)[0]
    assert generate(engine,ids,{first},3) == [first]
