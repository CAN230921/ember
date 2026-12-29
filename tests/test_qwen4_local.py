"""Small deterministic FP4-Local tests. All fixture bytes are synthetic."""
from copy import deepcopy
import hashlib
import json

import pytest
import torch
from safetensors.torch import load_file, save_file

from engine.model import GreedyEngineRef
from engine.ops.qwen4_local import decode_nvfp4, PackedExperts
from engine.ops.ple_lookup import DiskPleTable
from engine.qwen4_lora import attach_adapter
from engine.run_qwen4 import load_config, engine_options
from engine.weights import WeightStore
from test_qwen4_reference import reference, save_fixture


def test_e2m1():
    codes = torch.arange(16).byte()
    raw = (codes[::2] | codes[1::2] << 4).repeat(2)[None]
    scale = torch.tensor([[1., .25]]).to(torch.float8_e4m3fn)
    y = decode_nvfp4(raw,scale,torch.tensor([2.]))
    levels = torch.tensor([0.,.5,1.,1.5,2.,3.,4.,6.])
    signed = torch.cat((levels,-levels))
    torch.testing.assert_close(y.float()[0],torch.cat((signed*2,signed*.5)),rtol=0,atol=0)


def test_ple_planes(tmp_path,monkeypatch):
    prefix = 'table'
    key = 'table.weight_scale_2'
    files = {key:'global.safetensors'}
    save_file({key:torch.ones(1)},tmp_path/files[key])
    for i,n in enumerate((3,2)):
        for field,value in [('weight',torch.full((n,64),0x42+i,dtype=torch.uint8)),
                            ('weight_scale',torch.full((n,8),float(i+1)).to(torch.float8_e4m3fn))]:
            name = f'{prefix}.shard_{i}.{field}'
            files[name] = name+'.safetensors'
            save_file({name:value},tmp_path/files[name])
    path = tmp_path/'model.safetensors.index.json'
    path.write_text(json.dumps({'weight_map':files}))
    for mode in ('','cpu'):
        monkeypatch.setenv('ENGINE_PLE_RESIDENT',mode)
        table=DiskPleTable(tmp_path,prefix,cache_rows=2)
        for _ in range(2):
            rows=table.lookup([[4,2,4],[1,3,2]]).view(2,3,72)
            y=decode_nvfp4(rows[...,:64],rows[...,64:],torch.ones(1))
            assert y.shape==(2,3,128)
            assert y[0,:,:2].tolist()==[[3.,4.],[1.,2.],[3.,4.]]
        with pytest.raises(IndexError):
            table.lookup([[5]])
    del files['table.shard_1.weight_scale']
    path.write_text(json.dumps({'weight_map':files}))
    with pytest.raises(ValueError,match='Mismatched'):
        DiskPleTable(tmp_path,prefix)


def local_fixture(root, model):
    save_fixture(root,model,'mixed')
    values = load_file(root/'fixture.safetensors')
    cfg = json.loads((root/'config.json').read_text())
    layers = cfg['quantization_config']['quantized_layers']
    for key, spec in layers.items():
        if key.endswith('.experts'):
            spec['quant_algo'] = 'W4A16_NVFP4'
    for name, v in list(values.items()):
        if name.endswith('.input_scale'):
            v.fill_(.25 if '.0.' in name.split('experts')[-1] else .75)
        if name.endswith(('in_proj_a.weight','in_proj_b.weight','index_qk_proj.weight',
                          'shared_expert.down_proj.weight','lm_head.weight')):
            base = name[:-7]
            values[name]=(v.float()*128).to(torch.float8_e4m3fn)
            values[base+'.weight_scale']=torch.full((v.shape[0],v.shape[1]//32),120,dtype=torch.uint8)
            layers[base]=dict(quant_algo='MXFP8',group_size=32)
            dict(model.named_parameters())[name.replace('model.language_model.','model.')].copy_(
                (values[name].float()/128).bfloat16())
    (root/'config.json').write_text(json.dumps(cfg))
    save_file(values,root/'local.safetensors')
    (root/'model.safetensors.index.json').write_text(json.dumps({'weight_map':dict.fromkeys(values,'local.safetensors')}))
    return WeightStore(str(root),'cpu'),load_config(root)


def make_adapter(root,model):
    (root/'adapter_config.json').write_text(json.dumps(dict(peft_type='LORA',r=4,lora_alpha=2,
        base_model_name_or_path='Qwen/Qwen4-35B-A3B')))
    tensors={}
    for i, suffix in [(0,'linear_attn.out_proj'),(1,'mlp.shared_expert.down_proj'),(2,'self_attn.o_proj')]:
        name=f'model.layers.{i}.{suffix}'
        module=model.get_submodule(name)
        a=torch.randn(4,module.in_features,dtype=torch.bfloat16)*.1
        b=torch.randn(module.out_features,4,dtype=torch.bfloat16)*.1
        key='base_model.model.'+name.replace('model.', 'model.language_model.')
        tensors[key+'.lora_A.weight']=a
        tensors[key+'.lora_B.weight']=b
        module.register_forward_hook(lambda _,x,y,a=a,b=b:y+((x[0]@a.T)@b.T)*.5)
    save_file(tensors,root/'adapter_model.safetensors')


@torch.no_grad()
def test_local_and_adapter(tmp_path,reference):
    torch.manual_seed(37)
    model=deepcopy(reference)
    store,cfg=local_fixture(tmp_path,model)
    assert cfg['ember_expert_format']=='w4a16'
    checkpoint=tmp_path/'local.safetensors'
    digest=hashlib.sha256(checkpoint.read_bytes()).digest()
    base=GreedyEngineRef(store,cfg,**engine_options('torch'))
    engine=GreedyEngineRef(store,cfg,**engine_options('w4a16'))
    ids=[2,3,1,4,5,9,27,8,7,11,14,5,12,15,20,3,19]
    plain,_=base.prefill(ids,64)
    out,_=engine.prefill(ids,64)
    torch.testing.assert_close(out,plain,atol=.012,rtol=0)
    make_adapter(tmp_path,model)
    assert attach_adapter(engine,tmp_path)==dict(rank=4,projections=3,active=3)
    with pytest.raises(ValueError,match='replace'):
        attach_adapter(engine,tmp_path)
    logits,state=engine.prefill(ids,64)
    assert not torch.equal(logits,plain)
    oracle=model(torch.tensor([ids]),use_cache=True,logits_to_keep=1)
    torch.testing.assert_close(logits,oracle.logits[0].float(),atol=.012,rtol=0)
    logits,_=engine([12],state)
    oracle=model(torch.tensor([[12]]),cache=oracle.past_key_values,use_cache=True,logits_to_keep=1)
    torch.testing.assert_close(logits,oracle.logits[0].float(),atol=.012,rtol=0)
    assert digest==hashlib.sha256(checkpoint.read_bytes()).digest()
    torch.testing.assert_close(base.prefill(ids,64)[0],plain,atol=0,rtol=0)


@torch.no_grad()
def test_nvfp4_ple_full_prefill_and_continuation(tmp_path, reference):
    """Use real shapes per head (128 values) and independently reconstruct BF16."""
    torch.manual_seed(44)
    cfg=deepcopy(reference.config)
    cfg.ple_embed_dim=512
    model=type(reference)(cfg).eval().bfloat16()
    save_fixture(tmp_path,model,'bf16')
    w=load_file(tmp_path/'fixture.safetensors')
    prefix='model.language_model.layers.1.ple.ple_embedding.ngram_embedding'
    parts=[]
    for i in range(2):
        name=prefix+f'.shard_{i}'
        rows,width=w[name+'.weight'].shape
        assert width==128
        nib=torch.randint(0,16,(rows,width),dtype=torch.uint8)
        scales=torch.randint(1,5,(rows,width//16)).float().to(torch.float8_e4m3fn)
        w[name+'.weight']=nib[:,::2] | (nib[:,1::2]<<4)
        w[name+'.weight_scale']=scales
        lut=torch.tensor([0.,.5,1.,1.5,2.,3.,4.,6.,-0.,-.5,-1.,-1.5,-2.,-3.,-4.,-6.])
        parts.append((lut[nib.long()]*scales.float().repeat_interleave(16,-1)/64).bfloat16())
    w[prefix+'.weight_scale_2']=torch.tensor([1./64])
    model.model.layers[1].ple.ple_embedding.ngram_embedding.weight.copy_(torch.cat(parts))
    save_file(w,tmp_path/'local.safetensors')
    (tmp_path/'model.safetensors.index.json').write_text(json.dumps({'weight_map':dict.fromkeys(w,'local.safetensors')}))
    e=GreedyEngineRef(WeightStore(str(tmp_path),'cpu'),load_config(tmp_path),**engine_options())
    ids=[1,7,8,1,5,3,9,19,23,33]
    logits,state=e.prefill(ids,64)
    ref=model(torch.tensor([ids]),use_cache=True,logits_to_keep=1)
    torch.testing.assert_close(logits,ref.logits[0].float(),atol=.012,rtol=0)
    logits,_=e([18],state)
    ref=model(torch.tensor([[18]]),cache=ref.past_key_values,use_cache=True,logits_to_keep=1)
    torch.testing.assert_close(logits,ref.logits[0].float(),atol=.012,rtol=0)


@torch.no_grad()
def test_bad_adapter_is_atomic(tmp_path,reference):
    model=deepcopy(reference)
    store,cfg=local_fixture(tmp_path,model)
    engine=GreedyEngineRef(store,cfg,**engine_options('w4a16'))
    make_adapter(tmp_path,model)
    path=tmp_path/'adapter_model.safetensors'
    values=load_file(path)
    del values[sorted(values)[-1]]
    save_file(values,path)
    with pytest.raises(ValueError,match='incomplete'):
        attach_adapter(engine,tmp_path)
    assert not any(hasattr(mod,'output_delta') for mod in engine.modules())
    with pytest.raises(ValueError,match='BF16 activations'):
        from engine.ops.qwen4_moe import Qwen4MoE
        Qwen4MoE(store,'model.language_model.layers.0.mlp',cfg,expert_backend='w4a4')
