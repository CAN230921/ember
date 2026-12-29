import pytest
import torch

from engine.model import GreedyEngineRef
from engine.ops.qwen4_w4a4 import pack_nvfp4_experts, swizzle_expert_scales


def source_experts():
    data = {}
    for index in range(2):
        for projection,packed,block,global_scale,input_scale in (
            ('up_proj',0x12,0x40,0.5,0.125),
            ('gate_proj',0x34,0x38,2,0.125),
            ('down_proj',0x56,0x30,4,0.25),
        ):
            prefix = f'experts.{index}.{projection}.'
            data[prefix+'weight'] = torch.full((128,64),packed+index,dtype=torch.uint8)
            data[prefix+'weight_scale'] = torch.full(
                (128,8),block+index,dtype=torch.uint8
            ).view(torch.float8_e4m3fn)
            data[prefix+'weight_scale_2'] = torch.tensor(global_scale*(1+index),dtype=torch.float32)
            data[prefix+'input_scale'] = torch.tensor(input_scale,dtype=torch.float32)
    return data


def test_scale_swizzle_matches_consumer_indexing():
    planes = torch.arange(2*256*12,dtype=torch.int32).remainder(251).byte().reshape(2,256,12)
    actual = swizzle_expert_scales(planes).flatten(1)
    expected = torch.empty_like(actual)
    for row in range(256):
        for column in range(12):
            address = ((row//128)*3+column//4)*512+(row%32)*16+((row%128)//32)*4+column%4
            expected[:,address] = planes[:,row,column]
    assert torch.equal(actual,expected)


def test_packed_banks_keep_separate_gate_up_scales_and_codes():
    data = source_experts()
    bank = pack_nvfp4_experts(data.__getitem__,'experts.',2,128,128)
    for expert in range(2):
        assert torch.equal(bank.w13[expert,:128],data[f'experts.{expert}.up_proj.weight'])
        assert torch.equal(bank.w13[expert,128:],data[f'experts.{expert}.gate_proj.weight'])
        assert torch.equal(bank.w2[expert],data[f'experts.{expert}.down_proj.weight'])
        assert bank.w13_swizzled[expert,0,0] == 0x40+expert
        assert bank.w13_swizzled[expert,128,0] == 0x38+expert
    assert bank.w13_alpha.tolist() == [[0.0625,0.25],[0.125,0.5]]
    assert bank.w2_alpha.tolist() == [1.0,2.0]
    assert bank.a13_multiplier.tolist() == [8.0]
    assert bank.a2_multiplier.tolist() == [4.0]


@pytest.mark.parametrize('projection',['gate_proj','up_proj','down_proj'])
def test_unsupported_activation_scale_is_rejected_without_requantization(projection):
    data = source_experts()
    data[f'experts.1.{projection}.input_scale'] *= 2
    with pytest.raises(ValueError,match='shared activation scale per GEMM'):
        pack_nvfp4_experts(data.__getitem__,'experts.',2,128,128)


def test_w4a4_does_not_attempt_to_load_weights_on_cpu():
    store = type('TestStore',(),{'device':'cpu'})()
    with pytest.raises(ValueError,match='requires an SM121 CUDA device'):
        GreedyEngineRef(store,{'model_type':'qwen4_moe_text'},activation_backend='torch',
                        hc_backend='torch',gdn_backend='torch',expert_backend='w4a4')
