import torch
import pytest
from engine.ops.qwen4_grouped import group_routes


@pytest.mark.parametrize('m',[1,2,4,7,16,17,31,32,128,513,2048])
@pytest.mark.parametrize('mode',['same','random','striped'])
@pytest.mark.parametrize('tile',[16,32,64])
def test_route_coverage(m,mode,tile):
    experts=256
    if mode=='same':
        ids=torch.arange(8).repeat(m,1)
    elif mode=='random':
        ids=torch.rand(m,experts,generator=torch.Generator().manual_seed(m)).topk(8).indices
    else:
        ids=torch.arange(m*8).reshape(m,8)%experts
    owners,slots=group_routes(ids,experts,tile)
    assert slots.shape[1]==tile
    live=slots>=0
    assert torch.equal(live.any(-1),owners>=0)
    assert torch.equal(slots[live].sort().values,torch.arange(m*8))
    assert torch.equal(ids.flatten()[slots[live].long()],owners[:,None].expand_as(slots)[live])
