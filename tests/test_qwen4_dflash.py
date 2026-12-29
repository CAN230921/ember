from types import SimpleNamespace

import pytest
import torch

from engine.dflash_draft import capture_feature, qwen4_aux_source
from engine.qwen4_dflash import generate_dflash
from test_continuous_mtp import ToyTarget, greedy_gold


class Observed(ToyTarget):
    def __call__(self, ids, state=None, *, observer=None, **kw):
        if observer:
            observer(1,(torch.tensor(ids).reshape(-1,1),None,None))
        return super().__call__(ids,state,**kw)

    def verify_tokens(self,ids,state,observer):
        observer(1,(torch.tensor(ids).reshape(-1,1),None,None))
        return super().verify_tokens(ids,state)


class Draft:
    B=8
    target_layers=(1,)

    def __init__(self,reject):
        self.reject=reject

    def tap(self,hidden,block,injection):
        return hidden

    def new_context(self):
        self.ctx=SimpleNamespace(tokens=[],length=0)
        return self.ctx

    def extend(self,ctx,features):
        ctx.tokens.extend(features.flatten().tolist())
        ctx.length+=len(features)

    push=extend

    def propose(self,ctx,anchor):
        ids=greedy_gold(ctx.tokens+[anchor],self.B-1)
        if self.reject is not None:
            ids[self.reject]+=1
        return ids


@pytest.mark.parametrize('reject',[0,1,2,None])
@pytest.mark.parametrize('budget',[1,2,3,4,5,12,17])
def test_dflash_commit(monkeypatch,reject,budget):
    # Use the real verifier width check, including the selector's row limit.
    monkeypatch.setattr('engine.qwen4_dflash.VERIFY_ROWS',4)
    monkeypatch.setattr('engine.ops.greedy_select.VERIFY_ROWS',4)
    prompt=[10,22,14,3,9]
    for eos in [set(),{greedy_gold(prompt,4)[2]}]:
        engine=Observed()
        engine.config={'max_position_embeddings':50}
        draft=Draft(reject)
        first=[]
        result=generate_dflash(engine,draft,prompt,budget,eos,depth=3,chunk=2,
                               on_first=lambda:first.append(True))
        assert result['generated_ids']==greedy_gold(prompt,budget,eos)
        assert first==[True]
        assert draft.ctx.tokens==(prompt+result['generated_ids'])[:draft.ctx.length]


def test_hc_mix(monkeypatch):
    monkeypatch.delenv('SPARK_QWEN4_DFLASH_AUX',raising=False)
    assert qwen4_aux_source({})=='hc_mix'
    assert qwen4_aux_source({'aux_hidden_state':'block_input'})=='hc_mix'
    mixer=SimpleNamespace(combine_and_mix=lambda h,b,w:(h,h+b*w,w))
    nxt=SimpleNamespace(ple=None,attn_hc=mixer)
    draft=SimpleNamespace(aux_source='hc_mix',engine=SimpleNamespace(layers=[None,nxt]))
    assert capture_feature(draft,0,(4,3,2))==10
    nxt.ple=object()
    with pytest.raises(ValueError,match='PLE'):
        capture_feature(draft,0,(4,3,2))
