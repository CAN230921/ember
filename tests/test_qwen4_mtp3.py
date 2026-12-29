"""Verify draft horizon, disposable state, correction, and EOS for Qwen4."""
from types import SimpleNamespace

import pytest
import torch
from engine import limits
from engine.continuous_mtp import ContinuousMTPRunner
from engine.speculative import generate_mtp
from engine.batched_mtp import BatchedMTPRunner
from test_continuous_mtp import ToyTarget, greedy_gold, history_hash, next_token, finish
from test_batched_mtp import ToyBatchTarget, ToyBatchDraft, prefilled, finish_all


class Draft:
    def __init__(self, reject):
        self.reject=reject

    def __call__(self, ids, hidden, state=None, prefill_chunk=False):
        start = state.length if state else 0
        assert hidden[:,0].tolist()==list(range(start,start+len(ids)))
        if state:
            assert state.last_hash == int(hidden[0,1])
        depth=int(hidden[0,2])+1
        if depth==1 and state:
            assert state.depth==1, 'A rejected branch escaped into committed state'
        assert depth<=3
        hashes=[history_hash([token],int(row[1])) for token,row in zip(ids,hidden)]
        multi=torch.tensor([[start+i+1,h,depth] for i,h in enumerate(hashes)])
        token=next_token(hashes[-1])
        logits=torch.full((1,256),-10.)
        logits[0,token+int(depth==self.reject)]=10.
        return SimpleNamespace(logits=logits,multi=multi,
            state=SimpleNamespace(length=start+len(ids),depth=depth,last_hash=hashes[-1]))


@pytest.mark.parametrize('reject',[None,1,2,3])
@pytest.mark.parametrize('budget',[1,2,3,4,5,6,13])
def test_three_drafts(monkeypatch,reject,budget):
    monkeypatch.setattr(limits,'VERIFY_ROWS',4)
    monkeypatch.setattr('engine.ops.greedy_select.VERIFY_ROWS',4)
    engine=ToyTarget()
    engine.config={'model_type':'qwen4_moe_text'}
    draft=Draft(reject)
    ids=[5,8,3]
    expected=greedy_gold(ids,budget)
    result,_=generate_mtp(engine,draft,ids,budget,{255},64,draft_tokens=3)
    assert result['generated_ids']==expected
    runner=ContinuousMTPRunner(engine,draft,draft_tokens=3)
    assert finish(runner,ids,budget).generated==expected
    if budget>=5:
        assert max(map(len,engine.verify_calls))==4
    for pos in range(1,min(4,len(expected))):
        eos={expected[pos]}
        assert finish(runner,ids,budget,eos).generated==greedy_gold(ids,budget,eos)
    # Ragged budgets, four independent lanes, and a tail with one lane.
    runner=BatchedMTPRunner(engine,draft,draft_tokens=3,
                            batch_target=ToyBatchTarget(engine),batch_draft=ToyBatchDraft(draft))
    prompts=[ids+[i] for i in range(4)]
    budgets=[budget+i for i in range(4)]
    sessions=prefilled(runner,prompts,budgets)
    finish_all(runner,sessions)
    for s,p,b in zip(sessions,prompts,budgets):
        assert s.generated==greedy_gold(p,b)


def test_depth_three_needs_verified_width(monkeypatch):
    monkeypatch.setattr(limits,'VERIFY_ROWS',3)
    engine=ToyTarget()
    engine.config={'model_type':'qwen4_moe_text'}
    with pytest.raises(ValueError,match='VERIFY_ROWS'):
        ContinuousMTPRunner(engine,Draft(None),draft_tokens=3)
