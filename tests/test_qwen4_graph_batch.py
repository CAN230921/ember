"""Ragged and cancelled requests must never borrow each other's graph histories."""
import pytest

from engine import qwen4_graph_batch as batch
from engine.qwen4_graph import VerifyGraph
from engine.request_control import GenerationCancelled
from test_continuous_mtp import ToyDraft, ToyTarget, greedy_gold, history_hash, next_token


class Lane:
    read_selection=VerifyGraph.read_selection

    def __init__(self,engine,width,capacity,mtp,head):
        self.bound=False
        self.capacity=capacity
        self.width=width
        self.mtp=mtp
        self.replays=0

    def bind(self,state,budget,*,draft_state):
        assert not self.bound and len(state.tokens)==draft_state.length
        self.bound=True
        self.tokens=list(state.tokens)
        self.pending=None
        self.last_count=0

    def prepare(self,ids,*,forced):
        assert self.bound and self.pending is None
        self.ids=ids
        self.forced=forced

    def simulate(self):
        known=self.tokens+self.ids[:1]
        first=next_token(history_hash(known))
        second=next_token(history_hash(known+self.ids[1:]))
        correct=len(self.ids)==2 and self.ids[1]==first
        prefix=known+self.ids[1:] if correct else known
        extra=second if correct else first if self.forced is None else self.forced
        draft=next_token(history_hash(prefix+[extra]))
        if (len(prefix)+self.tokens[0])%4==0:
            draft+=1
        return [(first,0),(second,0),(draft,0)]

    def verify(self,ids,*,forced):
        self.prepare(ids,forced=forced)
        return self.read_selection(ids,self.simulate())

    def commit(self,count,*,buffers=None):
        if buffers is not None:
            assert buffers is self
        self.tokens+=self.pending[:count]
        self.pending=None
        self.last_count=count

    def transfer_to(self,dst):
        assert self.bound and self.pending is None and not dst.bound
        dst.tokens=list(self.tokens)
        dst.last_count=0
        dst.pending=None
        dst.bound=True
        self.release()

    def release(self):
        self.tokens=[]
        self.bound=False


class Replay:
    def __init__(self,lanes):
        self.buffers=lanes
        self.replays=0

    def replay(self):
        self.replays+=1
        return [g.simulate() for g in self.buffers]


@pytest.fixture
def runner(monkeypatch):
    monkeypatch.setattr(batch,'VERIFY_ROWS',8)
    return batch.GraphBatchRunner(ToyTarget(),ToyDraft(),graph_factory=Lane,batch_factory=Replay)


def prefill(runner,tokens,budget,cancel=None):
    s=runner.start(tokens,budget,{255},64,should_cancel=cancel)
    while s.phase=='prefill':
        runner.prefill(s)
    return s


@pytest.mark.parametrize('n',[2,3,4])
def test_ragged_reordered_and_reused(runner,n):
    prompts=[[i,3,7]*i for i in range(1,n+1)]
    for repeat in range(2):
        sessions=[prefill(runner,x,14+3*i) for i,x in enumerate(prompts)]
        runner.decode(sessions)
        captured=set(runner.replays)
        runner.decode(list(reversed(sessions)))
        assert set(runner.replays)==captured and tuple(range(n)) in captured
        turn=0
        while any(not s.done for s in sessions):
            work=[s for s in sessions if not s.done]
            if turn%2:
                work.reverse()
            runner.decode(work)
            turn+=1
        for s,ids in zip(sessions,prompts):
            assert s.generated==greedy_gold(ids,s.budget)
            assert s.stats['batch_rounds']>=2
            runner.close(s)
        assert all(not g.bound for g in runner.short)
        assert len(runner.short)==n
        assert runner.snapshot()['target']['replays_by_lanes'][n]>=2


def test_isolated_forced_tokens_and_cancellation(runner):
    cancel=[False]
    sessions=[prefill(runner,[i,1],15,lambda slot=i:cancel[0] and slot==3) for i in range(4)]
    assert runner.decode_batch(sessions,forced_tokens=[None,217,None,None],
                              emission_limits=[1,None,None,2])==[None]*4
    assert sessions[1].generated[-1]==217
    assert len(sessions[0].generated)==2
    cancel[0]=True
    errors=runner.decode_batch(sessions)
    assert errors[:3]==[None]*3 and isinstance(errors[-1],GenerationCancelled)
    runner.close(sessions.pop())
    sessions.append(prefill(runner,[44,5],10))
    while any(not s.done for s in sessions):
        runner.decode([s for s in sessions if not s.done])
    for i,s in enumerate(sessions):
        prefix=s.generated[:2] if i==1 else []
        assert s.generated==prefix+greedy_gold(s.ids+prefix,s.budget-len(prefix))
        runner.close(s)


def test_bad_batch_is_rejected_before_launch(runner):
    s=prefill(runner,[15,1,4],9)
    for args in (dict(forced_tokens=[255]),dict(emission_limits=[0]),dict(forced_tokens=[1,1])):
        with pytest.raises(ValueError):
            runner.decode_batch([s],**args)
    with pytest.raises(ValueError):
        runner.decode_batch([s,s])
    assert not runner.short
    runner.close(s)


def test_warmup_and_compaction_reuse_the_same_captures(runner):
    ids=[2,1,6]
    runner.warmup(ids,{255},64,greedy_gold(ids,64))
    assert set(runner.replays)=={(0,1),(0,1,2),(0,1,2,3)}
    assert not any(g.bound for g in runner.short)
    group=[prefill(runner,[i+10,3],14) for i in range(4)]
    runner.decode(group)
    runner.close(group.pop(0))
    runner.decode(group)
    assert {s.verify_graph for s in group}==set(runner.short[:3])
    runner.close(group.pop(1))
    while not all(s.done for s in group):
        active=[s for s in group if not s.done]
        assert not any(runner.decode_batch(active))
    assert len(runner.replays)==3
    for s in group:
        assert s.generated==greedy_gold(s.ids,14)
        runner.close(s)


def test_wide_solo_returns_to_primary_when_peer_arrives(monkeypatch):
    monkeypatch.setattr(batch,'VERIFY_ROWS',8)
    class WideLane(Lane):
        def verify(self,ids,*,forced=None):
            assert self.bound and not self.pending
            pred=[next_token(history_hash(self.tokens+ids[:j+1])) for j in range(len(ids))]
            self.pending=ids
            self.next_proposals=greedy_gold(self.tokens+ids+[pred[-1]],self.width-1)
            return pred

        def transfer_to(self,dst):
            assert self.bound and not dst.bound
            dst.tokens=list(self.tokens)
            dst.pending=None
            dst.bound=True
            self.release()

        def commit(self,count,*,buffers=None):
            if buffers is not None:
                return super().commit(count,buffers=buffers)
            assert count==len(self.pending)
            self.tokens+=self.pending
            self.pending=None
    r=batch.GraphBatchRunner(ToyTarget(),ToyDraft(),graph_factory=WideLane,batch_factory=Replay,
                             draft_tokens='adaptive')
    first=prefill(r,[1,2,3],64)
    for _ in range(14):
        assert r.decode_batch([first])==[None]
    assert first.verify_graph is r.wide and r.wide.bound
    second=prefill(r,[32,7],35)
    assert r.decode_batch([second,first])==[None,None]
    assert not r.wide.bound and first.verify_graph is r.short[0]
    assert second.verify_graph is r.short[1]
    for _ in range(5):
        assert r.decode_batch([first,second])==[None,None]
    for s in (first,second):
        assert s.generated==greedy_gold(s.ids,len(s.generated))
        r.close(s)
