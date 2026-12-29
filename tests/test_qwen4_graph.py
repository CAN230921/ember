"""CPU contract and rollback oracle for the opt-in Qwen4 verification graph."""
from types import SimpleNamespace
import pytest
import torch
from engine.qwen4_graph import VerifyGraph, accepted_row, draft_prefix, generate, select_prefix
from test_continuous_mtp import greedy_gold, history_hash, next_token
from test_qwen4_mtp3 import Draft


class Target:
    def __call__(self, ids, state=None, observer=None, **kw):
        prev=state.tokens if state else []
        if observer:
            observer(1,(torch.tensor(ids)[:,None],None,None))
        toks=prev+ids
        scores=torch.full((1,256),-10.)
        scores[0,next_token(history_hash(toks))]=10
        return scores,SimpleNamespace(tokens=toks),SimpleNamespace(multi=hidden(toks,len(prev)))


def hidden(toks,start):
    return torch.tensor([[i,history_hash(toks[:i+1]),0] for i in range(start,len(toks))])


class Rig:
    capacity=2048
    capture_layers=(1,)
    bound=False

    def __init__(self,width):
        self.width=width
        self.engine=Target()

    def bind(self,state,budget):
        assert not self.bound
        self.tokens=list(state.tokens)
        self.bound=True

    def verify(self,ids):
        assert len(ids)<=self.width
        old=len(self.tokens)
        self.ids=ids
        tokens=self.tokens+ids
        self.multi=hidden(tokens,old)
        self.features=torch.tensor(ids)[:,None]
        return [next_token(history_hash(tokens[:i+1])) for i in range(old,len(tokens))]

    def commit(self,n):
        self.tokens.extend(self.ids[:n])

    def release(self):
        self.bound=False


class DFlash:
    target_layers=(1,)
    B=8
    aux_source='hc_mix'
    def __init__(self,reject):
        self.reject=reject
        mixer=SimpleNamespace(mix=lambda h:(h,h,None))
        self.engine=SimpleNamespace(layers=[None,None,SimpleNamespace(ple=None,attn_hc=mixer)])

    def new_context(self):
        return SimpleNamespace(length=0,ids=[])

    def push(self,ctx,features):
        ctx.ids+=features.flatten().tolist()
        ctx.length+=len(features)
    extend=push

    def propose(self,ctx,token):
        assert token==greedy_gold(ctx.ids,1)[0]
        result=greedy_gold(ctx.ids+[token],7)
        if self.reject:
            result[self.reject-1]+=1
        return result


@pytest.mark.parametrize('method,width',[('none',1),('mtp',2),('mtp',3),('mtp',4),('dflash',2),('dflash',4),('dflash',8)])
@pytest.mark.parametrize('reject',[None,1,2,3])
def test_rounds(method,width,reject):
    graph=Rig(width)
    ids=[4,5,6,8,9,10]
    draft={'none':None,'mtp':Draft(reject),'dflash':DFlash(reject)}[method]
    for budget in (1,2,3,4,5,6,12,17):
        for eos in (set(),{greedy_gold(ids,6)[-1]}):
            emitted=[]
            result=generate(graph,ids,budget,eos,drafter=draft,method=method,chunk=2,on_tokens=emitted.append)
            ref=greedy_gold(ids,budget,eos)
            assert result['generated_ids']==ref
            assert emitted[-1]==tuple(ref)
            assert graph.tokens==ids+ref[:-1]
            assert not graph.bound


def test_draft_rejection_at_every_index():
    for n in range(1,8):
        p=list(range(n))
        for i in range(n):
            q=p.copy()+[42]
            q[i]=101
            assert select_prefix(p,q,set())==(q[:i+1],i)
        assert select_prefix(p,p+[42],set())==(p+[42],n)
        assert select_prefix(p,p+[42],{n-1})==(p,n)
    with pytest.raises(ValueError):
        select_prefix([1],[1],set())


def test_commit_copies_selected_rows_only():
    g=VerifyGraph.__new__(VerifyGraph)
    def state(i):
        return SimpleNamespace(conv=torch.full((2,),i,dtype=torch.bfloat16),recurrent=torch.full((2,),float(i)))
    g.gdn={i:state(0) for i in [1,3,7]}
    g._branches={i:[state(j+i) for j in range(4)] for i in g.gdn}
    g.ple_state=torch.zeros(2)
    g._ple_branches=[torch.full((2,),float(i)) for i in range(4)]
    g.tokens=[5,9]
    g.pending=[3,7,1]
    for n in (0,4,-1):
        with pytest.raises(ValueError):g.commit(n)
    g.commit(2)
    assert g.tokens==[5,9,3,7]
    for i,s in g.gdn.items():
        g._branches[i][1].conv.zero_()
        assert (s.conv==i+1).all() and (s.recurrent==i+1).all()
    assert (g.ple_state==1).all()
    with pytest.raises(ValueError):g.commit(1)


def test_graph_body_with_miniature_model(tmp_path,monkeypatch):
    from engine.model import GreedyEngineRef
    from engine.weights import WeightStore
    from engine.run_qwen4 import engine_options,load_config
    from engine.ops.qsa_attention import sparse_attention_bf16
    from test_qwen4_reference import save_fixture

    upstream=pytest.importorskip('transformers.models.qwen4_moe.modeling_qwen4_moe')
    torch.manual_seed(88)
    cfg=upstream.Qwen4MoeTextConfig(
        vocab_size=160,hidden_size=128,num_hidden_layers=3,
        layer_types=['linear_attention','linear_attention','full_attention'],
        linear_num_key_heads=2,linear_num_value_heads=4,
        linear_key_head_dim=8,linear_value_head_dim=8,
        num_attention_heads=4,num_key_value_heads=2,head_dim=16,
        rope_parameters={'rope_type':'default','rope_theta':10000000.,'partial_rotary_factor':0.5,
                         'mrope_section':[2,1,1]},
        indexer_n_heads=2,indexer_kv_heads=1,indexer_head_dim=16,indexer_budget=32,indexer_compress_ratio=4,
        num_experts=4,num_experts_per_tok=2,moe_intermediate_size=128,shared_expert_intermediate_size=32,
        hc_count=4,hc_lowrank=16,ple_layer_ids=[2],ple_embed_dim=32,heads_per_ngram=2,
        ngram_vocab_size_base=257,make_ngram_vocab_size_divisible_by=16,split_ngram_parts=2,
        output_gate_type='sigmoid',initializer_range=0.06,
        bos_token_id=1,eos_token_id=1,max_position_embeddings=64,tie_word_embeddings=False,
        attn_implementation='eager')
    ref=upstream.Qwen4MoeForCausalLM(cfg).eval().bfloat16()
    save_fixture(tmp_path,ref,'bf16')
    engine=GreedyEngineRef(WeightStore(str(tmp_path),'cpu'),load_config(tmp_path),**engine_options())

    class CpuGraph(VerifyGraph):
        def __init__(self):
            self.engine=engine
            self.capacity=32
            self.sparse={}
            self.width=3
            self.device='cpu'
            self.inputs=torch.zeros(3,dtype=torch.long)
            self.positions=torch.arange(3)
            self.offsets=self.positions.clone()
            self.rows=torch.empty(3,32,dtype=torch.bfloat16)
            self.ple=engine.layers[1].ple
            self.ple_state=None
            self.gdn={}
            self.history={2:torch.zeros(35,2,32,dtype=torch.bfloat16)}
            self.pending=None
            self.bound=False
            self.replays=0
            self.graph=SimpleNamespace(replay=self._body)
            self.capture_layers=(1,)

        def _attention(self,i,attention,x):
            q,k,v,gate=attention.project(x,self.positions)
            hist=self.history[i]
            hist.index_copy_(0,self.positions,torch.cat([k,v],-1))
            core=sparse_attention_bf16(q,hist,[torch.arange(1+p) for p in self.positions])
            return attention.projection(core.flatten(1)*torch.sigmoid(gate),attention.out,attention.out_scale)

    g=CpuGraph()
    for ids in [[3,5,2,1,4],[2,3,5],[3,5,2,1,4]]:
        logits,state=engine.prefill(ids,64)
        initial=state.layers[0].attention.recurrent.clone()
        g.bind(state,20)
        with pytest.raises(RuntimeError):
            g.bind(state,20)
        old=state
        for batch,count in [([8,2,7],1),([10,11,12],2),([8,5,6],3),([34,25],1),([7],1)]:
            pred=g.verify(batch)
            with pytest.raises(RuntimeError):g.verify(batch)
            actual,new,hidden=engine.verify_tokens(batch,state)
            torch.testing.assert_close(g.scores[:len(batch)],actual,rtol=0,atol=.01)
            assert pred==actual.argmax(-1).tolist()
            g.commit(count)
            state=new.prefixes[count-1]
            assert g.tokens==state.tokens
            torch.testing.assert_close(g.ple_state,state.layers[1].ple,atol=.01,rtol=0)
            torch.testing.assert_close(g.history[2][:len(g.tokens)],state.layers[2].attention.packed,atol=.01,rtol=0)
            assert torch.equal(initial,old.layers[0].attention.recurrent)
        g.release()
    with pytest.raises(ValueError):g.bind(old,32)


@pytest.mark.parametrize('width',range(1,9))
def test_sparse_history_after_rejections(width):
    from engine.qwen4_graph import SparseHistory
    bank=SparseHistory(2112,width,'cpu')
    for start in (2045,2046,2047,2048,2049,2050,2051,2052):
        src=torch.randn(start,1,128).bfloat16()
        m=start//4
        keys=src[:4*m].float().view(m,4,1,128).mean(1).bfloat16()
        state=SimpleNamespace(compressed=keys,raw_tail=src[4*m:],length=start)
        bank.bind(state)
        for i in range(7):
            old=len(src)
            suffix=torch.randn(width,1,128).bfloat16()
            positions=torch.arange(old,old+width)
            bank.update(suffix,positions,lambda k,pos:k)
            keep=min(width,1+i%4,2112-old)
            src=torch.cat([src,suffix[:keep]])
            groups=len(src)//4
            expected=src[:4*groups].float().view(groups,4,1,128).mean(1).bfloat16()
            assert torch.equal(expected,bank.compressed[:groups])
            assert torch.equal(src[groups*4:],bank.raw[groups*4:len(src)])
        assert torch.equal(keys,bank.compressed[:m])


@pytest.mark.parametrize('depth',[1,2,3])
def test_integrated_mtp_disposable_suffix(depth):
    class Integrated(Rig):
        def bind(self,state,budget,*,draft_state):
            super().bind(state,budget)
            assert len(self.tokens)==draft_state.length
        def verify(self,ids):
            preds=super().verify(ids)
            emitted,_=select_prefix(ids[1:],preds,set())
            committed=self.tokens+ids[:len(emitted)]
            # Next proposal is after the bonus/correction, not after a rejected token.
            self.next_proposals=greedy_gold(committed+[emitted[-1]],depth)
            if len(self.tokens)%4==0:
                self.next_proposals[len(self.tokens)%depth]+=1
            return preds
    graph=Integrated(depth+1)
    graph.mtp=Draft(1)
    ids=[1,2,3,7,6]
    for budget in (1,3,4,5,8,12,17,44):
        for eos in (set(),{greedy_gold(ids,7)[-1]}):
            row=generate(graph,ids,budget,eos,drafter=graph.mtp,method='mtp',chunk=3)
            assert row['generated_ids']==greedy_gold(ids,budget,eos)
            assert not graph.bound


class SessionGraph:
    def __init__(self,engine,width,capacity,mtp,head):
        self.bound=False
        self.capacity=capacity
        self.width=width
        self.turns=0

    def bind(self,state,budget,*,draft_state):
        assert not self.bound and draft_state.length==len(state.tokens)
        self.tokens=list(state.tokens)
        self.bound=True

    def verify(self,ids,*,forced=None):
        self.turns+=1
        pred=[next_token(history_hash(self.tokens+ids[:i+1])) for i in range(len(ids))]
        committed=len(select_prefix(ids[1:],pred,set())[0])
        final=forced if forced is not None else pred[committed-1]
        self.last=final
        self.pending=ids[:committed]
        self.next_proposals=greedy_gold(self.tokens+self.pending+[final],self.width-1)
        if self.turns%3==0:
            self.next_proposals[self.turns%(self.width-1)]+=1
        return pred

    def commit(self,n):
        assert n==len(self.pending)
        self.tokens+=self.pending

    def checkout(self):
        h=history_hash(self.tokens)
        shifted=history_hash([self.last],h)
        target=SimpleNamespace(tokens=list(self.tokens),bank=torch.tensor([h]))
        draft=SimpleNamespace(length=len(self.tokens),depth=1,last_hash=shifted)
        return target,draft,torch.tensor([[len(self.tokens),shifted,1]])

    def release(self):
        self.bound=False
        self.tokens=[]


def graph_runner(depth=1):
    from engine.qwen4_graph_runner import GraphMTPRunner
    from test_continuous_mtp import ToyTarget, ToyDraft
    draft=ToyDraft()
    draft.head=None
    target=ToyTarget()
    target.config={'model_type':'qwen4_moe_text'}
    return GraphMTPRunner(target,draft,limit=4096,draft_tokens=depth,graph_factory=SessionGraph)


def test_exclusive_graph_arena_cancel_and_reuse():
    from engine.request_control import GenerationCancelled
    r=graph_runner()
    p1,p2=[10,21,8,7],[2,5,17]
    cancel=[False]
    first=r.start(p1,12,{255},64,should_cancel=lambda:cancel[0])
    second=r.start(p2,15,{255},64)
    r.prefill(first)
    r.prefill(second)
    r.decode([first,second])
    arena=first.verify_graph
    assert arena.bound and second.verify_graph is None
    cancel[0]=True
    with pytest.raises(GenerationCancelled):
        r.decode([first])
    r.close(first)
    assert not arena.bound
    third=r.start(p1,11,{255},64)
    r.prefill(third)
    while not (second.done and third.done):
        r.decode([s for s in (second,third) if not s.done])
    assert second.verify_graph is None and third.verify_graph is arena
    assert second.generated==greedy_gold(p2,15)
    assert third.generated==greedy_gold(p1,11)
    r.close(first)
    assert arena.bound
    r.close(second)
    r.close(third)
    assert not arena.bound


@pytest.mark.parametrize('budget',(1,2,3,4,13,21))
@pytest.mark.parametrize('depth',[1,2,3])
def test_graph_runner_budgets_and_controls(budget,depth,monkeypatch):
    monkeypatch.setattr('engine.limits.VERIFY_ROWS',8)
    r=graph_runner(depth)
    prompt=[1,17,4]
    session=r.start(prompt,budget,{255},64)
    r.prefill(session)
    if not session.done:
        r.decode([session],emission_limit=1)
        assert session.generated==greedy_gold(prompt,2)
    if not session.done:
        r.force_next(session,202)
    fixed=session.generated[:]
    while not session.done:r.decode([session])
    assert session.generated==fixed+greedy_gold(prompt+fixed,budget-len(fixed))
    if budget>=3:
        assert session.stats['forced_control_tokens']==1
    r.close(session)


@pytest.mark.parametrize('depth',[1,2,3])
def test_graph_clips_after_first_mismatch(depth,monkeypatch):
    import itertools
    monkeypatch.setattr('engine.limits.VERIFY_ROWS',8)
    slots=list(range(10,10+depth))
    for mask in itertools.product([False,True],repeat=depth):
        pred=[x if ok else 0 for x,ok in zip(slots,mask)]+[33]
        for limit in range(depth+1):
            expected=select_prefix(slots[:limit],pred[:limit+1],set())[1]
            actual=accepted_row(torch.tensor(pred),torch.tensor([0,*slots]),torch.tensor([limit]))
            assert actual.item()==expected
    assert draft_prefix(slots,depth,{10})==[10]
    r=graph_runner(depth)
    prompt=[1,17,4]
    for limit in range(1,depth+2):
        s=r.start(prompt,23,{255},64)
        r.prefill(s)
        while not s.done:
            before=len(s.generated)
            r.decode([s],emission_limit=limit)
            assert 0<len(s.generated)-before<=limit
        assert s.generated==greedy_gold(prompt,23)
        assert s.stats['accepted']+s.stats['discarded']+s.stats['corrections']==s.stats['proposed']
        r.close(s)


@pytest.mark.parametrize('width',[1,2,3,4,8])
def test_banked_prefix_commit(width):
    g=VerifyGraph.__new__(VerifyGraph)
    g.banked=True
    g.width=width
    g._write_start=width
    g.slots=torch.tensor([0,width],dtype=torch.int32)
    g.ple_state=torch.zeros(2)
    g._ple_branches=[torch.full((2,),float(i)) for i in range(width)]
    bank=torch.zeros(2*width,4)
    g.gdn={1:SimpleNamespace(recurrent=bank[0],conv=torch.zeros(2),verify_bank=bank)}
    g.tokens=[]
    for i in range(3*width+1):
        read,write=g.slots.tolist()
        assert abs(read//width-write//width)==1
        old=bank[read].clone()
        bank[write:write+width]=torch.arange(i,i+width)[:,None].float()
        assert torch.equal(old,bank[read])
        g._branches={1:[SimpleNamespace(conv=torch.full((2,),float(j)),recurrent=None) for j in range(width)]}
        g.pending=list(range(width))
        n=1+i%width
        g.commit(n)
        assert g.gdn[1].recurrent.data_ptr()==bank[write+n-1].data_ptr()
        assert g.slots.tolist()==[write+n-1,width-write]
        assert (g.gdn[1].recurrent==(i+n-1)).all()


@pytest.mark.parametrize('depth',[1,2,3])
def test_graph_handoff_resumes_reserved_context(depth,monkeypatch):
    from engine.qwen4_graph_runner import GraphMTPRunner
    from test_continuous_mtp import ToyTarget
    monkeypatch.setattr('engine.limits.VERIFY_ROWS',8)
    monkeypatch.setattr('engine.ops.greedy_select.VERIFY_ROWS',8)
    target=ToyTarget()
    target.config={'model_type':'qwen4_moe_text'}
    runner=GraphMTPRunner(target,Draft(2),limit=2053,draft_tokens=depth,graph_factory=SessionGraph)
    for size in (2044,2049,2052,2053,2054):
        prompt=[1]*size
        s=runner.start(prompt,18,{255},2048)
        while s.phase=='prefill':
            runner.prefill(s)
        while not s.done:
            runner.decode([s])
        assert s.generated==greedy_gold(prompt,18)
        if size<2053:
            assert s.stats['graph_checkout']==2053
        else:
            assert 'graph_rounds' not in s.stats
        assert not runner.arenas[2053].bound
        runner.close(s)


@pytest.mark.parametrize('length',[256,257,258,259])
def test_graph_checkout_has_no_aliases(length):
    from engine.qwen4_graph import SparseHistory
    from engine.ops.kv_cache import materialize_kv
    g=VerifyGraph.__new__(VerifyGraph)
    g.engine=SimpleNamespace(layers=[SimpleNamespace(ple=1),SimpleNamespace(ple=None)])
    g.device='cpu'
    g.bound=True
    g.mtp=object()
    g.pending=None
    g.last_count=2
    g._draft_multi=torch.arange(9).reshape(3,3)
    g.ple_state=torch.ones(5)
    g.tokens=list(range(length))
    g.gdn={0:SimpleNamespace(recurrent=torch.ones(4),conv=torch.ones(2))}
    g.history={i:torch.ones(262,2,512,dtype=torch.bfloat16) for i in (1,'mtp')}
    g.sparse={i:SparseHistory(260,3,'cpu') for i in (1,'mtp')}
    for sparse in g.sparse.values():
        sparse.raw.fill_(1)
        sparse.compressed.fill_(1)
    target,draft,multi=g.checkout()
    for i in (1,'mtp'):
        g.history[i].zero_()
        g.sparse[i].raw.zero_()
        g.sparse[i].compressed.zero_()
    g._draft_multi.zero_()
    g.gdn[0].recurrent.zero_()
    g.gdn[0].conv.zero_()
    g.ple_state.zero_()
    assert multi.tolist()==[[3,4,5]]
    assert target.layers[0].attention.recurrent.all() and target.layers[0].attention.conv.all()
    assert target.layers[0].ple.all()
    for state in (draft,target.layers[1].attention):
        assert state.length==length and materialize_kv(state.packed).all()
        assert len(state.raw_tail)==length%4 and state.raw_tail.all()
        assert len(state.compressed)==length//4 and state.compressed.all()
        assert state.tail_positions.tolist()==list(range(length//4*4,length))


def test_adaptive_graph_rejects_and_preserves_ownership():
    from engine.qwen4_graph_runner import GraphMTPRunner
    from test_continuous_mtp import ToyTarget, ToyDraft

    class AdaptiveSession(SessionGraph):
        def verify(self,ids,*,forced=None):
            pred=super().verify(ids,forced=forced)
            self.next_proposals=greedy_gold(self.tokens+self.pending+[self.last],self.width-1)
            if self.width==3 and self.turns==4:
                self.next_proposals[0]+=1
            return pred

        def transfer_to(self,other):
            assert self.bound and not other.bound
            other.tokens=list(self.tokens)
            other.bound=True
            self.release()

    runner=GraphMTPRunner(ToyTarget(),ToyDraft(),limit=4096,draft_tokens='adaptive',
                          graph_factory=AdaptiveSession)
    ids=[1,6,19]
    s=runner.start(ids,90,{255},64)
    runner.prefill(s)
    for _ in range(12):
        runner.decode([s])
    assert s.verify_graph is runner.wide and runner.wide.bound
    contender=runner.start(ids,8,{255},64)
    runner.prefill(contender)
    runner.decode([contender])
    assert contender.verify_graph is None
    runner.close(contender)
    assert runner.wide.bound
    for _ in range(5):
        runner.decode([s])
    assert s.verify_graph is runner.arenas[2048] and not runner.wide.bound
    while not s.done:
        runner.decode([s])
    assert s.generated==greedy_gold(ids,90)
    assert s.stats['corrections']>0 and s.stats['recursive_drafts']>0
    assert s.policy.switches>=2
    runner.close(s)
    assert not runner.wide.bound and not runner.arenas[2048].bound


def test_graph_width_transfer_excludes_scratch():
    from engine.ops.gdn import GDNState
    src,dst=(VerifyGraph.__new__(VerifyGraph) for _ in range(2))
    layers=[SimpleNamespace(ple=None,layer_type='linear_attention'),
            SimpleNamespace(ple=object(),layer_type='indexed_attention',
                            attention=SimpleNamespace(bf16_cache=True))]
    src.engine=dst.engine=SimpleNamespace(layers=layers,config={'indexer_budget':2048})
    src.mtp=dst.mtp=object()
    src.capacity=dst.capacity=2048
    src.bound=True
    src.limit=24
    src.last_count=1
    src.tokens=[3,1,4]
    src.pending=None
    src.ple_state=torch.ones(4)
    src.gdn={0:GDNState(torch.ones(1),torch.ones(1))}
    src.history={i:torch.ones(5,2,512,dtype=torch.bfloat16) for i in (1,'mtp')}
    for v in src.history.values():
        v[3:]=42
    dst.device='cpu'
    dst.bound=False
    dst.gdn={}
    dst.banked=True
    dst.width=3
    dst.slots=torch.zeros(2,dtype=torch.int32)
    dst.history={}
    dst.ple_state=None
    src.transfer_to(dst)
    assert not src.bound and dst.bound and dst.tokens==[3,1,4]
    assert dst.slots.tolist()==[0,3] and dst.limit==24
    src.gdn[0].recurrent.zero_()
    src.ple_state.zero_()
    assert dst.gdn[0].recurrent.item()==1 and dst.ple_state.sum()==4
    for i in (1,'mtp'):
        src.history[i].zero_()
        assert (dst.history[i][:3]==1).all()
