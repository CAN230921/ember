from types import SimpleNamespace
import json

import torch

from api_protocol import Qwen4OutputFramer
from engine.candidate_tree import CandidateTree
from engine.model import EngineState
from engine.ops.kv_cache import append_kv, PagedBF16KV
from engine.prefix_cache import clone_state
from engine.tokenization import native_qwen4_controls, prompt_starts_in_reasoning
from engine.tree_runner import TreeMTPRunner


def test_paged_qwen4_kv_branches_share_closed_pages_but_not_open_pages():
    head=torch.arange(20,dtype=torch.bfloat16).view(20,1,1).expand(-1,2,512).contiguous()
    history=PagedBF16KV.from_dense(head,block_size=16)
    prefix=history[:19]
    a=append_kv(prefix,torch.full((1,2,512),42,dtype=torch.bfloat16),'paged')
    b=append_kv(prefix,torch.full((1,2,512),43,dtype=torch.bfloat16),'paged')
    assert a.shape==(20,2,512)
    assert a._pages[0] is b._pages[0] is history._pages[0]
    assert a._pages[1] is not b._pages[1]
    assert torch.equal(history.to_dense(),head)
    assert a.to_dense()[-1,0,0]==42 and b.to_dense()[-1,0,0]==43
    snapshot=clone_state(prefix)
    assert type(snapshot) is PagedBF16KV
    assert snapshot.block_table is not prefix.block_table
    assert append_kv(snapshot,torch.full((1,2,512),44,dtype=torch.bfloat16),'paged').to_dense()[-1,0,0]==44


def test_qwen4_tool_and_reasoning_framing_uses_token_identity():
    markers={name:i for i,name in enumerate(
        ('<think>','</think>','<tool_call>','</tool_call>','<|im_start|>','<|im_end|>','<|endoftext|>'),1)}
    values={10:b'<think> literal ',11:b'\xe4\xb8',12:b'\xad',
        13:b'<function=echo>\n<parameter=value>\nliteral </tool_call>\n</parameter>\n</function>'}
    t=SimpleNamespace(special_tokens=markers,model=SimpleNamespace(decode_single_token_bytes=values.__getitem__))
    controls=native_qwen4_controls(t)
    assert not prompt_starts_in_reasoning(t,[5,10,1,2])
    assert prompt_starts_in_reasoning(t,[5,10,1])
    tools=[{'function':{'name':'echo','parameters':{'type':'object','properties':{'value':{'type':'string'}}}}}]
    f=Qwen4OutputFramer(t,controls,{6,7},tools,starts_in_reasoning=True)
    f.feed_tokens([11]); f.feed_tokens([12,2,10,3]); f.feed_tokens([13,4,6],final=True)
    result=f.message()
    assert result['reasoning_content']=='中' and result['content']=='<think> literal '
    assert json.loads(result['tool_calls'][0]['function']['arguments'])=={'value':'literal </tool_call>'}


def test_qwen4_tree_checks_only_selected_rows_and_keeps_base_private():
    runner=TreeMTPRunner.__new__(TreeMTPRunner)
    checked=[]
    runner._cancel=lambda session:None

    def forward(ids,state,observer,owned_graph_cache):
        assert owned_graph_cache and len(ids)==1
        token=ids[0]
        checked.append(token)
        state.tokens.append(token)
        return torch.tensor([[0,0,token+1]]),state

    runner.engine=forward
    base=EngineState([], [20,21])
    session=SimpleNamespace(state=base,eos={5},select=lambda logits:[int(logits[0,2])])
    tree=CandidateTree((2,7,3,4),(-1,0,0,2))
    result=runner._select_exact_path(session,tree,6,None,lambda nodes:torch.tensor([[checked[-1]]]))
    committed,nodes,emitted,reason,features=result
    assert base.tokens==[20,21]
    assert checked==[2,3,4] and committed.tokens==[20,21,2,3,4]
    assert nodes==(0,2,3) and emitted==(3,4,5) and reason=='eos'
    assert features.flatten().tolist()==checked
