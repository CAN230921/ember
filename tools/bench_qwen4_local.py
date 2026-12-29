"""Compare Qwen4 greedy, MTP and external BF16 DFlash2 with a single target.

Start in a private container with SPARK_VERIFY_ROWS >= depth + 1.
Use read-only model mounts. This is an offline, single-stream diagnostic.
"""
import argparse
import gc
import json
from pathlib import Path
import sys
import time

import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'runtime'))
from engine.dflash_draft import DFlashDraft
from engine.limits import VERIFY_ROWS
from engine.model import GreedyEngineRef
from engine.ops.greedy_select import GreedySelector
from engine.qwen4_dflash import generate_dflash
from engine.qwen4_lora import attach_adapter
from engine.run_qwen4 import engine_options, load_config
from engine.speculative import generate_mtp
from engine.tokenization import chat_token_ids, generation_eos_ids
from engine.weights import WeightStore

PROMPTS = (
    '请用中文详细介绍海洋环流及其形成原因、对不同大陆气候的影响，写一篇两千字的科普文章。',
    '请用 Python 编写一个完整的图书借阅管理系统，使用 SQLite，包含建表、借阅、归还、搜索和单元测试。',
    '详细解释城市公共交通的规划与运营，写一篇两千字的文章，比较地铁、公交、轻轨的适用条件和运营成本。',
)


def sample(engine, draft, ids, budget, eos, depth, graph=None):
    def stamp():
        torch.cuda.synchronize()
        return time.perf_counter()
    first = []
    def first_token(*_):
        if not first:
            first.append(stamp())

    start = stamp()
    if graph is not None:
        from engine.qwen4_graph import generate
        method='none' if draft is None else 'dflash' if isinstance(draft,DFlashDraft) else 'mtp'
        result=generate(graph,ids,budget,eos,drafter=draft,method=method,on_tokens=first_token)
    elif draft is None:
        select = GreedySelector()
        logits, state = engine.prefill(ids,2048)
        tokens = [select(logits)[0]]
        first_token()
        while len(tokens)<budget and tokens[-1] not in eos:
            logits,state = engine([tokens[-1]],state)
            tokens.append(select(logits)[0])
        result = dict(generated_ids=tokens,speculative={})
    elif isinstance(draft,DFlashDraft):
        result = generate_dflash(engine,draft,ids,budget,eos,depth=depth,on_first=first_token)
    else:
        result,_ = generate_mtp(engine,draft,ids,budget,eos,2048,low_sync=True,
                                draft_tokens=depth,on_tokens=first_token)
    end = stamp()
    count = len(result['generated_ids'])
    return dict(tokens=count,ttft_s=first[0]-start,total_s=end-start,
                decode_tok_s=(count-1)/(end-first[0]) if count>1 else None,
                ids=result['generated_ids'],stats=result['speculative'])


@torch.no_grad()
def main():
    from transformers import AutoTokenizer
    from engine.mtp import MTPDraft
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model',type=Path,required=True)
    parser.add_argument('--adapter',type=Path)
    parser.add_argument('--dflash',action='append',type=Path,default=[])
    parser.add_argument('--depth',type=int,choices=(1,2,3),default=3)
    parser.add_argument('--verify-graph', action='store_true',
                        help='Also compare fixed-width target graphs against ordinary greedy IDs')
    parser.add_argument('--draft-mxfp8',action='store_true',
                        help='Use a native MXFP8 draft head for the integrated MTP graph')
    parser.add_argument('--tokens',type=int,default=48)
    parser.add_argument('--repeat',type=int,default=1)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--trust-tokenizer-code',action='store_true',required=True)
    args=parser.parse_args()
    if args.draft_mxfp8 and not args.verify_graph:
        parser.error('--draft-mxfp8 requires --verify-graph')
    if args.tokens<2 or args.repeat<1 or args.depth>=VERIFY_ROWS:
        parser.error('Check tokens, repeat, and SPARK_VERIFY_ROWS')
    if args.output.exists():
        parser.error('Choose a new output file')
    cfg=load_config(args.model)
    if cfg.get('ember_expert_format')!='w4a16':
        parser.error('Expected the NVIDIA W4A16_NVFP4 text profile')
    tok=AutoTokenizer.from_pretrained(args.model,local_files_only=True,trust_remote_code=True)
    eos=generation_eos_ids(tok,cfg,args.model)
    ids=[chat_token_ids(tok,[dict(role='user',content=p)],False) for p in PROMPTS]
    store=WeightStore(str(args.model),'cuda')
    engine=GreedyEngineRef(store,cfg,**engine_options('w4a16',True,True))
    if args.adapter:
        attach_adapter(engine,args.adapter)
    reference={}
    mismatch=False
    with args.output.open('x') as f:
        for name,source in [('greedy',None),('mtp',None)]+[('dflash',p) for p in args.dflash]:
            if name=='greedy':
                draft=None
            elif name=='mtp':
                draft=MTPDraft(store,cfg,engine.embedding,engine.logits,kv_backend='paged',attention_backend='triton')
            else:
                draft=DFlashDraft(source,engine,8,device='cuda')
            for enabled in ([False,True] if args.verify_graph else [False]):
                graph=None
                if enabled:
                    from engine.qwen4_graph import VerifyGraph
                    from engine.ops.qwen4_graph_head import MXHead, DraftMXHead
                    output_head=MXHead(store)
                    if name=='mtp':
                        draft.head=DraftMXHead(store) if args.draft_mxfp8 else output_head
                    graph=VerifyGraph(engine,1 if draft is None else args.depth+1,
                                      mtp=draft if name=='mtp' else None,
                                      head=output_head,
                                      capacity=max(map(len,ids))+args.tokens,
                                      capture_layers=getattr(draft,'target_layers',()))
                sample(engine,draft,ids[0],min(args.tokens,12),eos,args.depth,graph)
                for rep in range(args.repeat):
                    for i,prompt in enumerate(ids):
                        row=sample(engine,draft,prompt,args.tokens,eos,args.depth,graph)
                        if graph is None and name=='greedy' and rep==0:
                            reference[i]=row['ids']
                        same=row['ids']==reference[i]
                        mismatch |= not same
                        row.update(mode=name,verify_graph=enabled,depth=args.depth if draft else 0,case=i,repeat=rep,
                                   draft_mxfp8=bool(enabled and name=='mtp' and args.draft_mxfp8),
                                   adapter=args.adapter.name if args.adapter else None,
                                   draft=source.name if source else None,matched=same,
                                   aux_source=getattr(draft,'aux_source',None))
                        print(json.dumps(row),file=f,flush=True)
                        print(name,enabled,i,row['decode_tok_s'],same,flush=True)
                del graph
            del draft
            gc.collect()
            torch.cuda.empty_cache()
    if mismatch:
        raise SystemExit('Generated IDs differ from greedy; inspect the retained results')


if __name__=='__main__':
    main()
