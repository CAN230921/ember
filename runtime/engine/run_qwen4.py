"""Run Qwen4 text with Ember's reference or SM121 W4A4 expert backend."""

import argparse
import json
from pathlib import Path

import torch

from .model import GreedyEngineRef
from .tokenization import generation_eos_ids
from .weights import WeightStore


def load_config(model_dir):
    config = json.loads((Path(model_dir)/'config.json').read_text())
    text = config.get('text_config', {})
    quantization = config.get('quantization_config') or text.get('quantization_config')
    if (config.get('model_type') != 'qwen4_moe'
            or text.get('model_type') != 'qwen4_moe_text'
            or text.get('dtype') != 'bfloat16'):
        raise ValueError('Expected the official Qwen4 MoE checkpoint layout')
    if quantization:
        method = quantization.get('quant_method')
        block_fp8 = (method=='fp8' and quantization.get('weight_block_size')==[128,128]
                     and quantization.get('weight_per_tensor') is False)
        layers = quantization.get('quantized_layers',{})
        mixed = (method=='modelopt' and quantization.get('quant_algo')=='MIXED_PRECISION'
                 and bool(layers) and all(
                     (entry.get('quant_algo'),entry.get('group_size')) in
                     {('W4A16_NVFP4',16),('NVFP4',16),('MXFP8',32),('FP8',None)}
                     for entry in layers.values()
                 ))
        if not (block_fp8 or mixed):
            raise ValueError('Expected Qwen4 BF16, blockwise FP8 or supported ModelOpt mixed weights')
        if mixed:
            routed = {v['quant_algo'] for k, v in layers.items()
                      if k.startswith('model.language_model.layers.') and k.endswith('.mlp.experts')}
            if 'W4A16_NVFP4' in routed:
                if len(routed) != 1:
                    raise ValueError('Mixed activation formats across routed experts')
                text = dict(text, ember_expert_format='w4a16')
    return text


def engine_options(expert_backend='torch', native=False, cuda_graphs=False, *, target_batch=False):
    if native and expert_backend not in ('w4a4','w4a16'):
        raise ValueError('The optimized Qwen4 profile requires a native NVFP4 expert backend')
    return dict(activation_backend='mxfp8' if native else 'torch',hc_backend='torch',
                gdn_backend='kernels' if native else 'torch',qsa_backend='triton' if native else 'torch',
                expert_backend=expert_backend,kv_backend='paged' if native else 'contiguous',
                graph_decode=cuda_graphs,qwen4_target_batch=target_batch)


@torch.no_grad()
def generate(engine, ids, eos, max_tokens):
    logits, state = engine.prefill(ids, chunk_size=64)
    generated = []
    for step in range(max_tokens):
        if not torch.isfinite(logits).all():
            raise RuntimeError('Non-finite Qwen4 logits')
        token = int(logits.argmax(dim=-1).item())
        generated.append(token)
        if token in eos or step+1 == max_tokens:
            break
        logits, state = engine([token],state)
    return generated


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model',type=Path,required=True)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument('--token-ids',type=Path,help='JSON array of exact input token IDs')
    inputs.add_argument('--prompt',help='Text for the official Qwen4 chat tokenizer')
    parser.add_argument('--trust-tokenizer-code',action='store_true',
                        help='Allow tokenizer Python code from the local checkpoint directory')
    parser.add_argument('--reasoning-effort',choices=('off','low','high','xhigh'),default='off')
    parser.add_argument('--max-tokens',type=int,default=16)
    parser.add_argument('--device',choices=('cpu','cuda'),default='cuda')
    parser.add_argument('--expert-backend',choices=('torch','w4a4','w4a16'),default='torch',
                        help='Use w4a16 for NVIDIA FP4-Local, w4a4 for calibrated W4A4')
    parser.add_argument('--native',action='store_true',help='Enable native MXFP8, GDN, and sparse BF16 attention')
    parser.add_argument('--cuda-graphs',action='store_true',help='Capture the native GDN decode blocks')
    parser.add_argument('--verify-graph',action='store_true',
                        help='Opt in to fixed-width FP4-Local verification (one session, private KV)')
    parser.add_argument('--draft-mxfp8',action='store_true',
                        help='Use native MXFP8 activations only for the integrated MTP draft head')
    parser.add_argument('--adapter', type=Path, help='Read-only trial25 PEFT directory')
    parser.add_argument('--draft-tokens', type=int, choices=(1,2,3), default=1)
    parser.add_argument('--dflash-dir', type=Path, help='Read-only BF16 DFlash2 draft')
    parser.add_argument('--speculation',choices=('none','mtp','dflash'),default='none')
    args = parser.parse_args()
    if args.max_tokens < 1:
        parser.error('--max-tokens must be positive')
    if args.prompt is not None and not args.trust_tokenizer_code:
        parser.error('--prompt requires --trust-tokenizer-code for a reviewed local checkpoint')
    if args.expert_backend=='w4a4' and args.device!='cuda':
        parser.error('--expert-backend w4a4 requires --device cuda')
    if args.native and args.expert_backend not in ('w4a4','w4a16'):
        parser.error('--native requires --expert-backend w4a4 or w4a16')
    if args.cuda_graphs and not args.native:
        parser.error('--cuda-graphs requires --native')

    if args.draft_mxfp8 and (not args.verify_graph or args.speculation!='mtp'):
        parser.error('--draft-mxfp8 requires --verify-graph --speculation mtp')
    if args.verify_graph:
        from .limits import VERIFY_ROWS
        if not args.native or args.device!='cuda' or args.expert_backend!='w4a16':
            parser.error('--verify-graph requires native CUDA w4a16')
        if args.speculation!='none' and args.draft_tokens>=VERIFY_ROWS:
            parser.error('Set SPARK_VERIFY_ROWS >= draft tokens + 1')
    config = load_config(args.model)
    tokenizer = None
    if args.token_ids is not None:
        ids = json.loads(args.token_ids.read_text())
    else:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(args.model,local_files_only=True,trust_remote_code=True)
        encoded = tokenizer.apply_chat_template(
            [{'role':'user','content':args.prompt}],
            tokenize=True,add_generation_prompt=True,return_tensors='pt',return_dict=True,
            reasoning_effort=args.reasoning_effort,
        )
        ids = encoded['input_ids'][0].tolist()
    if (not isinstance(ids,list) or not ids
            or any(type(token) is not int or not 0 <= token < config['vocab_size'] for token in ids)):
        parser.error('Expected a nonempty array of in-vocabulary integer token IDs')
    if len(ids) + args.max_tokens > config['max_position_embeddings']:
        parser.error('Prompt and generation budget exceed the checkpoint context limit')

    eos = generation_eos_ids(tokenizer,config,args.model)
    store = WeightStore(str(args.model),args.device)
    engine = GreedyEngineRef(store,config,**engine_options(args.expert_backend,args.native,args.cuda_graphs))
    if args.adapter:
        from .qwen4_lora import attach_adapter
        attach_adapter(engine, args.adapter)
    draft=None
    if args.speculation=='dflash':
        from .dflash_draft import DFlashDraft
        from .qwen4_dflash import generate_dflash
        if not args.dflash_dir:
            parser.error('--speculation dflash requires --dflash-dir')
        draft=DFlashDraft(args.dflash_dir,engine,8,device=args.device)
    elif args.speculation=='mtp':
        from .mtp import MTPDraft
        from .speculative import generate_mtp
        draft=MTPDraft(store,config,engine.embedding,engine.logits,
                       expert_backend='flashinfer' if args.device=='cuda' else 'torch',
                       attention_backend='triton' if args.native else 'torch',
                       kv_backend='paged' if args.native else 'contiguous')
    if args.verify_graph:
        from .qwen4_graph import VerifyGraph, generate as graph_generate
        from .ops.qwen4_graph_head import MXHead, DraftMXHead
        output_head=MXHead(store)
        if args.speculation=='mtp':
            draft.head=DraftMXHead(store) if args.draft_mxfp8 else output_head
        graph=VerifyGraph(engine,1 if draft is None else args.draft_tokens+1,
                          mtp=draft if args.speculation=='mtp' else None,
                          head=output_head,
                          capacity=len(ids)+args.max_tokens,
                          capture_layers=getattr(draft,'target_layers',()))
        row=graph_generate(graph,ids,args.max_tokens,eos,drafter=draft,method=args.speculation,chunk=64)
        generated=row['generated_ids']
    elif args.speculation=='dflash':
        row=generate_dflash(engine,draft,ids,args.max_tokens,eos,depth=args.draft_tokens,chunk=64)
        generated=row['generated_ids']
    elif args.speculation=='mtp':
        row,_=generate_mtp(engine,draft,ids,args.max_tokens,eos,64,draft_tokens=args.draft_tokens)
        generated=row['generated_ids']
    else:
        row=None
        generated = generate(engine,ids,eos,args.max_tokens)
    result = {'generated_ids':generated,'finish_reason':'stop' if generated[-1] in eos else 'length'}
    if row is not None:
        result['speculative']=row['speculative']
    if tokenizer is not None:
        result['text'] = tokenizer.decode(generated,skip_special_tokens=True)
    print(json.dumps(result,ensure_ascii=False))


if __name__ == '__main__':
    main()
