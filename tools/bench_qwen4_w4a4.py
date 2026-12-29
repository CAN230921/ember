"""Same-checkpoint SM121 W4A16/W4A4 latency and next-token fidelity."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys
import time

import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'runtime'))
from engine.model import GreedyEngineRef
from engine.run_qwen4 import load_config
from engine.weights import WeightStore


def validate_cases(cases, config):
    if not isinstance(cases,list) or not cases:
        raise ValueError('Expected an array of named prompt/continuation cases')
    names = set()
    for case in cases:
        name,prompt,continuation = case['name'],case['prompt_ids'],case['continuation_ids']
        if not isinstance(name,str) or not name or name in names:
            raise ValueError('Case names must be nonempty and unique')
        names.add(name)
        if not isinstance(prompt,list) or not prompt or not isinstance(continuation,list) or len(continuation)<2:
            raise ValueError(f'Case {name} needs a prompt and at least two continuation tokens')
        if (any(type(token) is not int or not 0<=token<config['vocab_size'] for token in prompt+continuation)
                or len(prompt)+len(continuation)>config['max_position_embeddings']):
            raise ValueError(f'Invalid token ID or context length for {name}')


def measure(engine, case, score):
    torch.cuda.synchronize()
    started = time.perf_counter()
    logits,state = engine.prefill(case['prompt_ids'],chunk_size=64)
    torch.cuda.synchronize()
    middle = time.perf_counter()
    sequence = [logits]
    for token in case['continuation_ids'][:-1]:
        logits,state = engine([token],state)
        sequence.append(logits)
    torch.cuda.synchronize()
    finished = time.perf_counter()
    if not score:
        return
    logits = torch.cat(sequence)
    if not torch.isfinite(logits).all():
        raise RuntimeError(f"Non-finite logits in {case['name']}")
    labels = torch.tensor(case['continuation_ids'],device=logits.device)
    nll = -logits.log_softmax(dim=-1).gather(1,labels[:,None]).flatten()
    return {'prefill_seconds':middle-started,'decode_seconds':finished-middle,
            'decode_tokens':len(sequence)-1,'top_ids':logits.argmax(-1).tolist(),
            'target_nll':nll.tolist()}


@torch.no_grad()
def run(model, config, cases, order, repeats):
    loads = []
    for backend in order:
        started = time.perf_counter()
        engine = GreedyEngineRef(WeightStore(str(model),'cuda'),config,
            activation_backend='torch',hc_backend='torch',gdn_backend='torch',
            expert_backend=backend)
        torch.cuda.synchronize()
        load_time = time.perf_counter()-started
        results = {}
        for case in cases:
            measure(engine,case,score=False)
            results[case['name']] = [measure(engine,case,score=True) for _ in range(repeats)]
        loads.append({'backend':backend,'load_seconds':load_time,'cases':results})
        del engine
        torch.cuda.empty_cache()
    return loads


def compare(loads):
    baseline = [load for load in loads if load['backend']=='torch']
    adapted = [load for load in loads if load['backend']=='w4a4']
    summary = {}
    for name in baseline[0]['cases']:
        refs = [sample for load in baseline for sample in load['cases'][name]]
        candidates = [sample for load in adapted for sample in load['cases'][name]]
        reference = refs[0]['top_ids']
        baseline_nll = statistics.mean(value for sample in refs for value in sample['target_nll'])
        candidate_nll = statistics.mean(value for sample in candidates for value in sample['target_nll'])
        summary[name] = {
            'scored_positions_per_run':len(reference),
            'baseline_top1_repeat_exact':all(sample['top_ids']==reference for sample in refs),
            'candidate_top1_matches_baseline':statistics.mean(
                sum(a==b for a,b in zip(sample['top_ids'],reference))/len(reference) for sample in candidates),
            'baseline_nll':baseline_nll,'candidate_nll':candidate_nll,
            'nll_delta':candidate_nll-baseline_nll,
            'perplexity_ratio':math.exp(candidate_nll-baseline_nll),
            'baseline_prefill_seconds':statistics.median(s['prefill_seconds'] for s in refs),
            'candidate_prefill_seconds':statistics.median(s['prefill_seconds'] for s in candidates),
            'baseline_decode_tok_s':statistics.median(s['decode_tokens']/s['decode_seconds'] for s in refs),
            'candidate_decode_tok_s':statistics.median(s['decode_tokens']/s['decode_seconds'] for s in candidates),
        }
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model',type=Path,required=True)
    parser.add_argument('--cases',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--repeats',type=int,default=2)
    args = parser.parse_args()
    if args.repeats<1 or args.output.exists():
        parser.error('Use a positive repeat count and a new report path')
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()!=(12,1):
        parser.error('The benchmark requires an SM121 CUDA device')
    content = args.cases.read_bytes()
    cases = json.loads(content)
    config = load_config(args.model)
    validate_cases(cases,config)
    loads = run(args.model,config,cases,('torch','w4a4','w4a4','torch'),args.repeats)
    report = {'cases_sha256':hashlib.sha256(content).hexdigest(),
              'model_index_sha256':hashlib.sha256((args.model/'model.safetensors.index.json').read_bytes()).hexdigest(),
              'quality_scope':'teacher-forced continuation fidelity against the same W4A16 weights',
              'timing_scope':'warm CUDA-synchronized single-lane prefill and fixed-token decode',
              'loads':loads,'summary':compare(loads),'release_approved':False}
    with args.output.open('x') as stream:
        json.dump(report,stream,indent=2)
        stream.write('\n')
    print(json.dumps(report['summary'],ensure_ascii=False,indent=2))


if __name__ == '__main__':
    main()
