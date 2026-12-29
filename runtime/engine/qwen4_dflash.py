"""Single-request greedy DFlash2 with target-owned commit boundaries."""
import torch
from .dflash_draft import capture_feature
from .limits import VERIFY_ROWS
from .ops.greedy_select import GreedySelector


@torch.no_grad()
def generate_dflash(engine, draft, ids, budget, eos, *, depth=3, chunk=2048, on_first=None):
    if not ids or budget < 1 or not 1 <= depth < min(draft.B, VERIFY_ROWS):
        raise ValueError('Check prompt, budget, DFlash block and SPARK_VERIFY_ROWS')
    if len(ids)+budget > engine.config['max_position_embeddings'] or chunk < 1:
        raise ValueError('Invalid DFlash context or prefill chunk')
    ctx = draft.new_context()
    select = GreedySelector()
    state = None
    taps = {}

    def observe(index, value):
        if index in draft.target_layers:
            taps[index] = capture_feature(draft, index, value)

    observe.layer_filter = frozenset(draft.target_layers)

    def features(n):
        rows = torch.cat([taps[i][:n] for i in draft.target_layers], dim=-1)
        taps.clear()
        return rows

    for start in range(0,len(ids),chunk):
        part = ids[start:start+chunk]
        logits, state = engine(part,state,observer=observe,prefill_chunk=True)
        draft.extend(ctx,features(len(part)))
    tokens = [select(logits)[0]]
    if on_first is not None:
        on_first()
    rounds = accepted = proposed = 0
    while len(tokens)<budget and tokens[-1] not in eos:
        if ctx.length != len(state.tokens):
            raise RuntimeError('Incomplete DFlash context')
        n = min(depth,budget-len(tokens)-1)
        if n == 0:
            logits,_ = engine([tokens[-1]],state)
            tokens.append(select(logits)[0])
            break
        proposals = draft.propose(ctx,tokens[-1])[:n]
        if len(proposals)!=n:
            raise RuntimeError('Incomplete DFlash proposal')
        for i, token in enumerate(proposals):
            if token in eos:
                proposals = proposals[:i+1]
                break
        rounds += 1
        proposed += len(proposals)
        verify = [tokens[-1],*proposals]
        logits,branch,_ = engine.verify_tokens(verify,state,observer=observe)
        predictions = select(logits)
        if len(predictions)!=len(verify):
            raise RuntimeError('Invalid target verification length')
        committed = 0
        for i, token in enumerate(predictions):
            tokens.append(token)
            committed += 1
            if i == len(proposals) or token != proposals[i]:
                break
            accepted += 1
            if token in eos:
                break
        state = branch if committed==len(verify) else branch.prefixes[committed-1]
        draft.push(ctx,features(committed))
    return dict(generated_ids=tokens, speculative=dict(rounds=rounds,accepted=accepted,proposed=proposed))
