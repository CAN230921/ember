"""Private, fixed-width Qwen4 FP4-Local verification graph.

After prefill we keep one private KV buffer per layer. New positions are scratch until commit.
No cache pages or recurrent state of the source request are ever modified.
"""
import numpy as np
import torch
from .graph_capture import graph as capture_graph
from .limits import VERIFY_ROWS
from .ops.gdn import GDNState
from .ops.kv_cache import materialize_kv
from .ops.qsa_attention import gemma_norm
from .ops.row_linear import per_row_linear


class SparseHistory:
    """Uncommitted suffix rows are overwritten before they can become visible."""
    def __init__(self, capacity, width, device):
        self.groups = (width+6)//4
        self.raw = torch.zeros(capacity+width+8,1,128,dtype=torch.bfloat16,device=device)
        self.compressed = torch.zeros((capacity+width+8)//4,1,128,dtype=torch.bfloat16,device=device)
        self.offsets = torch.arange(self.groups,device=device)
        self.slots = torch.arange(self.groups*4,device=device)

    def bind(self, state):
        groups, tail = divmod(state.length,4)
        if len(state.compressed)!=groups or len(state.raw_tail)!=tail:
            raise ValueError('Inconsistent QSA index history')
        self.compressed[:groups].copy_(state.compressed)
        if tail:
            self.raw[4*groups:state.length].copy_(state.raw_tail)

    def update(self, raw, positions, normalize):
        # Each replay covers the partial group, new complete groups, and at
        # most one group not yet visible. Only the causal selector sees keys.
        self.raw.index_copy_(0,positions,raw)
        groups = self.offsets + positions[0]//4
        rows = self.slots + groups[0]*4
        mean = self.raw.index_select(0,rows).float().reshape(self.groups,4,1,128).mean(1)
        keys = normalize(mean.bfloat16(),groups*4)
        self.compressed.index_copy_(0,groups,keys)

    def select(self, attention, x, positions):
        from .ops.qsa_indexer import select
        q,raw = per_row_linear(x,attention.index_qk).split((512,128),-1)
        q = attention.rope(gemma_norm(q.view(-1,4,128),attention.index_qnorm,attention.eps),positions)
        self.update(raw[:,None],positions,
                    lambda k,pos:attention.rope(gemma_norm(k,attention.index_knorm,attention.eps),pos))
        return select(q,self.compressed,positions,torch_topk=True)



def select_prefix(proposals, predictions, eos):
    """Return output, accepted draft count. Last emitted ID stays unconsumed."""
    if len(predictions) != len(proposals)+1:
        raise ValueError('One anchor plus one prediction per proposal required')
    emitted = []
    accepted = 0
    for i,token in enumerate(predictions):
        emitted.append(token)
        if i==len(proposals) or proposals[i]!=token:
            break
        accepted += 1
        if token in eos:
            break
    return emitted,accepted


def draft_prefix(proposals, limit, eos):
    """Clip a disposable draft at the first EOS or the last permitted bonus."""
    ids=[]
    for token in proposals[:limit]:
        ids.append(token)
        if token in eos:
            break
    return ids


def accepted_row(predictions, inputs, limit):
    """Last committed HC row on device. Mismatches invalidate all descendants."""
    hit=(inputs[1:2]==predictions[:1]) & (limit>=1)
    row=hit.long()
    for i in range(2,len(inputs)):
        hit=hit & (inputs[i:i+1]==predictions[i-1:i]) & (limit>=i)
        row=row+hit.long()
    return row


def graph_top1(scores):
    """Return [token, bad] on device, including first-ID tie handling."""
    if not scores.is_cuda:
        return torch.stack((scores.argmax(-1),(~scores.isfinite().all(-1)).long()),-1)
    from .ops.greedy_triton import select
    rows,vocab=scores.shape
    tiles=(vocab+1023)//1024
    buffers=(scores.new_empty((rows,tiles),dtype=torch.float32),
             scores.new_empty((rows,tiles),dtype=torch.int32),
             scores.new_empty((rows,tiles),dtype=torch.int32),
             scores.new_empty((rows,2),dtype=torch.int64))
    return select(scores.contiguous(),buffers)


class CapturedBody:
    def _capture(self):
        stream=torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(2):
                self._body()
        torch.cuda.current_stream().wait_stream(stream)
        candidate=torch.cuda.CUDAGraph()
        with capture_graph(candidate,stream=stream):
            self._body()
        self.graph=candidate


class VerifyGraph(CapturedBody):
    """One engine, one active request. Reset explicitly between requests."""
    def __init__(self, engine, width, *, capture_layers=(), capacity=2048,
                 mtp=None, head=None, banked=None, shared_up=None):
        cfg=engine.config
        if (cfg.get('ember_expert_format')!='w4a16' or cfg.get('model_type')!='qwen4_moe_text'
                or cfg['indexer_compress_ratio']!=4 or cfg['indexer_budget']!=2048
                or cfg['ple_layer_ids']!=[2] or cfg['ngram_size']!=3
                or cfg['hidden_size']!=2048 or cfg['hc_count']!=4
                or type(capacity)!=int or not 1<=capacity<=cfg['max_position_embeddings']
                or not engine.embedding.is_cuda or not 1<=width<=VERIFY_ROWS):
            raise ValueError('Expected native Qwen4 FP4-Local and a supported verification width')
        if mtp is not None and (width not in (2,3,4) or capture_layers):
            raise ValueError('Graph-integrated MTP requires 1 to 3 drafts without DFlash')
        self.banked=mtp is not None if banked is None else banked
        self.shared_up=mtp is not None if shared_up is None else shared_up
        self.mtp=mtp
        self.head=head
        self.engine=engine
        self.width=width
        self.capacity=capacity
        self.sparse={}
        self.device=engine.embedding.device
        self.capture_layers=tuple(capture_layers)
        if any(not 0<=i<len(engine.layers)-1 or engine.layers[i+1].ple is not None
               for i in self.capture_layers):
            raise ValueError('Unexpected DFlash layer selection')
        self.slots=torch.tensor([0,width],device=self.device,dtype=torch.int32)
        self.control=torch.full((2,),-1,dtype=torch.long,device=self.device)
        self.inputs=torch.zeros(width,dtype=torch.long,device=self.device)
        self.positions=torch.arange(width,device=self.device)
        self.offsets=self.positions.clone()
        self.ple=engine.layers[1].ple
        table=self.ple.table
        if table.format!='nvfp4':
            raise ValueError('Expected NVFP4 PLE rows')
        self.rows=torch.empty(width,len(self.ple.hasher.sizes)*(table.width+table.scales.width),
                              device=self.device,dtype=torch.uint8)
        self.gdn={}
        self.history={}
        self.ple_state=None
        self.graph=None
        self.replays=0
        self.pending=None
        self.tokens=[]
        self.bound=False

    def bind(self, state, budget, *, draft_state=None):
        if self.bound:
            raise RuntimeError('Release the previous graph session before binding')
        length=len(state.tokens)
        if not length or budget<1 or length+budget>self.capacity:
            raise ValueError('Request exceeds graph capacity')
        if len(state.layers)!=len(self.engine.layers):
            raise ValueError('Incomplete prefill')
        if getattr(self,'banked',False):
            self._write_start=self.width
            self.slots.copy_(torch.tensor([0,self.width],dtype=torch.int32))
        for i,(layer,s) in enumerate(zip(self.engine.layers,state.layers)):
            if layer.ple is not None:
                if self.ple_state is None:
                    self.ple_state=torch.empty_like(s.ple)
                self.ple_state.copy_(s.ple)
            a=s.attention
            if layer.layer_type=='linear_attention':
                if i not in self.gdn:
                    self.gdn[i]=GDNState(torch.empty_like(a.conv),torch.empty_like(a.recurrent))
                    if getattr(self,'banked',False):
                        self.gdn[i].verify_bank=a.recurrent.new_empty((2*self.width,*a.recurrent.shape))
                        self.gdn[i].verify_slots=self.slots
                if getattr(self,'banked',False):
                    self.gdn[i].recurrent=self.gdn[i].verify_bank[0]
                self.gdn[i].conv.copy_(a.conv)
                self.gdn[i].recurrent.copy_(a.recurrent)
            else:
                if a.length!=length or not layer.attention.bf16_cache:
                    raise ValueError('Expected full-length BF16 QSA prefill')
                if i not in self.history:
                    self.history[i]=torch.empty(self.capacity+self.width,2,512,
                                                dtype=torch.bfloat16,device=self.device)
                self.history[i][:length].copy_(materialize_kv(a.packed))
                if self.capacity>self.engine.config['indexer_budget']:
                    if i not in self.sparse:
                        self.sparse[i]=SparseHistory(self.capacity,self.width,self.device)
                    self.sparse[i].bind(a)
        if getattr(self,'mtp',None) is not None:
            if draft_state is None or draft_state.length!=length:
                raise ValueError('MTP prefill and target positions differ')
            if 'mtp' not in self.history:
                self.history['mtp']=torch.empty(self.capacity+self.width,2,512,
                                                dtype=torch.bfloat16,device=self.device)
            self.history['mtp'][:length].copy_(materialize_kv(draft_state.packed))
            if self.capacity>self.engine.config['indexer_budget']:
                if 'mtp' not in self.sparse:
                    self.sparse['mtp']=SparseHistory(self.capacity,self.width,self.device)
                self.sparse['mtp'].bind(draft_state)
        self.tokens=list(state.tokens)
        self.last_count=0
        self.limit=length+budget
        self.bound=True

    def release(self):
        self.pending=None
        self.tokens=[]
        self.bound=False

    def transfer_to(self,other):
        """Move only a committed short prefix between two MTP graph widths."""
        from .decoder import DecoderState
        from .model import EngineState
        from .ops.qsa_attention import QSAState
        if (not self.bound or self.pending is not None or not self.last_count
                or other.bound or self.engine is not other.engine or self.mtp is None
                or self.mtp is not other.mtp or self.capacity!=other.capacity
                or self.capacity>2048 or len(self.tokens)>=self.limit):
            raise RuntimeError('Incompatible width change or uncommitted graph')
        # bind() copies all of these views on the owner stream. Each graph
        # retains its own captured addresses, slots and scratch suffix.
        length=len(self.tokens)
        layers=[]
        for i,layer in enumerate(self.engine.layers):
            attn=self.gdn[i] if i in self.gdn else QSAState(self.history[i][:length])
            layers.append(DecoderState(attn,self.ple_state if layer.ple is not None else None))
        other.bind(EngineState(layers,self.tokens),self.limit-length,
                   draft_state=QSAState(self.history['mtp'][:length]))
        self.release()

    def checkout(self):
        """Copy a committed long-graph prefix into ordinary, independently owned state.

        Used only once when an open-ended request actually crosses the graph
        limit. Never return a view into a bank that a later request can reuse.
        """
        from .decoder import DecoderState
        from .model import EngineState
        from .ops.kv_cache import PagedBF16KV
        from .ops.qsa_attention import QSAState
        if (not self.bound or self.pending is not None or not self.last_count
                or self.mtp is None or 'mtp' not in self.sparse):
            raise RuntimeError('Checkout needs a committed sparse MTP graph')
        length=len(self.tokens)
        groups=length//4

        def qsa(index):
            sparse=self.sparse[index]
            kv=PagedBF16KV.from_dense(self.history[index][:length].clone())
            return QSAState(kv,sparse.raw[groups*4:length].clone(),
                            torch.arange(groups*4,length,device=self.device),
                            sparse.compressed[:groups].clone())

        layers=[]
        for i,layer in enumerate(self.engine.layers):
            if i in self.gdn:
                state=self.gdn[i]
                attention=GDNState(state.conv.clone(),state.recurrent.clone())
            else:
                attention=qsa(i)
            ple=self.ple_state.clone() if layer.ple is not None else None
            layers.append(DecoderState(attention,ple))
        multi=self._draft_multi[self.last_count-1:self.last_count].clone()
        return EngineState(layers,list(self.tokens)),qsa('mtp'),multi

    def _attention(self, i, attention, x, positions=None):
        if positions is None:
            positions=self.positions
        projected=attention.project(x,positions)
        gated=self._attention_core(i,attention,x,projected,positions)
        return attention.projection(gated,attention.out,attention.out_scale)

    def _attention_core(self,i,attention,x,projected,positions):
        from .ops.qsa_bf16_triton import graph_attention
        q,k,v,gate=projected
        cache=self.history[i]
        cache.index_copy_(0,positions,torch.cat((k,v),-1))
        indices=self.sparse[i].select(attention,x,positions) if i in self.sparse else None
        core=graph_attention(q,cache,positions,indices)
        return core.flatten(1)*torch.sigmoid(gate)

    def _draft_block(self, ids, multi, positions):
        d=self.mtp
        hidden=d.fuse_ids(ids,multi)
        residual,x,inject=d.attn_hc.mix(hidden,True)
        attn=self._attention('mtp',d.attention,x,positions)
        residual,x,inject=d.mlp_hc.combine_and_mix(residual,attn,inject,True)
        block=d.moe(x)
        multi,sampled,_=d.final_mixer.combine_and_mix(residual,block,inject,True)
        return multi,sampled

    def _draft_row(self, predictions, target_multi):
        # MTP state is shifted one token forward. Store every causal row,
        # then start recursion at the correction/bonus, never at a rejection.
        forced,limit=self.control[:1],self.control[1:]
        first=torch.where(forced>=0,forced,predictions[:1])
        ids=torch.cat((first,predictions[1:]))
        multi,sampled=self._draft_block(ids,target_multi,self.positions)
        accepted=accepted_row(ids,self.inputs,limit)
        return sampled.index_select(0,accepted),multi,accepted

    def _next_draft(self, predictions):
        row,multi,accepted=self._draft_row(predictions,self.multi)
        self._draft_multi=multi
        result=[]
        for j in range(self.width-1):
            logits=self.mtp.head(row)
            selected=graph_top1(logits)
            result.append(selected)
            if j+2<self.width:
                # Disposable positions are overwritten by the next replay.
                if j==0:
                    multi=multi.index_select(0,accepted)
                position=self.positions[:1]+accepted+(j+1)
                token=selected[:,0].clamp_max(logits.shape[-1]-1)
                multi,row=self._draft_block(token,multi,position)
        return result

    def _mix(self,module,hidden):
        if not getattr(self,'shared_up',False) or self.width==1:
            return module.mix(hidden,True)
        # Reproduce single-row normalization and split-K projections. Combining
        # the normalization reductions changed real BF16 midpoints on GB10.
        import torch.nn.functional as F
        if module.qwen4_fused:
            from .ops.qwen4_hc import down, normalize
            hidden,xn=normalize(module,hidden,single_rows=True)
            projected=down(xn,module.down_weight)
        else:
            rows=[]
            affine=1+module.norm_weight.float().reshape(4,-1)
            for x in hidden.split(1):
                v=x.float().view(1,4,-1)
                z=v*torch.rsqrt(v.square().mean(-1,keepdim=True)+module.eps)
                rows.append((z*affine).bfloat16().flatten(1))
            xn=torch.cat(rows)
            projected=per_row_linear(xn,module.down_weight)
        low=F.silu(projected/4)
        gates=F.linear(low,module.up_weight)
        if module.qwen4_fused:
            from .ops.qwen4_hc import gate
            mixed=gate(gates,xn,module.hc_sigmoid)
        else:
            mixed=(gates.sigmoid()*xn).reshape(len(hidden),4,-1).mean(1)
        injection=None
        if module.use_combine:
            injection=2*(per_row_linear(xn,module.inject_weight)/4).sigmoid()
        return hidden,mixed,injection

    def _body(self):
        self._branches={}
        taps={}
        h=self.engine.embedding.index_select(0,self.inputs).repeat(1,4)
        for i,layer in enumerate(self.engine.layers):
            if layer.ple is not None:
                delta,_,self._ple_branches=layer.ple.core(h,self.rows,self.ple_state,True)
                h=h+delta
            residual,x,inject=self._mix(layer.attn_hc,h)
            if i-1 in self.capture_layers:
                taps[i-1]=x
            if i in self.gdn:
                attn,_,self._branches[i]=layer.attention(x,self.gdn[i],return_prefixes=True)
            else:
                attn=self._attention(i,layer.attention,x)
            h=layer.mlp_hc.combine(residual,attn,inject)
            residual,x,inject=self._mix(layer.mlp_hc,h)
            y=layer.moe(x,batch_verify=True)
            h=layer.mlp_hc.combine(residual,y,inject)
        self.multi,sampled,_=self._mix(self.engine.final_mixer,h)
        self.features=torch.cat([taps[i] for i in self.capture_layers],-1) if taps else None
        if getattr(self,'head',None) is not None:
            self.scores=self.head(sampled)
        elif self.width>1 and sampled.is_cuda:
            from .ops.row_gemv import qwen4_head
            self.scores=qwen4_head(sampled,self.engine.head_weight).float()
        else:
            self.scores=self.engine.logits(sampled)
        self._selection=graph_top1(self.scores)
        if getattr(self,'mtp',None) is not None:
            # All-nonfinite rows are reported after replay. Keep the
            # speculative embedding lookup in bounds until that host check.
            predictions=self._selection[:,0].clamp_max(self.scores.shape[-1]-1)
            self._selection=torch.cat([self._selection,*self._next_draft(predictions)])

    @torch.no_grad()
    def prepare(self, ids, *, forced=None):
        if not self.bound or self.pending is not None:
            raise RuntimeError('Verification requires a bound session with no pending result')
        n=len(ids)
        start=len(self.tokens)
        if (not 1<=n<=self.width or start+n>self.limit
                or any(type(t) is not int or not 0<=t<self.engine.config['vocab_size'] for t in ids)):
            raise ValueError('Invalid verification input')
        if forced is not None and (n!=1 or self.mtp is None or type(forced)!=int
                                   or not 0<=forced<self.engine.config['vocab_size']):
            raise ValueError('Invalid forced graph token')
        if getattr(self,'mtp',None) is not None:
            self.control.copy_(torch.tensor([-1 if forced is None else forced,n-1]),non_blocking=True)
        padded=list(ids)+[ids[-1]]*(self.width-n)
        ctx=np.asarray([([self.engine.config['eos_token_id']]*2+self.tokens[-2:])[-2:]],dtype=np.int64)
        indices=self.ple.hasher(padded,[0,self.width],ctx)
        self.rows.copy_(self.ple.table.lookup(indices,'cpu'),non_blocking=True)
        self.inputs.copy_(torch.tensor(padded,dtype=torch.long),non_blocking=True)
        torch.add(self.offsets,start,out=self.positions)

    @torch.no_grad()
    def verify(self, ids, *, forced=None):
        self.prepare(ids,forced=forced)
        if self.graph is None:
            self._capture()
        self.graph.replay()
        return self.read_selection(ids,self._selection.cpu().tolist())

    def read_selection(self, ids, host):
        self.replays+=1
        if getattr(self,'mtp',None) is not None:
            draft=host[self.width:]
            if any(bad for _,bad in draft):
                raise RuntimeError('Nonfinite draft logits')
            self.next_proposals=[token for token,_ in draft]
        host=host[:len(ids)]
        if any(bad for _,bad in host):
            raise RuntimeError('Nonfinite verification logits')
        self.pending=list(ids)
        return [token for token,_ in host]

    def commit(self,n,*,buffers=None):
        if self.pending is None or not 1<=n<=len(self.pending):
            raise ValueError('Invalid commit boundary')
        ple,branches=(self._ple_branches,self._branches) if buffers is None else buffers
        dst=[self.ple_state]
        src=[ple[n-1]]
        for i,state in self.gdn.items():
            branch=branches[i][n-1]
            dst.append(state.conv)
            src.append(branch.conv)
            if getattr(self,'banked',False):
                state.recurrent=state.verify_bank[self._write_start+n-1]
            else:
                dst.append(state.recurrent)
                src.append(branch.recurrent)
        if getattr(self,'banked',False):
            read=self._write_start+n-1
            self._write_start=self.width-self._write_start
            self.slots.copy_(torch.tensor([read,self._write_start],dtype=torch.int32),non_blocking=True)
        torch._foreach_copy_(dst,src)
        self.tokens.extend(self.pending[:n])
        self.last_count=n
        self.pending=None


@torch.no_grad()
def generate(graph, ids, budget, eos, *, drafter=None, method='none', on_tokens=None,
             chunk=2048):
    """One unshared graph session. Greedy decoding or a fixed MTP/DFlash depth."""
    from .ops.greedy_select import GreedySelector
    from .dflash_draft import capture_feature
    if method not in ('none','mtp','dflash'):
        raise ValueError('Unknown graph speculation method')
    if (not ids or budget<1 or len(ids)+budget>graph.capacity or chunk<1
            or graph.bound or (method=='none')!=(graph.width==1)
            or (drafter is None)!=(method=='none')):
        raise ValueError('Check graph width, request length, owner and draft method')
    integrated=getattr(graph,'mtp',None) is not None
    if integrated and (method!='mtp' or graph.mtp is not drafter):
        raise ValueError('Graph and draft owner must match')
    dflash=method=='dflash'
    if dflash and (graph.width>drafter.B or tuple(drafter.target_layers)!=graph.capture_layers
                   or drafter.aux_source!='hc_mix'):
        raise ValueError('Expected a matching hc_mix DFlash2 draft')
    ctx=drafter.new_context() if dflash else None
    select=GreedySelector()
    taps={}
    def observe(i,value):
        if i in graph.capture_layers:
            taps[i]=capture_feature(drafter,i,value)
    state=None
    for start in range(0,len(ids),chunk):
        part=ids[start:start+chunk]
        logits,state,hidden=graph.engine(part,state,observer=observe if dflash else None,
                                        return_hidden=True,prefill_chunk=True)
        final=start+len(part)==len(ids)
        if final:
            tokens=[select(logits)[0]]
        if dflash:
            drafter.extend(ctx,torch.cat([taps[i] for i in graph.capture_layers],-1))
            taps.clear()
        if method=='mtp' and budget>=3 and (not final or tokens[0] not in eos):
            shifted=ids[start+1:start+len(part)+1] if not final else part[1:]+tokens
            draft=drafter(shifted,hidden.multi,None if start==0 else draft.state,prefill_chunk=True)
    if on_tokens:
        on_tokens(tuple(tokens))
    rounds=accepted=proposed=0
    if integrated and (budget==1 or tokens[-1] in eos):
        return dict(generated_ids=tokens,speculative=dict(rounds=0,accepted=0,proposed=0))
    if integrated and budget<3:
        remaining,_=graph.engine([tokens[-1]],state)
        tokens.append(select(remaining)[0])
        if on_tokens:
            on_tokens(tuple(tokens))
        return dict(generated_ids=tokens,speculative=dict(rounds=1,accepted=0,proposed=0))
    if integrated:
        future_ids=[select(draft.logits)[0]]
        graph.bind(state,budget,draft_state=draft.state)
    else:
        graph.bind(state,budget)
    try:
        while len(tokens)<budget and tokens[-1] not in eos:
            n=min(graph.width-1,budget-len(tokens)-1)
            proposals=[]
            if n and dflash:
                if ctx.length!=len(graph.tokens):
                    raise RuntimeError('Draft/target history mismatch')
                for token in drafter.propose(ctx,tokens[-1])[:n]:
                    proposals.append(token)
                    if token in eos:
                        break
            elif n and integrated:
                proposals=draft_prefix(future_ids,n,eos)
            elif n:
                future=draft
                for j in range(n):
                    if j:
                        future=drafter([proposals[-1]],future.multi[-1:],future.state)
                    token=select(future.logits)[0]
                    proposals.append(token)
                    if token in eos:
                        break
            predictions=graph.verify([tokens[-1],*proposals])
            emitted,hits=select_prefix(proposals,predictions,eos)
            count=len(emitted)
            graph.commit(count)
            rounds+=1
            proposed+=len(proposals)
            accepted+=hits
            tokens.extend(emitted)
            if on_tokens:
                on_tokens(tuple(tokens))
            if tokens[-1] not in eos and budget-len(tokens)>1:
                if dflash:
                    drafter.push(ctx,graph.features[:count])
                elif integrated:
                    future_ids=graph.next_proposals
                elif method=='mtp':
                    draft=drafter(emitted,graph.multi[:count],draft.state)
        return dict(generated_ids=tokens,speculative=dict(rounds=rounds,accepted=accepted,proposed=proposed))
    finally:
        graph.release()
