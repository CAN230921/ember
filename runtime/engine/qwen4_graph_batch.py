"""Two to four private Qwen4 sessions sharing a fixed two-row verifier.

Only ready short sessions are packed. PLE, convolution, recurrent state,
positions, KV and draft acceptance are always addressed through their lane.
The target's dense projections, expert dispatch and vocabulary reductions
are shared. Cached replays refer to stable arena objects, never to requests.
"""
import time

import torch

from .batched_mtp import device_failure
from .limits import VERIFY_ROWS
from .qwen4_graph import CapturedBody, draft_prefix, graph_top1
from .qwen4_graph_runner import GraphDepth, GraphMTPRunner


class BatchReplay(CapturedBody):
    def __init__(self,lanes):
        self.lanes=tuple(lanes)
        first=self.lanes[0]
        if (not 2<=len(lanes)<=4 or len(set(lanes))!=len(lanes) or len(lanes)*2>VERIFY_ROWS
                or first.head is None or first.mtp is None
                or any(g.engine is not first.engine or g.head is not first.head or g.mtp is not first.mtp
                       or g.width!=2 or not g.banked or g.capacity!=2048 for g in lanes)):
            raise ValueError('Batch replay requires distinct matching two-row Qwen4 arenas')
        self.device=first.device
        self.graph=None
        self.replays=0

    def _attention(self,index,attention,x):
        projected=attention.projection(x,attention.qkv,attention.qkv_scale)
        rows=[]
        for g,pair,qkv in zip(self.lanes,x.split(2),projected.split(2)):
            # Keep the rotary and key norm reductions at their single-pair
            # shape, even when the two large matrices are shared.
            parts=attention.project_core(qkv,g.positions)
            rows.append(g._attention_core(index,attention,pair,parts,g.positions))
        return attention.projection(torch.cat(rows),attention.out,attention.out_scale)

    def _draft(self,predictions,multi):
        first=self.lanes[0]
        d=first.mtp
        shifted=[]
        keep=[]
        for i,(g,pair) in enumerate(zip(self.lanes,predictions.split(2))):
            forced,limit=g.control[:1],g.control[1:]
            token=torch.where(forced>=0,forced,pair[:1])
            shifted.extend((token,pair[1:]))
            keep.append(2*i+((token==g.inputs[1:]) & (limit==1)).long())
        h=d.fuse_ids(torch.cat(shifted),multi)
        residual,x,inject=first._mix(d.attn_hc,h)
        attn=self._attention('mtp',d.attention,x)
        h=d.mlp_hc.combine(residual,attn,inject)
        residual,x,inject=first._mix(d.mlp_hc,h)
        h=d.final_mixer.combine(residual,d.moe(x),inject)
        _,sampled,_=first._mix(d.final_mixer,h)
        return graph_top1(d.head(sampled.index_select(0,torch.cat(keep))))

    def _body(self):
        lanes=self.lanes
        first=lanes[0]
        engine=first.engine
        ids=torch.cat([g.inputs for g in lanes])
        h=engine.embedding.index_select(0,ids).repeat(1,4)
        branches=[{} for g in lanes]
        ple=[]
        for i,layer in enumerate(engine.layers):
            if layer.ple is not None:
                rows=[]
                for g,pair in zip(lanes,h.split(2)):
                    delta,_,prefix=layer.ple.core(pair,g.rows,g.ple_state,True)
                    ple.append(prefix)
                    rows.append(delta)
                h=h+torch.cat(rows)
            residual,x,inject=first._mix(layer.attn_hc,h)
            a=layer.attention
            if i in first.gdn:
                projected,ba=a.project(x,preserve_rows=True)
                cores=[]
                for g,pair,gate,bank in zip(lanes,projected.split(2),ba.split(2),branches):
                    y,_,bank[i]=a.run_core(pair,gate,g.gdn[i],return_prefixes=True)
                    cores.append(y)
                attn=a.out_linear(torch.cat(cores))
            else:
                attn=self._attention(i,a,x)
            h=layer.mlp_hc.combine(residual,attn,inject)
            residual,x,inject=first._mix(layer.mlp_hc,h)
            y=layer.moe(x,batch_verify=True)
            h=layer.mlp_hc.combine(residual,y,inject)
        multi,sampled,_=first._mix(engine.final_mixer,h)
        self.scores=first.head(sampled)
        selection=graph_top1(self.scores)
        predict=selection[:,0].clamp_max(self.scores.shape[1]-1)
        proposals=self._draft(predict,multi)
        self.selection=torch.cat([selection.view(len(lanes),2,2),proposals[:,None,:]],dim=1)
        self.buffers=list(zip(ple,branches))

    def replay(self):
        if any(not g.bound or g.pending is not None for g in self.lanes):
            raise RuntimeError('Unbound lane or previous batch has not committed')
        if self.graph is None:
            self._capture()
        self.graph.replay()
        self.replays+=1
        return self.selection.cpu().tolist()


class GraphBatchRunner(GraphMTPRunner):
    """Use the continuous scheduler's per-lane completion and error protocol."""
    def __init__(self,*args,max_lanes=4,batch_factory=BatchReplay,**kwargs):
        super().__init__(*args,**kwargs)
        if (self.draft_tokens not in (1,'adaptive') or not 2<=max_lanes<=4 or max_lanes*2>VERIFY_ROWS):
            raise ValueError('Graph batching needs depth one or adaptive, and two rows per lane')
        self.max_lanes=max_lanes
        self.short=[]
        self.batch_factory=batch_factory
        self.replays={}

    def _available(self,capacity,width):
        if capacity!=2048:
            return super()._available(capacity,width)
        for i,g in enumerate(self.short):
            if i==0 and self.wide is not None and self.wide.bound:
                continue
            if not g.bound:
                return g
        if len(self.short)==self.max_lanes:
            return None
        g=self.graph_factory(self.engine,2,capacity=2048,mtp=self.draft,head=self.target_head)
        if not self.short:
            self.arenas[2048]=g
        self.short.append(g)
        return g

    def _narrow(self,s,g):
        # Once another request is ready, keep this session on the two-row
        # graph. The short primary slot stays reserved during a wide replay.
        if isinstance(s.policy,GraphDepth):
            if g is self.wide:
                g.transfer_to(self.short[0])
                g=s.verify_graph=self.short[0]
                s.graph_proposals=s.graph_proposals[:1]
            s.stats['solo_policy']=s.policy.snapshot()
            s.policy=None
            s.draft_tokens=1
        return g

    def _claim(self,session):
        graph=super()._claim(session)
        if graph is not None and graph.capacity==2048 and graph not in (self.short[0],self.wide):
            return self._narrow(session,graph)
        return graph

    def snapshot(self):
        captured=tuple(self.replays.items())
        counts={n:sum(g.replays for slots,g in captured if len(slots)==n)
                for n in range(2,self.max_lanes+1)}
        return dict(enabled=True,scheduling='decode_priority_batch',mixed_prefill_decode=False,
                    target=dict(short_arenas=len(self.short),batch_graphs=len(captured),
                                replays_by_lanes=counts,max_lanes=self.max_lanes))

    @torch.no_grad()
    def warmup(self,ids,eos,chunk,expected):
        """Capture the common prefixes of the slot array and verify real IDs."""
        sessions=[]
        try:
            for _ in range(self.max_lanes):
                s=self.start(ids,64,eos,chunk,cache=False)
                sessions.append(s)
                while s.phase=='prefill':
                    self.prefill(s)
            for count in range(self.max_lanes,1,-1):
                live=[s for s in sessions[:count] if not s.done]
                if len(live)!=count:
                    break
                for error in self.decode_batch(live):
                    if error is not None:
                        raise error
                if any(s.generated!=expected[:len(s.generated)] for s in live):
                    raise RuntimeError('Graph warmup differs from single-session JSON')
        finally:
            for s in sessions:
                self.close(s)

    def _pack(self,sessions,plans):
        """Move an already committed survivor into a released slot.

        Reuse the graphs captured at startup when a peer finishes early.
        Never move a newly checked-out prefill or write an inactive owner's
        graph. Once a lane moves, no view of its old prefix is retained.
        """
        if self.wide is not None and self.wide.bound:
            return
        for slot,g in enumerate(self.short[:len(plans)]):
            if g.bound:
                continue
            for j,(old,i,src,ids) in enumerate(plans):
                if old>=len(plans) and getattr(src,'last_count',0):
                    src.transfer_to(g)
                    sessions[i].verify_graph=g
                    plans[j]=(slot,i,g,ids)
                    break

    @torch.no_grad()
    def decode(self,sessions,*,emission_limit=None):
        if len(sessions)==1:
            return super().decode(sessions,emission_limit=emission_limit)
        errors=self.decode_batch(sessions,emission_limits=[emission_limit]*len(sessions))
        for error in errors:
            if error is not None:
                raise error

    @torch.no_grad()
    def decode_batch(self,sessions,*,emission_limits=None,forced_tokens=None):
        count=len(sessions)
        limits=[None]*count if emission_limits is None else list(emission_limits)
        forced=[None]*count if forced_tokens is None else list(forced_tokens)
        if (not 1<=count<=self.max_lanes or len({id(s) for s in sessions})!=count
                or any(s.closed or s.phase!='decode' for s in sessions)
                or len(limits)!=count or len(forced)!=count
                or any(v is not None and (type(v)!=int or v<1) for v in limits)
                or any(t is not None and (type(t)!=int or t<0 or t in s.eos)
                       for s,t in zip(sessions,forced))):
            raise ValueError('Invalid graph batch or lane controls')
        errors=[None]*count
        plans=[]
        def serial(i):
            if forced[i] is not None:
                self.force_next(sessions[i],forced[i])
            else:
                self._decode_one(sessions[i],limits[i])

        for i,s in enumerate(sessions):
            try:
                self._cancel(s)
                g=self._claim(s)
                if g is not None and g.capacity==2048 and count>1:
                    g=self._narrow(s,g)
                if g is None or g.capacity!=2048 or g is self.wide:
                    serial(i)
                    continue
                remaining=s.budget-len(s.generated)
                if limits[i] is not None:
                    remaining=min(remaining,limits[i])
                if forced[i] is not None:
                    remaining=1
                proposals=draft_prefix(s.graph_proposals,min(2,remaining)-1,s.eos)
                ids=[s.generated[-1],*proposals]
                plans.append((self.short.index(g),i,g,ids))
            except Exception as error:
                if device_failure(error):
                    raise
                errors[i]=error
        if not plans:
            return errors
        self._pack(sessions,plans)
        if len(plans)>1:
            ready=[]
            for slot,i,g,ids in plans:
                try:
                    g.prepare(ids,forced=forced[i])
                    ready.append((slot,i,g,ids))
                except Exception as error:
                    if device_failure(error):
                        raise
                    errors[i]=error
            plans=ready
            if not plans:
                return errors
        if len(plans)==1:
            i=plans[0][1]
            try:
                serial(i)
            except Exception as error:
                errors[i]=error
            return errors
        # A scheduler can change fairness order every turn. Canonicalize by
        # arena index so only 11 address sets can ever be captured at B=4.
        plans.sort(key=lambda p:p[0])
        key=tuple(p[0] for p in plans)
        if key not in self.replays:
            self.replays[key]=self.batch_factory([p[2] for p in plans])
        batch=self.replays[key]
        begin=time.perf_counter()
        selections=batch.replay()
        pending=[]
        for lane,(_,i,g,ids) in enumerate(plans):
            pred=g.read_selection(ids,selections[lane])
            pending.append((i,g,ids,pred,batch.buffers[lane]))
        for i,g,ids,pred,buffers in pending:
            s=sessions[i]
            try:
                n,hit=self._complete(s,g,ids[1:],pred,forced[i],buffers=buffers)
                for field in ('batch_rounds','batch_verifications'):
                    s.stats[field]=s.stats.get(field,0)+1
                s.iterations.append(dict(mode='graph_batch',lanes=len(plans),emitted=n,
                                         verification_rows=2,first_proposal_accepted=hit,
                                         seconds=time.perf_counter()-begin))
                self._cancel(s)
            except Exception as error:
                if device_failure(error):
                    raise
                errors[i]=error
        return errors
