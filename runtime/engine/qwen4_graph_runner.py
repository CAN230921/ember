"""Continuous MTP adapter for fixed-width verification, one exclusive arena per bucket."""
from collections import deque
import time

from .continuous_mtp import ContinuousMTPRunner
from .qwen4_graph import VerifyGraph, draft_prefix, select_prefix


class GraphDepth:
    """Use a second draft only after sustained first-position acceptance."""
    def __init__(self):
        self.streak=0
        self.deep=deque(maxlen=4)
        self.counts={1:0,2:0}
        self.switches=0
        self.current=1

    def depth(self):
        return self.current

    def snapshot(self):
        return dict(strategy='graph_acceptance',depth=self.current,
                    rounds=dict(self.counts),switches=self.switches)

    def update(self,depth,proposed,hits,remaining):
        self.counts[depth]+=1
        if depth==1:
            self.streak=self.streak+1 if proposed==hits==1 else 0
            if self.streak>=12 and remaining>=24:
                self.current=2
                self.streak=0
                self.deep.clear()
                self.switches+=1
        elif proposed:
            # The first wider replay can have just the incumbent proposal.
            if proposed==2:
                self.deep.append(hits==2)
            if hits==0 or self.deep.count(False)>=2:
                self.current=1
                self.switches+=1
        return self.current


class GraphMTPRunner(ContinuousMTPRunner):
    """Retain the shared prefill/checkout path, then claim a private graph.

    At most one short session and one long session use graphs. Contenders
    remain on the regular MTP runner for their whole lifetime. A suspended
    graph request owns its banks until close, including on disconnect.
    """
    def __init__(self, engine, draft, cache=None, *, draft_tokens=1, policy_factory=None,
                 limit=32768, graph_factory=VerifyGraph, target_head=None):
        if draft_tokens not in (1,2,3,'adaptive') or policy_factory is not None:
            raise ValueError('Expected MTP depth 1 to 3 or adaptive graph verification')
        if type(limit)!=int or not 2048<=limit<=262144:
            raise ValueError('Expected a graph limit between 2048 and 262144')
        super().__init__(engine,draft,cache,draft_tokens=draft_tokens)
        self.graph_factory=graph_factory
        self.target_head=target_head
        self.limit=limit
        self.arenas={}
        self.wide=None

    def _available(self,capacity,width):
        if capacity not in self.arenas:
            self.arenas[capacity]=self.graph_factory(self.engine,width,capacity=capacity,
                                                      mtp=self.draft,head=self.target_head)
        graph=self.arenas[capacity]
        if graph.bound or (capacity==2048 and self.wide is not None and self.wide.bound):
            return None
        return graph

    def _claim(self, session):
        if hasattr(session,'verify_graph'):
            return session.verify_graph
        session.verify_graph=None
        total=len(session.ids)+session.budget
        # An omitted max_tokens reserves the whole remaining context. The
        # long arena can export its committed prefix if generation reaches
        # the boundary. A dense-only arena lacks sparse keys for checkout.
        if (session.draft_state is None or len(session.ids)>=self.limit
                or (total>self.limit and self.limit==2048)):
            return None
        capacity=2048 if total<=2048 else self.limit
        adaptive=self.draft_tokens=='adaptive'
        width=2 if adaptive else self.draft_tokens+1
        graph=self._available(capacity,width)
        if graph is None:
            return None
        if adaptive and capacity==2048:
            session.policy=GraphDepth()
            if self.wide is None:
                # Capture during the initial warmup using an isolated copy of
                # the immutable prefill. No speculative row is published.
                wide=self.graph_factory(self.engine,3,capacity=capacity,
                                        mtp=self.draft,head=self.target_head)
                wide.bind(session.state,session.budget,draft_state=session.draft_state)
                try:
                    wide.verify([session.generated[-1],session.proposal])
                finally:
                    wide.release()
                self.wide=wide
        elif adaptive:
            # Sparse attention makes recursion more expensive. Retain the
            # standard session policy only for possible post-checkout decode.
            session.stats['graph_fixed_depth']=1
        graph.bind(session.state,min(total,capacity)-len(session.ids),draft_state=session.draft_state)
        session.verify_graph=graph
        session.graph_proposals=[session.proposal]
        # The prefill states remain immutable in the prefix cache. Only the
        # graph owns subsequent decode state. No uncommitted views escape.
        session.state=session.draft_state=session.draft_multi=None
        session.stats['graph_capacity']=capacity
        session.stats['graph_rounds']=0
        return graph

    def _step(self, session, graph, *, remaining=1, forced=None):
        remaining=min(remaining,graph.capacity-len(graph.tokens))
        proposals=draft_prefix(session.graph_proposals,min(graph.width,remaining)-1,session.eos)
        ids=[session.generated[-1],*proposals]
        predictions=graph.verify(ids,forced=forced)
        return self._complete(session,graph,proposals,predictions,forced)

    def _complete(self,session,graph,proposals,predictions,forced,*,buffers=None):
        if not proposals:
            emitted=[predictions[0] if forced is None else forced]
            session.stats['single_steps' if forced is None else 'forced_control_tokens']+=1
            hit=False
            hits=0
        else:
            emitted,hits=select_prefix(proposals,predictions,session.eos)
            hit=bool(hits)
            session.stats['proposed']+=len(proposals)
            session.stats['accepted']+=hits
            session.stats['bonus_tokens']+=int(len(emitted)>len(proposals))
            session.stats['corrections']+=int(hits<len(proposals))
            session.stats['discarded']+=max(0,len(proposals)-len(emitted))
            session.stats['recursive_drafts']+=len(proposals)-1
        if buffers is None:
            graph.commit(len(emitted))
        else:
            graph.commit(len(emitted),buffers=buffers)
        session.accept(emitted,None)
        session.graph_proposals=graph.next_proposals
        session.proposal=session.graph_proposals[0]
        session.stats['graph_rounds']+=1
        if isinstance(session.policy,GraphDepth):
            new_depth=session.policy.update(graph.width-1,len(proposals),hits,
                                            session.budget-len(session.generated))
            if not session.done and new_depth!=graph.width-1:
                dest=self.wide if new_depth==2 else self.arenas[2048]
                graph.transfer_to(dest)
                session.verify_graph=dest
                graph=dest
        if not session.done and len(graph.tokens)==graph.capacity:
            session.state,session.draft_state,session.draft_multi=graph.checkout()
            session.stats['graph_checkout']=len(graph.tokens)
            session.graph_proposals=None
            session.verify_graph=None
            graph.release()
        return len(emitted),hit

    def _one_token(self,session,forced=None):
        graph=self._claim(session)
        if graph is None:
            return super()._one_token(session,forced)
        self._step(session,graph,forced=forced)

    def _decode_one(self,session,emission_limit=None):
        self._cancel(session)
        graph=self._claim(session)
        if graph is None:
            return super()._decode_one(session,emission_limit)
        remaining=session.budget-len(session.generated)
        if emission_limit is not None:
            remaining=min(remaining,emission_limit)
        begin=time.perf_counter()
        before=session.stats['corrections']
        count,hit=self._step(session,graph,remaining=remaining)
        mode='reject' if session.stats['corrections']>before else 'accept'
        session.iterations.append(dict(mode='single' if remaining==1 else mode,
                                       emitted=count,verification_rows=graph.width,first_proposal_accepted=hit,
                                       seconds=time.perf_counter()-begin))
        self._cancel(session)

    def close(self,session):
        try:
            super().close(session)
        finally:
            graph=getattr(session,'verify_graph',None)
            if graph is not None:
                graph.release()
                session.verify_graph=None
                session.graph_proposals=None
