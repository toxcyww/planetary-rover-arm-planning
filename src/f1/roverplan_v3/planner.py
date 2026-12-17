from __future__ import annotations
import heapq,time,hashlib
import numpy as np
from scipy.spatial.distance import cdist
from .model import PI,wrap
from .motion import connector,base_cost,lower_bound,validate_motion,concatenate,check_deadline,Deadline

class Roadmap:
    def __init__(self,world,entries,goals,prefixes,prefix_costs,seed,selector='alternate',max_samples=256,first_side='target',static=False):
        if selector not in ('forward','reverse','alternate','bridge_alternate'):raise ValueError(selector)
        self.world=world;self.q=[];self.edges={};self.adj={};self.node_sources={}
        self.start_costs={};self.prefixes={};self.goal_candidate_ids={};self.goal_nodes=set()
        for i,q in enumerate(entries):
            n=self.add(q,'initial_entry');self.start_costs[n]=float(prefix_costs[i]);self.prefixes[n]=np.asarray(prefixes[i])
        for i,q in enumerate(goals):
            n=self.add(q,'goal');self.goal_nodes.add(n);self.goal_candidate_ids[n]=i
        self.initial_node_count=len(self.q);self.initial_entry_ids=list(self.start_costs)
        self.entry_states=list(entries[:12]);self.goal_states=list(goals)
        self.rng=np.random.default_rng(seed);self.max_samples=max_samples;self.sample_count=0;self.sample_attempts=0
        self.selector=selector;self.next_side=first_side;self.static=static
        self.evaluations=0;self.failed_final=0;self.reuse=0;self.used_edges=set();self.next_growth=32
        self.use_motion_bounds = False
        self.bounded_pairs = 0
        self.bound_researches = 0
        self.bound_seconds = 0.
        self.initialized=False;self.init_cursor=0;self.neighbors_initialized=False
        self.events=[];self.connectivity_seconds=0.;self.graph_update_seconds=0.;self.search_seconds=0.;self.final_seconds=0.
        self.revision=0;self._connectivity_cache=None;self.last_event='created';self.t0=time.monotonic()
    @property
    def starts(self):return self.start_costs
    @property
    def targets(self):return self.goal_nodes
    def touch(self):self.revision+=1;self._connectivity_cache=None
    def add(self,q,source='random'):
        idx=len(self.q);self.q.append(np.array(q,float));self.adj[idx]=[];self.node_sources[idx]=source;return idx
    def add_pair(self,u,v):
        if u==v or (u,v) in self.edges:return
        lb=lower_bound(self.q[u],self.q[v],self.world.robot.ranges)
        self.edges[u,v]=[{'status':0,'cost':lb,'motion':None} for _ in range(4)]
        self.adj[u].append(v)
    def nearest_connections(self,new_start=0,k=12):
        t=time.monotonic()
        if len(self.q)>1:
            q=np.array(self.q);f=np.column_stack([q[:,:2],.5*np.cos(q[:,2]),.5*np.sin(q[:,2]),q[:,3:]/PI]);D=cdist(f[new_start:],f)
            for row,u in enumerate(range(new_start,len(q))):
                for v in [int(i) for i in np.argsort(D[row]) if i!=u][:k]:self.add_pair(u,v);self.add_pair(v,u)
        self.graph_update_seconds+=time.monotonic()-t
    def initialize(self,deadline):
        if not self.neighbors_initialized:self.nearest_connections();self.neighbors_initialized=True
        while self.init_cursor<self.initial_node_count:
            u=self.init_cursor;check_deadline(deadline);q=self.q[u];previous=u
            for a1 in [q[3],0.]:
                raised=np.r_[q[:3],a1,-PI/2,0.,0.,0.,0.]
                if self.world.valid(raised):
                    v=self.add(raised,'raised');self.add_pair(previous,v);self.add_pair(v,previous);previous=v
            self.init_cursor+=1
        self.nearest_connections(self.initial_node_count);self.initialized=True
    def sample(self,deadline,batch=32):
        if self.static:return 0
        first=len(self.q);accepted=0
        while accepted<batch and self.sample_count<self.max_samples:
            check_deadline(deadline);self.sample_attempts+=1
            if self.sample_attempts%2:
                b=np.r_[self.world.target[:2]+self.rng.uniform(-6,6,2),self.rng.uniform(-PI,PI)]
                if np.linalg.norm(b[:2]-self.world.target[:2])>6:continue
                q=np.r_[b,self.rng.uniform(self.world.robot.limits[:,0],self.world.robot.limits[:,1])]
            else:
                e=self.entry_states[self.rng.integers(len(self.entry_states))];g=self.goal_states[self.rng.integers(len(self.goal_states))]
                u=self.rng.random();q=e+u*(g-e);q[2]=e[2]+u*wrap(g[2]-e[2]);q+=self.rng.normal(0,np.r_[.25,.25,np.deg2rad(15),np.full(6,np.deg2rad(15))]);q[2]=wrap(q[2])
            if np.linalg.norm(q[:2]-self.world.target[:2])>6:continue
            if self.world.valid(q):self.add(q,'random');accepted+=1;self.sample_count+=1
        self.nearest_connections(first);return accepted
    def choice(self,u,v):
        a=[(e['cost'],i) for i,e in enumerate(self.edges[u,v]) if e['status']!=-1]
        return min(a) if a else (float('inf'),None)
    def optimistic(self):
        t=time.monotonic()
        try:
            heap=[(c,i) for i,c in self.start_costs.items()];heapq.heapify(heap);dist=dict(self.start_costs);parent={}
            while heap:
                d,u=heapq.heappop(heap)
                if d>dist[u]:continue
                if u in self.goal_nodes:
                    path=[];node=u
                    while node in parent:
                        v,k=parent[node];path.append((v,node,k));node=v
                    return list(reversed(path)),node,u,d
                for v in self.adj[u]:
                    w,k=self.choice(u,v);nd=d+w
                    if nd<dist.get(v,float('inf')):dist[v]=nd;parent[v]=(u,k);heapq.heappush(heap,(nd,v))
            return None
        finally:self.search_seconds+=time.monotonic()-t
    def connectivity(self):
        t=time.monotonic()
        try:
            if self._connectivity_cache is not None:return self._connectivity_cache
            forward={v:[] for v in self.adj};reverse={v:[] for v in self.adj}
            for (u,v),es in self.edges.items():
                valid=[(e['cost'],k) for k,e in enumerate(es) if e['status']==1]
                if valid:
                    cost,k=min(valid);forward[u].append(v);reverse[v].append((u,cost,k))
            plus=set(self.start_costs);todo=sorted(plus)
            for u in todo:
                for v in forward[u]:
                    if v not in plus:plus.add(v);todo.append(v)
            dist={i:0. for i in self.goal_nodes};heap=[(0.,i) for i in sorted(self.goal_nodes)];heapq.heapify(heap);suffix={}
            while heap:
                d,v=heapq.heappop(heap)
                if d>dist[v]:continue
                for u,c,k in reverse[v]:
                    nd=d+c
                    if nd<dist.get(u,float('inf')):dist[u]=nd;suffix[u]=(u,v,k);heapq.heappush(heap,(nd,u))
            self._connectivity_cache=(plus,set(dist),dist,suffix);return self._connectivity_cache
        finally:self.connectivity_seconds+=time.monotonic()-t
    def frontiers(self):return self.connectivity()[:2]
    def suffix(self,node):
        _,minus,_,parents=self.connectivity()
        if node not in minus:return None
        out=[]
        while node not in self.goal_nodes:
            edge=parents[node];out.append(edge);node=edge[1]
        return out
    def select(self,path):
        unknown=[e for e in path if self.edges[e[:2]][e[2]]['status']==0]
        if not unknown:return None
        reason=self.selector
        alternate_choice=unknown[0] if self.next_side=='source' else unknown[-1]
        if self.selector=='forward':selected=unknown[0]
        elif self.selector=='reverse':selected=unknown[-1]
        else:
            bridges=[]
            if self.selector=='bridge_alternate':
                plus,minus=self.frontiers();bridges=[e for e in unknown if e[0] in plus and e[1] in minus]
            if bridges:selected=bridges[0];reason='bridge'
            else:
                reason='alternate_'+self.next_side;selected=unknown[0] if self.next_side=='source' else unknown[-1];self.next_side='target' if self.next_side=='source' else 'source'
        self.events.append({'event_id':len(self.events),'edge':list(selected),'reason':reason,'unknown_count':len(unknown),'would_alternate':list(alternate_choice),'bridge_changes_choice':reason=='bridge' and selected!=alternate_choice,'next_side':self.next_side,'time':time.monotonic()-self.t0,'status':'selected'})
        return selected
    def evaluate(self,selected,deadline):
        u,v,k=selected;edge=self.edges[u,v][k];event=self.events[-1];before=dict(self.world.counts);t=time.monotonic()
        if edge['motion'] is None:edge['motion']=connector(self.q[u],self.q[v],reverse=bool(k//2),arm_first=bool(k%2))
        try:
            ok,cost=validate_motion(self.world,edge['motion'],deadline);check_deadline(deadline)
        except Deadline:event['status']='unknown_timeout';raise
        else:
            edge.update(status=1 if ok else -1,cost=cost);self.evaluations+=1;self.touch();event['status']='valid' if ok else 'invalid'
        finally:
            event['seconds']=time.monotonic()-t;event['counts_delta']={k:self.world.counts[k]-v for k,v in before.items()}
    def add_start(self,q,prefix,cost,anchor,k,motion,edge_cost,source,deadline):
        check_deadline(deadline);t=time.monotonic();previous_update=self.graph_update_seconds;node=None
        for i,p in enumerate(self.q):
            if np.linalg.norm(p[:2]-q[:2])<1e-8 and abs(wrap(p[2]-q[2]))<1e-8 and np.max(np.abs(p[3:]-q[3:]))<1e-8:node=i;break
        new=node is None
        if new:node=self.add(q,source);self.nearest_connections(node)
        check_deadline(deadline)
        if node!=anchor:self.add_pair(node,anchor);self.edges[node,anchor][k].update(status=1,cost=edge_cost,motion=motion)
        self.prefixes[node]=prefix;self.start_costs[node]=float(cost);self.touch();self.graph_update_seconds=previous_update+time.monotonic()-t
        return node,new
    def final_solution(self,result,deadline):
        t=time.monotonic()
        try:
            path,start,goal,_=result;parts=[];total=0.
            ok,cost=validate_motion(self.world,self.prefixes[start],deadline,final=True);check_deadline(deadline)
            if not ok:self.start_costs.pop(start,None);self.failed_final+=1;self.touch();return None
            parts.append(self.prefixes[start]);total+=cost
            for u,v,k in path:
                edge=self.edges[u,v][k];ok,cost=validate_motion(self.world,edge['motion'],deadline,final=True);check_deadline(deadline)
                if not ok:edge.update(status=-1,cost=float('inf'));self.failed_final+=1;self.touch();return None
                if edge['cost']!=cost:edge['cost']=cost;self.touch()
                total+=cost;parts.append(edge['motion'])
                if (u,v,k) in self.used_edges:self.reuse+=1
                self.used_edges.add((u,v,k))
            full=concatenate(parts);pos,ang=self.world.goal_error(full[-1]);check_deadline(deadline)
            if pos>.02 or ang>5:raise RuntimeError('Invalid terminal reached')
            return {'path':full,'cost':total,'entry':start,'entry_source':self.node_sources[start],'goal_node':goal,'goal':self.goal_candidate_ids[goal],'position_error':pos,'axis_error_deg':ang,'local_edges':[list(e) for e in path],'entry_state':self.q[start].tolist()}
        finally:self.final_seconds+=time.monotonic()-t
    def tighten_path(self, path, deadline):
        started = time.monotonic()
        reconsider = False
        try:
            for u, v, chosen in path:
                check_deadline(deadline)
                variants = self.edges[u, v]
                edge = variants[chosen]
                if edge['status'] != 0 or edge['motion'] is not None:
                    continue
                previous = edge['cost']
                for k, variant in enumerate(variants):
                    if variant['status'] != 0 or variant['motion'] is not None:
                        continue
                    motion = connector(self.q[u], self.q[v], reverse=bool(k//2), arm_first=bool(k%2))
                    bound = base_cost(motion, self.world.robot.ranges)
                    variant['motion'] = motion
                    # Round down to break numerical ties consistently.
                    if bound > variant['cost'] + 1e-9:
                        variant['cost'] = np.floor(bound * 1e9) / 1e9
                self.bounded_pairs += 1
                reconsider |= edge['cost'] > previous
            return reconsider
        finally:
            self.bound_seconds += time.monotonic() - started

    def step(self,deadline):
        check_deadline(deadline)
        if not self.initialized:self.initialize(deadline)
        if self.evaluations>=self.next_growth and self.sample_count<self.max_samples and not self.static:
            self.sample(deadline);self.next_growth+=32
        result=self.optimistic()
        if self.use_motion_bounds:
            while result is not None and self.tighten_path(result[0], deadline):
                self.bound_researches += 1
                result = self.optimistic()
        if result is None:self.last_event='no_optimistic_path';return None
        selected=self.select(result[0])
        if selected is not None:self.last_event='edge';self.evaluate(selected,deadline);return None
        self.last_event='final';return self.final_solution(result,deadline)
    def snapshot(self):
        return {'bounded_pairs':self.bounded_pairs,'bound_researches':self.bound_researches,'bound_seconds':self.bound_seconds,'nodes':len(self.q),'pairs':len(self.edges),'edge_evaluations':self.evaluations,'final_rejections':self.failed_final,'reuse_on_solutions':self.reuse,'intermediate_samples':self.sample_count,'sample_attempts':self.sample_attempts,'random_stream_hash':hashlib.sha256(np.asarray([self.q[i] for i in range(len(self.q)) if self.node_sources[i]=='random'],dtype=float).tobytes()).hexdigest(),'start_count':len(self.start_costs),'goal_candidate_ids':self.goal_candidate_ids,'connectivity_seconds':self.connectivity_seconds,'graph_update_seconds':self.graph_update_seconds,'search_seconds':self.search_seconds,'final_seconds':self.final_seconds,'bridge_hits':sum(e['reason']=='bridge' for e in self.events),'bridge_changes_choice':sum(e['bridge_changes_choice'] for e in self.events),'selector_counts':{r:sum(e['reason']==r for e in self.events) for r in ['forward','reverse','alternate_source','alternate_target','bridge']}}
