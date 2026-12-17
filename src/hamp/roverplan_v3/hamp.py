import time,heapq
import numpy as np
from .model import World,STOW,wrap
from .motion import connector,base_cost,validate_motion,concatenate,Deadline,check_deadline
from .navigation import Navigation
from .candidates import goal_candidates
from .entry_stream import entry_stream
from .motion import interpolate
from .run import array_hash
from .arm_native import solve as solve_arm

DEFAULTS={'entry_max':24,'goal_max':12,'neighbors':5,'arm_goal_seconds':2.,'arm_seconds':6.,'arm_goals':3}

def feasible_motion(world,knots,deadline):
 world.counts['motion_checks']+=1
 samples=interpolate(knots)
 for i in [0,len(samples)-1,*range(1,len(samples)-1)]:
  if i%8==0:check_deadline(deadline)
  if not world.valid(samples[i]):return False
 check_deadline(deadline)
 return True

def canonical(q):
 q=np.asarray(q,float).copy();q[2]=wrap(q[2]);return q

def base_distance(a,b):
 return float(np.linalg.norm([a[0]-b[0],a[1]-b[1],wrap(a[2]-b[2])]))

class MotionCache:
 def __init__(self,world):self.world=world;self.records={};self.fine_invalid=0;self.hits=0
 def get(self,a,b,kind,deadline,reverse=False):
  check_deadline(deadline);a,b=canonical(a),canonical(b);key=(kind,tuple(a),tuple(b),bool(reverse))
  if key in self.records:self.hits+=1;return self.records[key]
  motion=np.array([a,b]) if kind=='arm' else connector(a,b,reverse=reverse)
  ok=feasible_motion(self.world,motion,deadline)
  rec={'motion':motion,'key':key} if ok else None
  self.records[key]=rec;return rec
 def arm(self,base,a,b,deadline):return self.get(np.r_[base,a],np.r_[base,b],'arm',deadline)
 def base(self,a,b,arm,deadline):
  aa,bb=np.r_[a,arm],np.r_[b,arm]
  order=sorted((base_cost(connector(aa,bb,reverse=k),self.world.robot.ranges),k) for k in [False,True])
  for _,reverse in order:
   rec=self.get(aa,bb,'base',deadline,reverse)
   if rec is not None:return rec
  return None
class Hierarchy:
 def __init__(self,world,roots,prefixes,goals,seed,config):
  self.w=world;self.roots=roots;self.prefixes=prefixes;self.goals=goals;self.cfg=config;self.seed=seed
  self.rng=np.random.default_rng(seed+3000000);self.view=world;self.cache=MotionCache(world)
  self.b=[];self.adj=[];self.root_nodes={};self.goal_nodes={};self.base_pairs={};self.events=[];self.rounds=0;self.prefix_fine={}
 def add(self,b,deadline):
  check_deadline(deadline);b=canonical(np.r_[b,STOW])[:3]
  if not self.view.valid(np.r_[b,STOW]):return None
  for i,a in enumerate(self.b):
   if base_distance(a,b)<1e-9:return i
  near=sorted(range(len(self.b)),key=lambda i:base_distance(self.b[i],b))[:self.cfg['neighbors']]
  v=len(self.b);self.b.append(b);self.adj.append(set())
  for u in near:
   self.connect(u,v,deadline);self.connect(v,u,deadline)
  return v
 def connect(self,x,y,deadline):
  if x==y:return True
  if (x,y) in self.base_pairs:return self.base_pairs[x,y]
  valid=False
  for rev in [False,True]:
   m=connector(np.r_[self.b[x],STOW],np.r_[self.b[y],STOW],reverse=rev)
   if feasible_motion(self.view,m,deadline):valid=True;break
  check_deadline(deadline);self.base_pairs[x,y]=valid
  if valid:self.adj[x].add(y)
  return valid
 def initialize(self,deadline):
  if not self.roots or not self.goals:return
  u=self.add(self.roots[0][:3],deadline);v=self.add(self.goals[0][:3],deadline)
  if u is not None:self.root_nodes.setdefault(u,[]).append(0)
  if v is not None:self.goal_nodes.setdefault(v,[]).append(0)
  if u is not None and v is not None:self.connect(u,v,deadline)
 def connected(self):
  reached=set(self.root_nodes);todo=list(reached)
  for u in todo:
   if u in self.goal_nodes:return True
   for v in self.adj[u]:
    if v not in reached:reached.add(v);todo.append(v)
  return False
 def sample_base(self):
  while True:
   delta=self.rng.uniform(-6,6,2)
   if np.linalg.norm(delta)<=6:return np.r_[self.w.target[:2]+delta,self.rng.uniform(-np.pi,np.pi)]
 def bounce(self,deadline):
  weights=np.array([1/(1+len(adj)) for adj in self.adj]);u=self.rng.choice(len(self.b),p=weights/weights.sum())
  for _ in range(3):
   target=self.sample_base()
   motion=connector(np.r_[self.b[u],STOW],np.r_[target,STOW])
   last=None
   for state in interpolate(motion)[1:]:
    check_deadline(deadline)
    if not self.w.valid(state):break
    last=state
   if last is None:continue
   v=self.add(last[:3],deadline)
   if v is not None and self.connect(u,v,deadline):u=v
 def solve_pair(self,deadline):
  self.initialize(deadline)
  if not self.root_nodes or not self.goal_nodes:return
  while True:
   check_deadline(deadline)
   if self.connected():
    solution=self.search_once(deadline)
    if solution is not None:
     yield solution
     return
    self.bounce(deadline)
   self.add(self.sample_base(),deadline)
   yield None
 def arm_plan(self,base,start,goals,deadline,reason):
  check_deadline(deadline);t=time.monotonic();local=min(deadline,t+self.cfg['arm_seconds'])
  path,stats=solve_arm(self.w,self.cache,base,start,goals,local,self.seed+2000000)
  self.events.append({'kind':'arm','reason':reason,'seconds':time.monotonic()-t,'success':path is not None,'direct':False,**stats})
  if path is None:return None
  parts=[]
  for a,b in zip(path[:-1],path[1:]):
   rec=self.cache.arm(base,a,b,deadline)
   if rec is None:raise RuntimeError('Native arm path uses invalid segment')
   parts.append(rec)
  return parts
 def traverse(self,u,v,arm,deadline):
  rec=self.cache.base(self.b[u],self.b[v],arm,deadline)
  if rec is not None:return arm,[rec]
  t=time.monotonic();local=min(deadline,t+self.cfg['arm_goal_seconds']);goals=[];edge_records=[]
  try:
   while len(goals)<self.cfg['arm_goals']:
    check_deadline(local);a=self.rng.uniform(self.w.robot.limits[:,0],self.w.robot.limits[:,1])
    if not self.w.valid(np.r_[self.b[u],a]):continue
    edge=self.cache.base(self.b[u],self.b[v],a,local)
    if edge is not None:goals.append(a);edge_records.append(edge)
  except Deadline:pass
  self.events.append({'kind':'arm_goal_sampling','seconds':time.monotonic()-t,'found':len(goals)})
  check_deadline(deadline)
  if not goals:return None
  parts=self.arm_plan(self.b[u],arm,goals,deadline,'blocked_base_edge')
  if parts is None:return None
  final=parts[-1]['motion'][-1,3:] if parts else arm
  ix=int(np.argmin([np.linalg.norm(final-g) for g in goals]))
  if np.linalg.norm(final-goals[ix])>1e-7:raise RuntimeError('Wrong arm target')
  return final,parts+[edge_records[ix]]
 def assemble(self,root,parts,goal):
  path=concatenate([self.prefixes[root]]+[r['motion'] for r in parts])
  return {'path':path,'entry_state':self.roots[root].tolist(),'goal':goal,'segments':len(parts)}
 def search_once(self,deadline):
  while True:
   check_deadline(deadline);self.rounds+=1;heap=[];labels={};counter=0
   for node,indices in self.root_nodes.items():
    for i in indices:
     if i in self.prefix_fine and self.prefix_fine[i] is None:continue
     c=base_cost(self.prefixes[i],self.w.robot.ranges)
     if node not in labels or c<labels[node][0]:
      labels[node]=(c,i,STOW.copy(),(),(node,));heapq.heappush(heap,(c,counter,node));counter+=1
   while heap:
    check_deadline(deadline);c,_,u=heapq.heappop(heap)
    if c>labels[u][0]+1e-12:continue
    _,root,arm,parts,visited=labels[u]
    if u in self.goal_nodes:
     targets=self.goal_nodes[u]
     try:tail=self.arm_plan(self.b[u],arm,[self.goals[i][3:] for i in targets],deadline,'terminal')
     except Deadline:
      check_deadline(deadline);tail=None
     if tail is not None:
      final=tail[-1]['motion'][-1,3:] if tail else arm
      ix=min(targets,key=lambda i:np.linalg.norm(final-self.goals[i][3:]))
      result=self.assemble(root,parts+tuple(tail),ix)
      if result is not None:return result
     continue
    for v in sorted(self.adj[u]):
     if v in visited:continue
     nc=c+base_distance(self.b[u],self.b[v])
     if v in labels and nc>=labels[v][0]-1e-12:continue
     try:transition=self.traverse(u,v,arm,deadline)
     except Deadline:
      check_deadline(deadline);transition=None
     if transition is None:continue
     newarm,newparts=transition;labels[v]=(nc,root,newarm,parts+tuple(newparts),visited+(v,))
     heapq.heappush(heap,(nc,counter,v));counter+=1
   return None

def run(spec,seed,budget=300.,config=None):
 cfg=DEFAULTS|(config or {});start=time.monotonic();deadline=start+budget;phase='world';pt=start;phases={};world=None;planner=None;best=None;status='budget_exhausted'
 r={'scene':spec['id'],'family':spec['family'],'split':spec.get('split'),'method':'HAMP_PRM','seed':seed,'budget':budget,'config':cfg,'success':False,'first_time':None,'best_cost':None,'solutions':[],'planner_seed':seed+2000000,'base_seed':seed+3000000}
 try:
  world=World(spec)
  if not world.valid(world.q0):status='invalid_initial';raise StopIteration
  check_deadline(deadline);phases[phase]=time.monotonic()-pt;phase='goals';pt=time.monotonic()
  goals,attempts=goal_candidates(world,deadline,cfg['goal_max'],seed);r.update(goal_count=len(goals),ik_attempts=attempts,goal_hash=array_hash(goals));check_deadline(deadline)
  if not goals:status='no_sampled_goal';raise StopIteration
  phases[phase]=time.monotonic()-pt;phase='navigation';pt=time.monotonic();nav=Navigation(world);nav.build(deadline)
  stream=entry_stream(world,nav,goals,deadline,cfg['entry_max']);roots=[];prefixes=[];costs=[]
  phases[phase]=time.monotonic()-pt;phase='local_and_entry_stream';pt=time.monotonic()
  def pairs():
   for entry,prefix,cost in stream:
    roots.append(entry)
    for goal in goals:
     if world.valid(np.r_[goal[:3],STOW]):yield entry,prefix,goal
  candidates=pairs();active=[];instances=[];exhausted=False
  while best is None:
   check_deadline(deadline)
   if not exhausted:
    try:entry,prefix,goal=next(candidates)
    except StopIteration:exhausted=True
    else:
     planner=Hierarchy(world,[entry],[prefix],[goal],seed+len(instances),cfg)
     instances.append(planner);active.append(planner.solve_pair(deadline))
   if exhausted and not active:
    status='no_home_valid_pair' if roots else 'no_validated_navigation_entry';raise StopIteration
   pending=[]
   for query in active:
    try:best=next(query)
    except StopIteration:continue
    if best is not None:break
    pending.append(query)
   active=pending
  check_deadline(deadline);t=time.monotonic()-start
  r.update(success=True,first_time=t,best_entry_state=best['entry_state'],status='success',
           solutions=[{'time':t,'entry_state':best['entry_state'],'path':best['path'].tolist()}]);status='returned'
 except Deadline:status='preparation_timeout' if phase!='local_and_entry_stream' else 'budget_exhausted';best=None
 except StopIteration:pass
 phases[phase]=time.monotonic()-pt;elapsed=time.monotonic()-start
 r.update(phases=phases,elapsed=elapsed,overshoot=max(0,elapsed-budget),status='success' if r['success'] else status,search_stop_reason=status)
 if world:r.update(counts=world.counts,invalid_reasons=world.reason_counts)
 if 'instances' in locals():
  r.update(pair_count=len(instances),prepared_entries=[q.tolist() for q in roots],search_rounds=sum(x.rounds for x in instances),arm_events=[e for x in instances for e in x.events])
 return r,best['path'] if best is not None else None
