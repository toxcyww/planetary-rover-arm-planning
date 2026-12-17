import time
import numpy as np
from .model import STOW,PI,wrap
from .motion import connector,validate_motion,Deadline,check_deadline

DEFAULT={'entry_cap':24,'proposal_cap':48,'round_cap':4,'online_seconds':3.,'interval':32,'position_dedup':.10,'yaw_dedup_deg':5.,'radius':6.,'proposal_seconds':.75}

def same_pose(a,b,position=.10,yaw=np.deg2rad(5)):
    return np.linalg.norm(np.asarray(a)[:2]-np.asarray(b)[:2])<=position and abs(wrap(a[2]-b[2]))<=yaw

class EntryAppender:
    def __init__(self,graph,nav,mode,seed,config=None):
        if mode not in ('feedback','no_connectivity'):raise ValueError(mode)
        self.graph=graph;self.nav=nav;self.mode=mode;self.config={**DEFAULT,**(config or {})}
        self.seed=seed;self.elapsed=0.;self.events=[];self.rounds=[];self.accepted=[];self.anchor_cursors={};self.next_trigger=self.config['interval'];self.sector_cursor=seed%8
        self.seen=[q[:3].copy() for q in (graph.q[i] for i in graph.starts)];self.wide_cursor=0
        self.wide=[]
        phase=(seed%16)*2*PI/16
        for radius in [2.5,3.5,1.5,4.5,5.5]:
            for sector in range(16):
                ang=wrap(phase+sector*2*PI/16);self.wide.append(np.r_[graph.world.target[:2]+radius*np.array([np.cos(ang),np.sin(ang)]),wrap(ang+PI)])
    def available(self):
        return len(self.events)<self.config['proposal_cap'] and self.elapsed<self.config['online_seconds'] and len(self.graph.initial_entry_ids)+len(self.accepted)<self.config['entry_cap']
    def sector(self,node):
        p=self.graph.q[node][:2]-self.graph.world.target[:2];return int((np.arctan2(p[1],p[0])+PI)/(PI/4))%8
    def anchor_order(self):
        g=self.graph
        if self.mode=='feedback':
            plus,minus,cost,_=g.connectivity();nonroots=minus-g.targets
            choices=(nonroots-plus) or nonroots or set(g.targets)
            def score(i):
                p=g.q[i][:2];lower=np.linalg.norm(p-g.world.q0[:2]);return lower+cost[i],i
            ranked=sorted(choices,key=score)
        else:
            ranked=sorted(range(len(g.q)),key=lambda i:(((i+1)*2654435761+self.seed*2246822519)&0xffffffff,i))
        groups={s:[i for i in ranked if self.sector(i)==s] for s in range(8)};order=[]
        for j in range(max((len(x) for x in groups.values()),default=0)):
            for k in range(8):
                bucket=groups[(self.sector_cursor+k)%8]
                if j<len(bucket):order.append(bucket[j])
        self.sector_cursor=(self.sector_cursor+1)%8;return order
    def local_pose(self,anchor):
        q=self.graph.q[anchor];yaw=q[2];c,s=np.cos(yaw),np.sin(yaw);R=np.array([[c,-s],[s,c]])
        poses=[q[:3].copy()]
        for offset in [( .5,0),(-.5,0),(0,.5),(0,-.5),(1.,0),(-1.,0)]:
            p=q[:2]+R@offset;facing=np.arctan2(q[1]-p[1],q[0]-p[0])
            for a in [facing,yaw,yaw+PI]:poses.append(np.r_[p,wrap(a)])
        cursor=self.anchor_cursors.get(anchor,0);self.anchor_cursors[anchor]=cursor+1
        return poses[cursor%len(poses)]
    def propose_round(self,deadline,reason):
        if not self.available():return 0
        begin=time.monotonic();stop=min(deadline,begin+self.config['online_seconds']-self.elapsed);g=self.graph;accepted=0
        event={'round_id':len(self.rounds),'reason':reason,'edge_evaluations':g.evaluations,'time':begin-g.t0,'proposal_start':len(self.events)};self.rounds.append(event)
        try:
            order=self.anchor_order();check_deadline(stop)
            if not order:event['status']='no_anchor';return 0
            for local in range(self.config['round_cap']):
                if len(self.events)>=self.config['proposal_cap'] or len(g.initial_entry_ids)+len(self.accepted)>=self.config['entry_cap']:break
                check_deadline(stop);proposal_id=len(self.events);anchor=order[local%len(order)]
                exploration=(proposal_id+1)%4==0
                if exploration:b=self.wide[self.wide_cursor%len(self.wide)].copy();self.wide_cursor+=1
                else:b=self.local_pose(anchor)
                _,minus,_,_=g.connectivity();suffix=g.suffix(anchor) if anchor in minus else None
                item={'proposal_id':proposal_id,'round_id':event['round_id'],'source':'exploration' if exploration else self.mode,'anchor_id':anchor,'anchor_source':g.node_sources[anchor],'anchor_in_R_G':anchor in minus,'anchor_is_goal':anchor in g.targets,'root_only':not bool(minus-g.targets),'verified_suffix':suffix,'pose':b.tolist(),'generated_time':time.monotonic()-g.t0,'status':'proposed','validation_stages':{},'parent_event':len(g.events)-1}
                self.events.append(item);t=time.monotonic();before=dict(g.world.counts)
                try:
                    self.validate_proposal(item,b,anchor,min(stop,t+self.config['proposal_seconds']))
                    if item['status']=='accepted':accepted+=1
                except Deadline:item['status']='unknown_timeout'
                finally:
                    item['seconds']=time.monotonic()-t;item['completed_time']=time.monotonic()-g.t0;item['counts_delta']={k:g.world.counts[k]-v for k,v in before.items()}
            event['status']='completed'
        except Deadline:event['status']='unknown_timeout'
        finally:
            event['seconds']=time.monotonic()-begin;self.elapsed+=event['seconds'];event['accepted']=accepted;event['proposal_end']=len(self.events)
            self.next_trigger=g.evaluations+self.config['interval']
        return accepted
    def validate_proposal(self,item,b,anchor,deadline):
        g=self.graph;w=g.world;cfg=self.config;check_deadline(deadline)
        if any(same_pose(b,p,cfg['position_dedup'],np.deg2rad(cfg['yaw_dedup_deg'])) for p in self.seen):item['status']='duplicate';return
        self.seen.append(b.copy());bounds=w.terrain.bounds
        if not(bounds[0]<=b[0]<=bounds[1] and bounds[2]<=b[1]<=bounds[3]) or np.linalg.norm(b[:2]-w.target[:2])>cfg['radius']:
            item['status']='outside_domain';return
        q=np.r_[b,STOW];t=time.monotonic();valid=w.valid(q);check_deadline(deadline);item['validation_stages']['state']=time.monotonic()-t
        if not valid:item['status']='invalid_stow';return
        if self.nav.index(b[:2]) not in self.nav.costs:item['status']='guide_unreachable';return
        found=None;t=time.monotonic();item['local_attempts']=[]
        for k in range(4):
            motion=connector(q,g.q[anchor],reverse=bool(k//2),arm_first=bool(k%2))
            ok,cost=validate_motion(w,motion,deadline);check_deadline(deadline);item['local_attempts'].append({'variant':k,'valid':ok})
            if ok:found=(k,motion,cost);break
        item['validation_stages']['local']=time.monotonic()-t
        if found is None:item['status']='local_connection_invalid';return
        t=time.monotonic();route=self.nav.plan(b,deadline);check_deadline(deadline);item['validation_stages']['navigation']=time.monotonic()-t
        if route is None:item['status']='navigation_invalid';return
        k,motion,cost=found;node,new=g.add_start(q,route[0],route[1],anchor,k,motion,cost,item['source'],deadline)
        item.update(status='accepted',node_id=node,new_node=new,accepted_time=time.monotonic()-g.t0,local_variant=k,local_cost=cost,prefix_cost=route[1]);self.accepted.append(node)
    def snapshot(self):
        return {'mode':self.mode,'seconds':self.elapsed,'proposals':len(self.events),'rounds':len(self.rounds),'accepted':len(self.accepted),'accepted_node_ids':self.accepted,'statuses':{x:sum(e['status']==x for e in self.events) for x in sorted({e['status'] for e in self.events})},'root_only_proposals':sum(e['root_only'] for e in self.events),'nonterminal_anchor_proposals':sum(not e['anchor_is_goal'] for e in self.events),'accepted_nonterminal_anchor':sum(e['status']=='accepted' and not e['anchor_is_goal'] for e in self.events)}
