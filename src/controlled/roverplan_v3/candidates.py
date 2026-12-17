import time
import numpy as np
from .model import STOW,PI,wrap
from .motion import Deadline,check_deadline

def goal_candidates(world,deadline,max_goals=12,seed=0):
    result=[];rng=np.random.default_rng(seed)
    seeds=[np.array([0.,-.5,1.2,0.,.8,0.]),np.array([0.,.5,1.5,0.,-.4,0.]),np.array([0.,-1.,1.8,.5,.2,0.]),rng.uniform(-1.,1.,6)]
    angles=np.array([0,8,4,12,2,10,6,14,1,9,5,13,3,11,7,15])*2*PI/16
    attempts=0
    try:
        for radius in [1.5,1.,2.]:
            for ang in angles:
                for offset in [0.,-PI/6,PI/6]:
                    check_deadline(deadline)
                    b=np.r_[world.target[:2]+radius*np.array([np.cos(ang),np.sin(ang)]),wrap(ang+PI+offset)]
                    lift=world.terrain.lift(b)
                    if lift is None:continue
                    found=False
                    for a in seeds:
                        check_deadline(deadline);attempts+=1
                        q=world.robot.ik(b,lift[0],world.target,a)
                        if q is not None and world.valid(q):
                            result.append(q);found=True;break
                    if found:break
                if len(result)>=max_goals:return result,attempts
    except Deadline:pass
    return result,attempts

def entry_candidates(world,nav,goals,deadline,max_entries=24,fixed_radius=3.):
    candidates=[]
    for radius in [1.5,2.5,3.5]:
        for ang in np.arange(16)*2*PI/16:
            for off in [0.,-PI/4,PI/4]:
                b=np.r_[world.target[:2]+radius*np.array([np.cos(ang),np.sin(ang)]),wrap(ang+PI+off)]
                node=nav.index(b[:2]);cost=nav.costs.get(node,float('inf'))
                if np.isfinite(cost):candidates.append((int(ang/(PI/4))%8,cost,b))
    groups=[[x for x in sorted(candidates,key=lambda x:x[1]) if x[0]==s] for s in range(8)]
    order=[]
    for k in range(max(map(len,groups),default=0)):
        for s in range(8):
            if k<len(groups[s]):order.append(groups[s][k][2])
    entries=[];prefixes=[];costs=[]
    ranked=sorted(range(len(goals)),key=lambda i:np.linalg.norm(world.q0[:2]-goals[i][:2]))
    fixed=None;fixed_goal=ranked[0] if ranked else None
    if ranked:
        fixed=nav.fixed_entry(goals[fixed_goal],fixed_radius)
        if fixed is not None:order.insert(0,fixed[:3])
    if np.linalg.norm(world.q0[:2]-world.target[:2])<=6:order.insert(0,world.q0[:3])
    fixed_index=None
    try:
        for b in order:
            check_deadline(deadline)
            if any(np.linalg.norm(np.r_[b,STOW]-e)<.1 for e in entries):continue
            route=nav.plan(b,deadline)
            if route is None:continue
            q=route[0][-1].copy();q[2]=wrap(q[2]);q[3:]=STOW
            if fixed is not None and np.linalg.norm(q[:2]-fixed[:2])<1e-6 and abs(wrap(q[2]-fixed[2]))<1e-6:fixed_index=len(entries)
            entries.append(q);prefixes.append(route[0]);costs.append(route[1])
            if len(entries)>=max_entries:break
    except Deadline:pass
    return entries,prefixes,costs,fixed_index,fixed_goal
