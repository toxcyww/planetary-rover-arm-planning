import argparse,concurrent.futures,hashlib,json,sys,time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent;sys.path.insert(0,str(ROOT))
from roverplan_v3.model import World,wrap,STOW
from roverplan_v3.motion import validate_motion

def check(item):
    spec,path,expected,entry=item;path=Path(path);w=World(spec);q=np.load(path);ok,cost=validate_motion(w,q,time.monotonic()+180,final=True)
    initial=np.linalg.norm(q[0,:2]-w.q0[:2])<1e-8 and abs(wrap(q[0,2]-w.q0[2]))<1e-8 and np.max(np.abs(q[0,3:]-STOW))<1e-8
    no_lateral=True
    for a,b in zip(q[:-1],q[1:]):
        d=b[:2]-a[:2]
        if np.linalg.norm(d)>1e-8 and (abs(b[2]-a[2])>1e-7 or abs(d[0]*np.sin(a[2])-d[1]*np.cos(a[2]))>1e-7):no_lateral=False
    matches=[i for i,p in enumerate(q) if np.linalg.norm(p[:2]-entry[:2])<1e-7 and abs(wrap(p[2]-entry[2]))<1e-7 and np.max(np.abs(p[3:]-STOW))<1e-7]
    stowed_prefix=bool(matches) and any(np.max(np.abs(q[:i+1,3:]-STOW))<1e-7 for i in matches)
    pos,axis=w.goal_error(q[-1]);cost_ok=(expected is None or abs(cost-expected)<1e-6)
    return {'run_id':path.stem,'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'valid':bool(ok and initial and no_lateral and stowed_prefix and pos<=.02 and axis<=5 and cost_ok),'cost_consistent':bool(cost_ok),'cost':float(cost) if np.isfinite(cost) else None,'reported_cost':expected,'start_ok':bool(initial),'nonholonomic':bool(no_lateral),'stowed_prefix':stowed_prefix,'position_error':pos,'axis_error_deg':axis,'counts':w.counts}
