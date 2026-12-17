import time
import numpy as np
from .model import wrap, PI

class Deadline(Exception): pass

def check_deadline(deadline):
    if time.monotonic()>=deadline:raise Deadline()

def connector(q1,q2,reverse=False,arm_first=False):
    q1=np.array(q1,float);q2=np.array(q2,float)
    d=q2[:2]-q1[:2];length=np.linalg.norm(d)
    heading=np.arctan2(d[1],d[0])+(PI if reverse else 0) if length>1e-10 else q1[2]
    heading=q1[2]+wrap(heading-q1[2])
    endyaw=heading+wrap(q2[2]-heading)
    bs=[q1[:3].copy(),np.r_[q1[:2],heading],np.r_[q2[:2],heading],np.r_[q2[:2],endyaw]]
    times=np.array([abs(heading-q1[2])/.15,length/.1,abs(endyaw-heading)/.15])
    total=sum(times)
    knots=[q1.copy()]
    if arm_first:knots.append(np.r_[q1[:3],q2[3:]])
    for i,b in enumerate(bs[1:]):
        u=(sum(times[:i+1])/total) if total>1e-12 else 1.
        a=q2[3:] if arm_first else q1[3:]+u*(q2[3:]-q1[3:])
        q=np.r_[b,a]
        if np.max(np.abs(q-knots[-1]))>1e-12:knots.append(q)
    if len(knots)==1:knots.append(np.r_[q2[:2],q1[2]+wrap(q2[2]-q1[2]),q2[3:]])
    return np.array(knots)

def interpolate(knots,translation=.025,angle=np.deg2rad(2)):
    out=[knots[0]]
    for a,b in zip(knots[:-1],knots[1:]):
        delta=b-a
        n=max(1,int(np.ceil(np.linalg.norm(delta[:2])/translation)),int(np.ceil(np.max(np.abs(delta[2:]))/angle)))
        out.extend(a+(i/n)*delta for i in range(1,n+1))
    return np.asarray(out)

def base_cost(knots,ranges):
    d=np.diff(knots,axis=0)
    return float(np.linalg.norm(d[:,:2],axis=1).sum()+.1*np.abs(d[:,2]).sum()/PI+.1*(np.abs(d[:,3:])/ranges).sum())

def lower_bound(q1,q2,ranges):
    return float(np.linalg.norm(q1[:2]-q2[:2])+.1*abs(wrap(q2[2]-q1[2]))/PI+.1*np.sum(np.abs(q2[3:]-q1[3:])/ranges))

def validate_motion(world,knots,deadline,final=False):
    world.counts['final_checks' if final else 'motion_checks']+=1
    samples=interpolate(knots,.01 if final else .025,np.deg2rad(1 if final else 2))
    # Keep interior samples in path order for cost integration.
    for i in [0,len(samples)-1,*range(1,len(samples)-1)]:
        if i%8==0:check_deadline(deadline)
        if not world.valid(samples[i]):return False,float('inf')
    check_deadline(deadline)
    dxy=np.linalg.norm(np.diff(samples[:,:2],axis=0),axis=1)
    cost=base_cost(knots,world.robot.ranges)
    for i in np.flatnonzero(dxy>0):cost+=.1*dxy[i]*.5*(world.rho(samples[i])+world.rho(samples[i+1]))
    return True,cost

def concatenate(parts):
    out=[]
    for part in parts:
        part=np.array(part,float).copy()
        if out:
            if np.linalg.norm(out[-1][:2]-part[0,:2])>1e-7 or abs(wrap(out[-1][2]-part[0,2]))>1e-7 or np.max(np.abs(out[-1][3:]-part[0,3:]))>1e-7:
                raise ValueError('Discontinuous full configuration')
            part[:,2]+=out[-1][2]-part[0,2]
            part=part[1:]
        out.extend(part)
    return np.array(out)
