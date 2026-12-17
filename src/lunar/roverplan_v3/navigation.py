import heapq,time
import numpy as np
from .model import STOW,wrap
from .motion import connector,concatenate,validate_motion,check_deadline,Deadline

class Navigation:
    def __init__(self,world,step=.25):
        self.world=world;self.step=step;b=world.terrain.bounds
        self.xs=np.arange(b[0]+1.1,b[1]-1.1+1e-6,step);self.ys=np.arange(b[2]+1.1,b[3]-1.1+1e-6,step)
        X,Y=np.meshgrid(self.xs,self.ys);self.blocked=np.zeros(X.shape,bool)
        for ob in world.spec.get('obstacles',[]):
            dx=X-ob['xy'][0];dy=Y-ob['xy'][1];a=ob.get('yaw',0.);c=np.cos(a);s=np.sin(a)
            u=np.maximum(np.abs(c*dx+s*dy)-ob['size'][0]/2,0);v=np.maximum(np.abs(-s*dx+c*dy)-ob['size'][1]/2,0)
            self.blocked|=np.hypot(u,v)<.82
        self.costs={};self.parents={};self.edge_cache={};self.routes={}
    def index(self,p):
        return int(np.rint((p[1]-self.ys[0])/self.step)),int(np.rint((p[0]-self.xs[0])/self.step))
    def xy(self,node):return np.array([self.xs[node[1]],self.ys[node[0]]])
    def build(self,deadline):
        start=self.index(self.world.q0[:2]);self.start=start
        h,w=self.blocked.shape
        if not(0<=start[0]<h and 0<=start[1]<w):return
        self.costs={start:0.};self.parents={};heap=[(0.,start)]
        moves=[(a,b) for a in [-1,0,1] for b in [-1,0,1] if a or b]
        it=0
        while heap:
            cost,node=heapq.heappop(heap);it+=1
            if it%128==0:check_deadline(deadline)
            if cost>self.costs[node]:continue
            for dy,dx in moves:
                v=(node[0]+dy,node[1]+dx)
                if not(0<=v[0]<h and 0<=v[1]<w) or self.blocked[v]:continue
                if dx and dy and (self.blocked[node[0]+dy,node[1]] or self.blocked[node[0],node[1]+dx]):continue
                nc=cost+self.step*np.hypot(dx,dy)
                if nc<self.costs.get(v,float('inf')):
                    self.costs[v]=nc;self.parents[v]=node;heapq.heappush(heap,(nc,v))
    def raw_path(self,b):
        end=self.index(b[:2])
        if end not in self.costs:return None
        nodes=[end]
        while nodes[-1]!=self.start:nodes.append(self.parents[nodes[-1]])
        points=[self.world.q0[:2],*[self.xy(n) for n in reversed(nodes)],np.array(b[:2])]
        cleaned=[]
        for p in points:
            if cleaned and np.linalg.norm(p-cleaned[-1])<1e-9:continue
            while len(cleaned)>=2:
                d1=cleaned[-1]-cleaned[-2];d2=p-cleaned[-1]
                if abs(np.cross(d1,d2))<1e-9 and np.dot(d1,d2)>0:cleaned.pop()
                else:break
            cleaned.append(p)
        return cleaned
    def plan(self,b,deadline):
        key=tuple(b)
        if key in self.routes:return self.routes[key]
        points=self.raw_path(b)
        if points is None:return None
        current=self.world.q0.copy();parts=[];total=0.
        for i,p in enumerate(points[1:]):
            check_deadline(deadline)
            yaw=b[2] if i==len(points)-2 else np.arctan2(p[1]-current[1],p[0]-current[0])
            end=np.r_[p,yaw,STOW];k=(tuple(current),tuple(end))
            if k in self.edge_cache:motion,cost=self.edge_cache[k]
            else:
                motion=connector(current,end);ok,cost=validate_motion(self.world,motion,deadline)
                if not ok:return None
                self.edge_cache[k]=(motion,cost)
            parts.append(motion);total+=cost;current=motion[-1]
        if not parts:
            motion=connector(current,np.r_[b,STOW]);ok,total=validate_motion(self.world,motion,deadline)
            if not ok:return None
            parts=[motion]
        route=concatenate(parts);self.routes[key]=(route,total)
        return route,total
    def fixed_entry(self,goal,radius):
        points=self.raw_path(goal[:3])
        if points is None:return None
        center=goal[:2]
        if np.linalg.norm(self.world.q0[:2]-center)<=radius:return self.world.q0.copy()
        for a,b in zip(points[:-1],points[1:]):
            d=b-a;A=np.dot(d,d);B=2*np.dot(a-center,d);C=np.dot(a-center,a-center)-radius**2
            disc=B*B-4*A*C
            if A<1e-12 or disc<0:continue
            t=(-B-np.sqrt(disc))/(2*A)
            if 0<=t<=1:
                p=a+t*d;yaw=np.arctan2(d[1],d[0])
                return np.r_[p,yaw,STOW]
        return None
