from __future__ import annotations
import json, math, time, xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
import fcl
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
STOW = np.array([3.14, 0., 0., 0., .314, 0.])
PI = np.pi

def wrap(a): return (a + PI) % (2 * PI) - PI

def rot(axis, angle):
    if abs(angle) < 1e-15: return np.eye(3)
    return Rotation.from_rotvec(np.asarray(axis) * angle).as_matrix()

def origin(el):
    t = np.eye(4)
    if el is not None:
        t[:3, 3] = np.fromstring(el.get('xyz', '0 0 0'), sep=' ')
        t[:3, :3] = Rotation.from_euler('xyz', np.fromstring(el.get('rpy', '0 0 0'), sep=' ')).as_matrix()
    return t

class Terrain:
    def __init__(self, spec):
        self.spec = spec
        self.resolution = spec.get('resolution', .1)
        self.bounds = np.array(spec.get('bounds', [-10., 10., -9., 9.]))
        self.xs = np.arange(self.bounds[0], self.bounds[1]+1e-7, self.resolution)
        self.ys = np.arange(self.bounds[2], self.bounds[3]+1e-7, self.resolution)
        x,y = np.meshgrid(self.xs,self.ys)
        self.z = self.surface(x,y)
        self.global_max = float(np.max(self.z))
        self.foot = np.array([[x,y] for x in [.6,0.,-.6] for y in [.5,-.5]])
        self.fit = np.linalg.pinv(np.column_stack([self.foot, np.ones(6)]))
        self.cache = {}
    def surface(self,x,y):
        s=self.spec
        if s.get("kind")=="lola_dem":
            from .dem import native_height
            return native_height(s,x,y)
        return (np.tan(np.deg2rad(s.get('slope_x_deg',0)))*x +
                np.tan(np.deg2rad(s.get('slope_y_deg',0)))*y +
                s.get('wave_amplitude',0)*np.sin(.45*x+s.get('phase',0))*np.cos(.4*y))
    def height(self,x,y):
        if self.spec.get("kind")=="lola_dem":
            from .dem import mesh_height
            return mesh_height(self,x,y)
        x,y=np.asarray(x),np.asarray(y)
        ix=(x-self.xs[0])/self.resolution; iy=(y-self.ys[0])/self.resolution
        valid=(ix>=0)&(iy>=0)&(ix<=len(self.xs)-1)&(iy<=len(self.ys)-1)
        i=np.clip(np.floor(ix).astype(int),0,len(self.xs)-2)
        j=np.clip(np.floor(iy).astype(int),0,len(self.ys)-2)
        u=ix-i;v=iy-j
        z=(1-u)*(1-v)*self.z[j,i]+u*(1-v)*self.z[j,i+1]+(1-u)*v*self.z[j+1,i]+u*v*self.z[j+1,i+1]
        return np.where(valid,z,np.nan)
    def lift(self,b):
        key=tuple(b)
        if key in self.cache: return self.cache[key]
        x,y,yaw=b;c,s=np.cos(yaw),np.sin(yaw)
        rz=np.array([[c,-s,0],[s,c,0],[0,0,1.]])
        xy=self.foot@rz[:2,:2].T+[x,y]
        h=self.height(xy[:,0],xy[:,1])
        if not np.all(np.isfinite(h)): out=None
        else:
            a,bb,z=self.fit@h
            residual=float(np.max(np.abs(np.column_stack([self.foot,np.ones(6)])@np.array([a,bb,z])-h)))
            n=rz@np.array([-a,-bb,1.]);n/=np.linalg.norm(n)
            ex=rz@np.array([1.,0.,a]);ex/=np.linalg.norm(ex)
            ey=np.cross(n,ex)
            R=np.column_stack([ex,ey,n])
            pitch=math.asin(np.clip(-R[2,0],-1,1));roll=math.atan2(R[2,1],R[2,2])
            T=np.eye(4);T[:3,:3]=R;T[:3,3]=[x,y,z+.3/n[2]]
            out=(T,roll,pitch,residual)
        self.cache[key]=out
        return out
    def mesh(self):
        x,y=np.meshgrid(self.xs,self.ys)
        vertices=np.column_stack([x.ravel(),y.ravel(),self.z.ravel()])
        w=len(self.xs);h=len(self.ys)
        j,i=np.meshgrid(np.arange(h-1),np.arange(w-1),indexing='ij')
        p=(j*w+i).ravel()
        faces=np.concatenate([np.column_stack([p,p+1,p+w]),np.column_stack([p+1,p+w+1,p+w])])
        model=fcl.BVHModel();model.beginModel(len(vertices),len(faces));model.addSubModel(vertices,faces);model.endModel()
        return fcl.CollisionObject(model)

class Robot:
    def __init__(self,path=None):
        tree=ET.parse(path or ROOT/'assets/reference_rover.urdf').getroot()
        self.joints=[];self.geometry=[];self.adjacent=set();self.limits=[]
        for el in tree.findall('joint'):
            parent=el.find('parent').get('link');child=el.find('child').get('link')
            axis=el.find('axis');a=np.fromstring(axis.get('xyz') if axis is not None else '0 0 1',sep=' ')
            name=el.get('name');idx=int(name[-1])-1 if name.startswith('arm_joint') else None
            self.joints.append((parent,child,origin(el.find('origin')),a,idx))
            self.adjacent.add(frozenset([parent,child]))
            if idx is not None:
                lim=el.find('limit');self.limits.append((idx,float(lim.get('lower')),float(lim.get('upper'))))
        self.limits=np.array([x[1:] for x in sorted(self.limits)])
        self.ranges=self.limits[:,1]-self.limits[:,0]
        for link in tree.findall('link'):
            name=link.get('name')
            for ce in link.findall('collision'):
                g=ce.find('geometry');trans=origin(ce.find('origin'))
                if g.find('box') is not None:
                    size=np.fromstring(g.find('box').get('size'),sep=' ');shape=fcl.Box(*size);radius=np.linalg.norm(size)/2
                elif g.find('cylinder') is not None:
                    c=g.find('cylinder');r=float(c.get('radius'));l=float(c.get('length'));shape=fcl.Cylinder(r,l);radius=np.hypot(r,l/2)
                else: raise ValueError('Unsupported URDF collision geometry')
                self.geometry.append((name,trans,shape,radius))
        self.objects=[fcl.CollisionObject(g[2]) for g in self.geometry]
        # Adjacent wheels are tangent in the reference URDF.
        for side in ['left','right']:
            for u,v in [('front','middle'),('middle','rear')]:
                self.adjacent.add(frozenset([f'{side}_{u}_wheel',f'{side}_{v}_wheel']))
        self.self_pairs=[(i,j) for i in range(len(self.geometry)) for j in range(i+1,len(self.geometry))
                         if frozenset([self.geometry[i][0],self.geometry[j][0]]) not in self.adjacent]
        self.arm_origins=[j[2] for j in self.joints if j[4] is not None]
        self.arm_axes=[j[3] for j in self.joints if j[4] is not None]
    def frames(self,q,Tbase):
        frames={'base_link':Tbase,'dummy_root':Tbase}
        for parent,child,T,a,idx in self.joints:
            if child=='base_link': continue
            if parent not in frames: raise ValueError(parent)
            R=np.eye(4)
            if idx is not None: R[:3,:3]=rot(a,q[3+idx])
            frames[child]=frames[parent]@T@R
        return frames
    def fk(self,a):
        T=np.eye(4)
        for To,axis,angle in zip(self.arm_origins,self.arm_axes,a):
            T=T@To;T[:3,:3]=T[:3,:3]@rot(axis,angle)
        T[:3,3]+=T[:3,:3]@np.array([.1,0,0])
        return T
    def ik(self,b,Tbase,target,seed,max_nfev=60):
        p=(Tbase[:3,:3].T@(target-Tbase[:3,3]));direction=Tbase[:3,:3].T@np.array([0.,0.,-1.])
        def residual(a):
            T=self.fk(a)
            return np.r_[T[:3,3]-p,.4*(T[:3,0]-direction)]
        sol=least_squares(residual,np.clip(seed,self.limits[:,0]+1e-6,self.limits[:,1]-1e-6),bounds=(self.limits[:,0],self.limits[:,1]),max_nfev=max_nfev,ftol=1e-5,xtol=1e-5,gtol=1e-5)
        q=np.r_[b,sol.x];Tw=Tbase@self.fk(sol.x)
        pos=np.linalg.norm(Tw[:3,3]-target);ang=np.arccos(np.clip(-Tw[2,0],-1,1))
        return q if pos<=.02 and ang<=np.deg2rad(5) else None

class World:
    def __init__(self,spec,clearance=.02):
        self.spec=spec;self.terrain=Terrain(spec['terrain']);self.robot=Robot();self.clearance=clearance
        self.terrain_object=self.terrain.mesh();self.obstacles=[]
        for box in spec.get('obstacles',[]):
            x,y=box['xy'];size=np.array(box['size']);yaw=box.get('yaw',0.)
            center=np.array([x,y,float(self.terrain.height(x,y))+size[2]/2])
            obj=fcl.CollisionObject(fcl.Box(*size),fcl.Transform(Rotation.from_euler('z',yaw).as_matrix(),center))
            self.obstacles.append((obj,center,np.linalg.norm(size)/2))
        self.target=np.array([*spec['target_xy'],float(self.terrain.height(*spec['target_xy']))+.5])
        self.q0=np.r_[spec['start'],STOW]
        self.state_cache={};self.counts={'state_checks':0,'state_cache_hits':0,'fcl_queries':0,'motion_checks':0,'final_checks':0}
        self.reason_counts={};self.request=fcl.DistanceRequest();self.collision_request=fcl.CollisionRequest()
        self.radii = np.array([g[3] for g in self.robot.geometry])
        self.wheel_mask = np.array(['wheel' in g[0] for g in self.robot.geometry])
        self.pair_i, self.pair_j = np.asarray(self.robot.self_pairs, dtype=int).reshape(-1, 2).T
        self.pair_cutoff = self.radii[self.pair_i] + self.radii[self.pair_j] + clearance
        self.obstacle_centers = np.array([o[1] for o in self.obstacles]).reshape(-1, 3)
        obstacle_radii = np.array([o[2] for o in self.obstacles])
        self.obstacle_cutoff = self.radii[:, None] + obstacle_radii + clearance

    @staticmethod
    def sphere_candidates(delta, cutoff):
        distances = np.linalg.norm(delta, axis=-1)
        mask = distances <= cutoff
        # Recompute the scalar norm at the rounding boundary.
        near = np.abs(distances - cutoff) <= 8 * np.finfo(float).eps * np.maximum(1., cutoff)
        for index in zip(*np.nonzero(near)):
            mask[index] = np.linalg.norm(delta[index]) <= cutoff[index]
        return mask

    def distance(self,o1,o2):
        self.counts['fcl_queries']+=1
        # Some distance backends return -1 for intersecting pairs.
        res=fcl.CollisionResult();n=fcl.collide(o1,o2,self.collision_request,res)
        if n: return -1.
        return fcl.distance(o1,o2,self.request,fcl.DistanceResult())
    def valid(self,q,cache=True):
        key=tuple(q)
        if cache and key in self.state_cache:
            self.counts['state_cache_hits']+=1;return self.state_cache[key]
        self.counts['state_checks']+=1
        ans,reason=self._valid(q)
        if cache:self.state_cache[key]=ans
        if not ans:self.reason_counts[reason]=self.reason_counts.get(reason,0)+1
        return ans
    def _valid(self,q):
        if not np.all(np.isfinite(q)):return False,'nonfinite'
        if np.any(q[3:]<self.robot.limits[:,0]) or np.any(q[3:]>self.robot.limits[:,1]):return False,'limits'
        lift=self.terrain.lift(q[:3])
        if lift is None:return False,'map_bounds'
        T,r,p,res=lift
        if abs(r)>np.deg2rad(6) or abs(p)>np.deg2rad(10) or res>.03:return False,'terrain_pose'
        frames = self.robot.frames(q, T)
        centers = np.empty((len(self.radii), 3))
        for i, ((name, local, _, _), obj) in enumerate(zip(self.robot.geometry, self.robot.objects)):
            transform = frames[name] @ local
            centers[i] = transform[:3, 3]
            obj.setTransform(fcl.Transform(transform[:3, :3], centers[i]))

        margin = self.clearance
        terrain_mask = ~self.wheel_mask & (centers[:, 2] - self.radii <= self.terrain.global_max + margin)
        obstacles = self.sphere_candidates(centers[:, None, :] - self.obstacle_centers, self.obstacle_cutoff)
        for i in np.flatnonzero(terrain_mask | obstacles.any(axis=1)):
            obj = self.robot.objects[i]
            if terrain_mask[i] and self.distance(obj, self.terrain_object) < margin:
                return False, 'terrain_collision'
            for j in np.flatnonzero(obstacles[i]):
                if self.distance(obj, self.obstacles[j][0]) < margin:
                    return False, 'obstacle_collision'

        pairs = self.sphere_candidates(centers[self.pair_i] - centers[self.pair_j], self.pair_cutoff)
        for k in np.flatnonzero(pairs):
            i, j = self.robot.self_pairs[k]
            if self.distance(self.robot.objects[i], self.robot.objects[j]) < margin:
                return False, 'self_collision'
        return True,'valid'
    def goal_error(self,q):
        lift=self.terrain.lift(q[:3])
        if lift is None:return float('inf'),float('inf')
        T=lift[0]@self.robot.fk(q[3:])
        return float(np.linalg.norm(T[:3,3]-self.target)),float(np.rad2deg(np.arccos(np.clip(-T[2,0],-1,1))))
    def rho(self,q):
        lift=self.terrain.lift(q[:3])
        if lift is None:return float('inf')
        return .5*((lift[1]/np.deg2rad(6))**2+(lift[2]/np.deg2rad(10))**2)
