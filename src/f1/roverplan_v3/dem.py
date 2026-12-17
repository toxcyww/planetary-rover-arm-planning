from pathlib import Path
import time
import numpy as np
ROOT=Path(__file__).resolve().parents[1];CACHE={}
def preload(spec):
 t=time.monotonic()
 if spec.get('kind')=='lola_dem':
  p=str((ROOT/spec['npz']).resolve())
  if p not in CACHE:
   with np.load(p) as d:CACHE[p]={k:d[k].copy() for k in d.files}
 return time.monotonic()-t

def native_height(spec,x,y):
 p=str((ROOT/spec['npz']).resolve())
 if p not in CACHE:preload(spec)
 d=CACHE[p];xs=d['xs'];ys=d['ys'];z=d['z'];x,y=np.asarray(x),np.asarray(y)
 ix=(x-xs[0])/5.;iy=(y-ys[0])/5.;i=np.clip(np.floor(ix).astype(int),0,len(xs)-2);j=np.clip(np.floor(iy).astype(int),0,len(ys)-2);u=ix-i;v=iy-j
 val=(1-u)*(1-v)*z[j,i]+u*(1-v)*z[j,i+1]+(1-u)*v*z[j+1,i]+u*v*z[j+1,i+1]
 return np.where((ix>=0)&(iy>=0)&(ix<=len(xs)-1)&(iy<=len(ys)-1),val,np.nan)

def mesh_height(t,x,y):
 # Use the same triangle diagonal as Terrain.mesh.
 x,y=np.asarray(x),np.asarray(y);ix=(x-t.xs[0])/t.resolution;iy=(y-t.ys[0])/t.resolution
 i=np.clip(np.floor(ix).astype(int),0,len(t.xs)-2);j=np.clip(np.floor(iy).astype(int),0,len(t.ys)-2);u=ix-i;v=iy-j
 a,b,c,d=t.z[j,i],t.z[j,i+1],t.z[j+1,i],t.z[j+1,i+1]
 z=np.where(u+v<=1,a+u*(b-a)+v*(c-a),d+(1-u)*(c-d)+(1-v)*(b-d))
 return np.where((ix>=0)&(iy>=0)&(ix<=len(t.xs)-1)&(iy<=len(t.ys)-1),z,np.nan)
