import ctypes as C
import time,traceback
from pathlib import Path
import numpy as np
from .motion import Deadline,check_deadline
D=C.POINTER(C.c_double);SV=C.CFUNCTYPE(C.c_int,D);MV=C.CFUNCTYPE(C.c_int,D,D);STOP=C.CFUNCTYPE(C.c_int);SOL=C.CFUNCTYPE(None,D,C.c_int)
LIB=C.CDLL(str(Path(__file__).resolve().parents[1]/'native/libarm.so'))
LIB.solve_arm.argtypes=[D,D,D,D,C.c_int,C.c_uint,SV,MV,STOP,SOL,D];LIB.solve_arm.restype=C.c_int

def arr(x):return np.ascontiguousarray(x,dtype=np.float64)
def ptr(x):return x.ctypes.data_as(D)
def read(x,n=6):return np.ctypeslib.as_array(x,shape=(n,)).copy()

def solve(world,cache,base,start,goals,deadline,seed):
 check_deadline(deadline);errors=[];answer=[]
 def valid(p):
  try:check_deadline(deadline);return int(world.valid(np.r_[base,read(p)]))
  except Deadline:return 0
  except Exception:errors.append(traceback.format_exc());return 0
 def motion(a,b):
  try:return int(cache.arm(base,read(a),read(b),deadline) is not None)
  except Deadline:return 0
  except Exception:errors.append(traceback.format_exc());return 0
 def solution(p,n):answer.append(read(p,n*6).reshape(n,6))
 callbacks=(SV(valid),MV(motion),STOP(lambda:time.monotonic()>=deadline or bool(errors)),SOL(solution))
 lo=arr(world.robot.limits[:,0]);hi=arr(world.robot.limits[:,1]);a=arr(start);g=arr(goals);stats=arr([0.,0.])
 ret=LIB.solve_arm(ptr(lo),ptr(hi),ptr(a),ptr(g),len(g),seed,*callbacks,ptr(stats))
 if errors or ret<0:raise RuntimeError(str(errors) or 'Native arm error')
 if time.monotonic()>=deadline:return None,{'nodes':int(stats[0]),'edges':int(stats[1]),'timeout':True}
 return (answer[0] if answer else None),{'nodes':int(stats[0]),'edges':int(stats[1]),'timeout':False}
