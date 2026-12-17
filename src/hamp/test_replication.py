import time
from types import SimpleNamespace
import numpy as np
import pytest
from roverplan_v3.hamp import Hierarchy,DEFAULTS
from roverplan_v3.arm_native import solve
def fake_world():return SimpleNamespace(robot=SimpleNamespace(ranges=np.ones(6),limits=np.tile([-1.,1.],(6,1))),target=np.array([0,0,0]),valid=lambda q:True)


def test_native_arm_routes_around_collision():
 w=fake_world()
 def valid(q):return not(abs(q[3])<.2 and abs(q[4])<.3)
 w.valid=valid
 class Cache:
  def arm(self,base,a,b,deadline):
   check=[valid(np.r_[base,a+t*(b-a)]) for t in np.linspace(0,1,101)]
   return {} if all(check) else None
 a=np.array([-.8,0,0,0,0,0]);b=-a
 path,stats=solve(w,Cache(),np.zeros(3),a,[b],time.monotonic()+3,98765)
 assert path is not None and np.allclose(path[0],a) and np.allclose(path[-1],b)
 assert any(abs(q[1])>=.3 for q in path)
 for x,y in zip(path[:-1],path[1:]):assert Cache().arm(np.zeros(3),x,y,None) is not None


def hierarchy_stub():
 h=Hierarchy.__new__(Hierarchy);h.w=fake_world();h.cfg=DEFAULTS.copy();h.seed=1;h.events=[];h.rng=np.random.default_rng(2);h.b=[np.array([0.,0,0]),np.array([1.,0,0])];return h


def test_hamp_keeps_arm_when_edge_clear():
 h=hierarchy_stub();rec={'motion':np.array([np.r_[h.b[0],np.zeros(6)],np.r_[h.b[1],np.zeros(6)]])}
 h.cache=SimpleNamespace(base=lambda *args:rec)
 h.arm_plan=lambda *args:pytest.fail('Unnecessary arm reconfiguration')
 arm,parts=h.traverse(0,1,np.zeros(6),time.monotonic()+2)
 assert np.allclose(arm,0) and parts==[rec]


def test_hamp_reconfigures_before_crossing_blocked_edge():
 h=hierarchy_stub()
 def base(a,b,arm,d):
  if np.allclose(arm,0):return None
  return {'motion':np.array([np.r_[a,arm],np.r_[b,arm]])}
 h.cache=SimpleNamespace(base=base)
 def plan(base,start,goals,deadline,reason):
  assert reason=='blocked_base_edge';return [{'motion':np.array([np.r_[base,start],np.r_[base,goals[0]]])}]
 h.arm_plan=plan
 arm,parts=h.traverse(0,1,np.zeros(6),time.monotonic()+2)
 assert len(parts)==2 and np.allclose(parts[0]['motion'][0,:3],parts[0]['motion'][-1,:3])
 assert np.allclose(parts[1]['motion'][0,3:],parts[1]['motion'][-1,3:])
 assert np.allclose(parts[0]['motion'][-1],parts[1]['motion'][0])



def test_home_invalid_goal_rejected():
 from roverplan_v3.model import STOW
 h=hierarchy_stub();h.roots=[np.r_[h.b[0],STOW]];h.goals=[np.r_[h.b[1],np.zeros(6)]]
 h.view=SimpleNamespace(valid=lambda q: not (q[0]==1 and np.array_equal(q[3:],STOW)))
 h.b=[];h.adj=[];h.root_nodes={};h.goal_nodes={}
 assert list(h.solve_pair(time.monotonic()+1))==[]

def test_connected_returns_before_roadmap_growth():
 h=hierarchy_stub();h.root_nodes={0:[0]};h.goal_nodes={1:[0]}
 h.initialize=lambda deadline:None;h.connected=lambda:True;h.search_once=lambda deadline:{'path':'found'}
 h.add=lambda *a:pytest.fail('Unexpected growth')
 assert next(h.solve_pair(time.monotonic()+1))=={'path':'found'}
