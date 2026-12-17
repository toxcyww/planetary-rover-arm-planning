import time,hashlib,json,resource
import numpy as np
from .model import World
from .motion import Deadline,check_deadline
from .navigation import Navigation
from .candidates import goal_candidates,entry_candidates
from .planner import Roadmap
from .feedback import EntryAppender
from .enhanced import EnhancedAppender
from . import baseline_run

ALIASES={"S":"Static12_A","A0":"Append12_A","F0":"Feedback12_A"}

METHODS={
 'Static24_A':{'entry_max':24,'selector':'alternate'},
 'Static24_B':{'entry_max':24,'selector':'bridge_alternate'},
 'Static12_A':{'entry_max':12,'selector':'alternate'},
 'Append12_A':{'entry_max':12,'selector':'alternate','append':'no_connectivity'},
 'Feedback12_A':{'entry_max':12,'selector':'alternate','append':'feedback'},
 'Feedback12_B':{'entry_max':12,'selector':'bridge_alternate','append':'feedback'},
}

METHODS.update({
 'S':METHODS['Static12_A'], 'A0':METHODS['Append12_A'], 'F0':METHODS['Feedback12_A'],
 'A1':{'entry_max':12,'selector':'alternate','append':'no_connectivity','enhanced':True,'refine':False},
 'F1':{'entry_max':12,'selector':'alternate','append':'feedback','enhanced':True,'refine':False},
 'A2':{'entry_max':12,'selector':'alternate','append':'no_connectivity','enhanced':True,'refine':True},
 'F2':{'entry_max':12,'selector':'alternate','append':'feedback','enhanced':True,'refine':True},
})

def array_hash(items):return hashlib.sha256(json.dumps([np.asarray(x).tolist() for x in items],separators=(',',':')).encode()).hexdigest()

def search(graph,deadline,budget,start,appender=None,stop_first=False):
    best=None;solutions=[];status='budget_exhausted'
    try:
        while time.monotonic()<deadline:
            if isinstance(appender,EnhancedAppender):appender.set_incumbent(best)
            if appender and appender.available() and graph.evaluations>=appender.next_trigger:appender.propose_round(deadline,'edge_interval')
            sol=graph.step(deadline)
            if sol is not None:
                now=time.monotonic()-start
                if now<=budget and (best is None or sol['cost']<best['cost']-1e-8):
                    best=sol;solutions.append({k:v for k,v in sol.items() if k!='path'}|{'path':sol['path'].tolist(),'time':now,'counts':dict(graph.world.counts),'edge_evaluations':graph.evaluations,'candidate_snapshot':appender.snapshot() if appender else None,'graph_snapshot':graph.snapshot()})
                if stop_first and best is not None:status='first_valid_solution';break
                if graph.sample_count<graph.max_samples and not graph.static:graph.sample(deadline)
                elif appender and appender.available():appender.propose_round(deadline,'solution_graph_exhausted')
                else:status='graph_search_completed';break
            elif graph.last_event=='no_optimistic_path':
                if appender and appender.available():appender.propose_round(deadline,'no_optimistic_path')
                if graph.sample_count<graph.max_samples and not graph.static:graph.sample(deadline)
                elif not(appender and appender.available()):status='graph_no_path';break
    except Deadline:status='budget_exhausted'
    return best,solutions,status

def run(spec,method,seed=1000,budget=20.,config=None):
    if method in ALIASES:
        result,path=baseline_run.run(spec,ALIASES[method],seed,budget,config)
        result.update(method=method,baseline_method=ALIASES[method])
        return result,path
    cfg=METHODS[method]|(config or {});start=time.monotonic();deadline=start+budget;world=None;graph=None;appender=None;best=None;solutions=[];status='budget_exhausted';phases={};phase='world';phase_start=start
    result={'scene':spec['id'],'family':spec['family'],'split':spec.get('split'),'method':method,'seed':seed,'budget':budget,'config':cfg,'success':False,'first_time':None,'best_cost':None}
    try:
        world=World(spec)
        if not world.valid(world.q0):status='invalid_initial';raise StopIteration()
        check_deadline(deadline);phases[phase]=time.monotonic()-phase_start;phase='goals';phase_start=time.monotonic()
        goals,attempts=goal_candidates(world,deadline,cfg.get('goal_max',12),seed);result.update(goal_count=len(goals),ik_attempts=attempts,goal_hash=array_hash(goals));check_deadline(deadline)
        if not goals:status='no_sampled_goal';raise StopIteration()
        phases[phase]=time.monotonic()-phase_start;phase='navigation';phase_start=time.monotonic();nav=Navigation(world);nav.build(deadline)
        entries,prefixes,costs,_,_=entry_candidates(world,nav,goals,deadline,cfg['entry_max']);result.update(initial_entry_count=len(entries),initial_entry_hash=array_hash(entries),common12_hash=array_hash(entries[:12]));check_deadline(deadline)
        if not entries:status='no_validated_navigation_entry';raise StopIteration()
        result.update(initial_entries=[q.tolist() for q in entries],terminal_candidates=[q.tolist() for q in goals],initial_prefix_costs=list(costs),random_stream_seed=seed,proposal_stream='deterministic_cursors_and_seeded_wide_stream')
        phases[phase]=time.monotonic()-phase_start;phase='local';phase_start=time.monotonic()
        graph=Roadmap(world,entries,goals,prefixes,costs,seed,cfg['selector'],cfg.get('max_samples',256),cfg.get('first_side','target'));graph.t0=start
        graph.use_motion_bounds = method == 'F1'
        if cfg.get('append'):
            appender=EnhancedAppender(graph,nav,cfg['append'],seed,cfg.get('feedback_config'),cfg.get('refine',False)) if cfg.get('enhanced') else EntryAppender(graph,nav,cfg['append'],seed,cfg.get('feedback_config'))
        best,solutions,status=search(graph,deadline,budget,start,appender,cfg.get('stop_first',False))
    except Deadline:status='preparation_timeout' if phase!='local' else 'budget_exhausted'
    except StopIteration:pass
    phases[phase]=time.monotonic()-phase_start;elapsed=time.monotonic()-start
    result.update(elapsed=elapsed,overshoot=max(0.,elapsed-budget),phases=phases,status=status,search_stop_reason=status,solutions=solutions,max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    if world is not None:result.update(counts=world.counts,invalid_reasons=world.reason_counts)
    if graph is not None:result.update(graph=graph.snapshot(),selector_events=graph.events,final_entry_count=len(graph.starts))
    if appender:result.update(append=appender.snapshot(),proposal_events=appender.events,proposal_rounds=appender.rounds,online_first_unavailable=getattr(appender,'first_unavailable',None))
    if isinstance(appender,EnhancedAppender):result.update(generation_events=appender.generated,refinement_updates=appender.center_updates)
    if best is not None:result.update(success=True,status='success',first_time=solutions[0]['time'],best_cost=best['cost'],position_error=best['position_error'],axis_error_deg=best['axis_error_deg'],best_entry=best['entry'],best_entry_source=best['entry_source'],best_entry_state=best['entry_state'],best_goal=best['goal'])
    return result,best['path'] if best is not None else None
