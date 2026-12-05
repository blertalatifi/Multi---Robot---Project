"""Matched fixed-layout metrics and online dispatch conflict diagnostics.
No changes to trained weights or existing simulation classes.
"""
import csv
import io
from itertools import combinations
from statistics import mean, median
from time import perf_counter
import simulation as sim
import benchmark_v6 as baseline
import madqn_optimization as opt
from simulation_v3 import HybridSimulation
from dynamic_tasks import DynamicTaskSimulation


def conflict_pairs(old, new):
    return {(a,b) for a,b in combinations(sorted(old),2)
            if new[a]==new[b] or (old[a]!=old[b] and new[a]==old[b] and new[b]==old[a])}


def static_case(factory):
    start=perf_counter(); r=factory(); completed_at={}; blocked=0
    while not r.done and r.steps < 110:
        old=r.positions.copy(); active=[n for n in old if not r.completed[n]]
        previous=r.steps; r.step()
        if r.steps==previous: break
        for n in active:
            if r.completed[n]: completed_at[n]=r.steps
        if hasattr(r,'last_actions'):
            blocked+=sum(r.last_actions.get(n,4)!=4 and old[n]==r.positions[n] for n in active)
    elapsed=perf_counter()-start
    moves=sum(sim.heuristic(a[n],b[n]) for a,b in zip(r.history,r.history[1:]) for n in a)
    delivered=sum(r.completed.values()); steps=r.steps
    conflicts=sum(len(conflict_pairs(a,b)) for a,b in zip(r.history,r.history[1:]))
    return {'Deliveries':delivered,'Tasks':len(r.completed),'Success (%)':round(100*delivered/len(r.completed),2),'Steps':steps,
            'Mean completed delivery steps':round(mean(completed_at.values()),2) if completed_at else None,
            'Robot moves':moves,'Moves per delivery':round(moves/delivered,2) if delivered else None,
            'Deliveries per 100 steps':round(100*delivered/max(1,steps),2),'Observed conflict pairs':conflicts,
            'Blocked move attempts':blocked if hasattr(r,'last_actions') else None,'Reward':round(float(r.reward),2),'Compute time (s)':elapsed}


def run_comparison(repeats=3):
    if not 1<=repeats<=5: raise ValueError('Use 1–5 repetitions')
    original=sim.load_saved_model(opt.ORIGINAL); candidate=sim.load_saved_model(opt.CANDIDATE)
    def learned(model):
        r=sim.MADQNSimulation(model); r.env.max_steps=110; return r
    factories=[('Coordinated A*',baseline.CoordinatedBaseline),('Original MADQN',lambda:learned(original)),('Hybrid MADQN + A*',lambda:HybridSimulation(original)),('Fine-tuned MADQN',lambda:learned(candidate))]
    rows=[]
    for label,factory in factories:
        runs=[static_case(factory) for _ in range(repeats)]
        # deterministic outcome; timing repetitions are not independent scenarios
        metrics={k:v for k,v in runs[0].items() if k!='Compute time (s)'}
        if any({k:v for k,v in x.items() if k!='Compute time (s)'}!=metrics for x in runs):
            raise RuntimeError('Deterministic repetitions differed')
        rows.append({'Algorithm':label,**metrics,'Timing repetitions':repeats,'Median compute (s)':round(median(x['Compute time (s)'] for x in runs),6)})
    return rows


class DiagnosticDispatch(DynamicTaskSimulation):
    def __init__(self, contention=False):
        self.inspect_tick=False; self.proposed=None; self.trace=[]
        super().__init__(auto_emergency=not contention,auto_obstacle=not contention)
        if contention:
            self.positions={'Robot 1':(0,0),'Robot 2':(0,2),'Robot 3':(9,0)}
            self.history=[self.positions.copy()]; self.jobs=[]; self.active={n:None for n in self.positions}; self.events=[]
            self.add_task((0,1),(9,8),5,'Shared pickup A')
            self.add_task((0,1),(8,5),4,'Shared pickup B')
            self.add_task((8,1),(1,6),1,'Task C')
            self.dispatch()
    def dispatch(self):
        super().dispatch()
        if not self.inspect_tick: return
        old=self.positions.copy(); proposal=old.copy()
        for n,job in self.active.items():
            if job is None: continue
            # Mirror pickup/delivery phase transition before proposing a move.
            carrying=job['status']=='Carrying' or old[n]==job['pickup']
            goal=job['delivery'] if carrying else job['pickup']
            if old[n]==goal: continue
            path=sim.astar(self.grid,old[n],goal)
            if path and len(path)>1: proposal[n]=path[1]
        self.proposed=conflict_pairs(old,proposal)
    def step(self):
        if self.done: return
        old=self.positions.copy(); previous=self.steps; self.inspect_tick=True; self.proposed=None
        try: super().step()
        finally: self.inspect_tick=False
        if self.steps>previous and self.proposed is not None:
            actual=conflict_pairs(old,self.positions)
            self.trace.append({'Step':self.steps,'Independent proposal conflict pairs':len(self.proposed),'Observed conflict pairs':len(actual),'Proposal pairs not realized':len(self.proposed-actual)})


def dynamic_diagnostics(contention=False):
    r=DiagnosticDispatch(contention)
    while not r.done: r.step()
    done=[j for j in r.jobs if j['completed'] is not None]
    jobs=[{'Task':j['id'],'Priority':j['priority'],'Robot':j['robot'],'Arrival':j['arrival'],'Assigned':j['assigned'],'Pickup':j['picked'],'Delivered':j['completed'],'Queue wait':None if j['assigned'] is None else j['assigned']-j['arrival'],'Delivery latency':None if j['completed'] is None else j['completed']-j['arrival']} for j in r.jobs]
    totals={'Deliveries':len(done),'Tasks':len(r.jobs),'Steps':r.steps,'Moves':r.moves,'Active waits':r.waits,'Safety stops':r.conflicts}
    for k in ('Independent proposal conflict pairs','Observed conflict pairs','Proposal pairs not realized'):
        totals[k]=sum(x[k] for x in r.trace)
    return totals,jobs,r.trace


def csv_results(rows):
    if not rows: return ''
    out=io.StringIO(); w=csv.DictWriter(out,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows); return out.getvalue()
