"""Reproducible scaling benchmark of the online A* auction dispatcher.
No retraining and no changes to the original three-robot simulation.
Each map/seed has the same starts prefix, tasks, releases and obstacle proposals
for every team size. Obstacles are rejected if currently occupied.
"""
import csv
import io
import random
from itertools import combinations
from time import perf_counter
import numpy as np
import simulation as sim
from dynamic_tasks import DynamicTaskSimulation

TEAM_SIZES = (3, 5, 10)
MAP_SIZES = (10, 15, 20)
SEEDS = (7, 19, 42)
TASK_COUNT = 12
STEP_BUDGET = 200


def scenario(size, seed):
    if size not in MAP_SIZES:
        raise ValueError('Unsupported warehouse size')
    grid = np.tile(sim.warehouse, ((size + 9)//10, (size + 9)//10))[:size,:size].copy()
    cells = [(r,c) for r in range(size) for c in range(size) if not grid[r,c]]
    rng = random.Random(seed)
    picks = rng.sample(cells, 10 + 2 * TASK_COUNT + 2)
    starts = picks[:10]
    jobs = [dict(id=f'Task {i+1}', pickup=picks[10+2*i], delivery=picks[11+2*i],
                 priority=1+i%5, release=0 if i<6 else 3 if i<9 else 8)
            for i in range(TASK_COUNT)]
    return grid, starts, jobs, {4:picks[-2],8:picks[-1]}


class ScalingSimulation(DynamicTaskSimulation):
    def __init__(self, size, team, seed):
        if team not in TEAM_SIZES:
            raise ValueError('Unsupported team size')
        self.grid, starts, self.schedule, self.obstacle_schedule = scenario(size, seed)
        self.positions = {f'Robot {i+1:02d}':p for i,p in enumerate(starts[:team])}
        self.history = [self.positions.copy()]
        self.jobs=[]; self.active={n:None for n in self.positions}; self.routes={}; self.events=[]
        self.steps=self.moves=self.waits=self.conflicts=self.planning_calls=0
        self.obstacle=None; self.auto_emergency=False; self.auto_obstacle=False
        self.max_steps=STEP_BUDGET; self.arrival_added=False
        self.accepted=self.rejected=0
        self.release_tasks(); self.dispatch()

    @property
    def done(self):
        return (self.steps>=self.max_steps or self.conflicts>0 or
                (len(self.jobs)==len(self.schedule) and self.delivered==len(self.schedule)))

    def release_tasks(self):
        for j in self.schedule:
            if j['release']==self.steps and not any(x['id']==j['id'] for x in self.jobs):
                self.add_task(j['pickup'],j['delivery'],j['priority'],j['id'])

    def step(self):
        if self.done: return
        self.release_tasks()
        if self.steps in self.obstacle_schedule:
            try:
                self.move_obstacle(self.obstacle_schedule[self.steps]); self.accepted+=1
            except ValueError as exc:
                self.rejected+=1; self.log('Obstacle rejected',str(exc))
        super().step()


def observed_conflicts(history):
    count = 0
    for old,new in zip(history,history[1:]):
        for a,b in combinations(old,2):
            count += int(new[a]==new[b] or (new[a]==old[b] and new[b]==old[a]))
    return count


def run_case(size, team, seed):
    start=perf_counter()
    r=ScalingSimulation(size,team,seed)
    while not r.done: r.step()
    elapsed=perf_counter()-start
    times=[j['completed']-j['arrival'] for j in r.jobs if j['completed'] is not None]
    return {'Grid':f'{size} × {size}','Robots':team,'Seed':seed,'Tasks':TASK_COUNT,
            'Deliveries':r.delivered,'Success (%)':round(100*r.delivered/TASK_COUNT,2),
            'Steps':r.steps,'Moves':r.moves,'Active waits':r.waits,'Planning calls':r.planning_calls,
            'Observed conflicts':observed_conflicts(r.history),'Safety stops':r.conflicts,
            'Obstacle moves accepted':r.accepted,'Obstacle moves rejected':r.rejected,
            'Mean delivery steps':round(sum(times)/len(times),2) if times else None,
            'Deliveries per 100 steps':round(100*r.delivered/max(1,r.steps),2),
            'Compute time (s)':round(elapsed,4),
            'Termination':'All deliveries complete' if r.delivered==TASK_COUNT else 'Safety stop' if r.conflicts else 'Step budget reached'}


def run_benchmark(sizes=MAP_SIZES, seeds=SEEDS):
    return [run_case(size,team,seed) for size in sizes for team in TEAM_SIZES for seed in seeds]


def summarize(rows):
    out=[]
    for grid in dict.fromkeys(r['Grid'] for r in rows):
        for team in TEAM_SIZES:
            group=[r for r in rows if r['Grid']==grid and r['Robots']==team]
            if not group: continue
            item={'Grid':grid,'Robots':team,'Runs':len(group),
                  'Full runs':sum(r['Deliveries']==r['Tasks'] for r in group)}
            for k in ('Success (%)','Steps','Moves','Active waits','Deliveries per 100 steps','Compute time (s)'):
                item[k]=round(sum(r[k] for r in group)/len(group), 4 if k=='Compute time (s)' else 2)
            for k in ('Observed conflicts','Safety stops'):
                item[k]=sum(r[k] for r in group)
            out.append(item)
    return out


def csv_results(rows):
    if not rows: return ''
    buf=io.StringIO(); writer=csv.DictWriter(buf,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    return buf.getvalue()
