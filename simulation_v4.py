"""Notebook CELL 106, 137, 140 auction experiments; no training."""
from copy import deepcopy
import simulation as sim
STANDARD_POSITIONS = {'Robot 1': (0,0), 'Robot 2': (0,9), 'Robot 3': (9,0)}
STANDARD_TASKS = [dict(id='Task 1',pickup=(1,1),delivery=(9,8),priority=2),dict(id='Task 2',pickup=(1,8),delivery=(8,5),priority=3),dict(id='Task 3',pickup=(8,1),delivery=(1,6),priority=1)]
EMERGENCY_POSITIONS = {'Robot 1': (2,2), 'Robot 2': (5,5), 'Robot 3': (8,2)}
FINISHED_POSITIONS = {'Robot 1': (9,8), 'Robot 2': (8,5), 'Robot 3': (1,6)}
EMERGENCY_TASK = dict(id='EmergencyTask',pickup=(7,3),delivery=(9,9),priority=5)

def auction(positions,tasks,busy=()):
    available=set(positions)-set(busy)
    rounds,assignments=[],{}
    for task in sorted(deepcopy(tasks),key=lambda t:-t['priority']):
        bids={n:sim.heuristic(positions[n],task['pickup']) for n in sorted(available)}
        winner=min(bids,key=lambda n:(bids[n],n)) if bids else None
        rounds.append(dict(task=task,bids=bids,winner=winner))
        if winner is not None:
            assignments[winner]=task
            available.remove(winner)
    return rounds,assignments

def safe_emergency(positions,task,grid):
    candidates={}
    for name,pos in positions.items():
        blocked=grid.copy()
        for other,p in positions.items():
            if other!=name: blocked[p]=1
        if blocked[pos] or blocked[task['pickup']] or blocked[task['delivery']]: continue
        p1=sim.astar(blocked,pos,task['pickup'])
        p2=sim.astar(blocked,task['pickup'],task['delivery'])
        if p1 is None or p2 is None: continue
        route=p1+p2[1:]
        others={p for n,p in positions.items() if n!=name}
        if (route[0]==pos and route[-1]==task['delivery'] and task['pickup'] in route and all(not grid[p] and p not in others for p in route) and all(sim.heuristic(a,b)==1 for a,b in zip(route,route[1:]))):
            candidates[name]=dict(bid=len(p1)-1,route=route)
    bids={n:v['bid'] for n,v in candidates.items()}
    winner=min(bids,key=lambda n:(bids[n],n)) if bids else None
    return dict(task=deepcopy(task),bids=bids,winner=winner),candidates
