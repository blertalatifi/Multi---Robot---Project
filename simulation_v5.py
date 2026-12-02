"""Moving obstacle experiments adapted from original notebook CELL 129/131/152.
No training or mutation of the original model or warehouse.
"""
from copy import deepcopy
from itertools import combinations
import simulation as sim

SCHEDULE = {3:(4,4), 6:(4,5), 9:(5,5), 12:(5,4)}
TRAJECTORY = [(8,8),(7,8),(6,8),(6,7),(5,7),(5,8),(6,8),(7,8),(8,8),(7,8),(6,8),(6,7)]


def coordinated_paths(env):
    """CELL 129: reserve vertices, edges and terminal cells for each robot."""
    reserved, edges, paths = set(), set(), {}
    for name, pos in env.positions.items():
        task = env.assignments[name]
        goal = pos if env.completed[name] else task['delivery'] if env.carrying[name] else task['pickup']
        path = sim.space_time_astar(env.warehouse, tuple(pos), tuple(goal), reserved, edges)
        if path is None:
            return None
        paths[name] = path
        for t, p in enumerate(path):
            reserved.add((*p,t))
            if t: edges.add((path[t-1],p,t-1))
        for t in range(len(path),101): reserved.add((*path[-1],t))
    return paths


class MovingWarehouse:
    """CELL 131: coordinated pickup/delivery, using the recovered original environment."""
    def __init__(self):
        self.env = sim.ProgressRewardEnvironment(sim.warehouse.copy(), sim.robots.copy(), deepcopy(sim.task_assignments), max_steps=100)
        self.env.reset()
        self.paths = {}; self.index = 0; self.previous_goals = None
        self.obstacle = None; self.accepted = 0; self.rejected = 0; self.replans = 0
        self.position_collisions = 0; self.swap_collisions = 0
        self.steps = 0; self.done = False; self.history = [self.positions.copy()]
        self.events = []; self.message = 'Ready'; self.reward = 0.0
        self.protected = {tuple(t[k]) for t in self.env.env.assignments.values() for k in ('pickup','delivery')}

    @property
    def positions(self): return self.env.env.positions
    @property
    def grid(self): return self.env.env.warehouse
    @property
    def completed(self): return self.env.env.completed
    @property
    def carrying(self): return self.env.env.carrying
    @property
    def routes(self): return {n:p[self.index:] for n,p in self.paths.items()}
    @property
    def collisions(self): return self.position_collisions + self.swap_collisions

    def step(self):
        if self.done: return
        k = self.steps
        self.message = f'Step {k+1}'
        if k in SCHEDULE:
            target = SCHEDULE[k]
            reason = ('occupied by robot' if target in self.positions.values() else 'protected pickup/delivery' if target in self.protected else 'static shelf' if sim.warehouse[target] else '')
            if not reason:
                if self.obstacle is not None: self.env.env.remove_obstacle(self.obstacle)
                self.env.env.add_obstacle(target)
                self.obstacle = target; self.accepted += 1; self.paths = {}; self.previous_goals = None
                result = 'Accepted'; reason = 'free cell; replan'
            else:
                self.rejected += 1; result = 'Rejected'
            self.events.append({'Schedule step':k,'Target':str(target),'Result':result,'Reason':reason})
            self.message = f'Schedule {k}: {result} {target} ({reason})'
        phases = tuple((n,'completed' if self.completed[n] else 'delivery' if self.carrying[n] else 'pickup') for n in self.positions)
        if not self.paths or phases != self.previous_goals:
            self.paths = coordinated_paths(self.env.env)
            if self.paths is None:
                self.paths = {}; self.done = True; self.message = 'No safe route available'; return
            self.index = 0; self.previous_goals = phases; self.replans += 1
        old = self.positions.copy()
        action_map = {delta:a for a,delta in sim.actions.items()}
        actions = {}
        for n,path in self.paths.items():
            p = path[min(self.index+1,len(path)-1)]
            delta = (p[0]-old[n][0], p[1]-old[n][1])
            if delta not in action_map:
                self.done = True; self.message = 'Movement diverged from coordinated plan'; return
            actions[n] = action_map[delta]
        _, rewards, done, truncated = self.env.step(actions)
        self.reward += sum(rewards.values()); self.index += 1; self.steps += 1
        new = self.positions.copy(); self.history.append(new)
        for a,b in combinations(new,2):
            self.position_collisions += int(new[a]==new[b])
            self.swap_collisions += int(old[a]==new[b] and old[b]==new[a] and old[a]!=old[b])
        self.done = bool(done or truncated)


class MovingRecovery:
    """CELL 152: Robot 2 navigation only, with other robots at recovered positions.
    The obstacle is a sampled blocked cell, not a continuous physical object.
    Original schedule includes an already blocked shelf at (6,7).
    """
    def __init__(self):
        self.positions = {'Robot 1':(9,8),'Robot 2':(8,9),'Robot 3':(1,6)}
        self.goal = (8,5); self.base_map = sim.warehouse.copy()
        for n,p in self.positions.items():
            if n!='Robot 2': self.base_map[p]=1
        self.grid = self.base_map.copy(); self.obstacle = None
        self.steps = 0; self.replans = 0; self.collisions = 0; self.waits = 0
        self.path_changes = 0; self.previous_path = None; self.routes = {}
        self.history = [self.positions.copy()]; self.events = []; self.done = False
        self.message = 'Ready'; self.reached = False

    def step(self):
        if self.done: return
        current = self.positions['Robot 2']
        self.obstacle = TRAJECTORY[self.steps % len(TRAJECTORY)]
        self.grid = self.base_map.copy(); self.grid[self.obstacle] = 1
        path = sim.astar(self.grid,current,self.goal); self.replans += 1
        self.routes = {'Robot 2':path} if path else {}
        result = 'Move'; next_pos = current
        if not path or len(path)<2:
            self.waits += 1; self.previous_path = None; result = 'Wait: no safe path'
        else:
            next_pos = tuple(path[1])
            if next_pos == self.obstacle:
                self.collisions += 1; self.done = True; self.message = 'Collision predicted; stopped'; return
            if self.previous_path is not None and next_pos != self.previous_path[0]: self.path_changes += 1
            self.previous_path = [tuple(p) for p in path[2:]]
            self.positions['Robot 2'] = next_pos
            self.routes = {'Robot 2':path[1:]}
        self.steps += 1; self.history.append(self.positions.copy())
        self.events.append({'Step':self.steps,'Obstacle':str(self.obstacle),'Robot 2':str(next_pos),'Result':result})
        self.message = f'{current} → {next_pos} | obstacle {self.obstacle}'
        self.reached = next_pos == self.goal; self.done = self.reached or self.steps>=40
