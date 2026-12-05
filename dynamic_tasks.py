"""New online dispatch experiment: priority auction + conservative A* execution.
Uses the original warehouse, initial tasks and starts; does not run MADQN.
Each tick blocks all other current robot cells and previously reserved next
cells. This deliberately forbids following into a cell vacated in that tick.
It is safe for discrete vertex/edge-swap conflicts, not a complete MAPF solver.
"""
from copy import deepcopy
from itertools import combinations
import simulation as sim
from simulation_v4 import EMERGENCY_TASK


class DynamicTaskSimulation:
    def __init__(self, auto_emergency=True, auto_obstacle=True, max_steps=150):
        self.grid = sim.warehouse.copy()
        self.positions = sim.robots.copy()
        self.history = [self.positions.copy()]
        self.jobs = []
        self.active = {n: None for n in self.positions}
        self.routes = {}
        self.events = []
        self.steps = self.moves = self.waits = self.conflicts = 0
        self.planning_calls = 0
        self.obstacle = None
        self.auto_emergency = auto_emergency
        self.auto_obstacle = auto_obstacle
        self.max_steps = max_steps
        self.arrival_added = False
        for task in deepcopy(sim.tasks):
            self.add_task(task['pickup'], task['delivery'], task['priority'], task['id'])
        self.dispatch()

    @property
    def delivered(self):
        return sum(j['status'] == 'Delivered' for j in self.jobs)

    @property
    def pending(self):
        return sum(j['status'] == 'Queued' for j in self.jobs)

    @property
    def done(self):
        return self.steps >= self.max_steps or self.conflicts > 0 or (
            self.delivered == len(self.jobs) and (not self.auto_emergency or self.arrival_added))

    def log(self, event, detail):
        self.events.append({'Step': self.steps, 'Event': event, 'Detail': detail})

    def valid(self, p):
        return len(p) == 2 and all(isinstance(v, int) for v in p) and all(0 <= p[i] < self.grid.shape[i] for i in (0,1)) and not self.grid[p]

    def add_task(self, pickup, delivery, priority=5, name=None):
        pickup, delivery = tuple(pickup), tuple(delivery)
        if self.steps >= self.max_steps or self.conflicts:
            raise ValueError('Run has stopped; reset before adding another task.')
        if not self.valid(pickup) or not self.valid(delivery) or pickup == delivery:
            raise ValueError('Choose two distinct free cells within the warehouse.')
        if not isinstance(priority, int) or not 1 <= priority <= 5:
            raise ValueError('Priority must be between 1 and 5.')
        if sim.astar(self.grid, pickup, delivery) is None:
            raise ValueError('No route between pickup and delivery.')
        name = name or f'Task {len(self.jobs)+1}'
        if any(j['id'] == name for j in self.jobs):
            raise ValueError('Task name already exists.')
        self.jobs.append(dict(id=name, pickup=pickup, delivery=delivery, priority=priority,
                              arrival=self.steps, status='Queued', robot=None, assigned=None,
                              picked=None, completed=None))
        self.log('Task arrived', f'{name} | priority {priority} | {pickup} → {delivery}')
        return name

    def move_obstacle(self, target):
        if self.steps >= self.max_steps or self.conflicts:
            raise ValueError('Run has stopped; reset first.')
        target = tuple(target)
        protected = {j[k] for j in self.jobs if j['status'] != 'Delivered' for k in ('pickup','delivery')}
        if self.auto_emergency and not self.arrival_added:
            protected.update(EMERGENCY_TASK[k] for k in ('pickup','delivery'))
        if target == self.obstacle:
            raise ValueError('Obstacle already occupies that cell.')
        if not self.valid(target) or target in self.positions.values() or target in protected:
            raise ValueError('Obstacle must be on a free cell, away from robots and unfinished task endpoints.')
        if self.obstacle is not None:
            self.grid[self.obstacle] = 0
        self.grid[target] = 1
        self.obstacle = target
        self.routes = {}  # previous plans are no longer valid
        self.log('Obstacle moved', str(target))

    def dispatch(self):
        """Highest priority first, then FIFO. Busy robots cannot bid.
        Bids use A* pickup length and require a map route to delivery.
        Robot occupancy is handled during actual motion, not bidding.
        """
        free = {n for n,j in self.active.items() if j is None}
        for job in sorted((j for j in self.jobs if j['status']=='Queued'), key=lambda j: (-j['priority'], j['arrival'])):
            if not free: break
            bids = {}
            if sim.astar(self.grid, job['pickup'], job['delivery']) is not None:
                for n in sorted(free):
                    path = sim.astar(self.grid, self.positions[n], job['pickup'])
                    if path is not None: bids[n] = len(path)-1
            if not bids: continue
            winner = min(bids, key=lambda n: (bids[n], n))
            self.active[winner] = job
            job.update(status='Assigned', robot=winner, assigned=self.steps)
            free.remove(winner)
            self.log('Auction assigned', f"{job['id']} → {winner}; bids {bids}")

    def _advance_phase(self, n, tick):
        job = self.active[n]
        if job is None: return
        if job['status']=='Assigned' and self.positions[n]==job['pickup']:
            job.update(status='Carrying', picked=tick)
            self.log('Pickup', f"{n}: {job['id']}")
        if job['status']=='Carrying' and self.positions[n]==job['delivery']:
            job.update(status='Delivered', completed=tick)
            self.active[n]=None
            self.log('Delivered', f"{n}: {job['id']}")

    def step(self):
        if self.done: return
        if self.auto_emergency and self.steps == 3 and not self.arrival_added:
            t = EMERGENCY_TASK
            self.add_task(t['pickup'], t['delivery'], t['priority'], t['id'])
            self.arrival_added = True
        if self.auto_obstacle and self.steps in (4, 8):
            target = {4:(4,4),8:(5,4)}[self.steps]
            try: self.move_obstacle(target)
            except ValueError as exc: self.log('Obstacle rejected', f'{target}: {exc}')
        self.dispatch()
        for n in self.positions: self._advance_phase(n, self.steps)
        old = self.positions.copy()
        nxt = old.copy()
        reserved = set()
        self.routes = {}
        # Priority applies to both the auction and next-cell reservation.
        order = sorted(self.positions, key=lambda n: (-(self.active[n]['priority'] if self.active[n] else 0), n))
        for n in order:
            job = self.active[n]
            if job is None: continue
            blocked = self.grid.copy()
            for other,p in old.items():
                if n!=other: blocked[p]=1
            for p in reserved: blocked[p]=1
            goal = job['delivery'] if job['status']=='Carrying' else job['pickup']
            self.planning_calls += 1
            route = sim.astar(blocked, old[n], goal)
            if route and len(route)>1:
                nxt[n] = route[1]
                self.routes[n] = route[1:]
            else:
                self.waits += 1
            reserved.add(nxt[n])
        # Defensive invariant: reject invalid simultaneous transitions.
        bad = any(nxt[a]==nxt[b] or (nxt[a]==old[b] and nxt[b]==old[a]) for a,b in combinations(old,2))
        bad = bad or any(not self.valid(p) or sim.heuristic(old[n],p)>1 for n,p in nxt.items())
        if bad:
            self.log('Safety stop', 'Invalid proposed transition; not executed.')
            self.conflicts += 1
            return
        self.positions = nxt
        self.moves += sum(sim.heuristic(old[n],p) for n,p in nxt.items())
        self.steps += 1
        self.history.append(nxt.copy())
        for n in self.positions: self._advance_phase(n, self.steps)
