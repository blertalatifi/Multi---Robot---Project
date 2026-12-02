"""Matched deterministic pickup-and-delivery benchmark (V6).
New experiment built from the original recovered environment and V3/V5 logic.
No training or modification of weights. A* uses coordinated space-time paths.
"""
from copy import deepcopy
from pathlib import Path
import csv
import io
import simulation as sim
from simulation_v3 import HybridSimulation
from simulation_v5 import coordinated_paths

BUDGET = 110
LABELS = ('Coordinated A*', 'MADQN (110 steps)', 'Hybrid MADQN + A*', 'MADQN (100-step reference)')

class CoordinatedBaseline:
    """Static-map delivery baseline using CELL 129 planning, not visual demo."""
    def __init__(self):
        self.env = sim.ProgressRewardEnvironment(sim.warehouse.copy(), sim.robots.copy(), deepcopy(sim.task_assignments), max_steps=BUDGET)
        self.env.reset()
        self.paths = {}; self.phase = None; self.index = 0
        self.done = False; self.collisions = 0; self.reward = 0.0
        self.history = [self.positions.copy()]; self.message = 'Ready'
    @property
    def positions(self): return self.env.env.positions
    @property
    def completed(self): return self.env.env.completed
    @property
    def steps(self): return self.env.current_step
    def step(self):
        if self.done: return
        env = self.env.env
        phase = tuple((n, env.carrying[n], env.completed[n]) for n in self.positions)
        if not self.paths or phase != self.phase:
            self.paths = coordinated_paths(env)
            self.phase = phase; self.index = 0
            if self.paths is None:
                self.done = True; self.message = 'No coordinated route'; return
        before = self.positions.copy()
        inverse = {v:k for k,v in sim.actions.items()}
        actions = {}
        for n,p in self.paths.items():
            target = p[min(self.index+1,len(p)-1)]
            delta = (target[0]-before[n][0],target[1]-before[n][1])
            if delta not in inverse:
                self.done = True; self.message = 'Diverged from path'; return
            actions[n] = inverse[delta]
        _, rewards, done, truncated = self.env.step(actions)
        self.reward += sum(rewards.values()); self.index += 1
        self.history.append(self.positions.copy())
        self.collisions += sim.collision_count(before,self.positions)
        self.done = bool(done or truncated)

def run_benchmark(model):
    """Fresh runs; first three share overall 110-step ceiling, fourth is reference."""
    results = []
    for label in LABELS:
        if label == LABELS[0]: run = CoordinatedBaseline()
        elif label == LABELS[2]: run = HybridSimulation(model)
        else:
            run = sim.MADQNSimulation(model)
            if label == LABELS[1]: run.env.max_steps = BUDGET
        limit = 100 if label == LABELS[3] else BUDGET
        for _ in range(limit):
            if run.done: break
            run.step()
        delivered = sum(bool(x) for x in run.completed.values())
        movement = sum(abs(a[n][0]-b[n][0])+abs(a[n][1]-b[n][1]) for a,b in zip(run.history,run.history[1:]) for n in a)
        results.append({'Algorithm':label,'Deliveries':delivered,'Tasks':len(run.completed),'Success (%)':round(100*delivered/len(run.completed),2),'Steps':run.steps,'Step budget':limit,'Robot moves':movement,'Observed conflicts':run.collisions,'Reward':round(float(run.reward),2),'Termination':'All deliveries complete' if delivered==len(run.completed) else ('Step budget reached' if run.steps>=limit else 'Stopped before budget'),'Recovery steps':getattr(run,'recovery_steps',0)})
    return results

def csv_results(rows):
    f = io.StringIO(newline=''); writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows); return f.getvalue()

if __name__ == '__main__':
    model = sim.load_saved_model(Path(__file__).resolve().parent / 'madqn_final_model.pth')
    print(csv_results(run_benchmark(model)))
