import csv
import io
import unittest
from itertools import combinations
import numpy as np
import simulation as sim
from scalability import (ScalingSimulation, MAP_SIZES, TEAM_SIZES, SEEDS,
                         TASK_COUNT, STEP_BUDGET, scenario, run_benchmark,
                         summarize, csv_results, observed_conflicts)


class ScalingTests(unittest.TestCase):
    def test_matched_workload(self):
        for size in MAP_SIZES:
            grid, starts, jobs, obstacles = scenario(size, SEEDS[0])
            self.assertEqual(grid.shape,(size,size))
            self.assertEqual(len(set(starts)),10)
            for team in TEAM_SIZES:
                r=ScalingSimulation(size,team,SEEDS[0])
                self.assertEqual(list(r.positions.values()),starts[:team])
                self.assertEqual(r.schedule,jobs)
                self.assertEqual(r.obstacle_schedule,obstacles)
                self.assertTrue(np.array_equal(r.grid,grid))

    def test_lifecycle_and_safety(self):
        for size in MAP_SIZES:
            for team in TEAM_SIZES:
                r=ScalingSimulation(size,team,SEEDS[0])
                while not r.done:
                    old=r.positions.copy();r.step()
                    for a,b in combinations(old,2):
                        self.assertNotEqual(r.positions[a],r.positions[b])
                        self.assertFalse(r.positions[a]==old[b] and r.positions[b]==old[a])
                    for n,p in r.positions.items():
                        self.assertEqual(r.grid[p],0)
                        self.assertLessEqual(sim.heuristic(old[n],p),1)
                self.assertEqual(r.delivered,TASK_COUNT)
                self.assertLessEqual(r.steps,STEP_BUDGET)
                self.assertEqual(observed_conflicts(r.history),0)
                self.assertEqual(r.conflicts,0)
                self.assertEqual(r.accepted+r.rejected,2)
                for j in r.jobs:
                    self.assertLessEqual(j['arrival'],j['assigned'])
                    self.assertLessEqual(j['assigned'],j['picked'])
                    self.assertLessEqual(j['picked'],j['completed'])
                    self.assertEqual(r.history[j['picked']][j['robot']],j['pickup'])
                    self.assertEqual(r.history[j['completed']][j['robot']],j['delivery'])

    def test_all_cases_and_csv(self):
        original=sim.warehouse.copy(); positions=sim.robots.copy()
        rows=run_benchmark(); summary=summarize(rows)
        self.assertEqual(len(rows),27)
        self.assertEqual(len(summary),9)
        self.assertTrue(all(r['Deliveries']==TASK_COUNT and r['Observed conflicts']==0 for r in rows))
        self.assertTrue(all(r['Compute time (s)']>=0 for r in rows))
        self.assertEqual(len(list(csv.DictReader(io.StringIO(csv_results(rows))))),27)
        self.assertTrue(np.array_equal(original,sim.warehouse))
        self.assertEqual(positions,sim.robots)

    def test_reproducibility(self):
        a=run_benchmark((10,),(7,)); b=run_benchmark((10,),(7,))
        for row in a+b: row.pop('Compute time (s)')
        self.assertEqual(a,b)

if __name__=='__main__':unittest.main(verbosity=2)
