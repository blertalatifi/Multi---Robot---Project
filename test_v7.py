"""Regression tests for the supplied deterministic research scenarios.
Run: python test_v7.py. No model training and no notebook execution.
"""
import unittest
import json
import hashlib
from pathlib import Path
import simulation as sim
import simulation_v4 as auction
import simulation_v5 as moving
import benchmark_v6 as benchmark
from simulation_v3 import HybridSimulation

ROOT = Path(__file__).resolve().parent
MODEL = ROOT / 'madqn_final_model.pth'
NOTEBOOK = ROOT / 'MultiRobot_Project_Cell196.ipynb'

def finish(run, limit):
    for _ in range(limit):
        if run.done: break
        run.step()
    return run

class RegressionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.original = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in (MODEL, NOTEBOOK)}
        cls.model = sim.load_saved_model(MODEL)

    @classmethod
    def tearDownClass(cls):
        for path, expected in cls.original.items():
            if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
                raise AssertionError(f'Original asset changed: {path.name}')

    def test_navigation(self):
        r = finish(sim.VisualSimulation(), 100)
        self.assertEqual((sum(r.completed.values()),r.steps,r.collisions),(3,17,0))

    def test_added_obstacle(self):
        r = sim.VisualSimulation()
        self.assertTrue(r.add_obstacle((0,4)))
        self.assertFalse(r.add_obstacle((0,0)))
        finish(r,100)
        self.assertEqual((sum(r.completed.values()),r.steps,r.collisions),(3,17,0))

    def test_madqn(self):
        r = finish(sim.MADQNSimulation(self.model),100)
        self.assertEqual((sum(r.completed.values()),r.steps,r.collisions),(2,100,0))
        self.assertAlmostEqual(r.reward,-300)

    def test_hybrid(self):
        r = finish(HybridSimulation(self.model),110)
        self.assertEqual((sum(r.completed.values()),r.steps,r.recovery_steps,r.collisions),(3,110,10,0))
        self.assertAlmostEqual(r.reward,-262)

    def test_standard_auction(self):
        rounds, assigned = auction.auction(auction.STANDARD_POSITIONS,auction.STANDARD_TASKS)
        self.assertEqual([r['winner'] for r in rounds],['Robot 2','Robot 1','Robot 3'])
        self.assertEqual(len(assigned),3)

    def test_urgent_auction(self):
        rounds,_ = auction.auction(auction.EMERGENCY_POSITIONS,[auction.EMERGENCY_TASK],['Robot 2'])
        self.assertEqual(rounds[0]['winner'],'Robot 3')
        self.assertNotIn('Robot 2',rounds[0]['bids'])

    def test_emergency_route(self):
        result,candidates = auction.safe_emergency(auction.FINISHED_POSITIONS,auction.EMERGENCY_TASK,sim.warehouse)
        self.assertEqual(result['winner'],'Robot 2')
        route = candidates['Robot 2']['route']
        self.assertEqual(len(route)-1,15)
        self.assertIn(auction.EMERGENCY_TASK['pickup'],route)
        self.assertEqual(route[-1],auction.EMERGENCY_TASK['delivery'])
        self.assertTrue(all(not sim.warehouse[p] for p in route))

    def test_moving_warehouse(self):
        r = finish(moving.MovingWarehouse(),100)
        self.assertEqual((sum(r.completed.values()),r.steps,r.replans,r.collisions,r.accepted,r.rejected),(3,17,5,0,2,2))

    def test_moving_recovery(self):
        r = finish(moving.MovingRecovery(),40)
        self.assertTrue(r.reached)
        self.assertEqual((r.steps,r.path_changes,r.collisions),(12,3,0))

    def test_benchmark_and_csv(self):
        rows = benchmark.run_benchmark(self.model)
        actual = [(r['Deliveries'],r['Steps'],r['Robot moves'],r['Observed conflicts'],r['Reward']) for r in rows]
        self.assertEqual(actual,[(3,17,43,0,379),(2,110,141,0,-370),(3,110,141,0,-262),(2,100,131,0,-300)])
        import csv,io
        data=list(csv.DictReader(io.StringIO(benchmark.csv_results(rows))))
        self.assertEqual(len(data),4)
        self.assertEqual(data[2]['Recovery steps'],'10')

    def test_notebook_archive(self):
        cells=json.loads(NOTEBOOK.read_text(encoding='utf-8'))['cells']
        self.assertEqual(len(cells),259)
        html=sum(any('text/html' in o.get('data',{}) for o in c.get('outputs',[])) for c in cells)
        self.assertEqual(html,12)

if __name__ == '__main__':
    unittest.main(verbosity=2)
