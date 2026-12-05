"""Regression tests for the new online task dispatch module."""
import unittest
from itertools import combinations
from dynamic_tasks import DynamicTaskSimulation
import simulation as sim

class DynamicTests(unittest.TestCase):
    def finish(self,r):
        while not r.done:r.step()
        return r

    def test_automatic_emergency_delivery(self):
        r=self.finish(DynamicTaskSimulation())
        self.assertEqual((r.delivered,len(r.jobs),r.steps,r.conflicts),(4,4,27,0))
        j=r.jobs[-1]
        self.assertEqual((j['arrival'],j['assigned'],j['picked'],j['completed']),(3,12,15,27))
        self.assertEqual(j['robot'],'Robot 2')

    def test_safety_and_lifecycle(self):
        r=DynamicTaskSimulation()
        while not r.done:
            old=r.positions.copy();r.step()
            for a,b in combinations(old,2):
                self.assertNotEqual(r.positions[a],r.positions[b])
                self.assertFalse(r.positions[a]==old[b] and r.positions[b]==old[a])
            for n,p in r.positions.items():
                self.assertEqual(r.grid[p],0)
                self.assertLessEqual(sim.heuristic(old[n],p),1)
        for j in r.jobs:
            self.assertLessEqual(j['arrival'],j['assigned'])
            self.assertLessEqual(j['assigned'],j['picked'])
            self.assertLessEqual(j['picked'],j['completed'])
            self.assertEqual(r.history[j['picked']][j['robot']],j['pickup'])
            self.assertEqual(r.history[j['completed']][j['robot']],j['delivery'])

    def test_priority_queue_and_busy_robots(self):
        r=DynamicTaskSimulation(False,False)
        r.step()
        r.add_task((7,3),(9,9),1,'Low')
        r.add_task((7,3),(9,9),5,'Urgent')
        r.dispatch()
        self.assertEqual(r.pending,2)
        while r.jobs[-1]['assigned'] is None and not r.done:r.step()
        self.assertEqual(r.jobs[-1]['robot'],'Robot 2')
        self.assertIsNone(r.jobs[-2]['assigned'])

    def test_invalid_inputs(self):
        r=DynamicTaskSimulation()
        for pickup,delivery,priority in [((2,2),(9,9),5),((10,0),(9,9),5),((0,1),(0,1),5),((0,1),(0,2),6)]:
            with self.assertRaises(ValueError):r.add_task(pickup,delivery,priority)
        for target in [(0,0),(1,1),(2,2),(7,3)]:
            with self.assertRaises(ValueError):r.move_obstacle(target)
        self.assertEqual(len(r.jobs),3)

    def test_moving_obstacle(self):
        r=DynamicTaskSimulation(False,False)
        r.move_obstacle((4,4));r.move_obstacle((5,4))
        self.assertEqual((r.grid[4,4],r.grid[5,4]),(0,1))
        self.assertEqual(sim.warehouse[5,4],0)
        self.finish(r)
        self.assertEqual((r.delivered,r.conflicts),(3,0))

    def test_manual_task_after_start(self):
        r=DynamicTaskSimulation(False,False)
        for _ in range(5):r.step()
        r.add_task((7,3),(9,9),5)
        self.finish(r)
        self.assertEqual((r.delivered,len(r.jobs),r.conflicts),(4,4,0))
        self.assertEqual(r.jobs[-1]['arrival'],5)

    def test_step_limit(self):
        r=self.finish(DynamicTaskSimulation(False,False,max_steps=2))
        self.assertEqual(r.steps,2)
        self.assertLess(r.delivered,len(r.jobs))
        with self.assertRaises(ValueError):r.add_task((7,3),(9,9))

if __name__=='__main__':unittest.main(verbosity=2)
