import hashlib
import tempfile
import unittest
from pathlib import Path
import madqn_optimization as opt
import simulation as sim

class OptimizationTests(unittest.TestCase):
    def test_original_reference(self):
        row=opt.evaluate(sim.load_saved_model(opt.ORIGINAL))
        self.assertEqual((row['Deliveries'],row['Steps'],row['Reward']),(2,110,-370.0))
    def test_saved_candidate(self):
        row=opt.evaluate(sim.load_saved_model(opt.CANDIDATE))
        self.assertEqual((row['Deliveries'],row['Steps'],row['Observed conflicts']),(3,17,0))
    def test_matched_holdouts(self):
        rows=opt.compare(); self.assertEqual(len(rows),10)
        self.assertEqual([r['Scenario'] for r in rows[:5]],[r['Scenario'] for r in rows[5:]])
        self.assertEqual(sum(r['Deliveries'] for r in rows[1:5]),1)
        self.assertEqual(sum(r['Deliveries'] for r in rows[6:]),5)
        self.assertTrue(all(r['Observed conflicts']==0 for r in rows))
        self.assertEqual(len(opt.csv_results(rows).splitlines()),11)
    def test_training_writes_separate_files(self):
        before=hashlib.sha256(opt.ORIGINAL.read_bytes()).hexdigest()
        with tempfile.TemporaryDirectory() as d:
            p=Path(d); opt.train(episodes=1, candidate_path=p/'test.pth',history_path=p/'history.json')
            self.assertTrue((p/'test.pth').is_file() and (p/'history.json').is_file())
        self.assertEqual(before,hashlib.sha256(opt.ORIGINAL.read_bytes()).hexdigest())
    def test_refuses_overwrite_original(self):
        with self.assertRaises(ValueError): opt.train(1,candidate_path=opt.ORIGINAL)

if __name__=='__main__': unittest.main(verbosity=2)
