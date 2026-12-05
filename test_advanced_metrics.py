import unittest
import advanced_metrics as m

class AdvancedMetricsTests(unittest.TestCase):
    def test_matched_comparison(self):
        rows=m.run_comparison(2)
        self.assertEqual([(r['Deliveries'],r['Steps'],r['Robot moves']) for r in rows],[(3,17,43),(2,110,141),(3,110,141),(3,17,49)])
        self.assertTrue(all(r['Observed conflict pairs']==0 and r['Median compute (s)']>=0 for r in rows))
        self.assertEqual(len(m.csv_results(rows).splitlines()),5)
    def test_conflict_pair_detection(self):
        old={'a':(0,0),'b':(0,2)}
        self.assertEqual(m.conflict_pairs(old,{'a':(0,1),'b':(0,1)}),{('a','b')})
        old={'a':(0,0),'b':(0,1)}
        self.assertEqual(m.conflict_pairs(old,{'a':(0,1),'b':(0,0)}),{('a','b')})
        self.assertEqual(m.conflict_pairs(old,old),set())
    def test_original_dynamic(self):
        t,j,trace=m.dynamic_diagnostics()
        self.assertEqual((t['Deliveries'],t['Steps'],t['Moves'],t['Observed conflict pairs']),(4,27,58,0))
        self.assertEqual((j[-1]['Queue wait'],j[-1]['Delivery latency']),(9,24))
        self.assertEqual(len(trace),27)
    def test_contention(self):
        t,j,trace=m.dynamic_diagnostics(True)
        self.assertEqual(t['Deliveries'],3)
        self.assertEqual(t['Observed conflict pairs'],0)
        self.assertGreater(t['Proposal pairs not realized'],0)

if __name__=='__main__': unittest.main(verbosity=2)
