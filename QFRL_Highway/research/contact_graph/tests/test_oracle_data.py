import sys
from pathlib import Path
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from model import Config, Node, Arrival, Simulation
from oracle_data import example, collect_scene
class OracleTests(unittest.TestCase):
    def test_single_local_candidate(self):
        cfg=Config(n_vehicles=1,duration=.2)
        a=Node(0,"vehicle",0,0,2e9)
        sim=Simulation(cfg,(a,),(),"queue")
        r=example(sim,Arrival(0,0,0,100_000,1000,.2),0)
        self.assertEqual(r["x"].shape,(1,7))
        self.assertEqual(r["candidate"].tolist(),[True])
        self.assertEqual(r["success"].tolist(),[1.])
        self.assertEqual(len(sim.active),0)
    def test_oracle_labels_infeasible_contact(self):
        cfg=Config(n_vehicles=2,duration=.2)
        a=Node(0,"vehicle",0,0,3e9)
        b=Node(1,"vehicle",119,20,3e9)
        sim=Simulation(cfg,(a,b),(),"queue")
        r=example(sim,Arrival(0,0,0,100_000,1000,.5),0)
        self.assertEqual(r["candidate"].tolist(),[True,True])
        self.assertEqual(r["success"].tolist(),[1.,0.])
        self.assertEqual(len(sim.active),0)
    def test_sampling_and_finite_inputs(self):
        rows=collect_scene(Config(n_vehicles=8,duration=1,arrival_rate=4),123,5)
        self.assertEqual(len(rows),5)
        for r in rows:
            self.assertTrue(np.isfinite(r["x"]).all())
            self.assertTrue(np.isfinite(r["edge"]).all())
            self.assertTrue(r["candidate"][r["ego"]])
            self.assertEqual(r["scene_seed"],123)
if __name__=="__main__": unittest.main()
