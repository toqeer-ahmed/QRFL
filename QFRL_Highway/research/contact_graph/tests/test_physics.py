import math
import sys
from pathlib import Path
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from model import Config, Node, Arrival, Simulation, contact_duration, graph_snapshot, make_scenario, link

class PhysicsTests(unittest.TestCase):
    def test_contact(self):
        self.assertAlmostEqual(contact_duration(-300, 120/3.6, 300),18)
        self.assertAlmostEqual(contact_duration(40,5/3.6,100),43.2)
        self.assertAlmostEqual(contact_duration(40,-5/3.6,100),100.8)
        self.assertEqual(contact_duration(301,-1,300),0)
        self.assertTrue(math.isinf(contact_duration(20,0,100)))
        self.assertEqual(contact_duration(100,1,100),0)
    def test_rate_changes_and_graph_edges(self):
        cfg=Config(n_vehicles=2)
        a,b=Node(0,"vehicle",0,30,3e9),Node(1,"vehicle",100,40,3e9)
        self.assertGreater(link(a,b,0,cfg)[2],link(a,b,1,cfg)[2])
        g=graph_snapshot((a,b),0,{},cfg)
        self.assertEqual(g["edge_index"].shape,(2,2))
        self.assertEqual(graph_snapshot((a,b),3,{},cfg)["edge_index"].shape,(2,0))
        rev=graph_snapshot((b,a),0,{},cfg)
        self.assertTrue(np.allclose(g["x"],rev["x"][::-1]))
        self.assertTrue(np.allclose(g["edge_attr"],rev["edge_attr"][::-1]))
    def test_capacity_and_deadline(self):
        cfg=Config(n_vehicles=1,duration=0.2)
        a=Node(0,"vehicle",0,0,1e9)
        arrivals=tuple(Arrival(i,0,0,100000,1000,.2) for i in range(4))
        s=Simulation(cfg,(a,),arrivals,"local"); r=s.run()
        self.assertEqual(r["completed_tasks"],2)
        self.assertEqual(r["deadline_drops"],2)
        self.assertEqual(r["completed_bits"],200000)
        self.assertAlmostEqual(r["cpu_energy_j"],0.02)
        self.assertEqual(r["pending_tasks"],0)
    def test_contact_loss_not_counted_as_completion(self):
        cfg=Config(n_vehicles=2,duration=.2)
        a=Node(0,"vehicle",0,0,3e9)
        b=Node(1,"vehicle",119,20,3e9)
        arr=(Arrival(0,0,0,100000,1000,0.5),)
        near=Simulation(cfg,(a,b),arr,"nearest").run()
        safe=Simulation(cfg,(a,b),arr,"contact").run()
        self.assertEqual(near["contact_drops"],1)
        self.assertEqual(near["completed_bits"],0)
        self.assertEqual(safe["completed_tasks"],1)
    def test_return_and_queue_accounting(self):
        cfg=Config(n_vehicles=1,duration=.2)
        a,b=Node(0,"vehicle",0,0,1e9),Node(1,"rsu",1,0,9e9)
        arr=(Arrival(0,0,0,100000,1000,.5),)
        s=Simulation(cfg,(a,b),arr,"nearest"); r=s.run()
        self.assertEqual(r["completed_tasks"],1)
        self.assertGreaterEqual(r["mean_completed_latency_s"],3*cfg.dt-1e-8)
        self.assertAlmostEqual(s.tx_bits,102000)
    def test_reproducible_and_paired(self):
        cfg=Config(n_vehicles=8,duration=1)
        a,b=make_scenario(cfg,42); c,d=make_scenario(cfg,42)
        self.assertEqual((a,b),(c,d))
        r1=Simulation(cfg,a,b,"queue").run(); r2=Simulation(cfg,c,d,"queue").run()
        self.assertEqual(r1,r2)
        self.assertEqual(r1["generated_tasks"],len(b))
        self.assertEqual(r1["generated_bits"],sum(x.bits for x in b))

if __name__=="__main__": unittest.main()
