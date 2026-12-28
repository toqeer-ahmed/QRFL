"""Remote neural preflight. Skips explicitly when PyTorch is unavailable locally."""
import sys
from pathlib import Path
import unittest
import importlib.util
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
HAS_TORCH=importlib.util.find_spec("torch") is not None
if HAS_TORCH:
    import torch
    import numpy as np
    from graph_pilot import GraphModel,PairMLP,matched_width,count,collate,masked_loss,train_epoch,evaluate
    from model import Config,Node,Arrival,Simulation
    from oracle_data import example
@unittest.skipUnless(HAS_TORCH,"PyTorch not installed (remote preflight required)")
class NeuralTests(unittest.TestCase):
    def data(self):
        cfg=Config(n_vehicles=2,duration=.2)
        a,b=Node(0,"vehicle",0,0,3e9),Node(1,"vehicle",119,20,3e9)
        return example(Simulation(cfg,(a,b),(),"queue"),Arrival(0,0,0,100000,1000,.5),0)
    def test_finite_gradients_and_equivariance(self):
        row=self.data()
        for model in [GraphModel(),PairMLP(matched_width())]:
            model.eval()
            x,a,e,c,y,d,ego,t=collate([row],"cpu")
            out=model(x,a,e,ego,t)
            self.assertEqual(out.shape,(1,2))
            loss=masked_loss(out,c,y);loss.backward()
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))
            perm=torch.tensor([1,0])
            new=model(x[:,perm],a[:,perm][:,:,perm],e[:,perm][:,:,perm],1-ego,t)
            self.assertTrue(torch.allclose(new,out[:,perm],atol=1e-5))
        self.assertLess(abs(count(PairMLP(matched_width()))-count(GraphModel()))/count(GraphModel()),.1)
    def test_training_and_eval(self):
        row=self.data(); model=GraphModel()
        opt=torch.optim.Adam(model.parameters(),lr=1e-3)
        train_epoch(model,[row,row],opt,"cpu")
        report=evaluate(model,[row],"cpu")
        self.assertTrue(np.isfinite(report["loss"]))
        self.assertEqual(report["oracle_success"],1.)
if __name__=="__main__": unittest.main()
