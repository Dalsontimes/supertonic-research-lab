import unittest
import numpy as np,torch
from core import parse_style,pack_style,sample_id,fixed_noise,Spectral,to16k,Native
class Tests(unittest.TestCase):
    def test_style(self):
        t=np.zeros((1,50,256),np.float32);d=np.ones((1,8,16),np.float32)
        a,b=parse_style(pack_style(t,d));np.testing.assert_array_equal(a,t);np.testing.assert_array_equal(b,d)
    def test_order(self):
        ids=[f"T{i:03d}" for i in range(1,73)]
        self.assertEqual(set(sample_id(ids,n) for n in range(1,73)),set(ids))
        self.assertEqual([sample_id(ids,n) for n in range(73,145)],[sample_id(ids,n) for n in range(73,145)])
    def test_noise(self):
        a=fixed_noise(73,1.);b=fixed_noise(73,1.);np.testing.assert_array_equal(a,b);self.assertEqual(a.shape,(1,144,15))
    def test_spectrum(self):
        y=torch.randn(1,4410,requires_grad=True);s=Spectral();target=s.stats(torch.randn_like(y))
        loss=s.loss(s.stats(y),target);loss.backward();self.assertTrue(torch.isfinite(y.grad).all())
    def test_resample(self):
        y=torch.randn(1,4410,requires_grad=True);x=to16k(y);self.assertEqual(x.shape,(1,1600));x.square().mean().backward();self.assertTrue(torch.isfinite(y.grad).all())
    def test_cfg_gradient(self):
        # Test the actual Native.render loop on a tiny mock, including functional buffer override.
        class TE(torch.nn.Module):
            def forward(self,ti,a,tm):return a
        class VE(torch.nn.Module):
            def __init__(self):super().__init__();self.register_buffer("k",torch.tensor(1.))
            def forward(self,z,e,a,lm,tm,cs,ts):return z*self.k+e+a
        class Voc(torch.nn.Module):
            def forward(self,z):return z
        from types import SimpleNamespace
        n=Native.__new__(Native);n.model=SimpleNamespace(te=TE(),ve=VE(),voc=Voc())
        n.kbuf={"k":torch.tensor(2.)};n.sv=torch.zeros(1,1,1);n.txt0=torch.zeros(1,1,1)
        n.steps={5:[(torch.tensor([float(i)]),torch.tensor([5.])) for i in range(5)]}
        a=torch.ones(1,1,1,requires_grad=True);z=torch.ones(1,1,1);m=torch.ones_like(z)
        actual=n.render(a,(m,m,m,z),5);actual.sum().backward()
        # In mock, vc=z+2a and vu=2z => z_next=.6z+1.6a.
        expected=1.6*sum(.6**i for i in range(5))
        self.assertAlmostEqual(float(a.grad.item()),expected,places=5)
        self.assertEqual(n.model.ve.k.item(),1.)
if __name__=="__main__":unittest.main()
