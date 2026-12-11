import tempfile
import unittest
from pathlib import Path
import json
import torch
from train import FIT, DEV, TEST, order_at, spectra, spectral_loss, wl_loss, read_style, save_style, read_prompts, optimizer_for

class TrainerTests(unittest.TestCase):
    def test_split(self):
        self.assertEqual((len(FIT),len(DEV),len(TEST)),(72,8,20))
        self.assertEqual(len(set(FIT+DEV+TEST)),100)
    def test_epoch(self):
        self.assertEqual(set(order_at(i,1701) for i in range(1,73)),set(FIT))
        self.assertEqual(order_at(1,1701),order_at(1,1701))
        self.assertEqual(set(order_at(i,1701) for i in range(73,145)),set(FIT))
    def test_losses_and_gradient(self):
        t=torch.arange(8192)/44100
        a=torch.sin(2*torch.pi*220*t).unsqueeze(0).requires_grad_(True)
        b=torch.sin(2*torch.pi*330*t).unsqueeze(0)
        loss=spectral_loss(spectra(a),spectra(b))
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(torch.isfinite(a.grad).all())
        self.assertGreater(a.grad.norm().item(),0)
    def test_wavlm_statistics_loss(self):
        # Test numerical objective, not pretrained WavLM.
        x=torch.ones(1,4,requires_grad=True)
        l=wl_loss((x,x),(torch.zeros_like(x),torch.ones_like(x)))
        l.backward()
        self.assertEqual(float(l.detach()),1.)
        self.assertTrue(torch.isfinite(x.grad).all())
    def test_style_roundtrip(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"style.json"
            ttl=torch.zeros(1,50,256);dp=torch.ones(1,8,16)
            save_style(p,ttl,dp)
            a,b=read_style(p,"cpu")
            self.assertTrue(torch.equal(ttl,a) and torch.equal(dp,b))
            with self.assertRaises(FileExistsError):save_style(p,ttl,dp)
    def test_prompt_schema(self):
        with tempfile.TemporaryDirectory() as d:
            d=Path(d)
            for n,ids in [("train.tsv",FIT+DEV),("holdout.tsv",TEST)]:
                (d/n).write_text("id\ttext\n"+"".join(i+"\t테스트 문장.\n" for i in ids),encoding="utf8")
            self.assertEqual(len(read_prompts(d)),100)
            (d/"train.tsv").write_text("id\ttext\nT081\t잘못된 분할\n",encoding="utf8")
            with self.assertRaises(ValueError):read_prompts(d)
    def test_optimizer_resume(self):
        x=torch.ones(1,50,256,requires_grad=True)
        o,s=optimizer_for(x,2e-4)
        def step(x,o,s):
            o.zero_grad()
            l=(x*x).mean(); l.backward(); o.step();s.step(float(l.detach()))
        step(x,o,s)
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"state.pt"
            torch.save({"ttl":x.detach(),"opt":o.state_dict(),"scheduler":s.state_dict()},p)
            state=torch.load(p,weights_only=True)
            y=state["ttl"].clone().requires_grad_(True)
            o2,s2=optimizer_for(y,2e-4)
            o2.load_state_dict(state["opt"]);s2.load_state_dict(state["scheduler"])
            step(x,o,s);step(y,o2,s2)
            self.assertTrue(torch.equal(x,y))

if __name__=="__main__":
    unittest.main()
