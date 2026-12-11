import tempfile
import unittest
from pathlib import Path
import torch
from builder import hybrid, project, anchor_loss, refine_loss, refine_step, make_texts, read_reference
from prosody import extract_prosody_target

def tone(f):
    t=torch.arange(22050,dtype=torch.float32)/44100
    return (.1*torch.sin(2*torch.pi*f*t)).unsqueeze(0)

class Tests(unittest.TestCase):
    def test_hybrid_shape_and_source_endpoint(self):
        a=extract_prosody_target(tone(180))
        b=extract_prosody_target(tone(220))
        h=hybrid(a,[b,b,b],source_blend=1.,ending_blend=1.)
        self.assertTrue(torch.allclose(h["st"],a["st"]))
        self.assertTrue(torch.allclose(h["energy_centered"],a["energy_centered"]))
        self.assertEqual(h["d2"].shape[-1],a["st"].shape[-1]-2)
    def test_hybrid_teacher_grad(self):
        a=extract_prosody_target(tone(180))
        h=hybrid(a,[extract_prosody_target(tone(f)) for f in (200,220,240)])
        w=tone(190).requires_grad_(True)
        l,_=refine_loss(w,h,a)
        l.backward()
        self.assertTrue(torch.isfinite(l))
        self.assertTrue(torch.isfinite(w.grad).all())
        self.assertGreater(float(w.grad.norm()),0)
    def test_projection(self):
        base=torch.zeros(1,50,256)
        x=torch.full_like(base,2.).requires_grad_(True)
        project(x,base)
        self.assertLessEqual(float(x.norm()),.12001)
        self.assertLessEqual(float(x.abs().max()),.004001)
    def test_element_cap(self):
        base=torch.zeros(1,50,256)
        x=base.clone();x[0,0,0]=1.
        project(x,base)
        self.assertAlmostEqual(float(x.abs().max()),.004,places=6)
    def test_anchor_loss(self):
        a=torch.randn(1,7,12,requires_grad=True)
        b=torch.randn(1,11,12)
        s,f=anchor_loss(a,b);(s+.15*f).backward()
        self.assertTrue(torch.isfinite(a.grad).all())
    def test_split(self):
        with tempfile.TemporaryDirectory() as d:
            d=Path(d)
            for name,lo,hi in [("train.tsv",1,80),("holdout.tsv",81,100)]:
                (d/name).write_text("id\ttext\n"+"".join(f"T{i:03d}\t문장 {i}\n" for i in range(lo,hi+1)),encoding="utf8")
            fit,test=make_texts(d,"새로운 정확한 대본")
            self.assertEqual(len(fit),89);self.assertEqual(len(test),10)
            self.assertNotIn("T081",[i for i,t in fit])
            self.assertEqual(test[0][0],"T091")
    def test_reference(self):
        import soundfile as sf
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"test.wav"
            sf.write(p,tone(180).squeeze().numpy(),44100)
            self.assertGreater(read_reference(p).shape[-1],11025)
            sf.write(p,torch.zeros(22050).numpy(),44100)
            with self.assertRaises(ValueError):read_reference(p)

if __name__=="__main__":
    unittest.main()
