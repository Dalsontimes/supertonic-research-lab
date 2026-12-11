"""One real V3 optimizer update using official preset-generated references.
No personal data, output audio, or style files are written.
"""
import argparse
from pathlib import Path
import torch
from builder import (native_audio, load_ssl, hidden, speaker, Pipeline,
                     read_style, v3_step, check_device)

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--wavlm", type=Path, required=True)
    p.add_argument("--speaker-model", type=Path, required=True)
    p.add_argument("--device", default="cpu")
    a = p.parse_args()
    device = check_device(a.device)
    root = a.model
    text = "오늘은 좋은 날입니다."
    ref = native_audio(root, root/"voice_styles"/"M3.json", text, 1701, 1, 1.)
    print("public reference OK", flush=True)
    models = load_ssl(a.wavlm, a.speaker_model, device)
    print("real feature models loaded", flush=True)
    with torch.no_grad():
        targets = (hidden(models[0], ref, device).detach(),
                   speaker(models[1], ref, device).detach())
    pipe = Pipeline(root, device)
    ttl, dp = read_style(root/"voice_styles"/"M1.json", device)
    base = ttl.detach().clone()
    ttl = base.clone().requires_grad_(True)
    anchor = pipe.prompt(text, dp, 42, 1.)
    cross = pipe.prompt("바람이 참 좋습니다.", dp, 43, 1.)
    loss, grad = v3_step(pipe, ttl, anchor, cross, models, targets, device, 1,
                         torch.optim.Adam([ttl], lr=2e-4))
    delta = float((ttl-base).detach().norm())
    assert delta > 0 and grad > 0
    assert all(not v.requires_grad for m in models for v in m.parameters())
    print(f"REAL V3 SMOKE PASS loss={loss:.6f} grad={grad:.6f} delta_l2={delta:.6f}")

if __name__ == "__main__":
    main()
