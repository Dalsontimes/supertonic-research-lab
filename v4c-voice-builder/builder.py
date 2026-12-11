#!/usr/bin/env python3
"""One-reference V3 fitting and V4-C teacher-prosody refinement.
Use only reference recordings and styles you are authorized to use.
No voice assets are distributed. Reuses the lab's V71 differentiable backend.
"""
import argparse
import gc
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"v71-training"))
from train import Pipeline, read_style, save_style, read_prompts, check_device, SR
from prosody import extract_prosody_target, prosody_losses

TEACHER_SEEDS = (4901, 5002, 5103)
REFINE_SEEDS = (4901, 5103)
WEIGHTS = {"f0":1., "d1":.55, "d2":.25, "energy":.16,
           "ending_f0":.55, "ending_energy":.18}


def read_reference(path):
    import soundfile as sf
    w, sr = sf.read(path, dtype="float32", always_2d=True)
    if not 0.25 <= len(w)/sr <= 40 or not np.isfinite(w).all():
        raise ValueError("reference must be finite, 0.25–40 seconds")
    import librosa
    mono = librosa.resample(w.mean(axis=1), orig_sr=sr, target_sr=SR)
    peak = np.max(np.abs(mono))
    if peak < 1e-5:
        raise ValueError("silent reference")
    ix = np.flatnonzero(np.abs(mono) >= peak * 10**(-35/20))
    w = torch.from_numpy(mono[ix[0]:ix[-1]+1].copy()).unsqueeze(0)
    if w.shape[-1] < SR//4:
        raise ValueError("active reference too short")
    return w


def resample_16k(w):
    # Historical V3 used band-limited torchaudio resampling. Keep on CPU for MPS.
    import torchaudio
    return torchaudio.functional.resample(w.cpu(), SR, 16000)


def hidden(model, w, device):
    return model(resample_16k(w).to(device), output_hidden_states=True).hidden_states[3]


def speaker(model, w, device):
    x = resample_16k(w).to(device)
    x = (x-x.mean(-1,keepdim=True))/(x.var(-1,keepdim=True,unbiased=False)+1e-7).sqrt()
    return F.normalize(model(input_values=x).embeddings, dim=-1)


def anchor_loss(h, target):
    stat = F.mse_loss(h.mean(1),target.mean(1))+F.mse_loss(h.std(1),target.std(1))
    aligned = F.interpolate(h.transpose(1,2), size=target.shape[1],mode="linear",align_corners=False).transpose(1,2)
    return stat, F.smooth_l1_loss(aligned,target)


def load_ssl(large_dir, sv_dir, device):
    from transformers import WavLMModel, AutoModelForAudioXVector
    # Local-only; no remote code, no downloads or TLS bypass.
    large = WavLMModel.from_pretrained(str(large_dir),local_files_only=True).eval().requires_grad_(False).to(device)
    sv = AutoModelForAudioXVector.from_pretrained(str(sv_dir),local_files_only=True).eval().requires_grad_(False).to(device)
    return large, sv


def v3_step(pipe, ttl, anchor, cross, models, targets, ssl_device, nfe, opt):
    large, sv = models
    h, s = targets
    opt.zero_grad(set_to_none=True)
    # Distinct graph per subpass, reducing peak memory.
    c = 1-F.cosine_similarity(speaker(sv,pipe.render(cross,ttl,nfe),ssl_device),s).mean()
    if not torch.isfinite(c):
        raise ValueError("invalid cross-text loss")
    c.backward()
    cv = float(c.detach())
    del c
    w = pipe.render(anchor,ttl,nfe)
    stat, frame = anchor_loss(hidden(large,w,ssl_device),h)
    sim = 1-F.cosine_similarity(speaker(sv,w,ssl_device),s).mean()
    loss = stat+.15*frame+.25*sim
    if not torch.isfinite(loss):
        raise ValueError("invalid anchor loss")
    loss.backward()
    value = cv+float(loss.detach())
    grad = torch.nn.utils.clip_grad_norm_([ttl],1.,error_if_nonfinite=True)
    if float(grad)==0:
        raise ValueError("zero gradient")
    opt.step()
    if not torch.isfinite(ttl).all():
        raise ValueError("nonfinite TTL")
    return value,float(grad)


def make_texts(root, transcript):
    # Different protocol from V71: T081 replaced by exact transcript, 90/10 text split.
    p = read_prompts(root)
    p["T081"] = transcript
    train = [(i,p[i]) for i in p if int(i[1:])<=90 and i!="T081"]
    test = [(i,p[i]) for i in p if int(i[1:])>90]
    return train,test


def fit(a):
    dev = check_device(a.device)
    sd = check_device(a.ssl_device or a.device)
    ref = read_reference(a.wav)
    cross, holdout = make_texts(a.prompts,a.text)
    pipe = Pipeline(a.model,dev)
    ttl,dp = read_style(a.initial,dev)
    ttl = ttl.detach().clone().requires_grad_(True)
    models = load_ssl(a.wavlm,a.speaker_model,sd)
    with torch.no_grad():
        targets = (hidden(models[0],ref,sd).detach(),speaker(models[1],ref,sd).detach())
    anchor = pipe.prompt(a.text,dp,a.seed+81081,a.speed)
    opt = torch.optim.Adam([ttl],lr=a.lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(opt,patience=200,factor=.5)
    for i in range(a.steps):
        key, text = cross[i%len(cross)]
        p = pipe.prompt(text,dp,a.seed+1009*int(key[1:]),a.speed)
        value, grad = v3_step(pipe,ttl,anchor,p,models,targets,sd,a.nfe,opt)
        scheduler.step(value)
        print(f"V3 {i+1}/{a.steps} {key} loss={value:.6f} grad={grad:.6f}",flush=True)
        if (i+1)%a.every==0 and i+1!=a.steps:
            save_style(a.out.with_name(a.out.stem+f".step{i+1:05d}.json"),ttl,dp)
    # Cross-text speaker consistency only; no independent same-text references.
    with torch.no_grad():
        scores = []
        for key,text in holdout:
            p=pipe.prompt(text,dp,a.seed+1009*int(key[1:]),a.speed)
            emb=speaker(models[1],pipe.render(p,ttl,a.nfe),sd)
            scores.append(float(F.cosine_similarity(emb,targets[1]).mean()))
    save_style(a.out,ttl,dp)
    print("V3 held-out text SV mean (same target reference):",sum(scores)/len(scores),flush=True)


def resize(x,n):
    return F.interpolate(x.unsqueeze(1),size=n,mode="linear",align_corners=False).squeeze(1) if x.shape[-1]!=n else x


def mean(x,w):
    return (x*w).sum(-1,keepdim=True)/w.sum(-1,keepdim=True).clamp_min(1e-6)


def std(x,w):
    return (mean((x-mean(x,w)).square(),w)+1e-8).sqrt()


def hybrid(source,teachers,source_blend=.1,ending_blend=.6,ending_fraction=.22):
    """Historical V4-C teacher shape, rescaled to reference spread."""
    n=source["st"].shape[-1]
    if n<4 or not teachers or any(t["st"].shape[-1]<4 for t in teachers):
        raise ValueError("prosody sequence too short")
    sw=source["weight"]; ss=source["st"]; se=source["energy_centered"]
    st, en, ws = [], [], []
    for t in teachers:
        w=resize(t["weight"],n).clamp(.02,1.)
        s=resize(t["st"],n); e=resize(t["energy_centered"],n)
        st.append(s/std(s,w).clamp_min(1e-4)*std(ss,sw))
        en.append(e/e.std(-1,keepdim=True).clamp_min(1e-4)*se.std(-1,keepdim=True).clamp_min(1e-4))
        ws.append(w)
    s=(1-source_blend)*torch.stack(st).mean(0)+source_blend*ss
    e=(1-source_blend)*torch.stack(en).mean(0)+source_blend*se
    tail=max(4,round(n*ending_fraction))
    s[...,-tail:]=(1-ending_blend)*s[...,-tail:]+ending_blend*ss[...,-tail:]
    e[...,-tail:]=(1-ending_blend)*e[...,-tail:]+ending_blend*se[...,-tail:]
    d1=s[...,1:]-s[...,:-1]
    result=dict(source)
    result.update(st=s,energy_centered=e,weight=(sw*torch.stack(ws).mean(0)).sqrt().clamp(.02,1),
                  d1=d1,d2=d1[...,1:]-d1[...,:-1])
    return {k:v.detach() for k,v in result.items()}


def pitch_stats(t):
    x=12*torch.log2(t["f0"].clamp_min(1e-4)); w=t["weight"].clamp_min(.02)
    return mean(x,w),std(x,w)


def refine_loss(w,target,source):
    from prosody import soft_f0_contour,energy_contour
    w=w.cpu()
    parts=prosody_losses(w,target)
    f0,per=soft_f0_contour(w)
    e=energy_contour(w)
    n=min(f0.shape[-1],e.shape[-1])
    t={"f0":resize(f0,n),"weight":(resize(per,n)*torch.sigmoid((resize(e,n)+38)/5)).clamp(.02,1.)}
    pc,ps=pitch_stats(t); sc,ss=pitch_stats(source)
    total=sum(v*parts[k] for k,v in WEIGHTS.items())+.2*F.smooth_l1_loss(pc,sc)+.3*F.smooth_l1_loss(ps,ss)
    return total,parts


def project(ttl,base,max_l2=.12,max_element=.004):
    with torch.no_grad():
        delta=(ttl-base).clamp(-max_element,max_element)
        delta=delta*torch.clamp(max_l2/delta.norm().clamp_min(1e-12),max=1.)
        ttl.copy_(base+delta)


def refine_step(pipe,ttl,base,prompts,target,source,nfe,opt):
    opt.zero_grad(set_to_none=True)
    l1,p1=refine_loss(pipe.render(prompts[0],ttl,nfe),target,source)
    l1=l1.to(ttl.device)+60*(ttl-base).square().mean()
    if not torch.isfinite(l1):
        raise ValueError("invalid seed-A loss")
    l1.backward()
    st=p1["st"].detach(); en=p1["energy_centered"].detach()
    v=float(l1.detach())
    del l1,p1
    l2,p2=refine_loss(pipe.render(prompts[1],ttl,nfe),target,source)
    l2=l2+.2*F.smooth_l1_loss(p2["st"],resize(st,p2["st"].shape[-1]))+.06*F.smooth_l1_loss(p2["energy_centered"],resize(en,p2["energy_centered"].shape[-1]))
    l2=l2.to(ttl.device)+60*(ttl-base).square().mean()
    if not torch.isfinite(l2):
        raise ValueError("invalid seed-B loss")
    l2.backward()
    grad=torch.nn.utils.clip_grad_norm_([ttl],.35,error_if_nonfinite=True)
    if float(grad)==0:
        raise ValueError("zero refinement gradient")
    opt.step()
    project(ttl,base)
    if not torch.isfinite(ttl).all():
        raise ValueError("nonfinite TTL")
    return v+float(l2.detach()),float(grad)


def native_audio(model_dir,style_path,text,seed,nfe,speed):
    from supertonic import TTS
    tts=TTS(model="supertonic-3",model_dir=model_dir,auto_download=False,intra_op_num_threads=2,inter_op_num_threads=1)
    style=tts.get_voice_style_from_path(style_path)
    old=np.random.get_state()
    try:
        np.random.seed(seed)
        wav,duration=tts.synthesize(text,voice_style=style,total_steps=nfe,speed=speed,lang="ko")
    finally:
        np.random.set_state(old)
    audio=np.asarray(wav,dtype=np.float32).reshape(-1)
    seconds=float(np.asarray(duration).reshape(-1)[0])
    audio=audio[:round(seconds*SR)]
    if not np.isfinite(audio).all() or audio.size<SR//4:
        raise ValueError("invalid generated audio")
    return torch.from_numpy(audio.copy()).unsqueeze(0)


def refine(a):
    dev=check_device(a.device)
    ref=read_reference(a.wav)
    source=extract_prosody_target(ref)
    teachers=[extract_prosody_target(native_audio(a.model,a.teacher,a.text,s,a.nfe,a.speed)) for s in TEACHER_SEEDS]
    target=hybrid(source,teachers)
    del teachers
    gc.collect()
    pipe=Pipeline(a.model,dev)
    base,dp=read_style(a.base,dev)
    ttl=base.detach().clone().requires_grad_(True)
    prompts=[pipe.prompt(a.text,dp,s,a.speed) for s in REFINE_SEEDS]
    opt=torch.optim.Adam([ttl],lr=a.lr)
    for i in range(a.steps):
        value,grad=refine_step(pipe,ttl,base,prompts,target,source,a.nfe,opt)
        print(f"V4-C {i+1}/{a.steps} loss={value:.6f} grad={grad:.6f} TTL_L2={float((ttl-base).detach().norm()):.6f}",flush=True)
        if (i+1)%a.every==0 and i+1!=a.steps:
            save_style(a.out.with_name(a.out.stem+f".step{i+1:05d}.json"),ttl,dp)
    save_style(a.out,ttl,dp)


def synth(a):
    import soundfile as sf
    wav=native_audio(a.model,a.style,a.text,a.seed,a.nfe,a.speed)
    with a.out.open("xb") as f:
        sf.write(f,wav.squeeze(0).numpy(),SR,format="WAV",subtype="PCM_16")


def smoke(a):
    # Only official public presets; synthetic data stay in RAM.
    text="오늘은 좋은 날입니다."
    model=Path(a.model)
    ref=native_audio(model,model/"voice_styles"/"M3.json",text,1701,1,1.)
    teachers=[extract_prosody_target(native_audio(model,model/"voice_styles"/"M1.json",text,s,1,1.)) for s in TEACHER_SEEDS]
    source=extract_prosody_target(ref)
    target=hybrid(source,teachers)
    dev=check_device(a.device)
    pipe=Pipeline(model,dev)
    base,dp=read_style(model/"voice_styles"/"M1.json",dev)
    ttl=base.detach().clone().requires_grad_(True)
    p=[pipe.prompt(text,dp,s,1.) for s in REFINE_SEEDS]
    loss,grad=refine_step(pipe,ttl,base,p,target,source,1,torch.optim.Adam([ttl],lr=2e-5))
    d=ttl.detach()-base
    assert 0 < float(d.norm()) <= .12001 and float(d.abs().max())<=.004001
    print(f"REAL V4-C SMOKE PASS loss={loss:.6f} grad={grad:.6f} delta_l2={float(d.norm()):.6f}",flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="cmd",required=True)
    for cmd in ("fit","refine","synthesize","smoke"):
        q=sub.add_parser(cmd)
        q.add_argument("--model",required=True,type=Path)
        q.add_argument("--device",default="cpu")
        if cmd=="smoke":continue
        q.add_argument("--text",required=True,help="exact Korean transcript for fit/refine; new text for synthesis")
        q.add_argument("--out",required=True,type=Path)
        q.add_argument("--nfe",type=int,default=6 if cmd!="synthesize" else 16)
        q.add_argument("--speed",type=float,default=1.05)
        q.add_argument("--seed",type=int,default=42)
        if cmd=="synthesize":
            q.add_argument("--style",required=True,type=Path)
            continue
        q.add_argument("--wav",required=True,type=Path)
        q.add_argument("--steps",type=int,default=2000 if cmd=="fit" else 100)
        q.add_argument("--every",type=int,default=100 if cmd=="fit" else 25)
        q.add_argument("--lr",type=float,default=2e-4 if cmd=="fit" else 2e-5)
        if cmd=="fit":
            q.add_argument("--initial",required=True,type=Path)
            q.add_argument("--wavlm",required=True,type=Path)
            q.add_argument("--speaker-model",required=True,type=Path)
            q.add_argument("--ssl-device",default="cpu")
            q.add_argument("--prompts",default=Path(__file__).resolve().parents[1]/"st100-ko",type=Path)
        else:
            q.add_argument("--base",required=True,type=Path)
            q.add_argument("--teacher",required=True,type=Path)
    a=parser.parse_args()
    if a.cmd!="smoke":
        if a.out.exists():
            parser.error("output already exists")
        if not a.text.strip() or not 1<=a.nfe<=64 or not math.isfinite(a.speed) or a.speed<=0:
            parser.error("invalid text, NFE or speed")
        if a.cmd!="synthesize" and (a.steps<1 or a.every<1 or not math.isfinite(a.lr) or a.lr<=0):
            parser.error("invalid training settings")
        a.out.parent.mkdir(parents=True,exist_ok=True)
    {"fit":fit,"refine":refine,"synthesize":synth,"smoke":smoke}[a.cmd](a)


if __name__=="__main__":
    main()
