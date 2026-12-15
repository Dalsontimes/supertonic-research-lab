"""Public ST154 training port. Native dependency must be installed separately.
No weights or recordings are included. Run only with authorized references."""
import argparse,os,sys,time,gc
from pathlib import Path
os.environ.update(OMP_NUM_THREADS="4",OPENBLAS_NUM_THREADS="1",VECLIB_MAXIMUM_THREADS="1",HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",HF_HUB_DISABLE_TELEMETRY="1",PYTORCH_ENABLE_MPS_FALLBACK="0")
import numpy as np,torch,soundfile as sf,librosa
from transformers import WavLMModel
from core import *

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ("manifest","native-root","onnx-dir","wavlm","initial","out"):
        p.add_argument("--"+arg,type=Path,required=True)
    p.add_argument("--until",type=int,default=2000)
    p.add_argument("--device",choices=["mps","cpu"],default="mps")
    p.add_argument("--resume",action="store_true")
    p.add_argument("--preflight-only",action="store_true",help="Verify one real forward/backward, no optimizer update or checkpoint")
    a=p.parse_args()
    if a.until<1: p.error("--until must be positive")
    if a.device=="mps" and not torch.backends.mps.is_available():raise RuntimeError("MPS unavailable")
    if a.preflight_only and a.resume:p.error("Preflight does not resume")
    torch.set_num_threads(4);torch.set_num_interop_threads(1);torch.manual_seed(1701)
    dev=torch.device(a.device)
    out=a.out.resolve()
    if out.exists() and any(out.iterdir()) and not a.resume:raise FileExistsError("Output exists; use --resume or a new directory")
    out.mkdir(parents=True,exist_ok=True)
    manifest=read(a.manifest);ids=[f"T{i:03d}" for i in range(1,73)];probes=["T073","T074"]
    assert manifest["split"]["train"]==ids and set(probes)<=set(manifest["split"]["selection"])
    assert not set(ids+probes)&set(manifest["split"]["holdout"])
    t,d=parse_style(read(a.initial))
    init=torch.from_numpy(t).to(dev);dp=torch.from_numpy(d).to(dev)
    native=Native(a.native_root,a.onnx_dir,dev)
    w=WavLMModel.from_pretrained(str(a.wavlm),local_files_only=True).eval()
    assert w.config.do_stable_layer_norm
    for param in w.parameters():param.requires_grad_(False)
    def path_for(id):
        row=manifest["records"][id];path=Path(row["path"])
        if not path.is_absolute():path=a.manifest.parent/path
        if sha(path)!=row["sha256"]:raise ValueError("Audio hash mismatch: "+id)
        return path
    ref=path_for("T051")
    test=torch.tensor(librosa.load(ref,sr=16000,mono=True)[0],dtype=torch.float32)[None,:]
    with torch.no_grad():
        h0=w(test,output_hidden_states=True).hidden_states[4];h1=prefix(w,test)
        err=float((h0-h1).norm()/h0.norm().clamp_min(1e-12))
    if err>1e-5:raise RuntimeError(f"WavLM prefix mismatch: {err}")
    del h0,h1,test
    w.encoder.layers=torch.nn.ModuleList(list(w.encoder.layers[:4]));gc.collect()
    spec=Spectral();cache={}
    def prepare(id):
        row=manifest["records"][id];path=path_for(id)
        y,sr=sf.read(path,dtype="float32")
        if sr!=44100 or y.ndim!=1 or not np.isfinite(y).all():raise ValueError("Require finite mono 44.1k WAV: "+id)
        x=torch.tensor(librosa.load(path,sr=16000,mono=True)[0],dtype=torch.float32)[None,:]
        with torch.no_grad():
            wt=tuple(v.to(dev) for v in wav_stats(w,x));st=spec.stats(torch.from_numpy(y));prepared=native.prepare(row["text"],dp,int(id[1:]))
        return prepared,wt,st
    if a.preflight_only:
        entry=prepare("T051");w.to(dev);ttl=init.clone().requires_grad_(True)
        loss,wl,sp,y=objective(native,w,spec,ttl,entry,5);loss.backward()
        grad=float(ttl.grad.norm())
        assert torch.isfinite(loss) and torch.isfinite(ttl.grad).all() and grad>0
        print("PREFLIGHT_OK",dict(prefix_error=err,loss=float(loss.detach()),gradient_norm=grad,device=a.device),flush=True);return
    print("Precomputing 74 immutable prompts...",flush=True)
    for id in ids+probes:cache[id]=prepare(id)
    w.to(dev);gc.collect()
    if a.device=="mps":torch.mps.empty_cache()
    # Hash exact inputs and code; no absolute paths are needed in the protocol.
    root=a.native_root
    backend_files=["models_base.py","supertonic_v3.py","assets/unicode_processor.py","assets/unicode_indexer.json","assets/tts.json"]+[f"WEIGHTS/{k}.safetensors" for k in ("duration_predictor","text_encoder","vector_estimator","vocoder","cfg_tokens")]
    provenance={k:sha(root/k) for k in backend_files}
    wavlm_files={str(f.relative_to(a.wavlm)):sha(f) for f in sorted(a.wavlm.glob("*")) if f.is_file() and (f.suffix in (".safetensors",".bin",".json"))}
    cfg=dict(protocol="ST154-public-1",device=a.device,torch=str(torch.__version__),manifest_sha=sha(a.manifest),initial_sha=sha(a.initial),code_sha={k:sha(Path(__file__).parent/k) for k in ("train.py","core.py")},backend=provenance,wavlm=wavlm_files,unicode_sha=sha(a.onnx_dir/"unicode_indexer.json"),seed=1701,train_ids=ids,probes=probes,lr=.0002,clip=1.,train_nfe=5,eval_nfe=16,allocator_gib=6,patience=200,factor=.5,prefix_error=err)
    protocol=out/"protocol.json";resume=out/"resume.pt"
    if a.resume:
        if not protocol.is_file() or not resume.is_file():raise FileNotFoundError("Missing resume state/protocol")
        if read(protocol)!=cfg:raise ValueError("Protocol changed; use original environment and inputs")
    else:atomic_json(protocol,cfg)
    ch=sha(protocol);ttl=init.clone().requires_grad_(True)
    opt=torch.optim.Adam([ttl],lr=.0002)
    scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,patience=200,factor=.5)
    start=0;history=[];evaluation=[]
    if a.resume:
        q=torch.load(resume,map_location="cpu",weights_only=True)
        assert q["config_sha"]==ch and q["ttl"].shape==ttl.shape and torch.isfinite(q["ttl"]).all()
        with torch.no_grad():ttl.copy_(q["ttl"].to(dev))
        opt.load_state_dict(q["optimizer"]);scheduler.load_state_dict(q["scheduler"])
        start=int(q["step"]);history=q["history"];evaluation=q["evaluation"]
        if start:assert int(opt.state[ttl]["step"].item())==start and history[-1]["step"]==start
        del q
    if start>a.until:raise ValueError("Requested stop precedes saved step")
    def save(path,n):
        atomic_state(path,dict(step=n,config_sha=ch,ttl=ttl.detach().cpu(),optimizer=opt.state_dict(),scheduler=scheduler.state_dict(),history=history,evaluation=evaluation))
    def progress(stage,n):
        atomic_json(out/"progress.json",dict(stage=stage,completed=n,until=a.until,history=history[-20:],evaluation=evaluation))
    def evaluate(n):
        folder=out/"checkpoints"/f"step_{n:04d}"
        if (folder/"COMPLETE").exists():
            # A completed checkpoint must match the currently restored state.
            old=torch.load(folder/"state.pt",map_location="cpu",weights_only=True)
            assert old["config_sha"]==ch and old["step"]==n and torch.equal(old["ttl"],ttl.detach().cpu())
            return
        folder.mkdir(parents=True,exist_ok=True)
        atomic_json(folder/"style.json",pack_style(ttl.detach().cpu().numpy(),d))
        evaluation[:]=[r for r in evaluation if r["step"]!=n]
        for id in probes:
            with torch.no_grad():l,wl,sp,y=objective(native,w,spec,ttl,cache[id],16)
            z=y.detach().cpu().numpy().ravel();assert np.isfinite(z).all()
            sf.write(folder/f"{id}.wav",z,44100,subtype="FLOAT")
            evaluation.append(dict(step=n,id=id,loss=float(l),wavlm=float(wl),spectral=float(sp),peak=float(abs(z).max()),overrange=int((abs(z)>=1).sum())))
            del l,wl,sp,y,z;gc.collect()
            if a.device=="mps":torch.mps.empty_cache()
        atomic_json(out/"evaluation.json",evaluation);save(resume,n);save(folder/"state.pt",n)
        (folder/"COMPLETE").write_text("complete\n",encoding="utf-8")
    progress("ready",start)
    if start==0 or start%200==0:evaluate(start)
    for n in range(start+1,a.until+1):
        tick=time.monotonic();id=sample_id(ids,n)
        before=ttl.detach().clone();opt.zero_grad(set_to_none=True)
        l,wl,sp,y=objective(native,w,spec,ttl,cache[id],5)
        assert torch.isfinite(l);l.backward()
        gn=torch.nn.utils.clip_grad_norm_([ttl],1.,error_if_nonfinite=True);opt.step();scheduler.step(float(l.detach()))
        assert torch.isfinite(ttl).all()
        row=dict(step=n,id=id,loss=float(l.detach()),wavlm=float(wl.detach()),spectral=float(sp.detach()),grad_norm=float(gn),shift=float((ttl.detach()-init).norm()),update_norm=float((ttl.detach()-before).norm()),lr=opt.param_groups[0]["lr"])
        del l,wl,sp,y,before
        mem,stop=memory_cleanup(dev,n);row.update(mps_driver_gib=mem/1024**3,seconds=time.monotonic()-tick);history.append(row)
        if n%10==0 or n==1 or stop:save(resume,n)
        progress("memory_stop" if stop else "training",n);print("STEP",row,flush=True)
        if stop:raise RuntimeError("Persistent MPS allocator exceeds management threshold; saved resume")
        if n%200==0 or n==a.until:evaluate(n)
    evaluate(a.until);progress("listening_gate",a.until)
    print("COMPLETE",a.until,flush=True)
if __name__=="__main__":main()
