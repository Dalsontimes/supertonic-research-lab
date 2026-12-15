"""ST154 objective and exact CFG graph. Original lab training orchestration.
Upstream model implementation and weights are supplied separately."""
import gc, hashlib, json, math, sys
from pathlib import Path
import numpy as np
import torch
from torch.func import functional_call
from torch.nn import functional as F

def sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda:f.read(1024*1024),b""):h.update(block)
    return h.hexdigest()

def read(path): return json.loads(Path(path).read_text(encoding="utf-8"))

def atomic_json(path,data):
    p=Path(path); q=p.with_suffix(p.suffix+".tmp")
    q.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8");q.replace(p)

def atomic_state(path,data):
    p=Path(path);q=p.with_suffix(p.suffix+".tmp");torch.save(data,q);q.replace(p)

def parse_style(payload):
    out=[]
    for key,shape in (("style_ttl",(1,50,256)),("style_dp",(1,8,16))):
        b=payload[key];a=np.asarray(b["data"],dtype=np.float32)
        if tuple(b["dims"])!=shape or a.shape not in (shape,(math.prod(shape),)) or not np.isfinite(a).all():
            raise ValueError("Invalid "+key)
        out.append(a.reshape(shape))
    return tuple(out)

def pack_style(ttl,dp):
    def block(x,shape):
        a=np.asarray(x,dtype=np.float32).reshape(shape)
        if not np.isfinite(a).all():raise ValueError("Nonfinite style")
        return {"dims":list(shape),"type":"float32","data":a.tolist()}
    return {"style_ttl":block(ttl,(1,50,256)),"style_dp":block(dp,(1,8,16))}

def sample_id(ids,step,seed=1701):
    epoch,i=divmod(step-1,len(ids))
    return str(np.random.RandomState(seed+100003*epoch).permutation(ids)[i])

def fixed_noise(index,seconds,seed=1701):
    n=max(1,math.ceil(int(seconds*44100)/3072))
    return np.random.RandomState(seed+1009*index).standard_normal((1,144,n)).astype(np.float32)

def prefix(w,x):
    e=w.encoder
    h,_=w.feature_projection(w.feature_extractor(x).transpose(1,2))
    h=e.dropout(h+e.pos_conv_embed(h));bias=None
    for layer in e.layers[:4]:
        h,bias=layer(h,attention_mask=None,output_attentions=False,position_bias=bias)[:2]
    return h

def wav_stats(w,x):
    h=prefix(w,x)
    return h.mean(dim=1),h.std(dim=1)

def to16k(y):
    return F.interpolate(y.reshape(1,1,-1),size=round(y.numel()*16000/44100),mode="linear",align_corners=False).squeeze(1)

class Spectral:
    def __init__(self):self.windows={}
    def stats(self,y):
        y=y.reshape(1,-1);y=y/torch.sqrt(y.square().mean(dim=-1,keepdim=True)+1e-5)
        out=[]
        for n in (512,1024,2048):
            k=(n,str(y.device),y.dtype)
            if k not in self.windows:self.windows[k]=torch.hann_window(n,device=y.device,dtype=y.dtype)
            z=torch.stft(y,n_fft=n,hop_length=n//4,win_length=n,window=self.windows[k],center=True,return_complex=True)
            z=torch.log(z.abs()+1e-4);out.append((z.mean(dim=-1),z.std(dim=-1)))
        return out
    def loss(self,g,t):
        vals=[]
        for (gm,gs),(tm,ts) in zip(g,t):
            gm=gm-gm.mean(dim=-1,keepdim=True);tm=tm-tm.mean(dim=-1,keepdim=True)
            vals.append(.5*((1-F.cosine_similarity(gm,tm,dim=-1).mean())+(1-F.cosine_similarity(gs,ts,dim=-1).mean())))
        return torch.stack(vals).mean()

class Native:
    """Adapter for separately obtained yentur/supertonic-v3-pytorch.
    Never use upstream inference synth() or the old detached CFG wrapper for training."""
    def __init__(self,root,onnx_dir,device):
        root=Path(root).resolve(); self.device=torch.device(device)
        sys.path.insert(0,str(root))
        from supertonic_v3 import SupertonicV3
        self.model=SupertonicV3(str(root/"WEIGHTS"),str(root/"assets"))
        from unicode_processor import UnicodeProcessor
        self.proc=UnicodeProcessor(str(Path(onnx_dir)/"unicode_indexer.json"))
        m=self.model
        if (int(m.SR),int(m.bc)*int(m.ccf),int(m.ld)*int(m.ccf))!=(44100,3072,144):
            raise ValueError("Unexpected ST3 architecture")
        for module in (m.dp,m.te,m.ve,m.voc):
            module.eval().to(self.device)
            for p in module.parameters():p.requires_grad_(False)
        self.kbuf={f"main_blocks.{i*7+5}.k_context":torch.from_numpy(np.asarray(m.skey_sp,dtype=np.float32)).to(self.device) for i in range(4)}
        self.sv=torch.from_numpy(np.asarray(m.sval_sp,dtype=np.float32)).to(self.device)
        self.txt0=torch.from_numpy(np.asarray(m.txt_sp,dtype=np.float32)).to(self.device)
        self.steps={n:[(torch.tensor([float(i)],device=self.device),torch.tensor([float(n)],device=self.device)) for i in range(n)] for n in (5,16)}
    def prepare(self,text,dp,index):
        ids,mask=self.proc([text],["ko"])
        ti=torch.from_numpy(np.asarray(ids)).to(self.device);tm=torch.from_numpy(np.asarray(mask)).to(self.device)
        with torch.no_grad():seconds=float(self.model.dp(ti,dp,tm).item())
        if not np.isfinite(seconds) or not .3<seconds<30:raise ValueError("Duration outside 0.3–30 seconds")
        z=torch.from_numpy(fixed_noise(index,seconds)).to(self.device)
        lm=torch.ones((1,1,z.shape[-1]),device=self.device)
        return ti,tm,lm,z
    def render(self,a,prepared,n):
        ti,tm,lm,z=prepared;m=self.model
        e=m.te(ti,a,tm);txt=self.txt0.expand(1,-1,e.shape[-1])
        for cs,ts in self.steps[n]:
            vc=m.ve(z,e,a,lm,tm,cs,ts)
            vu=functional_call(m.ve,self.kbuf,(z,txt,self.sv,lm,tm,cs,ts))
            # No detach: unconditional branch depends on z, which depends on TTL.
            z=(z+(4*vc-3*vu)/n)*lm
        return m.voc(z).reshape(1,-1)

def objective(native,w,spectral,ttl,entry,n):
    prepared,wt,st=entry
    y=native.render(ttl,prepared,n)
    g=wav_stats(w,to16k(y))
    wl=F.mse_loss(g[0],wt[0])+F.mse_loss(g[1],wt[1])
    sp=spectral.loss(spectral.stats(y.to("cpu")),st)
    return wl+.25*sp.to(ttl.device),wl,sp,y

def memory_cleanup(device,step,cap=6*1024**3):
    if torch.device(device).type!="mps":return 0,False
    torch.mps.synchronize()
    before=torch.mps.driver_allocated_memory()
    if before>=cap:gc.collect();torch.mps.empty_cache()
    elif step%6==0:gc.collect()
    torch.mps.synchronize()
    return before,torch.mps.driver_allocated_memory()>=cap
