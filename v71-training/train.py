#!/usr/bin/env python3
"""V71 shared-TTL research trainer; frozen Supertonic 3 and WavLM.
No voice assets or model weights are bundled. Use only authorized references.
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

SR = 44100
FFTS = (512, 1024, 2048)
FIT = tuple(f"T{i:03d}" for i in range(1, 73))
DEV = tuple(f"T{i:03d}" for i in range(73, 81))
TEST = tuple(f"T{i:03d}" for i in range(81, 101))


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path, data):
    with Path(path).open("x", encoding="utf8") as f:
        json.dump(data, f, ensure_ascii=False, allow_nan=False, indent=2)


def read_style(path, device):
    raw = json.loads(Path(path).read_text(encoding="utf8"))
    out = []
    for key, shape in [("style_ttl", (1, 50, 256)), ("style_dp", (1, 8, 16))]:
        x = torch.tensor(raw[key]["data"], dtype=torch.float32, device=device)
        if tuple(x.shape) != shape or not torch.isfinite(x).all():
            raise ValueError(f"bad style tensor {key}")
        out.append(x)
    return tuple(out)


def save_style(path, ttl, dp):
    def pack(x):
        if not torch.isfinite(x).all():
            raise ValueError("nonfinite style")
        return {"data": x.detach().cpu().tolist(), "dims": list(x.shape), "type": "float32"}
    write_json(path, {"style_ttl": pack(ttl), "style_dp": pack(dp)})


def read_prompts(root):
    rows = {}
    for name, expected in [("train.tsv", FIT + DEV), ("holdout.tsv", TEST)]:
        with (Path(root) / name).open(encoding="utf8", newline="") as f:
            reader = csv.DictReader(f, delimiter="\t")
            if reader.fieldnames != ["id", "text"]:
                raise ValueError("expected id/text TSV")
            items = list(reader)
        if tuple(x["id"] for x in items) != expected or any(not x["text"].strip() for x in items):
            raise ValueError("unexpected prompt split")
        rows.update({x["id"]: x["text"] for x in items})
    return rows


def order_at(step, seed):
    # V69/V71 shuffled each 72-utterance epoch with a fixed derived seed.
    e, i = divmod(step - 1, len(FIT))
    return str(np.random.RandomState(seed + 100003 * e).permutation(FIT)[i])


def waveform(x):
    if x.ndim == 1:
        x = x.unsqueeze(0)
    if x.ndim != 2 or x.shape[0] != 1 or x.shape[-1] < 2048:
        raise ValueError(f"expected one mono waveform of >=2048 samples: {tuple(x.shape)}")
    return x


def spectra(w):
    w = waveform(w)
    w = w / (w.square().mean(-1, keepdim=True) + 1e-5).sqrt()
    result = []
    for n in FFTS:
        spec = torch.stft(w, n, hop_length=n//4, win_length=n,
                          window=torch.hann_window(n, device=w.device, dtype=w.dtype),
                          return_complex=True)
        logmag = (spec.abs() + 1e-4).log()
        result.append((logmag.mean(-1), logmag.std(-1)))
    return result


def spectral_loss(a, b):
    terms = []
    for (am, ast), (bm, bst) in zip(a, b):
        terms.append(1 - .5 * (F.cosine_similarity(am-am.mean(-1, keepdim=True),
                                                   bm-bm.mean(-1, keepdim=True)).mean()
                               + F.cosine_similarity(ast, bst).mean()))
    return torch.stack(terms).mean()


def wl_stats(model, x):
    h = model(x, output_hidden_states=True).hidden_states[4]
    return h.mean(1), h.std(1)


def wl_loss(a, b):
    return sum(F.mse_loss(x, y) for x, y in zip(a, b))


def to16k(w):
    return F.interpolate(w.unsqueeze(1), size=round(w.shape[-1]*16000/SR),
                         mode="linear", align_corners=False).squeeze(1)


class Pipeline:
    """Differentiable ONNX conversion, following the historical embed approach.
    Uses official tokenizer/config. No external repository code imported.
    """
    def __init__(self, root, device):
        import onnx
        import onnxslim
        import onnx2torch
        from supertonic.loader import load_text_processor
        self.device = device
        root = Path(root)
        onnx_root = root / "onnx"
        cfg = json.loads((onnx_root/"tts.json").read_text())
        self.chunk = cfg["ae"]["base_chunk_size"] * cfg["ttl"]["chunk_compress_factor"]
        self.latdim = cfg["ttl"]["latent_dim"] * cfg["ttl"]["chunk_compress_factor"]
        if cfg["ae"]["sample_rate"] != SR:
            raise ValueError("this implementation expects ST3 44100 Hz")
        self.tokenize = load_text_processor(root)
        # Compatibility technique from supertonic.embed (MIT); keep local,
        # avoid unsafe TLS monkeypatches or untrusted deserialization.
        original = onnx2torch.converter.safe_shape_inference
        def infer_in_memory(m):
            if isinstance(m, (str, Path)):
                m = onnx.load(str(m))
            try:
                return onnx.shape_inference.infer_shapes(m)
            except Exception:
                return m
        def load(name):
            graph = onnxslim.slim(str(onnx_root / (name+".onnx")))
            # Historical converter targeted opset 17. This is a compatibility
            # rewrite, NOT a general semantic opset conversion.
            for v in graph.opset_import:
                if v.domain in ("", "ai.onnx"):
                    v.version = 17
            for node in graph.graph.node:
                if node.op_type == "Clip":
                    while len(node.input) > 1 and node.input[-1] == "":
                        node.input.pop()
            model = onnx2torch.convert(graph).eval().requires_grad_(False)
            return model.to(device)
        onnx2torch.converter.safe_shape_inference = infer_in_memory
        try:
            self.dp, self.te, self.ve, self.voc = [
                load(n) for n in ("duration_predictor", "text_encoder", "vector_estimator", "vocoder")]
        finally:
            onnx2torch.converter.safe_shape_inference = original

    def prompt(self, text, dp, seed, speed):
        ids, mask = self.tokenize([text], "ko")
        ids = torch.as_tensor(ids, dtype=torch.long, device=self.device)
        mask = torch.as_tensor(mask, dtype=torch.float32, device=self.device)
        with torch.no_grad():
            dur = float((self.dp(ids, dp, mask)/speed).item())
        if not math.isfinite(dur) or not 0 < dur <= 40:
            raise ValueError("invalid/excessive predicted duration")
        length = max(1, math.ceil(int(dur*SR)/self.chunk))
        noise = np.random.RandomState(seed).randn(1, self.latdim, length).astype("float32")
        return ids, mask, torch.tensor(noise, device=self.device), torch.ones(1, 1, length, device=self.device)

    def render(self, p, ttl, nfe):
        ids, mask, lat, lm = p
        emb = self.te(ids, ttl, mask)
        xt = lat * lm
        total = torch.full((1,), float(nfe), device=self.device)
        for step in range(nfe):
            cur = torch.full((1,), float(step), device=self.device)
            xt = self.ve(xt, emb, ttl, lm, mask, cur, total)
        return waveform(self.voc(xt))


class Objective:
    def __init__(self, wavlm_path, device, spectral_only):
        self.device = device
        self.model = None
        if not spectral_only:
            from transformers import WavLMModel
            self.model = WavLMModel.from_pretrained(str(wavlm_path), local_files_only=True).eval().requires_grad_(False).to(device)

    def ref(self, path):
        import librosa
        a, _ = librosa.load(path, sr=SR, mono=True)
        if len(a) < 2048 or not np.isfinite(a).all() or float(np.sqrt(np.mean(a*a))) < 1e-5:
            raise ValueError(f"invalid reference waveform: {Path(path).name}")
        w = torch.from_numpy(a.astype("float32")).unsqueeze(0)
        with torch.no_grad():
            sp = spectra(w)
            # Original reference WavLM resampling used librosa at 16 kHz.
            if self.model is None:
                wl = None
            else:
                b, _ = librosa.load(path, sr=16000, mono=True)
                wl = tuple(t.cpu() for t in wl_stats(self.model, torch.from_numpy(b).unsqueeze(0).to(self.device)))
        return sp, wl

    def loss(self, w, target):
        # CPU STFT avoids unsupported MPS complex operations while preserving autograd.
        sp, wl = target
        spectral = spectral_loss(spectra(w.to("cpu")), sp)
        if self.model is None:
            return spectral, None, spectral
        stats = wl_stats(self.model, to16k(w).to(self.device))
        voice = wl_loss(stats, tuple(x.to(self.device) for x in wl))
        return voice + .25 * spectral.to(voice.device), voice, spectral


def optimizer_for(ttl, lr):
    o = torch.optim.Adam([ttl], lr=lr)
    s = torch.optim.lr_scheduler.ReduceLROnPlateau(o, patience=200, factor=.5)
    return o, s


def check_device(device):
    if device == "mps" and not torch.backends.mps.is_available():
        raise ValueError("MPS unavailable")
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise ValueError("CUDA unavailable")
    return torch.device(device)


def train(a):
    device = check_device(a.device)
    wd = check_device(a.wavlm_device or a.device)
    if not a.spectral_only and not a.wavlm:
        raise ValueError("--wavlm requires a local WavLM-Large directory")
    if a.steps < 1 or a.every < 1 or a.train_nfe < 1 or a.eval_nfe < 1 or a.lr <= 0 or a.speed <= 0:
        raise ValueError("positive training parameters required")
    prompts = read_prompts(a.prompts)
    # Strict: only fitting and selection audio may be opened or hashed here.
    refs = {i: Path(a.audio)/(i+".wav") for i in FIT+DEV}
    for f in refs.values():
        if not f.is_file():
            raise FileNotFoundError(f)
    config = {"model": {n:digest(Path(a.model)/"onnx"/n) for n in
                         ("tts.json","unicode_indexer.json","duration_predictor.onnx","text_encoder.onnx","vector_estimator.onnx","vocoder.onnx")},
              "initial_style":digest(a.initial), "refs":{i:digest(f) for i,f in refs.items()},
              "prompt_train":digest(Path(a.prompts)/"train.tsv"),
              "wavlm":None if a.spectral_only else {str(p.relative_to(a.wavlm)):digest(p) for p in sorted(Path(a.wavlm).rglob("*")) if p.is_file() and p.suffix in (".json",".bin",".safetensors")},
              "seed":a.seed,"lr":a.lr,"speed":a.speed,"train_nfe":a.train_nfe,"eval_nfe":a.eval_nfe,
              "device":a.device,"wavlm_device":str(wd),"spectral_only":a.spectral_only}
    out = Path(a.out)
    state = None
    if a.resume:
        if json.loads((out/"config.json").read_text()) != config:
            raise ValueError("resume configuration/data mismatch")
        # Only resume your own local checkpoint. Restricted tensor deserialization.
        state = torch.load(a.resume, map_location="cpu", weights_only=True)
        if state["config"] != config:
            raise ValueError("resume checkpoint mismatch")
    else:
        out.mkdir(parents=True, exist_ok=False)
        write_json(out/"config.json", config)
    pipe = Pipeline(a.model, device)
    obj = Objective(a.wavlm, wd, a.spectral_only)
    ttl, dp = read_style(a.initial, device)
    ttl = (state["ttl"].to(device) if state else ttl).detach().clone().requires_grad_(True)
    opt, scheduler = optimizer_for(ttl, a.lr)
    start = 0
    best = float("inf")
    if state:
        opt.load_state_dict(state["opt"]); scheduler.load_state_dict(state["scheduler"])
        start, best = state["step"], state["best"]
    if start >= a.steps:
        raise ValueError("steps must exceed checkpoint step")
    targets, pp = {}, {}
    def get(i):
        if i not in pp:
            pp[i] = pipe.prompt(prompts[i], dp, a.seed+1009*int(i[1:]), a.speed)
            targets[i] = obj.ref(refs[i])
        return pp[i], targets[i]
    for step in range(start+1, a.steps+1):
        i = order_at(step, a.seed)
        p, target = get(i)
        opt.zero_grad(set_to_none=True)
        loss, _, _ = obj.loss(pipe.render(p, ttl, a.train_nfe), target)
        if not torch.isfinite(loss):
            raise ValueError("nonfinite loss")
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_([ttl], 1., error_if_nonfinite=True)
        if gn.item() == 0:
            raise ValueError("zero TTL gradient; check differentiable backend")
        opt.step()
        value = float(loss.detach())
        scheduler.step(value)
        if not torch.isfinite(ttl).all():
            raise ValueError("nonfinite TTL")
        del loss
        if device.type == "mps":
            torch.mps.empty_cache()
        print(f"step={step} id={i} loss={value:.6f} grad={float(gn):.6f}", flush=True)
        if step % a.every == 0 or step == a.steps:
            with torch.no_grad():
                scores = [float(obj.loss(pipe.render(get(j)[0], ttl, a.eval_nfe), get(j)[1])[0]) for j in DEV]
            score = sum(scores)/len(scores)
            if not math.isfinite(score):
                raise ValueError("nonfinite selection score")
            cp = out/f"step_{step:05d}"
            cp.mkdir(exist_ok=False)
            save_style(cp/"style.json", ttl, dp)
            improved = score < best
            best = min(best, score)
            with (cp/"state.pt").open("xb") as f:
                torch.save({"config":config,"ttl":ttl.detach().cpu(),"opt":opt.state_dict(),
                            "scheduler":scheduler.state_dict(),"step":step,"best":best},f)
            write_json(cp/"selection.json", {"mean_loss":score,"ids":list(DEV),"losses":scores,"best_so_far":improved})
            print(f"selection={score:.6f} best={best:.6f}",flush=True)


def evaluate(a):
    # User chooses and freezes a checkpoint BEFORE opening these references.
    device=check_device(a.device)
    pipe=Pipeline(a.model,device)
    ttl,dp=read_style(a.style,device)
    obj=Objective(a.wavlm,check_device(a.wavlm_device or a.device),a.spectral_only)
    prompts=read_prompts(a.prompts)
    rows=[]
    with torch.no_grad():
        for i in TEST:
            p=pipe.prompt(prompts[i],dp,a.seed+1009*int(i[1:]),a.speed)
            target=obj.ref(Path(a.audio)/(i+".wav"))
            v,wl,sp=obj.loss(pipe.render(p,ttl,a.eval_nfe),target)
            rows.append({"id":i,"loss":float(v),"wavlm":None if wl is None else float(wl),"spectral":float(sp)})
    write_json(a.out, {"style_sha256":digest(a.style),"results":rows,"mean_loss":sum(r["loss"] for r in rows)/len(rows)})


def smoke(a):
    # Official public presets loaded locally. No audio or learned style written.
    device=check_device(a.device)
    pipe=Pipeline(a.model,device)
    ttl,dp=read_style(Path(a.model)/"voice_styles"/"M1.json",device)
    target,_=read_style(Path(a.model)/"voice_styles"/"M3.json",device)
    p=pipe.prompt("오늘은 날씨가 좋습니다.",dp,1701,1.)
    with torch.no_grad():
        target_stats=spectra(pipe.render(p,target,1).cpu())
    ttl=ttl.detach().clone().requires_grad_(True)
    original=ttl.detach().clone()
    opt,_=optimizer_for(ttl,2e-4)
    loss=spectral_loss(spectra(pipe.render(p,ttl,1).cpu()),target_stats)
    loss.backward()
    grad=torch.nn.utils.clip_grad_norm_([ttl],1.,error_if_nonfinite=True)
    opt.step()
    assert float(grad)>0 and torch.isfinite(ttl).all() and not torch.equal(ttl,original)
    print(f"SMOKE PASS: real ST3 forward/backward; spectral-only loss={float(loss.detach()):.6f}, grad={float(grad):.6f}",flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="cmd",required=True)
    for cmd in ("train","evaluate","smoke"):
        q=sub.add_parser(cmd)
        q.add_argument("--model",required=True,help="local Supertonic 3 root containing onnx/ and voice_styles/")
        q.add_argument("--device",default="cpu")
        if cmd=="smoke":
            continue
        q.add_argument("--wavlm",help="local WavLM-Large model directory")
        q.add_argument("--wavlm-device")
        q.add_argument("--spectral-only",action="store_true",help="ablation, NOT historical V71 objective")
        q.add_argument("--audio",required=True,help="directory of authorized T001.wav ... T100.wav")
        q.add_argument("--prompts",default=str(Path(__file__).resolve().parents[1]/"st100-ko"))
        q.add_argument("--out",required=True)
        q.add_argument("--seed",type=int,default=1701)
        q.add_argument("--speed",type=float,default=1.)
        q.add_argument("--eval-nfe",type=int,default=16)
        if cmd=="train":
            q.add_argument("--initial",required=True,help="local authorized starting style JSON")
            q.add_argument("--resume",help="own state.pt, same output directory")
            q.add_argument("--steps",type=int,default=2000)
            q.add_argument("--every",type=int,default=80)
            q.add_argument("--lr",type=float,default=2e-4)
            q.add_argument("--train-nfe",type=int,default=5)
        else:
            q.add_argument("--style",required=True)
    a=p.parse_args()
    if a.cmd!="smoke" and not a.spectral_only and not a.wavlm:
        p.error("--wavlm required unless explicitly using --spectral-only")
    {"train":train,"evaluate":evaluate,"smoke":smoke}[a.cmd](a)


if __name__=="__main__":
    main()
