"""Official ONNX listening with the same ST154 seed and NFE. No native weights required."""
import argparse,sys,math
from pathlib import Path
import numpy as np,soundfile as sf,onnxruntime as ort
from core import read,parse_style
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--native-root",type=Path,required=True,help="Tokenizer source (assets/unicode_processor.py); native weights not used")
    p.add_argument("--onnx-dir",type=Path,required=True);p.add_argument("--style",type=Path,required=True)
    p.add_argument("--text",required=True);p.add_argument("--prompt-index",type=int,default=73);p.add_argument("--out",type=Path,required=True)
    p.add_argument("--raw",action="store_true",help="Float WAV without listening gain")
    a=p.parse_args()
    if a.out.exists():raise FileExistsError(a.out)
    sys.path.insert(0,str(a.native_root/"assets"))
    from unicode_processor import UnicodeProcessor
    proc=UnicodeProcessor(str(a.onnx_dir/"unicode_indexer.json"))
    ort.disable_telemetry_events()
    def session(k):
        o=ort.SessionOptions();o.intra_op_num_threads=1;o.inter_op_num_threads=1;o.enable_cpu_mem_arena=False;o.enable_mem_pattern=False
        return ort.InferenceSession(str(a.onnx_dir/(k+".onnx")),o,providers=["CPUExecutionProvider"])
    dp,te,ve,voc=[session(k) for k in ("duration_predictor","text_encoder","vector_estimator","vocoder")]
    ttl,d=parse_style(read(a.style));ids,mask=proc([a.text],["ko"]);data=dict(text_ids=ids,text_mask=mask)
    seconds=float(dp.run(None,dict(style_dp=d,**data))[0].reshape(-1)[0])
    if not .3<seconds<30:raise ValueError("Duration outside 0.3–30 seconds")
    n=max(1,math.ceil(int(seconds*44100)/3072));emb=te.run(None,dict(style_ttl=ttl,**data))[0]
    z=np.random.RandomState(1701+1009*a.prompt_index).standard_normal((1,144,n)).astype(np.float32)
    kw=dict(text_emb=emb,style_ttl=ttl,text_mask=mask,latent_mask=np.ones((1,1,n),np.float32),total_step=np.array([16],np.float32))
    for i in range(16):z=ve.run(None,dict(noisy_latent=z,current_step=np.array([i],np.float32),**kw))[0]
    y=voc.run(None,{"latent":z})[0].ravel()[:round(seconds*44100)]
    assert np.isfinite(y).all() and y.size>0
    peak=float(abs(y).max());rms=float(np.sqrt(np.mean(y*y)))
    if rms<=0:raise ValueError("Silent output")
    gain=1. if a.raw else min(.08/rms,.95/max(peak,1e-12))
    sf.write(a.out,y*gain,44100,subtype="FLOAT" if a.raw else "PCM_16")
    print(dict(seconds=len(y)/44100,raw_peak=peak,raw_rms=rms,raw_overrange=int((abs(y)>=1).sum()),gain=gain))
if __name__=="__main__":main()
