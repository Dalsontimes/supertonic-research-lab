"""Compare official ONNX tensors to existing native weights; read-only inputs."""
import argparse,collections,hashlib,json,gc
from pathlib import Path
import numpy as np,onnx
from onnx import numpy_helper
from safetensors.numpy import load_file

def digest(a):
    a=np.ascontiguousarray(a)
    return hashlib.sha256(a.tobytes()).hexdigest()

def tensors(graph):
    for t in graph.initializer:yield "initializer",t.name,numpy_helper.to_array(t)
    for node in graph.node:
        if node.op_type=="Constant":
            for attr in node.attribute:
                if attr.name=="value" and attr.type==onnx.AttributeProto.TENSOR:
                    yield "constant",node.output[0],numpy_helper.to_array(attr.t)

def variants(a):
    yield "identity",a
    if a.ndim==2:yield "transpose",a.T
    if a.ndim>2:
        s=a.squeeze()
        if s.ndim==2:yield "squeeze_transpose",s.T

def audit(onnx_path,weight_files):
    model=onnx.load(str(onnx_path)); source=list(tensors(model.graph))
    index=collections.defaultdict(list)
    for kind,name,a in source:
        if a.dtype.kind not in "fiub":continue
        for op,z in variants(a):
            index[(z.dtype.str,z.size,digest(z))].append((kind,name,op,list(z.shape)))
    rows=[]
    for file in weight_files:
        for key,a in load_file(str(file)).items():
            matches=index.get((a.dtype.str,a.size,digest(a)),[])
            # Prefer an exact shape, then original initializer, then name similarity.
            def rank(m):
                kind,name,op,shape=m
                suffix=sum(x==y for x,y in zip(reversed(key.split(".")),reversed(name.split("."))))
                return (shape==list(a.shape),kind=="initializer",suffix,op=="identity")
            matches=sorted(matches,key=rank,reverse=True)
            rows.append(dict(file=file.name,key=key,shape=list(a.shape),dtype=a.dtype.str,numel=int(a.size),matches=[dict(kind=k,name=n,op=o,shape=s) for k,n,o,s in matches],sha256=digest(a)))
    missing=[r for r in rows if not r["matches"]]
    return dict(onnx=onnx_path.name,source_count=len(source),count=len(rows),matched=len(rows)-len(missing),numel=sum(r["numel"] for r in rows),matched_numel=sum(r["numel"] for r in rows if r["matches"]),missing=[{k:r[k] for k in ("file","key","shape","dtype","numel")} for r in missing],rows=rows)

def main():
    p=argparse.ArgumentParser();p.add_argument("--onnx",type=Path,required=True);p.add_argument("--weights",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    result={}
    for module in ("duration_predictor","text_encoder","vocoder","vector_estimator"):
        files=[a.weights/(module+".safetensors")]
        if module=="vector_estimator":files.append(a.weights/"cfg_tokens.safetensors")
        q=audit(a.onnx/(module+".onnx"),files);result[module]=q
        print(module,{k:q[k] for k in ("source_count","count","matched","numel","matched_numel","missing")},flush=True)
        a.out.write_text(json.dumps(result,indent=2));gc.collect()
if __name__=="__main__":main()
