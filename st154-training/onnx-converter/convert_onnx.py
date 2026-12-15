"""ST3 official ONNX -> native v3 safetensors. No reference weights required.
Generate a compact mapping from the ST155 audit once; then conversion uses
only official ONNX files, mapping metadata and NumPy.
"""
import argparse, hashlib, json, gc
from pathlib import Path
import numpy as np, onnx
from onnx import numpy_helper
from safetensors.numpy import save_file

def digest(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def sha(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""):h.update(chunk)
    return h.hexdigest()
def read(p):return json.loads(p.read_text())
def write(p,x):p.write_text(json.dumps(x,indent=2)+"\n")
def generate_map(audit,onnx_dir,out):
    result={"format":"ST156-map-1","modules":{}}
    for mod,q in read(audit).items():
        rules=[]
        for r in q["rows"]:
            if not r["matches"]:raise ValueError("Unmatched "+r["key"])
            m=r["matches"][0]
            rules.append({k:r[k] for k in ("file","key","shape","dtype","sha256")}|{k:m[k] for k in ("kind","name","op")})
        result["modules"][mod]={"onnx_sha256":sha(onnx_dir/q["onnx"]),"rules":rules}
    if out.exists():raise FileExistsError(out)
    write(out,result)
def convert(mapping,onnx_dir,out):
    m=read(mapping);assert m["format"]=="ST156-map-1"
    if out.exists():raise FileExistsError(out)
    out.mkdir(parents=True)
    report=[]
    for mod,q in m["modules"].items():
        path=onnx_dir/(mod+".onnx")
        if sha(path)!=q["onnx_sha256"]:raise ValueError("Unverified ONNX revision: "+str(path))
        graph=onnx.load(str(path)).graph
        wanted={(r["kind"],r["name"]) for r in q["rules"]}
        source={}
        for t in graph.initializer:
            if ("initializer",t.name) in wanted:source["initializer",t.name]=numpy_helper.to_array(t)
        for node in graph.node:
            if node.op_type=="Constant" and ("constant",node.output[0]) in wanted:
                for attr in node.attribute:
                    if attr.name=="value" and attr.type==onnx.AttributeProto.TENSOR:source["constant",node.output[0]]=numpy_helper.to_array(attr.t)
        groups={}
        for r in q["rules"]:
            a=source[r["kind"],r["name"]]
            if r["op"]=="transpose":a=a.T
            elif r["op"]=="squeeze_transpose":a=a.squeeze().T
            elif r["op"]!="identity":raise ValueError(r["op"])
            a=np.array(a.reshape(r["shape"]),copy=True,order="C")
            if a.dtype.str!=r["dtype"] or digest(a)!=r["sha256"]:raise ValueError("Tensor verification failed: "+r["key"])
            group=groups.setdefault(r["file"],{})
            if r["key"] in group:raise ValueError("Duplicate tensor")
            group[r["key"]]=a
        for name,weights in groups.items():
            target=out/name;save_file(weights,str(target))
            row=dict(file=name,tensors=len(weights),numel=sum(x.size for x in weights.values()),bytes=target.stat().st_size,sha256=sha(target))
            report.append(row);print(row,flush=True)
        del graph,source,groups,weights;gc.collect()
    write(out/"conversion_report.json",dict(status="complete",mapping_sha256=sha(mapping),files=report))
def main():
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest="cmd",required=True)
    for name,extra in (("make-map","audit"),("convert","mapping")):
        s=sub.add_parser(name)
        for k in (extra,"onnx","out"):s.add_argument("--"+k,type=Path,required=True)
    a=p.parse_args()
    if a.cmd=="make-map":generate_map(a.audit,a.onnx,a.out)
    else:convert(a.mapping,a.onnx,a.out)
if __name__=="__main__":main()
