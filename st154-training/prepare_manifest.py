"""Build a local-only manifest from the existing ST100 text files and authorized WAVs."""
import argparse,csv,hashlib,json
from pathlib import Path
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--wav-dir",type=Path,required=True);p.add_argument("--texts",type=Path,default=Path(__file__).resolve().parents[1]/"st100-ko");p.add_argument("--out",type=Path,required=True)
    a=p.parse_args();records={}
    for file in ("train.tsv","holdout.tsv"):
        with (a.texts/file).open(encoding="utf-8",newline="") as f:
            for row in csv.DictReader(f,delimiter="\t"):
                id=row["id"];assert id not in records
                path=(a.wav_dir/f"{id}.wav").resolve(strict=True)
                records[id]={"text":row["text"],"path":str(path),"sha256":hashlib.sha256(path.read_bytes()).hexdigest()}
    assert set(records)=={f"T{i:03d}" for i in range(1,101)}
    split={k:[f"T{i:03d}" for i in range(lo,hi+1)] for k,lo,hi in (("train",1,72),("selection",73,80),("holdout",81,100))}
    a.out.parent.mkdir(parents=True,exist_ok=True)
    with a.out.open("x",encoding="utf-8") as f:json.dump({"records":records,"split":split},f,ensure_ascii=False,indent=2)
    print("LOCAL ONLY:",a.out)
if __name__=="__main__":main()
