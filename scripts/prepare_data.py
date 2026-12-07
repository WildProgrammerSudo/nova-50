import argparse, json
from pathlib import Path

def main():
    p=argparse.ArgumentParser(description="Validate and normalize NOVA JSONL text data")
    p.add_argument("--input",required=True)
    p.add_argument("--output",required=True)
    p.add_argument("--min-chars",type=int,default=2)
    args=p.parse_args()
    src=Path(args.input); dst=Path(args.output); dst.parent.mkdir(parents=True,exist_ok=True)
    seen=set(); kept=0; dropped=0
    with src.open(encoding="utf-8") as fi, dst.open("w",encoding="utf-8") as fo:
        for line_no,line in enumerate(fi,1):
            try: obj=json.loads(line)
            except json.JSONDecodeError as exc:
                dropped+=1; print(f"skip line {line_no}: invalid JSON ({exc})"); continue
            text=obj.get("text") if isinstance(obj,dict) else None
            if not isinstance(text,str) or len(text.strip())<args.min_chars:
                dropped+=1; continue
            text=" ".join(text.split())
            key=text.casefold()
            if key in seen: dropped+=1; continue
            seen.add(key); fo.write(json.dumps({"text":text},ensure_ascii=False)+"\n"); kept+=1
    print({"kept":kept,"dropped":dropped,"output":str(dst)})
if __name__=="__main__": main()
