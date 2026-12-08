import argparse, json, random
from pathlib import Path
import torch
from torch.utils.data import Dataset, DataLoader
from .config import ModelConfig
from .model import NOVA50

class TextDataset(Dataset):
    def __init__(self, path, tokenizer, seq_len):
        self.rows=[]
        with open(path, encoding="utf-8") as f:
            for line in f:
                obj=json.loads(line)
                ids=tokenizer.encode(obj["text"], out_type=int)
                if len(ids)>seq_len:
                    self.rows.extend([ids[i:i+seq_len] for i in range(0,len(ids)-seq_len+1,seq_len)])
                elif len(ids)>1:
                    self.rows.append(ids)
        if not self.rows:
            raise ValueError("No usable token sequences found in JSONL dataset")
    def __len__(self): return len(self.rows)
    def __getitem__(self, i): return self.rows[i]

def collate(batch, pad=0):
    width=max(map(len,batch))
    x=torch.full((len(batch),width),pad,dtype=torch.long)
    for i,row in enumerate(batch): x[i,:len(row)]=torch.tensor(row)
    labels=x.clone()
    for i,row in enumerate(batch): labels[i,len(row):]=-100
    return x,labels

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--config",default="configs/model.yaml")
    p.add_argument("--data",required=True)
    p.add_argument("--tokenizer",required=True)
    p.add_argument("--output",default="checkpoints/nova-50")
    p.add_argument("--steps",type=int,default=1000)
    p.add_argument("--resume")
    p.add_argument("--batch-size",type=int,default=2)
    p.add_argument("--lr",type=float,default=3e-4)
    p.add_argument("--warmup-steps",type=int,default=100)
    args=p.parse_args()
    import sentencepiece as spm
    cfg=ModelConfig.from_yaml(args.config); tok=spm.SentencePieceProcessor(model_file=args.tokenizer)
    ds=TextDataset(args.data,tok,cfg.max_seq_len)
    loader=DataLoader(ds,batch_size=args.batch_size,shuffle=True,collate_fn=collate)
    device="cuda" if torch.cuda.is_available() else "cpu"
    model=NOVA50(cfg).to(device); opt=torch.optim.AdamW(model.parameters(),lr=args.lr)
    # Linear warmup followed by linear decay. Define before resume so its
    # state can be restored safely from a checkpoint.
    warmup_steps=max(0,min(args.warmup_steps,args.steps))
    def lr_lambda(current_step):
        if warmup_steps and current_step < warmup_steps:
            return float(current_step + 1) / float(warmup_steps)
        decay_steps=max(1,args.steps-warmup_steps)
        return max(0.0,float(args.steps-current_step)/float(decay_steps))
    scheduler=torch.optim.lr_scheduler.LambdaLR(opt,lr_lambda)
    step=0
    if args.resume:
        ckpt=torch.load(args.resume,map_location=device,weights_only=False)
        model.load_state_dict(ckpt["model"]); opt.load_state_dict(ckpt["optimizer"]); step=ckpt["step"]
        if "scheduler" in ckpt: scheduler.load_state_dict(ckpt["scheduler"])
        if "python_rng" in ckpt: random.setstate(ckpt["python_rng"])
        if "torch_rng" in ckpt: torch.set_rng_state(ckpt["torch_rng"])
        if torch.cuda.is_available() and ckpt.get("cuda_rng"): torch.cuda.set_rng_state_all(ckpt["cuda_rng"])
    out=Path(args.output); out.mkdir(parents=True,exist_ok=True)
    model.train()
    while step<args.steps:
        for x,y in loader:
            x,y=x.to(device),y.to(device)
            opt.zero_grad(set_to_none=True); loss=model(x,labels=y)["loss"]; loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.0); opt.step(); scheduler.step(); step+=1
            if step%10==0: print(f"step={step} loss={loss.item():.4f}",flush=True)
            if step%500==0 or step==args.steps:
                payload={"step":step,"model":model.state_dict(),"optimizer":opt.state_dict(),"scheduler":scheduler.state_dict(),
                         "python_rng":random.getstate(),"torch_rng":torch.get_rng_state(),
                         "cuda_rng":torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}
                torch.save(payload,out/f"step-{step}.pt")
            if step>=args.steps: break
if __name__=="__main__": main()
