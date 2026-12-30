"""Validated isolated-sign recognition baseline for the practical ISL demo.
Fresh model on audited official INCLUDE train/validation/test partitions.
The test is evaluated once using validation-selected weights and confidence gate.
It recognizes one known sign per clip, not unrestricted continuous language.
"""
from __future__ import annotations
import argparse,json,math,random,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.metrics import f1_score
from src.preprocessing.prepare_include_mvp import DIM,FRAMES,OUT as DATA,ROOT,geometry

OUT=ROOT/"checkpoints/include_mvp_v1.pt"
REPORT=ROOT/"reports/include_mvp_v1.json"
TEST=ROOT/"reports/include_mvp_v1_test.json"

class Residual(nn.Module):
    def __init__(self,d,dilation):
        super().__init__()
        self.net=nn.Sequential(nn.Conv1d(d,d,3,padding=dilation,dilation=dilation),nn.BatchNorm1d(d),nn.GELU(),nn.Dropout(.12),nn.Conv1d(d,d,1),nn.BatchNorm1d(d))
    def forward(self,x):return F.gelu(x+self.net(x))
class SignClassifier(nn.Module):
    def __init__(self,classes,d=128):
        super().__init__()
        self.input=nn.Sequential(nn.Linear(DIM*2,d),nn.LayerNorm(d),nn.GELU())
        self.temporal=nn.Sequential(*[Residual(d,k) for k in (1,2,4,8)])
        self.rnn=nn.GRU(d,d//2,batch_first=True,bidirectional=True)
        self.attn=nn.Linear(d,1)
        self.head=nn.Sequential(nn.LayerNorm(d*3),nn.Linear(d*3,d*2),nn.GELU(),nn.Dropout(.25),nn.Linear(d*2,classes))
    def forward(self,x):
        vel=torch.cat((torch.zeros_like(x[:,:1]),x[:,1:]-x[:,:-1]),dim=1)
        h=self.input(torch.cat([x,vel],dim=-1))
        h=self.temporal(h.transpose(1,2)).transpose(1,2).contiguous()
        h,_=self.rnn(h)
        att=torch.softmax(self.attn(h).float(),dim=1).to(h.dtype)
        pooled=torch.cat([(h*att).sum(1),h.mean(1),h.max(1).values],dim=-1)
        return self.head(pooled)

def augment(x):
    x=x.clone()
    x+=torch.randn_like(x)*.012
    # Temporal warp up to three sampled frames and small frame dropout.
    if random.random()<.5:
        t=torch.arange(FRAMES,device=x.device).float()
        center=(FRAMES-1)/2
        factor=1+torch.empty((len(x),1),device=x.device).uniform_(-.12,.12)
        shift=torch.empty((len(x),1),device=x.device).uniform_(-2,2)
        ind=((t-center)*factor+center+shift).round().long().clamp(0,FRAMES-1)
        x=x.gather(1,ind.unsqueeze(-1).expand(-1,-1,x.shape[-1]))
    if random.random()<.35:
        ix=torch.randint(1,FRAMES-1,(len(x),),device=x.device);bi=torch.arange(len(x),device=x.device)
        x[bi,ix]=(x[bi,ix-1]+x[bi,ix+1])/2
    return x

@torch.inference_mode()
def logits_for(model,X,Y,ids,batch,amp):
    model.eval();all_logits=[];all_y=[]
    for i in ids.split(batch):
        with torch.amp.autocast("cuda",enabled=amp,dtype=torch.bfloat16):z=model(X[i].float())
        all_logits.append(z.float().cpu());all_y.append(Y[i].cpu())
    return torch.cat(all_logits),torch.cat(all_y)

def stats(z,y):
    p=z.argmax(-1);k=min(z.shape[-1],5)
    return {"clips":len(y),"accuracy":float((p==y).float().mean()),"top5":float((z.topk(k,dim=-1).indices==y[:,None]).any(1).float().mean()),"macro_f1":float(f1_score(y.numpy(),p.numpy(),average="macro",zero_division=0)),"loss":float(F.cross_entropy(z,y))}

def calibrate(z,y):
    # Validation-only temperature; grid search selects a confidence gate at >=80% accuracy,
    # at least 20 accepted validation clips. If no gate qualifies, abstain by default.
    temps=np.linspace(.5,3.,26);temp=min(temps,key=lambda t:float(F.cross_entropy(z/float(t),y)))
    conf,p=(z/float(temp)).softmax(-1).max(-1);correct=p==y
    candidates=[]
    for thresh in np.linspace(.25,.98,74):
        accept=conf>=float(thresh);n=int(accept.sum())
        if n>=20:
            acc=float(correct[accept].float().mean())
            if acc>=.8:candidates.append((n,acc,float(thresh)))
    thresh=max(candidates)[2] if candidates else 1.01
    return float(temp),float(thresh)

def selective(z,y,temp,thresh):
    conf,p=(z/temp).softmax(-1).max(-1);accept=conf>=thresh;n=int(accept.sum())
    return {"coverage":n/len(y),"accepted":n,"correct_accepted":int(((p==y)&accept).sum()),"accuracy_accepted":float((p[accept]==y[accept]).float().mean()) if n else None}

def main():
    p=argparse.ArgumentParser();p.add_argument("--epochs",type=int,default=60);p.add_argument("--batch-size",type=int,default=96);p.add_argument("--smoke",action="store_true");args=p.parse_args()
    random.seed(42);np.random.seed(42);torch.manual_seed(42);torch.set_num_threads(4)
    if not torch.cuda.is_available():raise RuntimeError("Training requires CUDA")
    dev=torch.device("cuda");amp=torch.cuda.is_bf16_supported()
    if args.smoke:
        m=json.loads((ROOT/"data/splits/include_metadata.json").read_text(encoding="utf8"))["videos"]
        rows=m[:args.batch_size];X=torch.tensor(np.stack([geometry(np.load(ROOT/r["npy_path"],allow_pickle=False)) for r in rows]),device=dev)
        labels=sorted({r["label"] for r in rows});Y=torch.tensor([labels.index(r["label"]) for r in rows],device=dev);splits={k:torch.arange(len(rows),device=dev) for k in ("train","val","test")}
    else:
        m=json.loads((DATA/"manifest.json").read_text(encoding="utf8"));rows=m["rows"];labels=m["labels"]
        X=torch.from_numpy(np.load(DATA/"features.npy",allow_pickle=False)).to(dev)
        Y=torch.tensor([r["class_id"] for r in rows],device=dev)
        assert len(X)==len(rows) and all(r["index"]==i for i,r in enumerate(rows))
        splits={k:torch.tensor([i for i,r in enumerate(rows) if r["split"]==k],device=dev) for k in ("train","val","test")}
        assert len({r["sha256"] for r in rows})==len(rows)
    model=SignClassifier(len(labels)).to(dev)
    opt=torch.optim.AdamW(model.parameters(),lr=8e-4,weight_decay=.002)
    sch=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,mode="min",factor=.5,patience=5,min_lr=2e-5)
    print("INCLUDE model",len(labels),"classes",{k:len(v) for k,v in splits.items()},"batch",args.batch_size,"bf16",amp,flush=True)
    best=None;stale=0;history=[]
    for epoch in range(1,(2 if args.smoke else args.epochs)+1):
        start=time.monotonic();model.train();ids=splits["train"];ids=ids[torch.randperm(len(ids),device=dev)]
        acc=0;loss_sum=0.
        for i in ids.split(args.batch_size):
            x=augment(X[i].float());y=Y[i];opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda",enabled=amp,dtype=torch.bfloat16):
                z=model(x);loss=F.cross_entropy(z,y,label_smoothing=.05)
            if not torch.isfinite(loss):raise RuntimeError("Nonfinite classifier loss")
            loss.backward();nn.utils.clip_grad_norm_(model.parameters(),2.);opt.step()
            acc+=int((z.argmax(-1)==y).sum());loss_sum+=float(loss.detach())*len(i)
        z,y=logits_for(model,X,Y,splits["val"],args.batch_size,amp);v=stats(z,y)
        sch.step(v["loss"])
        h={"epoch":epoch,"train_accuracy":acc/len(ids),"train_loss":loss_sum/len(ids),"validation":v}
        history.append(h)
        print("EPOCH",epoch,"train",round(h["train_accuracy"],4),"dev",json.dumps(v),"seconds",round(time.monotonic()-start,1),"peak MiB",round(torch.cuda.max_memory_allocated()/2**20),flush=True)
        if args.smoke:continue
        key=(-v["macro_f1"],-v["accuracy"],v["loss"])
        if best is None or key<best:
            best=key;stale=0;tmp=OUT.with_suffix(".tmp")
            temp,threshold=calibrate(z,y)
            torch.save({"state_dict":model.state_dict(),"classes":labels,"epoch":epoch,"validation":v,"temperature":temp,"threshold":threshold,"validation_selective":selective(z,y,temp,threshold),"frame_count":FRAMES,"feature_dim":DIM},tmp);tmp.replace(OUT)
        else:stale+=1
        REPORT.write_text(json.dumps({"history":history,"selection":"validation macro F1 then accuracy then loss","classes":len(labels)},indent=2),encoding="utf8")
        if stale>=12 and epoch>=20:break
    if args.smoke:print("SMOKE COMPLETE",flush=True);return
    ck=torch.load(OUT,map_location=dev,weights_only=True);model.load_state_dict(ck["state_dict"])
    z,y=logits_for(model,X,Y,splits["test"],args.batch_size,amp)
    scores=stats(z,y);scores["selective"]=selective(z,y,ck["temperature"],ck["threshold"])
    pred=z.argmax(1);conf=(z/ck["temperature"]).softmax(-1).max(-1).values
    answers=[{"id":rows[int(idx)]["video_path"],"reference":labels[int(yi)],"prediction":labels[int(pi)],"confidence":float(ci)} for idx,yi,pi,ci in zip(splits["test"].cpu(),y,pred,conf)]
    result={"best_epoch":ck["epoch"],"validation":ck["validation"],"validation_selective":ck["validation_selective"],"threshold":ck["threshold"],"temperature":ck["temperature"],"test":scores,"predictions":answers,"limitation":"Isolated seen vocabulary; published clip split, signer-disjoint not verified; no claims for unknown signs or full continuous sentences."}
    TEST.write_text(json.dumps(result,indent=2),encoding="utf8")
    print("TEST",json.dumps({k:v for k,v in result.items() if k!="predictions"}),flush=True)
    print("INCLUDE MVP TRAINING COMPLETE",flush=True)
if __name__=="__main__":main()
