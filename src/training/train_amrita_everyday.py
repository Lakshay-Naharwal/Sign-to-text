"""Focused everyday-sign prototype from Amrita + matching INCLUDE signs.
Train only explicit filename families A/B, validation recording session D, test C.
The recording groups are proxies (not verified distinct signers); C was already used
for research CV, so final result is comparative, not a pristine new blind benchmark.
No unknown-family examples are trained on. Do not replace the original 262 model.
"""
import argparse,collections,json,random,re
import numpy as np
import torch
from torch.nn import functional as F
from src.preprocessing.prepare_include_mvp import ROOT,OUT as DATA
from src.preprocessing.prepare_amrita_slr import OUT as AMRITA
from src.training.train_include_mvp import SignClassifier,OUT as WORDS,augment,logits_for,stats,selective

OUT=ROOT/"checkpoints/amrita_everyday_v1.pt"
REPORT=ROOT/"reports/amrita_everyday_v1.json"
def norm(s):return re.sub(r"[^a-z0-9]","",re.sub(r"^\s*\d+\.\s*","",s).lower())
def calibrate(z,y):
    temp=float(min(np.linspace(.5,4,36),key=lambda t:float(F.cross_entropy(z/float(t),y))))
    conf,p=(z/temp).softmax(-1).max(-1);correct=p==y
    options=[]
    for th in np.linspace(.25,.99,75):
        accept=conf>=float(th);n=int(accept.sum())
        if n>=20 and float(correct[accept].float().mean())>=.8: options.append((n,float(correct[accept].float().mean()),float(th)))
    return temp,max(options)[2] if options else 1.01
def main():
    p=argparse.ArgumentParser();p.add_argument("--epochs",type=int,default=50);p.add_argument("--batch-size",type=int,default=48);a=p.parse_args()
    device=torch.device("cuda");amp=torch.cuda.is_bf16_supported();torch.set_num_threads(4);torch.manual_seed(42);random.seed(42);np.random.seed(42)
    ma=json.loads((AMRITA/"manifest.json").read_text(encoding="utf8"));a_rows=ma["rows"]
    cats={r["category_id"]:r["label"] for r in a_rows};labels=[cats[i] for i in sorted(cats)];lookup={norm(s):i for i,s in enumerate(labels)}
    d=json.loads((DATA/"manifest.json").read_text(encoding="utf8"));source=d["rows"];base=torch.load(WORDS,map_location="cpu",weights_only=True);old=base["classes"];oldmap={norm(s):i for i,s in enumerate(old)}
    AX=torch.from_numpy(np.stack([np.load(AMRITA/r["array"],allow_pickle=False) for r in a_rows])).to(device)
    AY=torch.tensor([lookup[norm(r["label"])] for r in a_rows],device=device)
    src=[r for r in source if norm(r["label"]) in lookup]
    matrix=np.load(DATA/"features.npy",mmap_mode="r",allow_pickle=False)
    SX=torch.from_numpy(np.stack([matrix[r["index"]] for r in src])).to(device)
    SY=torch.tensor([lookup[norm(r["label"])] for r in src],device=device)
    groups={k:torch.tensor([i for i,r in enumerate(a_rows) if r["recording_group"] in vs],device=device) for k,vs in {"train":("named_A","named_B"),"val":("session_D",),"test":("named_C",)}.items()}
    ss={k:torch.tensor([i for i,r in enumerate(src) if r["split"]==k],device=device) for k in ("train","val","test")}
    model=SignClassifier(len(labels)).to(device)
    missing,unexpected=model.load_state_dict({k:v for k,v in base["state_dict"].items() if not k.startswith("head.4.")},strict=False);assert not unexpected and all(k.startswith("head.4.") for k in missing)
    with torch.no_grad():
        for i,l in enumerate(labels):
            if norm(l) in oldmap:
                j=oldmap[norm(l)];model.head[4].weight[i].copy_(base["state_dict"]["head.4.weight"][j]);model.head[4].bias[i].copy_(base["state_dict"]["head.4.bias"][j])
    opt=torch.optim.AdamW([{"params":[p for k,p in model.named_parameters() if not k.startswith("head.4.")],"lr":1.8e-4},{"params":model.head[4].parameters(),"lr":8e-4}],weight_decay=.002)
    best=None;stale=0;history=[]
    print("Everyday",len(labels),"labels", {k:len(v) for k,v in groups.items()},"INCLUDE subset",{k:len(v) for k,v in ss.items()},flush=True)
    for epoch in range(1,a.epochs+1):
        model.train();ids=groups["train"];ids=ids[torch.randperm(len(ids),device=device)]
        for b in ids.split(a.batch_size//2):
            j=ss["train"][torch.randint(len(ss["train"]),(len(b),),device=device)]
            x=augment(torch.cat([AX[b].float(),SX[j].float()]));y=torch.cat([AY[b],SY[j]])
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda",enabled=amp,dtype=torch.bfloat16):z=model(x);loss=F.cross_entropy(z,y,label_smoothing=.05)
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),2.);opt.step()
        z,y=logits_for(model,AX,AY,groups["val"],96,amp);v=stats(z,y)
        sz,sy=logits_for(model,SX,SY,ss["val"],96,amp);sv=stats(sz,sy)
        score=(-v["macro_f1"],-v["accuracy"],v["loss"]);history.append({"epoch":epoch,"amrita_validation":v,"source_validation":sv})
        if epoch%5==0 or epoch==1:print("EPOCH",epoch,"Amrita dev",v["accuracy"],"macro F1",v["macro_f1"],"INCLUDE dev",sv["accuracy"],flush=True)
        if best is None or score<best:
            best=score;stale=0;temp,th=calibrate(z,y)
            ck={"state_dict":model.state_dict(),"classes":labels,"epoch":epoch,"validation":v,"source_validation":sv,"temperature":temp,"threshold":th,"validation_selective":selective(z,y,temp,th),"course":"Amrita recording family proxy train A/B, dev session D, test C; no verified signer identity.","frame_count":48,"feature_dim":352}
            tmp=OUT.with_suffix(".tmp");torch.save(ck,tmp);tmp.replace(OUT)
        else:stale+=1
        if epoch>=20 and stale>=12:break
    ck=torch.load(OUT,map_location=device,weights_only=True);model.load_state_dict(ck["state_dict"])
    z,y=logits_for(model,AX,AY,groups["test"],96,amp);result=stats(z,y);result["selective"]=selective(z,y,ck["temperature"],ck["threshold"])
    sz,sy=logits_for(model,SX,SY,ss["test"],96,amp);source=stats(sz,sy)
    pred=z.argmax(1);conf=(z/ck["temperature"]).softmax(-1).max(-1).values
    answer=[{"reference":labels[int(yi)],"prediction":labels[int(pi)],"confidence":float(ci),"overlaps_include":norm(labels[int(yi)]) in oldmap} for yi,pi,ci in zip(y,pred,conf)]
    report={"selected_epoch":ck["epoch"],"classes":labels,"history":history,"validation":ck["validation"],"validation_selective":ck["validation_selective"],"threshold":ck["threshold"],"temperature":ck["temperature"],"amrita_named_C_test":result,"include_matching_subset_test":source,"predictions":answer,"note":"49 fixed signs, filename recording groups not verified signers, family C previously part of CV. No unverified family trained. Not continuous translation."}
    REPORT.write_text(json.dumps(report,indent=2),encoding="utf8");print("TEST",json.dumps({k:v for k,v in report.items() if k not in ("history","predictions","classes")}),flush=True);print("EVERYDAY MODEL COMPLETE",flush=True)
if __name__=="__main__":main()
