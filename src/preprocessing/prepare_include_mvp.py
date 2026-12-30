"""Prepare an isolated-sign recognizer on the original INCLUDE paper split.
Uses existing landmark arrays; source-file and pose-content hashes quarantine
duplicates crossing partitions. No old files are modified.
"""
from __future__ import annotations
import argparse, collections, hashlib, json, os, re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import requests

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/"data/include_mvp_v1"
META=ROOT/"data/splits/include_metadata.json"
FRAMES=48
DIM=352
URL="https://raw.githubusercontent.com/AI4Bharat/INCLUDE"
def hash_file(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for data in iter(lambda:f.read(1024*1024),b""):h.update(data)
    return h.hexdigest()

def geometry(raw,frames=FRAMES):
    raw=np.asarray(raw,dtype=np.float32)
    if raw.ndim!=2 or raw.shape[1]!=1692 or len(raw)<3 or not np.isfinite(raw).all():raise ValueError("bad landmarks")
    body=raw[:,:132].reshape(-1,33,4);hands=raw[:,-126:].reshape(-1,2,21,3)
    body_seen=(body[:,:,3]>.05)&np.any(body[:,:,:3]!=0,axis=-1)
    hand_seen=np.any(hands!=0,axis=(2,3))
    if not hand_seen.any():raise ValueError("no hands")
    shoulders=body[:,[11,12],:3]
    center=shoulders.mean(1)
    dist=np.linalg.norm(shoulders[:,0,:2]-shoulders[:,1,:2],axis=1)
    good=body_seen[:,11]&body_seen[:,12]&(dist>.005)
    scale=float(np.median(dist[good])) if good.any() else .2
    c=np.median(center[good],axis=0) if good.any() else np.array([.5,.5,0.])
    center=np.where(good[:,None],center,c)
    sd=np.where(good,dist,scale).clip(max(scale*.35,.01),None)
    bp=(body[:,:25,:3]-center[:,None,:])/sd[:,None,None]
    bp=np.where(body_seen[:,:25,None],bp,0.).clip(-6,6)
    bfeat=np.concatenate([bp,np.clip(body[:,:25,3:4],0,1)*body_seen[:,:25,None]],-1).reshape(len(raw),100)
    hp=(hands[:,:,:,:2]-center[:,None,None,:2])/sd[:,None,None,None]
    hp=np.where(hand_seen[:,:,None,None],hp,0.).clip(-6,6)
    conf=np.broadcast_to(hand_seen[:,:,None,None],(len(raw),2,21,1))
    hfeat=np.concatenate([hp,conf],-1).reshape(len(raw),126)
    palm=np.linalg.norm(hands[:,:,9,:2]-hands[:,:,0,:2],axis=-1)
    local=(hands-hands[:,:,0:1,:])/np.maximum(palm[:,:,None,None],.01)
    local=np.where(hand_seen[:,:,None,None],local,0.).clip(-5,5).reshape(len(raw),126)
    x=np.concatenate([bfeat,hfeat,local],axis=1)
    # Preserve full sign trajectory with uniform temporal interpolation.
    sample=np.linspace(0,len(x)-1,frames)
    lo=sample.astype(int);hi=np.minimum(lo+1,len(x)-1);a=(sample-lo)[:,None].astype(np.float32)
    out=(x[lo]*(1-a)+x[hi]*a).astype(np.float32)
    if out.shape!=(frames,DIM) or not np.isfinite(out).all():raise ValueError("bad geometry")
    return out

def atomic(path,value):
    temp=path.with_suffix(path.suffix+".tmp")
    temp.write_text(json.dumps(value,indent=2,ensure_ascii=False),encoding="utf8")
    os.replace(temp,path)

def main():
    p=argparse.ArgumentParser();p.add_argument("--workers",type=int,default=4);p.add_argument("--smoke",action="store_true");args=p.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    revision="master"; source_hashes={}
    remote={}; exclusions=[]
    def get(s):
        local=OUT/f"include_{s}.txt"
        if not local.exists():
            res=requests.get(f"{URL}/{revision}/train_test_paths/include_{s}.txt",timeout=30);res.raise_for_status();local.write_bytes(res.content)
        contents=local.read_bytes();source_hashes[s]=hashlib.sha256(contents).hexdigest()
        return s,[x.strip().replace("\\","/") for x in contents.decode("utf8").splitlines() if x.strip()]
    with ThreadPoolExecutor(max_workers=3) as ex:
        for s,paths in ex.map(get,("train","val","test")):
            for path in paths:
                key=str(Path(path).with_suffix("")).replace("\\","/").casefold()
                if key in remote:raise ValueError("Published split collision "+path)
                remote[key]=s
    local=json.loads(META.read_text(encoding="utf8"))["videos"]; seen=set();tasks=[]
    for r in local:
        key=str(Path(r["video_path"].replace("\\","/").split("data/raw/INCLUDE/",1)[-1]).with_suffix("")).replace("\\","/").casefold()
        if key in seen:raise ValueError("Duplicate local path")
        seen.add(key)
        if key not in remote:exclusions.append({"path":r["video_path"],"reason":"not in published split"});continue
        if re.fullmatch(r"extra",r["label"],re.I):exclusions.append({"path":r["video_path"],"reason":"non-linguistic extra label"});continue
        tasks.append(dict(r,split=remote[key]))
    missing=sorted(set(remote)-seen)
    print("Official",collections.Counter(remote.values()),"local matched",collections.Counter(r["split"] for r in tasks),"missing",len(missing),"excluded",len(exclusions),flush=True)
    if args.smoke:tasks=tasks[:16]
    def convert(r):
        try:
            path=ROOT/r["npy_path"];raw=np.load(path,allow_pickle=False)
            arr=geometry(raw)
            # Hash unnormalized cached pose and raw recording (official source file).
            source=hash_file(ROOT/r["video_path"]);ph=hashlib.sha256(np.ascontiguousarray(raw).tobytes()).hexdigest()
            return dict(r,sha256=source,pose_sha256=ph),arr,None
        except (OSError,ValueError) as e:return r,None,str(e)
    items=[]
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        for i,(r,x,error) in enumerate(ex.map(convert,tasks),1):
            if error:exclusions.append({"path":r["video_path"],"reason":error})
            else:items.append((r,x))
            if i%200==0 or args.smoke:print("Prepared",i,"/",len(tasks),"valid",len(items),flush=True)
    if args.smoke:
        print("SMOKE COMPLETE",len(items),items[0][1].shape,flush=True);return
    forbidden=set()
    for field in ("sha256","pose_sha256"):
        groups=collections.defaultdict(list)
        for i,(r,x) in enumerate(items):groups[r[field]].append(i)
        for group in groups.values():
            if len(group)<2:continue
            records=[items[i][0] for i in group]
            if len({(r["split"],r["label"]) for r in records})>1:forbidden.update(group)
            else:forbidden.update(group[1:])
    kept=[]
    for i,(r,x) in enumerate(items):
        if i in forbidden:exclusions.append({"path":r["video_path"],"reason":"duplicate source or cached pose"})
        else:kept.append((r,x))
    classes=sorted({r["label"] for r,x in kept if r["split"]=="train"})
    lookup={c:i for i,c in enumerate(classes)}
    rows=[];data=[]
    for r,x in kept:
        if r["label"] not in lookup:
            exclusions.append({"path":r["video_path"],"reason":"class absent in train"});continue
        rows.append(dict(r,index=len(data),class_id=lookup[r["label"]]))
        data.append(x.astype(np.float16))
    for key in ("sha256","pose_sha256"):
        assert len({r[key] for r in rows})==len(rows)
    matrix=np.stack(data)
    tmp=OUT/"features.tmp.npy";np.save(tmp,matrix,allow_pickle=False);os.replace(tmp,OUT/"features.npy")
    atomic(OUT/"manifest.json",{"source":"AI4Bharat/INCLUDE original paper train_test_paths","revision":revision,"split_file_hashes":source_hashes,"labels":classes,"frames":FRAMES,"dim":DIM,"rows":rows,"missing_published_paths":missing,"excluded":exclusions,"note":"Original clip partitions, not verified signer-disjoint."})
    print("INCLUDE MVP DATA COMPLETE",collections.Counter(r["split"] for r in rows),"classes",len(classes),"shape",matrix.shape,"exclusions",len(exclusions),flush=True)
if __name__=="__main__":main()
