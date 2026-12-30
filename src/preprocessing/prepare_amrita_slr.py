"""Audit and prepare public Amrita SLR videos for cross-corpus evaluation.
Only video members are accepted. We hash each original file, quarantine conflicting
duplicate labels or explicit recording groups, and never use archive paths as output
paths. Filename-derived recording groups are not verified signer identities.
"""
from __future__ import annotations
import argparse,collections,hashlib,json,os,re,shutil,stat,zipfile
from concurrent.futures import ThreadPoolExecutor,as_completed
from pathlib import Path,PurePosixPath
import cv2,mediapipe as mp,numpy as np
from src.preprocessing.step3_preprocess import extract_landmarks
from src.preprocessing.prepare_include_mvp import ROOT,geometry
SRC=ROOT/"data/raw/additional_isl_v1/Amrita_SLR"
OUT=ROOT/"data/amrita_mvp_v1"
VIDEO_EXT={".mp4",".mov",".avi",".mkv"}
# Explicit filename prefixes found in this public release, represented by pseudonymous IDs.
FAMILIES={"krishnaraj":"named_A","manideep":"named_B","nachiketh":"named_C","0403":"session_D"}
def recording_group(filename):
    stem=PurePosixPath(filename).stem.lower()
    for prefix,group in FAMILIES.items():
        if stem.startswith(prefix):return group
    return "unverified"
def atomic(path,value):
    tmp=path.with_suffix(".tmp.json");tmp.write_text(json.dumps(value,indent=2,ensure_ascii=False),encoding="utf8");os.replace(tmp,path)
def audit():
    path=SRC/"Amrita SLR Dataset.zip"
    if not path.exists():raise RuntimeError("Amrita archive is not yet fully downloaded and verified")
    cache=OUT/"source_audit.json"
    if cache.exists():return json.loads(cache.read_text(encoding="utf8"))
    groups=collections.defaultdict(list);excluded=[]
    with zipfile.ZipFile(path) as z:
        files=[i for i in z.infolist() if not i.is_dir()]
        total=sum(i.file_size for i in files)
        if total>2.5e9 or shutil.disk_usage(OUT).free<total+40e9:raise ValueError("Unexpected archive size or low storage")
        for i,info in enumerate(files,1):
            pp=PurePosixPath(info.filename)
            if pp.is_absolute() or ".." in pp.parts or "\\" in info.filename or stat.S_ISLNK(info.external_attr>>16):
                excluded.append({"member":info.filename,"reason":"unsafe entry"});continue
            if pp.suffix.lower() not in VIDEO_EXT:continue
            label=pp.parent.name
            m=re.match(r"^(\d+)\.(.+)$",label)
            if not m or info.file_size>100_000_000:excluded.append({"member":info.filename,"reason":"invalid category or oversized video"});continue
            data=z.read(info);digest=hashlib.sha256(data).hexdigest()
            groups[digest].append({"archive_member":info.filename,"category_id":int(m.group(1)),"label":m.group(2).strip(),"recording_group":recording_group(info.filename),"sha256":digest,"size":len(data),"ext":pp.suffix.lower()})
            if i%200==0:print("HASH",i,"/",len(files),flush=True)
        kept=[]
        for digest,rs in groups.items():
            labels={r["category_id"] for r in rs};known={r["recording_group"] for r in rs if r["recording_group"]!="unverified"}
            if len(labels)>1 or len(known)>1:
                excluded.extend(dict(r,reason="conflicting identical content label/recording group") for r in rs);continue
            # Prefer an explicitly named recording group when identical archive entries differ in naming.
            rs.sort(key=lambda r:(r["recording_group"]=="unverified",r["archive_member"]))
            r=rs[0];out=OUT/"videos"/(r["sha256"]+r["ext"])
            if not out.exists():
                tmp=out.with_suffix(out.suffix+".tmp")
                with z.open(r["archive_member"]) as source,tmp.open("wb") as dest:shutil.copyfileobj(source,dest,1024*1024)
                os.replace(tmp,out)
            r=dict(r,path=out.relative_to(OUT).as_posix());kept.append(r)
            excluded.extend(dict(q,reason="duplicate identical content") for q in rs[1:])
    value={"dataset":"Amrita SLR","doi":"10.17632/dtg9s785v8.1","license":"CC BY 4.0","original_members":len(files),"rows":kept,"excluded":excluded,"note":"Filename prefixes are recording-family proxies, not verified signer IDs. Never claim verified signer independence."}
    atomic(cache,value)
    print("AUDIT COMPLETE",len(kept),"unique",len({r["category_id"] for r in kept}),"classes",len(excluded),"excluded",collections.Counter(r["recording_group"] for r in kept),flush=True)
    return value
def extract(r):
    path=OUT/r["path"];target=OUT/"arrays"/(r["sha256"]+".npy")
    if target.exists():
        x=np.load(target,allow_pickle=False)
        if x.shape==(48,352) and np.isfinite(x).all():return dict(r,array=target.relative_to(OUT).as_posix()),None
    cap=cv2.VideoCapture(str(path))
    try:
        fps=float(cap.get(cv2.CAP_PROP_FPS));n=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if not cap.isOpened() or not 0<fps<=240 or n<3 or n/fps>20:raise ValueError("Invalid video")
        # Bound CPU work; fixed 48-frame downstream resampling preserves overall trajectory.
        num=min(n,128,max(8,round(n/fps*18)));ids=set(np.linspace(0,n-1,num).round().astype(int).tolist())
        opts=mp.tasks.vision.HolisticLandmarkerOptions(base_options=mp.tasks.BaseOptions(model_asset_path=str(ROOT/"holistic_landmarker.task")),running_mode=mp.tasks.vision.RunningMode.VIDEO)
        frames=[]
        with mp.tasks.vision.HolisticLandmarker.create_from_options(opts) as det:
            for i in range(n):
                if not cap.grab():break
                if i not in ids:continue
                ok,f=cap.retrieve()
                if not ok:continue
                if f.shape[1]>640:f=cv2.resize(f,(640,round(f.shape[0]*640/f.shape[1])),interpolation=cv2.INTER_AREA)
                rgb=cv2.cvtColor(f,cv2.COLOR_BGR2RGB);rs=det.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB,data=rgb),int(i/fps*1000));frames.append(extract_landmarks(rs))
        raw=np.asarray(frames,dtype=np.float32);x=geometry(raw).astype(np.float16)
        tmp=target.with_suffix(".tmp.npy");np.save(tmp,x,allow_pickle=False);os.replace(tmp,target)
        return dict(r,fps=fps,source_frames=n,pose_frames=len(raw),array=target.relative_to(OUT).as_posix()),None
    except (ValueError,OSError,RuntimeError) as e:return None,{"sha256":r["sha256"],"reason":str(e)}
    finally:cap.release()
def main():
    p=argparse.ArgumentParser();p.add_argument("--workers",type=int,default=3);p.add_argument("--audit-only",action="store_true");p.add_argument("--smoke",action="store_true");a=p.parse_args()
    cv2.setNumThreads(1);OUT.mkdir(parents=True,exist_ok=True);(OUT/"videos").mkdir(exist_ok=True);(OUT/"arrays").mkdir(exist_ok=True)
    d=audit()
    if a.audit_only:return
    rows=d["rows"][:6] if a.smoke else d["rows"];done=[];errors=[]
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        fs=[pool.submit(extract,r) for r in rows]
        for f in as_completed(fs):
            r,e=f.result()
            if e:errors.append(e)
            else:done.append(r)
            if (len(done)+len(errors))%25==0 or a.smoke:print("POSE",len(done)+len(errors),"/",len(rows),"valid",len(done),"errors",len(errors),flush=True)
    if a.smoke:print("AMRITA SMOKE COMPLETE",len(done),len(errors),flush=True);return
    assert len({r["sha256"] for r in done})==len(done)
    atomic(OUT/"manifest.json",dict(d,rows=done,pose_errors=errors))
    print("AMRITA PREPARATION COMPLETE",len(done),"valid",len(errors),"pose errors",len({r["category_id"] for r in done}),"classes",collections.Counter(r["recording_group"] for r in done),flush=True)
if __name__=="__main__":main()
