"""Pinned ISL-FS dense release. Prepare train/dev first using official signer split.
Annotations are frame ranges; sample every other frame without interpolation.
Download & CPU landmarker pipeline; no test clips read during development.
"""
import argparse,collections,concurrent.futures,csv,hashlib,json,pathlib,sqlite3,time
import cv2,numpy as np,requests,mediapipe as mp
from src.preprocessing.step3_preprocess import extract_landmarks
ROOT=pathlib.Path(__file__).resolve().parents[2];D=ROOT/'data/isl_fingerspelling_dense_v1'
REPO='kirandevraj/ISL-Fingerspelling'
def readcsv(n):
    with (D/n).open(encoding='utf8',newline='') as f:return list(csv.DictReader(f))
def plan():
    meta=json.loads((D/'repository_metadata.json').read_text(encoding='utf8'));files={x['rfilename']:x for x in meta['siblings']}
    splits=readcsv('signer_split.csv');times=readcsv('letter_timestamps.csv');letters=collections.defaultdict(list)
    for r in times:letters[r['uid']].append(r)
    old=json.loads((ROOT/'data/glosl_scale_v1/manifest.json').read_text(encoding='utf8'));bad={r['video_ref'] for r in old['rows'] if r['split'] in ('dev','test')}
    with sqlite3.connect((ROOT/'data/every_sign_counts_research_v1/annotations.db').resolve().as_uri()+'?mode=ro',uri=True) as db:bad|={r[0] for r in db.execute('select distinct youtube_id from isl_spot_units')}
    rows=[]
    for r in splits:
        uid=r['uid'];src=uid.rsplit('_seg',1)[0];p='videos/'+uid+'.mp4'
        if r['split']=='test':sp='test'
        elif src in bad:sp='excluded'
        else:sp='dev' if int(hashlib.sha256(('fs-v1:'+src).encode()).hexdigest()[:8],16)%100<15 else 'train'
        a=sorted(letters[uid],key=lambda x:int(x['start_frame']));bounds=[{'char':x['letter'],'start':int(x['start_frame']),'end':int(x['end_frame'])} for x in a]
        assert all(x['video_id']==src and x['signer']==r['signer'] for x in a)
        f=files[p];rows.append(dict(uid=uid,source=src,signer=r['signer'],split=sp,official_split=r['split'],path=p,size=f['size'],sha256=(f.get('lfs') or {}).get('sha256'),fps=float(a[0]['fps']),bounds=bounds,text=''.join(x['char'] for x in bounds)))
    by=collections.defaultdict(set)
    for r in rows:
        if r['split']!='excluded':by[r['source']].add(r['split'])
    assert not any(len(s)>1 for s in by.values()),'source crosses split'
    out={'revision':meta['sha'],'rows':rows,'note':'Official signer-independent test signer_02; train/dev source hash partition on other two signers; exclude prior GloSL dev/test and ISLSpot sources from training/development. Test untouched until frozen selection.'}
    path=D/'plan.json'
    if path.exists():assert json.loads(path.read_text(encoding='utf8'))==out
    else:path.write_text(json.dumps(out,indent=2),encoding='utf8')
    return out
def hashfile(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def download(r,rev):
    p=D/r['path'];p.parent.mkdir(exist_ok=True)
    for attempt in range(3):
        try:
            if p.is_file() and p.stat().st_size==r['size']:
                h=hashfile(p)
                if not r['sha256'] or h==r['sha256']:return r,h
            tmp=p.with_suffix('.part');h=hashlib.sha256();size=0
            with requests.get(f'https://huggingface.co/datasets/{REPO}/resolve/{rev}/{r["path"]}',stream=True,timeout=(20,45)) as resp:
                resp.raise_for_status()
                with tmp.open('wb') as f:
                    for b in resp.iter_content(256*1024):
                        size+=len(b);assert size<=r['size'];f.write(b);h.update(b)
            digest=h.hexdigest();assert size==r['size'] and (not r['sha256'] or digest==r['sha256'])
            tmp.replace(p);return r,digest
        except (requests.RequestException,OSError,AssertionError):
            if attempt==2:raise
            time.sleep(2*(attempt+1))
def geometry(raw,w,h):
    body=raw[:,:132].reshape(-1,33,4).copy();hand=raw[:,-126:].reshape(-1,2,21,3).copy()
    aspect=w/h;body[:,:,0]*=aspect;hand[:,:,:,0]*=aspect
    bv=(body[:,:,3]>.05)&np.any(body[:,:,:3]!=0,-1);hv=np.any(hand!=0,axis=(2,3))
    shoulder=body[:,[11,12],:3];s=shoulder.mean(1);dist=np.linalg.norm(shoulder[:,0,:2]-shoulder[:,1,:2],axis=1)
    good=bv[:,11]&bv[:,12]&(dist>.01);center=np.median(s[good],axis=0) if good.any() else np.array([aspect*.5,.5,0.]);scale=float(np.median(dist[good])) if good.any() else .25
    s=np.where(good[:,None],s,center);dist=np.maximum(np.where(good,dist,scale),max(.01,scale*.35))
    b=(body[:,:25,:3]-s[:,None,:])/dist[:,None,None];b=np.where(bv[:,:25,None],b,0).clip(-6,6)
    b=np.concatenate([b,body[:,:25,3:4]*bv[:,:25,None]],-1).reshape(len(raw),100)
    hp=(hand[:,:,:,:2]-s[:,None,None,:2])/dist[:,None,None,None];hp=np.where(hv[:,:,None,None],hp,0).clip(-6,6)
    conf=np.broadcast_to(hv[:,:,None,None],(len(raw),2,21,1))
    hg=np.concatenate([hp,conf],-1).reshape(len(raw),126);palm=np.linalg.norm(hand[:,:,9,:2]-hand[:,:,0,:2],axis=-1)
    local=(hand-hand[:,:,0:1,:])/np.maximum(palm[:,:,None,None],.01);local=np.where(hv[:,:,None,None],local,0).clip(-5,5).reshape(len(raw),126)
    return np.concatenate([b,hg,local],1).astype(np.float32),hv
def prepare(r,digest):
    p=D/r['path'];target=D/'arrays'/f'{r["uid"]}.npz';target.parent.mkdir(exist_ok=True)
    cap=cv2.VideoCapture(str(p))
    try:
        fps=float(cap.get(cv2.CAP_PROP_FPS));n=int(cap.get(cv2.CAP_PROP_FRAME_COUNT));w=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH));h=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        assert cap.isOpened() and 0<fps<120 and n>=3 and w>0 and h>0
        end=max(x['end'] for x in r['bounds'])
        # Original annotation frame indices refer to released clip frames, validate duration.
        if abs(n/fps-end/r['fps'])>max(.15,3/r['fps']):
            raise ValueError(f'annotation/video duration mismatch {n}/{fps} vs {end}/{r["fps"]}')
        if target.exists():
            with np.load(target,allow_pickle=False) as q:
                x=q['features'];idx=q['frame_index'];vis=q['hand_seen']
                assert len(x)==len(idx)==len(vis) and x.shape[1]==352 and np.isfinite(x).all()
        else:
            stride=max(1,round(fps/15));raw=[];idx=[]
            opts=mp.tasks.vision.HolisticLandmarkerOptions(base_options=mp.tasks.BaseOptions(model_asset_path=str(ROOT/'holistic_landmarker.task')),running_mode=mp.tasks.vision.RunningMode.VIDEO)
            with mp.tasks.vision.HolisticLandmarker.create_from_options(opts) as det:
                for i in range(n):
                    if not cap.grab():break
                    if i%stride:continue
                    ok,frame=cap.retrieve()
                    if not ok:raise ValueError('frame decode failed')
                    if frame.shape[1]>640:frame=cv2.resize(frame,(640,round(frame.shape[0]*640/frame.shape[1])),interpolation=cv2.INTER_AREA)
                    rgb=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB);out=det.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB,data=rgb),round(i/fps*1000))
                    raw.append(extract_landmarks(out));idx.append(round(i/fps*r['fps']))
            raw=np.asarray(raw,dtype=np.float32);idx=np.asarray(idx,dtype=np.int32);assert raw.ndim==2 and raw.shape[1]==1692 and len(raw)>=2
            x,vis=geometry(raw,w,h);assert np.isfinite(x).all()
            tmp=target.with_suffix('.tmp.npz');np.savez(tmp,features=x.astype(np.float16),frame_index=idx,hand_seen=vis);tmp.replace(target)
        # Zero-hand clips remain in eval to avoid inflated accuracy.
        return dict(r,raw_sha256=digest,array=target.relative_to(D).as_posix(),decoded_frames=n,decoded_fps=fps,n_frames=len(x),both_hand_fraction=float(vis.all(1).mean()),any_hand_fraction=float(vis.any(1).mean()))
    finally:cap.release()
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--split',choices=['development','test'],default='development');ap.add_argument('--workers',type=int,default=4);ap.add_argument('--smoke',action='store_true');args=ap.parse_args()
    cv2.setNumThreads(1);d=plan();rows=[r for r in d['rows'] if r['split'] in (('train','dev') if args.split=='development' else ('test',))]
    if args.smoke:rows=rows[:8]
    print('FS PLAN',args.split,dict(collections.Counter(r['split'] for r in rows)),sum(r['size'] for r in rows),'bytes',flush=True)
    results=[];errors=[];downloads=0
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as dp,concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pp:
        df={dp.submit(download,r,d['revision']):r for r in rows};pf={}
        for f in concurrent.futures.as_completed(df):
            r=df[f]
            try:r,h=f.result();downloads+=1;pf[pp.submit(prepare,r,h)]=r
            except Exception as e:errors.append({'uid':r['uid'],'stage':'download','error':str(e)[:200]})
            if downloads%50==0:print('FS DOWNLOADED',downloads,'/',len(rows),'errors',len(errors),flush=True)
            for g in [q for q in pf if q.done()]:
                r=pf.pop(g)
                try:results.append(g.result())
                except Exception as e:errors.append({'uid':r['uid'],'stage':'prepare','error':str(e)[:200]})
                if (len(results)+len(errors))%50==0:print('FS PREPARED',len(results),'errors',len(errors),flush=True)
        for g in concurrent.futures.as_completed(pf):
            r=pf[g]
            try:results.append(g.result())
            except Exception as e:errors.append({'uid':r['uid'],'stage':'prepare','error':str(e)[:200]})
            if (len(results)+len(errors))%50==0:print('FS PREPARED',len(results),'errors',len(errors),flush=True)
    grouped=collections.defaultdict(list)
    for r in results:grouped[r['raw_sha256']].append(r)
    kept=[]
    for rs in grouped.values():
        if len({(x['split'],x['text']) for x in rs})>1:
            errors.extend({'uid':x['uid'],'stage':'audit','error':'duplicate cross split or label conflict'} for x in rs);continue
        kept.append(sorted(rs,key=lambda x:x['uid'])[0]);errors.extend({'uid':x['uid'],'stage':'audit','error':'duplicate'} for x in sorted(rs,key=lambda x:x['uid'])[1:])
    report={'revision':d['revision'],'rows':sorted(kept,key=lambda x:x['uid']),'errors':errors,'note':d['note']}
    name='smoke_manifest.json' if args.smoke else args.split+'_manifest.json'
    tmp=D/(name+'.tmp');tmp.write_text(json.dumps(report,indent=2),encoding='utf8');tmp.replace(D/name)
    print('FS PREP COMPLETE',len(kept),dict(collections.Counter(r['split'] for r in kept)),'errors',len(errors),'any hand',np.mean([r['any_hand_fraction'] for r in kept]) if kept else 0,flush=True)
if __name__=='__main__':main()
