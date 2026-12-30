"""Explicit, pre-segmented ISL fingerspelling transcription.
No automatic fingerspelling detection, dictionary correction, or sentence translation.
"""
from __future__ import annotations
import hashlib,json,threading,time
from pathlib import Path
import cv2,mediapipe as mp,numpy as np,torch
from src.preprocessing.prepare_isl_fingerspelling_dense import geometry
from src.preprocessing.step3_preprocess import extract_landmarks
from src.training.train_isl_fingerspelling_dense import Model,decode
ROOT=Path(__file__).resolve().parents[2]
CK=ROOT/'checkpoints/isl_fingerspelling_dense_ctc_v1.pt'
REPORT=ROOT/'reports/isl_fingerspelling_test_v1.json'
_MAX_SECONDS=12
_LOCK=threading.Lock();_MODEL=None
def availability():
    if not REPORT.is_file() or not CK.is_file():return None
    try:
        r=json.loads(REPORT.read_text(encoding='utf8'));m=r['arms']['dense_ctc']
        # Only the preselected development model can enter this reviewed mode.
        if r['protocol']['selected_on_dev']!='dense_ctc' or m['cer_including_failed_as_blank']>.25 or m['exact_segment_accuracy']<.2:return None
        with CK.open('rb') as f:h=hashlib.file_digest(f,'sha256').hexdigest()
        if h!=r['protocol']['checkpoint_sha256']['dense_ctc']:return None
        return {'cer':m['char_error_rate'],'conservative_cer':m['cer_including_failed_as_blank'],'exact':m['exact_segment_accuracy'],'n':m['n'],'expected':r['expected_clips']}
    except (OSError,ValueError,KeyError,TypeError):return None
def load():
    global _MODEL
    with _LOCK:
        if _MODEL is None:
            if availability() is None:raise RuntimeError('Fingerspelling checkpoint has not passed independent evaluation.')
            ck=torch.load(CK,map_location='cpu',weights_only=True)
            model=Model(len(ck['labels'])+1);model.load_state_dict(ck['state_dict'],strict=True);model.eval()
            # The compact model uses CPU; landmark extraction dominates latency.
            _MODEL=(model,ck['labels'])
        return _MODEL
def landmarks(path):
    cap=cv2.VideoCapture(str(path))
    try:
        fps=float(cap.get(cv2.CAP_PROP_FPS));n=int(cap.get(cv2.CAP_PROP_FRAME_COUNT));w=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH));h=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if not cap.isOpened() or not 0<fps<120 or not 3<=n<=fps*_MAX_SECONDS or w<=0 or h<=0:raise ValueError('Use a readable, complete fingerspelled word or name, at most 12 seconds.')
        stride=max(1,round(fps/15));raw=[]
        opts=mp.tasks.vision.HolisticLandmarkerOptions(base_options=mp.tasks.BaseOptions(model_asset_path=str(ROOT/'holistic_landmarker.task')),running_mode=mp.tasks.vision.RunningMode.VIDEO)
        with mp.tasks.vision.HolisticLandmarker.create_from_options(opts) as det:
            for i in range(n):
                if not cap.grab():raise ValueError('Video stopped before the expected end.')
                if i%stride:continue
                ok,frame=cap.retrieve()
                if not ok:raise ValueError('Could not decode a video frame.')
                if frame.shape[1]>640:frame=cv2.resize(frame,(640,round(frame.shape[0]*640/frame.shape[1])),interpolation=cv2.INTER_AREA)
                rgb=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
                raw.append(extract_landmarks(det.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB,data=rgb),round(i/fps*1000))))
        x,seen=geometry(np.asarray(raw,dtype=np.float32),w,h)
        if len(x)<4 or not np.isfinite(x).all() or seen.any(1).sum()<4 or seen.any(1).mean()<.5:raise ValueError('Hands were not visible frequently enough. Record again with both hands and upper body in frame.')
        return x.astype(np.float16).astype(np.float32),float(seen.any(1).mean())
    finally:cap.release()
@torch.inference_mode()
def transcribe_features(features):
    model,labels=load();x=torch.from_numpy(np.asarray(features,dtype=np.float32)).unsqueeze(0)
    with _LOCK:z,_=model(x,torch.tensor([x.shape[1]]))
    return decode(z[0],labels)
def transcribe(path):
    if not path:return '','Upload or record one fingerspelled word or name.'
    try:
        started=time.perf_counter();x,seen=landmarks(path);s=transcribe_features(x);elapsed=time.perf_counter()-started
        if not s.strip():return '','No letters decoded. Try another recording.'
        return s,f'Candidate only. Review every letter and edit before adding. Hands detected in {seen:.0%} of sampled frames; processing {elapsed:.1f}s.'
    except (ValueError,RuntimeError,OSError) as e:return '',f'Could not transcribe: {e}'
def review(value,ready,tokens):
    """A valid explicitly reviewed word/phrase may be appended; never auto-add."""
    tokens=list(tokens or []);s=' '.join((value or '').strip().split())
    if not ready:return tokens,' '.join(tokens),f'{len(tokens)} items added','Recognize a recording first.','',False
    if not s or len(s)>100 or any(not(c.isascii() and (c.isalnum() or c in " .-'()")) for c in s):
        return tokens,' '.join(tokens),f'{len(tokens)} items added','Enter the corrected spelling (letters, numbers, spaces, basic punctuation).',value,True
    tokens.append(s)
    return tokens,' '.join(tokens),f'{len(tokens)} items added','Reviewed spelling added.','',False
