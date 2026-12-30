"""Portable, CPU-only inference for the public INCLUDE demo.
Uses exactly the validated classifier, landmark extractor and geometry.
No training records, personal metadata, or restricted checkpoints required.
"""
from __future__ import annotations
import hashlib, os, re, tempfile, threading, urllib.request
from pathlib import Path
import cv2
import mediapipe as mp
import numpy as np
import torch
from src.preprocessing.prepare_include_mvp import ROOT, geometry
from src.preprocessing.preprocess_include import extract_landmarks
from src.training.train_include_mvp import SignClassifier
from src.inference.paused_signs import recognize_paused

CHECKPOINT = ROOT / "checkpoints/include_mvp_v1.pt"
CK_SHA = "2f87ddee7c22c110c036955243f297f1b50a8ec9ca4127235afa94ac98f7be9e"
TASK_SHA = "e2dab61191e2dcd0a15f943d8e3ed1dce13c82dfa597b9dd39f562975a50c3f8"
TASK_BYTES = 13683609
TASK_URL = "https://storage.googleapis.com/mediapipe-models/holistic_landmarker/holistic_landmarker/float16/1/holistic_landmarker.task"
MAX_SECONDS = 12
MAX_UPLOAD_BYTES = 20 * 1024 * 1024
_LOCK = threading.RLock()
_MODEL = None

def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def ensure_task():
    """Use the verified local task or fetch the pinned official Google asset atomically."""
    with _LOCK:
        local = ROOT / "holistic_landmarker.task"
        if local.is_file() and local.stat().st_size == TASK_BYTES and sha(local) == TASK_SHA:
            return local
        dest = Path(tempfile.gettempdir()) / ("isl-holistic-" + TASK_SHA[:12] + ".task")
        if dest.is_file() and dest.stat().st_size == TASK_BYTES and sha(dest) == TASK_SHA:
            return dest
        tmp = None
        try:
            with urllib.request.urlopen(TASK_URL, timeout=45) as response, tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as output:
                tmp = Path(output.name)
                total = 0
                while True:
                    chunk = response.read(65536)
                    if not chunk: break
                    total += len(chunk)
                    if total > TASK_BYTES: raise RuntimeError("Model asset size mismatch.")
                    output.write(chunk)
            if total != TASK_BYTES or sha(tmp) != TASK_SHA:
                raise RuntimeError("MediaPipe asset checksum mismatch.")
            os.replace(tmp, dest)
            return dest
        finally:
            if tmp and tmp.exists(): tmp.unlink(missing_ok=True)

def label(value): return re.sub(r"^\s*\d+\.\s*", "", str(value)).strip()

def load_model():
    global _MODEL
    with _LOCK:
        if _MODEL is None:
            if sha(CHECKPOINT) != CK_SHA: raise RuntimeError("Classifier checkpoint checksum mismatch.")
            ck = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
            model = SignClassifier(len(ck["classes"]))
            model.load_state_dict(ck["state_dict"], strict=True)
            model.eval()
            torch.set_num_threads(1)
            cv2.setNumThreads(1)
            _MODEL = model, list(ck["classes"]), float(ck["temperature"]), float(ck["threshold"])
        return _MODEL

def vocabulary(): return sorted(set(label(x) for x in load_model()[1]), key=str.casefold)

def video_landmarks(path):
    p = Path(path)
    if p.stat().st_size > MAX_UPLOAD_BYTES:
        raise ValueError("Upload a video smaller than 20 MB.")
    cap = cv2.VideoCapture(str(p))
    try:
        fps=float(cap.get(cv2.CAP_PROP_FPS))
        count=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        w=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH));h=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if not cap.isOpened() or not 0 < fps <= 60 or count < 3:
            raise ValueError("Use a readable video of at least 3 frames, up to 60 fps.")
        if count > int(fps * MAX_SECONDS) + 1:
            raise ValueError("Use a clip of at most 12 seconds.")
        if not 0 < w*h <= 1920*1080:
            raise ValueError("Use a video no larger than 1080p.")
        options=mp.tasks.vision.HolisticLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(ensure_task())),
            running_mode=mp.tasks.vision.RunningMode.VIDEO)
        frames=[]
        with mp.tasks.vision.HolisticLandmarker.create_from_options(options) as det:
            for i in range(int(fps*MAX_SECONDS)+2):
                ok,frame=cap.read()
                if not ok: break
                if i > int(fps*MAX_SECONDS): raise ValueError("Clip exceeds 12 seconds.")
                if frame.shape[0]*frame.shape[1] > 1920*1080: raise ValueError("Video exceeds 1080p.")
                rgb=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
                result=det.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB,data=rgb),int(i/fps*1000))
                frames.append(extract_landmarks(result))
        raw=np.asarray(frames,dtype=np.float32)
        if raw.ndim!=2 or raw.shape[1]!=1692 or len(raw)<3: raise ValueError("Could not extract valid landmarks.")
        return raw,fps
    finally: cap.release()

@torch.inference_mode()
def predict_raw(raw):
    raw=np.asarray(raw,dtype=np.float32)
    if raw.ndim!=2 or raw.shape[1]!=1692 or np.any(~np.isfinite(raw)): raise ValueError("Invalid landmarks.")
    if np.any(raw[:,-126:]!=0,axis=1).sum()<3: raise ValueError("Hands were not detected reliably.")
    model,classes,temp,threshold=load_model()
    features=torch.from_numpy(geometry(raw)).unsqueeze(0)
    probs=(model(features).float()/temp).softmax(-1)[0]
    scores,ids=probs.topk(min(5,len(classes)))
    top=label(classes[int(ids[0])]); confidence=float(scores[0])
    ranked={label(classes[int(i)]):float(s) for s,i in zip(scores,ids)}
    return ranked, f"Top candidate: {top} ({confidence:.1%})", top if confidence>=threshold else ""

def predict_file(path, paused=False):
    # Serialize expensive processing to keep shared CPU/RAM use predictable.
    with _LOCK:
        raw,fps=video_landmarks(path)
        if paused:
            spans,note=recognize_paused(raw,fps,predict_raw)
            return {"segments":spans,"note":note}
        ranks,note,accepted=predict_raw(raw)
        return {"ranked":ranks,"note":note,"accepted":accepted}
