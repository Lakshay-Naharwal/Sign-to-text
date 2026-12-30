"""Local ISL sign recognition + explicit sentence composer.
Run: .venv/Scripts/python.exe -B app_mvp.py
A single known sign per clip; not open-vocabulary translation.
"""
from __future__ import annotations
import argparse,json,re,threading,time
from pathlib import Path
import cv2
import gradio as gr
import mediapipe as mp
import numpy as np
import torch
from src.training.train_include_mvp import SignClassifier, OUT
from src.preprocessing.prepare_include_mvp import geometry, ROOT
from src.preprocessing.preprocess_include import extract_landmarks
from src.inference.phrase_composer import suggest as suggest_english, parse_reviewed_sequence

DEVICE=torch.device("cuda" if torch.cuda.is_available() else "cpu")
_MODEL=None
_EVERYDAY=None
EVERYDAY_PATH=ROOT/"checkpoints/amrita_everyday_v1.pt"
MODE_IN="INCLUDE · 262 signs"
MODE_EVERY="Amrita everyday · 49 signs (experimental)"
_LOCK=threading.Lock()
_DETECTOR=None
_DETECT_LOCK=threading.Lock()
MODEL_TASK=ROOT/"holistic_landmarker.task"
MAX_SECONDS=12

def text_label(label):
    return re.sub(r"^\s*\d+\.\s*","",label).strip()

def load_model(mode=MODE_IN):
    global _MODEL,_EVERYDAY
    with _LOCK:
        everyday=mode==MODE_EVERY
        cached=_EVERYDAY if everyday else _MODEL
        if cached is None:
            checkpoint=EVERYDAY_PATH if everyday else OUT
            if not checkpoint.exists():raise RuntimeError("Recognizer checkpoint is not ready.")
            ck=torch.load(checkpoint,map_location="cpu",weights_only=True)
            model=SignClassifier(len(ck["classes"]))
            model.load_state_dict(ck["state_dict"]);model.to(DEVICE).eval()
            cached=(model,ck["classes"],float(ck["temperature"]),float(ck["threshold"]))
            if everyday:_EVERYDAY=cached
            else:_MODEL=cached
        return cached

def opts(mode):
    return mp.tasks.vision.HolisticLandmarkerOptions(base_options=mp.tasks.BaseOptions(model_asset_path=str(MODEL_TASK)),running_mode=mode)

def video_landmarks(path):
    cap=cv2.VideoCapture(str(path))
    try:
        fps=float(cap.get(cv2.CAP_PROP_FPS));count=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if not cap.isOpened() or not 0<fps<=240:raise ValueError("Could not decode the uploaded video.")
        if count>fps*MAX_SECONDS:raise ValueError("Use one sign per clip, at most 12 seconds.")
        rows=[]
        with mp.tasks.vision.HolisticLandmarker.create_from_options(opts(mp.tasks.vision.RunningMode.VIDEO)) as det:
            while len(rows)<int(fps*MAX_SECONDS)+1:
                ok,frame=cap.read()
                if not ok:break
                # Match the training extractor: full original frame with no mirroring.
                rgb=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
                rs=det.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB,data=rgb),int(len(rows)/fps*1000))
                rows.append(extract_landmarks(rs))
        if len(rows)<3:raise ValueError("Clip is too short. Record the entire sign.")
        return np.asarray(rows,dtype=np.float32)
    finally:cap.release()

def trim_sign(raw):
    raw=np.asarray(raw,dtype=np.float32)
    if raw.ndim!=2 or raw.shape[1]!=1692:raise ValueError("No valid landmarks found.")
    seen=np.any(raw[:,-126:]!=0,axis=1)
    if seen.sum()<3:raise ValueError("Hands were not detected. Keep both hands and upper body in frame.")
    # Retain whole user-recorded clip for training parity; no silent guessed segmentation.
    return raw

@torch.inference_mode()
def predict_raw(raw,mode=MODE_IN):
    raw=trim_sign(raw)
    model,labels,temp,threshold=load_model(mode)
    features=torch.from_numpy(geometry(raw)).unsqueeze(0).to(DEVICE)
    with _LOCK:
        probs=(model(features).float()/temp).softmax(-1)[0].cpu()
    scores,ids=probs.topk(min(5,len(labels)))
    # Disambiguate repeated display labels if dataset has spelling variants.
    ranked={text_label(labels[int(i)]):float(s) for s,i in zip(scores,ids)}
    top=text_label(labels[int(ids[0])]);conf=float(scores[0]);accepted=conf>=threshold
    domain="Amrita recording-family validation" if mode==MODE_EVERY else "INCLUDE validation"
    info=f"**Suggested sign:** {top} · {conf:.1%} confidence calibrated on {domain}." if accepted else f"**Uncertain.** Best candidate: {top} ({conf:.1%}). Re-record or select manually."
    info+="\n\nReview before adding. The model recognizes one known sign, not an unrestricted sentence."
    return ranked,info,top if accepted else ""

def predict_video(path,mode=MODE_IN):
    if not path:return {},"Upload or record one sign first.",""
    try:return predict_raw(video_landmarks(path),mode)
    except (ValueError,RuntimeError,OSError) as exc:return {},f"Could not recognize sign: {exc}",""

def predict_paused_video(path,mode=MODE_IN):
    if not path:return "Upload or record a paused-sign clip first.",[],[]
    from src.inference.paused_signs import recognize_paused
    cap=cv2.VideoCapture(str(path));fps=float(cap.get(cv2.CAP_PROP_FPS));cap.release()
    try:
        spans,note=recognize_paused(video_landmarks(path),fps,lambda raw:predict_raw(raw,mode))
        if not spans:return note,[],[]
        table=[[round(s["start"],1),round(s["end"],1),s["candidate"],round(s["confidence"]*100,1),"accepted" if s["accepted"] else "uncertain"] for s in spans]
        words=[s["accepted"] for s in spans]
        display=" ".join(v if v else "[uncertain]" for v in words)
        return f"**Detected sequence:** {display}\n\n{note}",table,words if all(words) else []
    except (ValueError,RuntimeError,OSError) as exc:return f"Could not segment video: {exc}",[],[]

def prepare_review(path,mode=MODE_IN):
    status,table,words=predict_paused_video(path,mode)
    review="\n".join(row[2] if row[4]=="accepted" else "[uncertain]" for row in table)
    return status,table,review,len(table)

def append_reviewed_sequence(review,expected,mode,tokens):
    _,labels,_,_=load_model(mode)
    words,note=parse_reviewed_sequence(review,expected,[text_label(x) for x in labels])
    tokens=list(tokens or [])
    if not words:return tokens," ".join(tokens),f"{len(tokens)} signs added",note,review,expected
    tokens+=words
    return tokens," ".join(tokens),f"{len(tokens)} signs added",note,"",0

def append_sequence(words,tokens):
    tokens=list(tokens or [])
    if words and all(words):tokens.extend(words)
    return tokens," ".join(tokens),f"{len(tokens)} signs added"


def new_state():
    return {"recording":False,"frames":[],"started":0.0}
def begin():
    return {"recording":True,"frames":[],"started":time.monotonic()},"Capturing. Perform one sign, then press Recognize."
def stream_frame(image,state):
    global _DETECTOR
    if not state.get("recording") or image is None:return state,gr.skip()
    if time.monotonic()-state["started"]>MAX_SECONDS or len(state["frames"])>=120:
        state["recording"]=False
        return state,"Capture limit reached. Press Recognize."
    with _DETECT_LOCK:
        if _DETECTOR is None:
            _DETECTOR=mp.tasks.vision.HolisticLandmarker.create_from_options(opts(mp.tasks.vision.RunningMode.IMAGE))
        image=np.ascontiguousarray(image,dtype=np.uint8)
        result=_DETECTOR.detect(mp.Image(image_format=mp.ImageFormat.SRGB,data=image))
        feat=np.asarray(extract_landmarks(result),dtype=np.float32)
    state["frames"].append(feat.tolist())
    return state,f"Capturing sign · {len(state['frames'])} sampled frames"
def finish(state,mode=MODE_IN):
    frames=state.get("frames",[])
    if len(frames)<6:return new_state(),{},"Capture at least six frames of one sign.","","Ready."
    try:
        ranked,info,top=predict_raw(np.asarray(frames,dtype=np.float32),mode)
        return new_state(),ranked,info,top,"Capture finished."
    except (ValueError,RuntimeError,OSError) as exc:
        return new_state(),{},f"Could not recognize sign: {exc}","","Ready."

def append_word(word,tokens):
    word=(word or "").strip()
    tokens=list(tokens or [])
    if word:tokens.append(word)
    return tokens," ".join(tokens),f"{len(tokens)} signs added"
def undo(tokens):
    tokens=list(tokens or [])[:-1]
    return tokens," ".join(tokens),f"{len(tokens)} signs added"
def clear():
    return [],"","0 signs added"

CSS="""
.gradio-container {max-width: 1180px !important; margin: auto !important;}
#masthead {background: linear-gradient(135deg,#16344a,#165f61); padding:25px 30px; border-radius:18px; color:white; }
#masthead h1, #masthead p {color:white !important;}
#disclaimer {border-left: 4px solid #d97706; background: var(--background-fill-secondary); padding:12px 16px; border-radius:8px}
"""

def build():
    _,labels,_,_=load_model()
    names=sorted({text_label(c) for c in labels},key=str.casefold)
    modes=[MODE_IN]
    everyday_names=[]
    if EVERYDAY_PATH.exists():
        _,every_labels,_,_=load_model(MODE_EVERY)
        everyday_names=sorted({text_label(c) for c in every_labels},key=str.casefold)
        modes.append(MODE_EVERY)
    fs=None
    fs_metrics=None
    if (ROOT/'checkpoints/isl_fingerspelling_dense_ctc_v1.pt').is_file() and (ROOT/'reports/isl_fingerspelling_test_v1.json').is_file():
        from src.inference import fingerspelling as fs
        fs_metrics=fs.availability()
    def fs_candidate(path):
        text,note=fs.transcribe(path)
        return text,note,bool(text.strip())
    with gr.Blocks(title="Sign-to-Text | ISL Recognition") as app:
        gr.Markdown("# Sign-to-Text\n**Indian Sign Language · Recognition & sentence composer**\nRecord signs, inspect suggestions, and compose text at your own pace.",elem_id="masthead")
        gr.Markdown("This research prototype recognizes **one sign at a time from a fixed vocabulary**. It does not understand unrestricted continuous ISL. Accuracy may drop sharply for new signers or datasets (15.9% on a small cross-corpus dictionary diagnostic). Use it as an assisted demo, not as a replacement for an interpreter.",elem_id="disclaimer")
        mode=gr.Radio(modes,value=MODE_IN,label="Recognition vocabulary")
        gr.Markdown("The 49 everyday-sign prototype is separately trained on Amrita and shared INCLUDE signs. It received 73.6% correct on 72 held-out filename-family clips; 88.2% of accepted suggestions were correct at 70.8% coverage. Recording families are proxies, not verified signer IDs. This is not sentence translation." if everyday_names else "262-sign model available.")
        tokens=gr.State([])
        selected=gr.State("")
        capture=gr.State(new_state())
        paused_words=gr.State([])
        review_count=gr.State(0)
        with gr.Row():
            with gr.Column(scale=3):
                with gr.Tabs():
                    with gr.Tab("Upload / record a clip"):
                        vid=gr.Video(sources=["upload","webcam"],include_audio=False,webcam_options=gr.WebcamOptions(mirror=False),label="One sign (up to 12 seconds)",height=340)
                        run=gr.Button("Recognize sign",variant="primary")
                    with gr.Tab("Live webcam capture"):
                        cam=gr.Image(sources=["webcam"],type="numpy",streaming=True,webcam_options=gr.WebcamOptions(mirror=False),label="Camera (explicit start and finish)",height=340)
                        cam_status=gr.Markdown("Ready. Start a capture only when you intend to sign.")
                        with gr.Row():
                            start=gr.Button("Start sign capture")
                            stop=gr.Button("Finish & recognize",variant="primary")
                    with gr.Tab("Paused multi-sign video (experimental)"):
                        gr.Markdown("Record 2 or more known signs, with hands completely lowered/out of frame for about half a second between them. Do not use this for fluent continuous ISL.")
                        paused=gr.Video(sources=["upload","webcam"],include_audio=False,webcam_options=gr.WebcamOptions(mirror=False),label="Paused sequence (up to 12 seconds)",height=300)
                        paused_run=gr.Button("Find and recognize each sign",variant="primary")
                        old_paused_api=gr.Button(visible=False)
                        paused_status=gr.Markdown("Awaiting paused-sign recording.")
                        paused_table=gr.Dataframe(headers=["Start (s)","End (s)","Candidate","Confidence (%)","Status"],interactive=False)
                        review_text=gr.Textbox(label="Review each segment (one supported sign per line)",lines=4,placeholder="Correct every [uncertain] before adding.")
                        review_note=gr.Markdown("Recognition suggestions require review.")
                        paused_add=gr.Button("Confirm and add reviewed sequence to composer")
                    if fs_metrics:
                        with gr.Tab("Fingerspell a name / word"):
                            gr.Markdown(
                                f"Record only a **complete fingerspelled word or name**, not ordinary signs. "
                                f"Unseen-signer test: {fs_metrics['cer']:.2%} character error "
                                f"({fs_metrics['conservative_cer']:.2%} including failed clips); "
                                f"{fs_metrics['exact']:.2%} exact recordings on {fs_metrics['n']} valid clips. "
                                "Every suggestion must be reviewed and corrected before adding. "
                                "This mode does not detect fingerspelling automatically or translate ISL sentences."
                            )
                            fs_file=gr.File(file_types=[".mp4",".mov",".avi",".mkv",".webm"],type="filepath",label="Upload original video (up to 12 seconds; avoids transcoding)")
                            fs_file_run=gr.Button("Transcribe original file",variant="primary")
                            fs_vid=gr.Video(sources=["webcam"],include_audio=False,webcam_options=gr.WebcamOptions(mirror=False),label="Or record a fingerspelled word/name",height=260)
                            fs_run=gr.Button("Transcribe webcam recording")
                            fs_text=gr.Textbox(label="Review and correct spelling",interactive=True,lines=2)
                            fs_note=gr.Markdown("Awaiting a fingerspelling recording.")
                            fs_ready=gr.State(False)
                            fs_add=gr.Button("Confirm corrected spelling and add")
                gr.Markdown("For best results, face the camera with hands and upper body visible. Sign once, then stop.")
            with gr.Column(scale=2):
                status=gr.Markdown("Awaiting a video or live sign.")
                prediction=gr.Label(num_top_classes=5,label="Ranked known signs",value=None)
                add=gr.Button("Add accepted suggestion",variant="primary")
                manual=gr.Dropdown(sorted(set(names+everyday_names),key=str.casefold),label="Choose a sign manually (correction)",allow_custom_value=False,filterable=True)
                manual_add=gr.Button("Add manual correction")
        gr.Markdown("## Sentence composer\nReview each sign before adding. Text preserves the selected sign order; it does not invent a translation.")
        composition=gr.Textbox(label="Composed text",lines=3,interactive=False)
        count=gr.Markdown("0 signs added")
        with gr.Row():
            back=gr.Button("Undo last sign")
            wipe=gr.Button("Clear")
        gr.Markdown("### Optional English phrase assistance\nFor a few exact, known sign combinations, show a conservative English template. No arbitrary grammar generation.")
        english_button=gr.Button("Suggest English phrase from reviewed signs")
        english_text=gr.Textbox(label="Editable English suggestion (confirm intended meaning)",lines=2,interactive=True)
        english_note=gr.Markdown("No suggestion until you request one.")
        run.click(predict_video,[vid,mode],[prediction,status,selected],api_name="recognize")
        paused_run.click(prepare_review,[paused,mode],[paused_status,paused_table,review_text,review_count],api_name='review_paused')
        old_paused_api.click(predict_paused_video,[paused,mode],[paused_status,paused_table,paused_words],api_name='recognize_paused')
        paused_add.click(append_reviewed_sequence,[review_text,review_count,mode,tokens],[tokens,composition,count,review_note,review_text,review_count],api_visibility='private')
        if fs_metrics:
            fs_vid.change(lambda:("","New recording. Transcribe before adding.",False),None,[fs_text,fs_note,fs_ready],api_visibility="private")
            fs_file.change(lambda:("","New file. Transcribe before adding.",False),None,[fs_text,fs_note,fs_ready],api_visibility="private")
            fs_file_run.click(fs_candidate,fs_file,[fs_text,fs_note,fs_ready],api_name="recognize_fingerspelling")
            fs_run.click(fs_candidate,fs_vid,[fs_text,fs_note,fs_ready],api_name="recognize_fingerspelling_camera")
            fs_add.click(fs.review,[fs_text,fs_ready,tokens],[tokens,composition,count,fs_note,fs_text,fs_ready],api_visibility="private")
        english_button.click(suggest_english,tokens,[english_text,english_note],api_visibility='private')
        tokens.change(lambda:("","Review current signs to create a new suggestion."),None,[english_text,english_note],api_visibility="private")
        mode.change(lambda:({},'Vocabulary changed. Recognize a new sign.','',[],0,''),None,[prediction,status,selected,paused_table,review_count,review_text],api_visibility='private')
        start.click(begin,None,[capture,cam_status],api_visibility="private")
        cam.stream(stream_frame,[cam,capture],[capture,cam_status],stream_every=.15,concurrency_limit=1,api_visibility="private")
        stop.click(finish,[capture,mode],[capture,prediction,status,selected,cam_status],api_visibility="private")
        add.click(append_word,[selected,tokens],[tokens,composition,count],api_visibility="private").then(lambda:"",None,selected,api_visibility="private")
        manual_add.click(append_word,[manual,tokens],[tokens,composition,count],api_visibility="private")
        back.click(undo,tokens,[tokens,composition,count],api_visibility="private")
        wipe.click(clear,None,[tokens,composition,count],api_visibility="private")
        with gr.Accordion("Supported sign vocabulary",open=False):
            gr.Markdown(f"INCLUDE: {len(names)} display labels.\n\n"+", ".join(names)+"\n\nAmrita everyday: "+", ".join(everyday_names))
    return app

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--port",type=int,default=7861);p.add_argument("--no-browser",action="store_true");a=p.parse_args()
    torch.set_num_threads(4);cv2.setNumThreads(1)
    build().queue(default_concurrency_limit=1).launch(server_name="127.0.0.1",server_port=a.port,share=False,inbrowser=not a.no_browser,show_error=True,css=CSS,max_file_size="150mb")
