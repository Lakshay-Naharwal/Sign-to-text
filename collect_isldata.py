"""Optional local-only collection interface for genuine annotated ISL sentences.
Run .venv/Scripts/python.exe -B collect_isldata.py
No video is stored unless the person explicitly confirms the signer's consent.
"""
from __future__ import annotations
import argparse,csv,hashlib,json,os,re,shutil,threading
from datetime import datetime,timezone
from pathlib import Path
import cv2
import gradio as gr
import numpy as np
from app_mvp import video_landmarks,trim_sign
from src.preprocessing.prepare_include_mvp import ROOT

DATA=ROOT/"data/collected_sentence_v1"
LOCK=threading.Lock()
MANIFEST=DATA/"manifest.json"
def prompts():
    split=json.loads((ROOT/"data/splits/split_metadata_clean_v1.json").read_text(encoding="utf8"))
    phrases=sorted({r["sentence"] for r in split["train"]},key=str.casefold)
    path=ROOT/"data/raw/ISL_CSLRT_Corpus/corpus_csv_files/ISL Corpus sign glosses.csv"
    gloss={}
    with path.open(encoding="utf-8-sig",newline="") as f:
        for r in csv.DictReader(f):
            if r["Sentence"] and r["SIGN GLOSSES"]:gloss[" ".join(r["Sentence"].lower().split())]=r["SIGN GLOSSES"]
    return phrases,gloss
def suggest(phrase):
    return phrase or "",prompts()[1].get(" ".join((phrase or "").lower().split()),"")
def save(path,signer,sentence,gloss,consent,reviewed):
    if not consent or not reviewed:return "Nothing saved. Confirm local storage consent and human-verified annotation first."
    signer=(signer or "").upper().strip();sentence=" ".join((sentence or "").split());gloss=" ".join((gloss or "").upper().split())
    if not re.fullmatch(r"S[A-Z0-9_-]{1,15}",signer):return "Use a pseudonymous signer ID such as S001. Do not enter a real name."
    if not sentence or not gloss or len(sentence)>240 or len(gloss)>240:return "Enter the English meaning and the verified actual sign gloss order."
    if not path:return "Upload or record the entire signed sentence."
    source=Path(path)
    if source.suffix.lower() not in {".mp4",".mov",".avi",".webm",".mkv"} or not source.is_file():return "Choose a valid local video."
    raw=trim_sign(video_landmarks(source))
    cap=cv2.VideoCapture(str(source));fps=float(cap.get(cv2.CAP_PROP_FPS));cap.release()
    h=hashlib.sha256()
    with source.open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""):h.update(chunk)
    digest=h.hexdigest()
    with LOCK:
        manifest=json.loads(MANIFEST.read_text(encoding="utf8")) if MANIFEST.exists() else {"schema":1,"rows":[],"note":"Group split by pseudonymous signer before training; do not randomly split clips. No names or contact details."}
        if any(r["sha256"]==digest for r in manifest["rows"]):return "Duplicate video, nothing saved."
        (DATA/"videos").mkdir(parents=True,exist_ok=True);(DATA/"landmarks").mkdir(exist_ok=True)
        vid=DATA/"videos"/(digest+source.suffix.lower());pose=DATA/"landmarks"/(digest+".npy")
        tmp=vid.with_suffix(vid.suffix+".tmp");shutil.copyfile(source,tmp);os.replace(tmp,vid)
        tmp_pose=pose.with_suffix(".tmp.npy");np.save(tmp_pose,raw,allow_pickle=False);os.replace(tmp_pose,pose)
        row={"signer_id":signer,"english":sentence,"gloss":gloss,"video":vid.relative_to(DATA).as_posix(),"landmarks":pose.relative_to(DATA).as_posix(),"sha256":digest,"fps":fps,"frames":len(raw),"consent_local_research":True,"annotation_reviewed":True,"created_utc":datetime.now(timezone.utc).isoformat()}
        manifest["rows"].append(row);tmp=MANIFEST.with_suffix(".tmp.json");tmp.write_text(json.dumps(manifest,indent=2,ensure_ascii=False),encoding="utf8");os.replace(tmp,MANIFEST)
        return f"Saved clip {len(manifest['rows'])} for {signer}. Stored locally; no external upload."
def build():
    phrases,_=prompts()
    with gr.Blocks(title="Local ISL sentence data collector") as app:
        gr.Markdown("# Collect genuine annotated ISL sentence clips\nThis optional research tool helps build a signer-aware dataset. A fluent ISL signer must review the exact meaning and sign order. It does not generate glosses or infer consent.")
        signer=gr.Textbox(label="Pseudonymous signer ID",placeholder="S001")
        choices=gr.Dropdown(phrases,label="Optional known practice sentence",filterable=True)
        sentence=gr.Textbox(label="Actual English meaning")
        gloss=gr.Textbox(label="Human-verified ISL gloss order",placeholder="Enter signs as actually performed, separated by spaces")
        choices.change(suggest,choices,[sentence,gloss])
        video=gr.Video(sources=["upload","webcam"],include_audio=False,webcam_options=gr.WebcamOptions(mirror=False),label="Continuous sentence clip (max 12 seconds)")
        consent=gr.Checkbox(label="The signer explicitly permits local recording and storage for this academic project.")
        reviewed=gr.Checkbox(label="A fluent signer has reviewed the English meaning and actual gloss order for this recording.")
        button=gr.Button("Save consented, annotated clip locally",variant="primary")
        status=gr.Markdown("No data saved")
        button.click(save,[video,signer,sentence,gloss,consent,reviewed],status,api_visibility="private")
    return app
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--port",type=int,default=7863);p.add_argument("--no-browser",action="store_true");a=p.parse_args()
    build().queue(default_concurrency_limit=1).launch(server_name="127.0.0.1",server_port=a.port,share=False,inbrowser=not a.no_browser,show_error=True,max_file_size="150mb")
