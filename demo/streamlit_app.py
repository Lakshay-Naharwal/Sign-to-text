"""Streamlit Community Cloud entry point: a limited online research demo."""
from __future__ import annotations
import hashlib, sys, tempfile, os
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import streamlit as st
from demo.engine import MAX_UPLOAD_BYTES, predict_file, vocabulary
from src.inference.phrase_composer import suggest

st.set_page_config(page_title="Sign-to-Text | Indian Sign Language",page_icon="🤟",layout="wide")
st.title("🤟 Sign-to-Text")
st.caption("Indian Sign Language · isolated signs and assisted text composition")
st.info("Fixed vocabulary research prototype, not unrestricted ISL-to-English translation. Accuracy can drop on unfamiliar signers or cameras. Always review suggestions; this is not a replacement for an interpreter.")
a,b,c=st.columns(3)
a.metric("Known signs",262)
b.metric("INCLUDE isolated test accuracy","96.81%")
c.metric("Held-out test clips",816)
st.caption("Official INCLUDE clip split; signer independence not verified. See the repository for independent cross-corpus limitations and evaluation details.")
left,right=st.columns([1.1,1])
with left:
    st.subheader("1. Upload a short clip")
    mode=st.radio("Recognition mode",["One known sign","Paused sequence (experimental)"])
    st.write("Use a well-lit clip with upper body and hands visible. For a sequence, completely lower/out of frame both hands for ~0.5 seconds between signs.")
    vid=st.file_uploader("MP4 / MOV / WEBM / AVI / MKV, max 20 MB and 12 s",type=["mp4","mov","webm","avi","mkv"],key="video")
    st.caption("Only upload a video you have permission to process. Inference occurs on the hosted server; temporary video files are deleted after processing.")
    if vid is not None:
        st.video(vid)
        uid=hashlib.sha256(vid.getbuffer()).hexdigest()+mode
        if st.button("Recognize",type="primary"):
            st.session_state.pop("prediction",None)
            if vid.size > MAX_UPLOAD_BYTES: st.error("Choose a file smaller than 20 MB.")
            else:
                tmp=None
                try:
                    with tempfile.NamedTemporaryFile(delete=False,suffix=Path(vid.name).suffix.lower()) as out:
                        tmp=Path(out.name);out.write(vid.getbuffer())
                    with st.spinner("Extracting landmarks and recognizing signs…"):
                        result=predict_file(tmp,paused=mode.startswith("Paused"))
                    st.session_state["prediction"]=(uid,result)
                except (ValueError,RuntimeError,OSError) as exc: st.error(f"Could not recognize this clip: {exc}")
                finally:
                    if tmp: tmp.unlink(missing_ok=True)
    else: uid=None
    with st.expander("Supported vocabulary"):
        try: st.write(", ".join(vocabulary()))
        except (OSError,RuntimeError): st.warning("Model not ready.")
with right:
    st.subheader("2. Review candidates")
    row=st.session_state.get("prediction")
    if row and row[0]==uid:
        result=row[1]
        if "ranked" in result:
            st.write(result["note"])
            st.dataframe([{"Sign":k,"Confidence (%)":round(100*v,2)} for k,v in result["ranked"].items()],hide_index=True,use_container_width=True)
            if not result["accepted"]: st.warning("Uncertain prediction. Re-record or manually choose the intended sign.")
            v=st.selectbox("Confirm / correct recognized sign",[""]+vocabulary(),index=0,key="review_"+uid[:12])
            if st.button("Add reviewed sign",disabled=not v):
                st.session_state.setdefault("tokens",[]).append(v)
        else:
            segments=result["segments"]
            st.write(result["note"])
            st.dataframe([{"Start (s)":round(x["start"],2),"End (s)":round(x["end"],2),"Candidate":x["candidate"],"Confidence (%)":round(x["confidence"]*100,1),"Status":"review" if x["accepted"] else "uncertain"} for x in segments],hide_index=True,use_container_width=True)
            if segments:
                opts=[""]+vocabulary()
                words=[st.selectbox(f"Confirm sign {i+1}",opts,key=f"segment_{uid[:12]}_{i}") for i in range(len(segments))]
                if st.button("Add reviewed sequence",disabled=not all(words)):
                    st.session_state.setdefault("tokens",[]).extend(words)
    else: st.write("Recognize a clip to view ranked candidates.")
    st.divider()
    st.subheader("3. Compose text")
    tokens=st.session_state.setdefault("tokens",[])
    st.code(" ".join(tokens) or "No reviewed signs yet",language=None)
    x,y=st.columns(2)
    if x.button("Undo",disabled=not tokens): tokens.pop();st.rerun()
    if y.button("Clear",disabled=not tokens): tokens.clear();st.rerun()
    phrase,note=suggest(tokens)
    if phrase: st.write("Optional phrase template:",phrase)
    else: st.caption(note)
st.divider()
st.markdown("**Source:** [AI4Bharat INCLUDE](https://github.com/AI4Bharat/INCLUDE) · [Dataset license and citation](https://huggingface.co/datasets/ai4bharat/INCLUDE) · [Project repository](https://github.com/Lakshay-Naharwal/Sign-to-text). This online demo uses only the INCLUDE model. Full local Gradio app supports explicit webcam capture.")
