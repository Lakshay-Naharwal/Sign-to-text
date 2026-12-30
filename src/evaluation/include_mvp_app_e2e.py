"""Smoke test real video, streamed frame handling, no-hands rejection and composer."""
import json,random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import cv2,numpy as np,torch
import app_mvp as app
from src.preprocessing.prepare_include_mvp import OUT,ROOT

def main():
    torch.set_num_threads(4);cv2.setNumThreads(1)
    app.load_model()
    rows=[r for r in json.loads((OUT/"manifest.json").read_text(encoding="utf8"))["rows"] if r["split"]=="test"]
    sample=random.Random(2026).sample(rows,12)
    def check(r):
        ranked,info,accepted=app.predict_video(str(ROOT/r["video_path"]))
        top=next(iter(ranked),"")
        return {"file":r["video_path"],"reference":app.text_label(r["label"]),"prediction":top,"accepted":accepted,"confidence":ranked.get(top,0),"info":info}
    with ThreadPoolExecutor(max_workers=3) as ex: results=list(ex.map(check,sample))
    correct=sum(r["reference"]==r["prediction"] for r in results)
    print("Real video tests",correct,"/",len(results),flush=True)
    for r in results:print(r["reference"],"=>",r["prediction"],round(r["confidence"],3),flush=True)
    # Exercise streamed capture with frames from an existing recording, not a live camera.
    source=ROOT/sample[0]["video_path"]
    cap=cv2.VideoCapture(str(source));fps=cap.get(cv2.CAP_PROP_FPS);step=max(1,round(fps*.15));state,_=app.begin();i=0
    try:
        while True:
            ok,frame=cap.read()
            if not ok:break
            if i%step==0:state,_=app.stream_frame(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB),state)
            i+=1
    finally:cap.release()
    captured=len(state["frames"]);_,ranked,status,accepted,_=app.finish(state)
    streaming={"source":sample[0]["video_path"],"reference":app.text_label(sample[0]["label"]),"frames":captured,"prediction":next(iter(ranked),""),"accepted":accepted}
    print("Stream simulation",streaming,flush=True)
    assert captured>=6 and ranked
    try:app.predict_raw(np.zeros((12,1692),dtype="float32"));raise AssertionError("No-hands input accepted")
    except ValueError:pass
    tokens,s,_=app.append_word("Hello",[]);tokens,s,_=app.append_word("Thank you",tokens);assert s=="Hello Thank you";tokens,s,_=app.undo(tokens);assert s=="Hello";assert app.clear()[0]==[]
    out={"raw_video_accuracy":correct/len(results),"samples":len(results),"predictions":results,"streamed_prerecorded_frames":streaming,"no_hand_rejected":True,"composer_actions_passed":True,"note":"Real camera hardware not activated; streamed handler tested using prerecorded video frames."}
    (ROOT/"reports/include_mvp_app_e2e_v1.json").write_text(json.dumps(out,indent=2),encoding="utf8")
    print("APP E2E COMPLETE",flush=True)
if __name__=="__main__":main()
