"""Download the pinned MediaPipe model for the local Gradio app."""
from pathlib import Path
import shutil
from demo.engine import ensure_task,sha,TASK_SHA
if __name__=="__main__":
    root=Path(__file__).resolve().parents[1];p=ensure_task();dest=root/"holistic_landmarker.task"
    if p!=dest:
        tmp=dest.with_suffix(".task.tmp");shutil.copyfile(p,tmp)
        if sha(tmp)!=TASK_SHA: raise RuntimeError("Checksum mismatch")
        tmp.replace(dest)
    print("Verified MediaPipe Holistic asset:",dest)
