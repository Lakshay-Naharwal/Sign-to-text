"""Serialize RTX training processes while download/preprocess continues independently."""
from contextlib import contextmanager
import msvcrt,time,os
from pathlib import Path
LOCK=Path(__file__).resolve().parents[2]/"reports/glosl_scale_gpu.lock"
@contextmanager
def training_lock():
    with LOCK.open("a+b") as f:
        while True:
            f.seek(0)
            try:
                msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
                break
            except OSError:
                print("Waiting for other scale GPU stage",flush=True)
                time.sleep(30)
        try:
            if os.fstat(f.fileno()).st_size==0:
                f.write(b"0");f.flush()
            yield
        finally:
            f.seek(0)
            msvcrt.locking(f.fileno(),msvcrt.LK_UNLCK,1)
