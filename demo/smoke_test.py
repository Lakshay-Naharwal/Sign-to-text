"""Run on user-provided held-out clips; public source does not contain signer videos."""
import argparse
from pathlib import Path
import numpy as np
from demo.engine import load_model, predict_file, predict_raw

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--clip", action="append", default=[], help="Path to a single-sign video")
    p.add_argument("--paused", help="Optional paused-gesture sequence video")
    args=p.parse_args()
    assert len(load_model()[1]) == 262
    try:
        predict_raw(np.zeros((8,1692), dtype=np.float32))
        raise AssertionError("No-hands rejection failed")
    except ValueError:
        print("No-hands rejection: PASS")
    for file in args.clip:
        result=predict_file(Path(file))
        print(Path(file).name, result["note"], "accepted:", result["accepted"])
        assert result["ranked"]
    if args.paused:
        result=predict_file(Path(args.paused), paused=True)
        print(result)
        assert len(result["segments"]) >= 2
    print("Smoke checks passed; compare predictions against independent labels.")

if __name__ == "__main__": main()
