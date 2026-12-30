"""Explicitly paused multi-sign recognition, not natural continuous ISL translation.
Require hands out of frame between signs; reject clips that cannot be segmented.
Reuses the independently validated isolated-sign classifier.
"""
from __future__ import annotations
import numpy as np

def segment_ranges(raw,fps,min_pause=.45,min_sign=.35,pad=.15):
    raw=np.asarray(raw,dtype=np.float32)
    if raw.ndim!=2 or raw.shape[1]!=1692 or not 0<fps<=240:raise ValueError("Invalid input")
    seen=np.any(raw[:,-126:]!=0,axis=1)
    hits=np.flatnonzero(seen)
    if not len(hits):return []
    gap=max(3,round(fps*min_pause));min_frames=max(3,round(fps*min_sign));padding=max(1,round(fps*pad))
    breaks=np.flatnonzero(np.diff(hits)>gap)+1
    groups=np.split(hits,breaks)
    ranges=[]
    for group in groups:
        if len(group)<min_frames:continue
        start=max(0,int(group[0])-padding);end=min(len(raw),int(group[-1])+padding+1)
        ranges.append((start,end))
    return ranges

def recognize_paused(raw,fps,predict):
    spans=segment_ranges(raw,fps)
    if len(spans)<2:return [],"Need at least two distinct signs. Lower hands out of frame for ~0.5 seconds between signs."
    output=[]
    for a,b in spans:
        ranked,info,accepted=predict(raw[a:b])
        top=next(iter(ranked),"")
        output.append({"start":a/fps,"end":b/fps,"candidate":top,"accepted":accepted,"confidence":ranked.get(top,0.)})
    return output,"Review each detected sign. This mode requires deliberate pauses, not fluent or co-articulated signing."
