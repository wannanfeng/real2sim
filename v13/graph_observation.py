"""Source-only dense corroboration for sparse, unresolved overhead measurements.

No sensitivity to the candidate determines which source patch is decoded.
The new observations test only motion in the image plane. Hidden contacts,
unknown orientation and missing hand-camera witnesses stay unresolved.
"""
from collections import Counter
from copy import deepcopy
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import subprocess

import numpy as np
from scipy.spatial.transform import Rotation

from experiments.io import ROOT, digest, plain
from v11 import sensors
from v12 import quality, tracking, video

# Supplement the published sparse criteria with denser temporal support.
COVERAGE=dict(extra_frames=3, min_fraction=.55, min_span=.65, max_gap=.30)


def _source(task,ep,visual):
    root=Path(os.environ.get("ROBO_HF",ROOT.parents[1]/"hf_datasets/real-robodojo-teleop-500")).resolve()
    name=visual["source"]
    path=root/name
    if (task,ep)!=(visual["task"],visual["episode"]) or not name.startswith("videos/observation.images.topdown_left/"):
        raise ValueError("Nonmatching overhead stream")
    if sensors._index(root)[name]!=visual["sha256"]:
        raise ValueError("Unpinned alias for the overhead stream")
    args=json.dumps(visual,sort_keys=True,separators=(",",":"),allow_nan=False)
    return _decode(path,path.stat().st_mtime_ns,args)


@lru_cache(maxsize=16)
def _decode(path,modified,serialized):
    """Cache only raw-media detections, keyed on the original source packet."""
    visual=json.loads(serialized)
    sensors._checked(path,visual["sha256"])
    n=visual["real_frames"]
    fields={}
    for key,tr in enumerate(visual["tracks"]+visual["placements"]):
        fields[key]=dict(track=tr,samples=[],templates=[])
    cmd=["ffmpeg","-nostdin","-v","error","-threads","2","-ss",f'{visual["offset_s"]:.9f}',
         "-i",str(path),"-vsync","0","-frames:v",str(n),"-pix_fmt","rgb24","-threads","1","-f","rawvideo","-"]
    h=hashlib.sha256()
    with subprocess.Popen(cmd,stdout=subprocess.PIPE) as stream:
        try:
            for frame in range(n):
                raw=stream.stdout.read(640*360*3)
                if len(raw)!=640*360*3:raise ValueError("Incomplete camera clock")
                h.update(raw)
                image=np.frombuffer(raw,np.uint8).reshape(360,640,3)
                for record in fields.values():
                    tr=record["track"]
                    if frame<tr["reference"] or frame>tr.get("end",n-1):continue
                    rad=tr["patch_half_px"]
                    r=rad+tr["search_px"]
                    pts=tr["reference_uv_px"]
                    if frame==tr["reference"]:
                        for u,v in np.rint(pts).astype(int):
                            if r<=u<640-r and r<=v<360-r:
                                record["templates"].append((image[v-rad:v+rad+1,u-rad:u+rad+1].copy(),v,u))
                    values=[]
                    for patch,y,x in record["templates"]:
                        m=video.match(patch,image[y-r:y+r+1,x-r:x+r+1])
                        if m is not None:values.append(m)
                    if len(values)<(2 if len(pts)>1 else 1):continue
                    xy=np.array(values)[:,:2]
                    mid=np.median(xy,axis=0)
                    if np.max(np.linalg.norm(xy-mid,axis=1))>3.:continue
                    record["samples"].append([frame,*mid.tolist(),min(m[2] for m in values),len(values)])
            if stream.wait(timeout=10):raise ValueError("Overhead video decode failed")
        finally:
            if stream.poll() is None:stream.kill()
    sparse=set(visual["samples"])
    result=[]
    for record in fields.values():
        tr=record["track"]
        if [r for r in record["samples"] if r[0] in sparse]!=tr["samples"]:
            raise ValueError("Dense decode disagrees with the frozen sparse source features")
        result.append(dict(tr,samples=record["samples"]))
    return h.hexdigest(),result


def _support(ids,a,b,sparse):
    count_new=sum(f not in sparse for f in ids)
    span=(ids[-1]-ids[0])/max(1,b-a) if ids else 0.
    frac=len(ids)/(b-a+1)
    max_gap=max(np.diff([a,*ids,b]),default=0)
    return dict(new_frames=count_new,visible=len(ids),span_fraction=round(span,5),
                visible_fraction=round(frac,5),max_gap=int(max_gap),
                adequate=bool(count_new>=COVERAGE["extra_frames"] and frac>=COVERAGE["min_fraction"]
                    and span>=COVERAGE["min_span"] and max_gap<=max(2,(b-a)*COVERAGE["max_gap"])))


def refine(task,ep,run,visual,review):
    """Return a fresh receipt. The caller keeps the immutable original review."""
    if (task,ep)!=(review["task"],review["episode"]) or digest(visual)!=review["visual"]:
        raise ValueError("Review must match camera evidence")
    result=deepcopy(review)
    checks=result["gates"]["tracking"]
    rows=checks["rows"]
    receipt=dict(original_sha256=digest(review),source_sha256=visual["sha256"],coverage=COVERAGE,
                 scope="Previously unknown static or post-placement image displacement only",attempts=[])
    result["reobservation"]=receipt
    todo=[r for r in rows if r["status"]=="unknown" and
          r["reason"] in ("overhead displacement","post-placement position and drift")]
    if not todo:return result
    try:
        frame_hash,records=_source(task,ep,visual)
    except (FileNotFoundError,subprocess.SubprocessError) as err:
        receipt["unavailable"]=type(err).__name__
        return result
    receipt.update(dense_rgb_sha256=frame_hash,tracks_sha256=digest(records))
    camera=video.cameras(task,ep)["overhead"]
    members=tracking.groups(task)
    index=tracking.names(task)
    sparse=set(visual["samples"])
    with np.load(Path(run)/"states.npz",allow_pickle=False) as f:
        poses=f["pose"].astype(float)
    if len(poses)!=visual["real_frames"]:raise ValueError("Different trajectory length")
    clock=np.arange(len(poses))
    for r in todo:
        a,b,name=r["start"],r["end"],r["object"]
        checks_in_row=r["metrics"]["checks"]
        # Never use 2-D patches to certify a different unobserved property.
        if any(x["status"]!="pass" and x["test"]!=r["reason"] for x in checks_in_row):continue
        if r["reason"]=="overhead displacement":
            applicable=[records[index.index(name)]]
        else:
            applicable=[tr for tr in records[len(index):] if tr["object"]==name and tr["reference"]<=b and tr["end"]>=a]
        if len(applicable)!=1:continue
        tr=applicable[0]
        p=poses[:,members[name][0]]
        xyz=1000*p[:,:3]+Rotation.from_quat(p[:,3:]).apply([0,0,tr["landmark_z_mm"]])
        dense=video.residual(camera,tr,xyz,clock,a,b)
        ids=[v[0] for v in tr["samples"] if a<=v[0]<=b]
        support=_support(ids,a,b,sparse)
        if dense["status"]=="pass" and not support["adequate"]:dense["status"]="unknown"
        if not support["new_frames"]:dense["status"]="unknown"
        receipt["attempts"].append(dict(stage=r["stage"],object=name,status=dense["status"],support=support))
        r["metrics"]["dense_displacement"]=dict(dense,support=support)
        if dense["status"]=="unknown":continue
        for check in checks_in_row:
            if check["test"]==r["reason"] and check["status"]=="unknown":
                check.update(status=dense["status"],frame=dense["frame"],source="Full-rate pinned overhead RGB")
        r.update(status=tracking.severity([c["status"] for c in checks_in_row]),
                 reason="dense "+r["reason"],frame=dense["frame"])
    checks["counts"]=dict(Counter(r["status"] for r in rows))
    checks["status"]=tracking.severity([r["status"] for r in rows])
    result["summary"]=quality.summarize(result["gates"])
    return plain(result)

