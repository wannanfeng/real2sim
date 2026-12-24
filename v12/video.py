"""Sparse, auditable image measurements from the original overhead stream only.

The frame-zero features are used for *changes*, never absolute 3-D labels or
contact inference. Matching is local and requires a unique, high-contrast
peak. Occlusions and large motion can leave a track entirely unobserved.
"""
import os
from pathlib import Path

import numpy as np
from scipy.signal import fftconvolve

from experiments.io import ROOT, load, plain
from v11 import sensors, environment
from .pose_sources import cameras

STEP = 6
LIMIT_PX = 3.5
MIN_NCC = .87


def match(template, search):
    """Zero-mean normalized cross correlation, summed over color channels."""
    h, w, channels = template.shape
    n = h*w
    a = template.astype(float)
    a -= a.mean(axis=(0, 1))
    energy = np.sum(a*a)
    if energy < 8**2*n*channels:
        return None
    x = search.astype(float)
    def sums(z):
        i = np.pad(z.cumsum(0).cumsum(1), ((1,0),(1,0),(0,0)))
        return i[h:,w:]-i[:-h,w:]-i[h:,:-w]+i[:-h,:-w]
    denom = np.maximum((sums(x*x)-sums(x)**2/n).sum(-1), 1.)
    ncc = fftconvolve(x, a[::-1,::-1], mode="valid", axes=(0,1)).sum(-1)/np.sqrt(energy*denom)
    j,i = np.unravel_index(ncc.argmax(), ncc.shape)
    center = (np.array(ncc.shape)-1)//2
    if j in (0,ncc.shape[0]-1) or i in (0,ncc.shape[1]-1) or ncc[j,i] < MIN_NCC:
        return None
    yy,xx = np.indices(ncc.shape)
    if (ncc[(xx-i)**2+(yy-j)**2>3**2] > ncc[j,i]-.045).any():
        return None
    return [int(i-center[1]),int(j-center[0]),round(float(ncc[j,i]),4)]


def features(task, ep):
    """Source-only ROIs in raw 640 x 360 pixels. Use actual rim corners for bins."""
    cam = cameras(task, ep)["overhead"]
    if task == 5:
        from v11.fit_hang import RACK, RIMS
        return [(RACK[:1],24,12,10), *[(p[None],14,9,95) for p in RIMS]]
    if task == 39 and ep == 487:
        from v11.watch import CORE
        import ast
        ann = {a.targets[0].id:np.array(ast.literal_eval(a.value))
               for a in ast.parse((CORE/"measure39.py").read_text()).body if isinstance(a,ast.Assign)
               and isinstance(a.targets[0],ast.Name) and a.targets[0].id in ("pts","z0","bins")}
        return [(p[None],(7 if i<2 else 12),10,float(z))
                for i,(p,z) in enumerate(zip(ann["pts"],ann["z0"],strict=True))] + [
                    (rim,13,18,110) for rim in ann["bins"]]
    z = [40,40,40,3,3] if task == 17 else [16,16,44,44,44,11,10,10,110,110,110]
    return [(cam.project([[x,y,h]]),15 if task==17 else 12,10,h)
            for (x,y,_,_),h in zip(environment.baseline(task,ep),z,strict=True)]


def observe(frames, feature, reference=0):
    points,rad,margin,z = feature
    patches = []
    for u,v in np.rint(points).astype(int):
        r = rad+margin
        if v-r < 0 or v+r >= 360 or u-r < 0 or u+r >= 640:
            continue
        patches.append((frames[reference][v-rad:v+rad+1,u-rad:u+rad+1],v,u,r))
    estimates = []
    for f,image in frames.items():
        matches = [m for temp,y,x,r in patches if (m:=match(temp, image[y-r:y+r+1,x-r:x+r+1])) is not None]
        if len(matches) < (2 if len(points)>1 else 1):
            continue
        offsets = np.array(matches)[:,:2]
        mid = np.median(offsets,axis=0)
        if np.max(np.linalg.norm(offsets-mid,axis=1)) > 3.:
            continue
        estimates.append([int(f),*mid,min(m[-1] for m in matches),len(matches)])
    return dict(reference=reference,reference_uv_px=points, landmark_z_mm=z, patch_half_px=rad, search_px=margin,
                samples=estimates, rejected=len(frames)-len(estimates))


def collect(task,ep,case,signals):
    key = "topdown_left"
    root = Path(os.environ.get("ROBO_HF",ROOT.parents[1]/"hf_datasets/real-robodojo-teleop-500")).resolve()
    name, = [k for k in signals["sources"] if "/observation.images."+key+"/" in k]
    expected = sensors._index(root)[name]
    if signals["sources"][name]!=expected:
        raise ValueError("Unpinned overhead reference")
    path = sensors._checked(root/name,expected)
    with np.load(case["obs"],allow_pickle=False) as raw:
        n = len(raw["q"])
    samples = {0,n-1,*range(0,n,STEP)}
    for w in case["windows"]:
        samples.update((w["start"],w["end"],w.get("peak_frame",(w["start"]+w["end"])//2)))
    marks=load(Path(__file__).with_name("landmarks.json")).get(f"{task:02d}-{ep}",[])
    samples.update(r["frame"] for r in marks)
    offset = signals["camera_offsets_s"][key]
    frames = sensors._decode(path,offset,samples,False)
    tracks = [observe(frames,f) for f in features(task,ep)]
    resets=[]
    for mark in marks:
        ref=mark["frame"]
        end=min([w["start"]-1 for w in case["windows"]
                 if w["object"]==mark["object"] and w["start"]>ref]+[n-1])
        patch=(np.array([mark["uv"]]),mark["radius"],12,mark["local_z_mm"])
        remaining={f:im for f,im in frames.items() if ref<=f<=end}
        resets.append(dict(object=mark["object"],end=end,
                           **observe(remaining,patch,reference=ref)))
    return plain(dict(task=task,episode=ep,source=name,sha256=expected,offset_s=offset,
                      real_frames=n, samples=sorted(samples),tracks=tracks,placements=resets,
                      columns=["frame","du_px","dv_px","correlation","patches"],
                      note="Local F0 features and manually registered post-placement patches. Sparse overhead observations. Missing matches include occlusions and large displacements."))


def residual(cam,track,pose_mm,indices,start,end):
    """Compare relative movement at matched frames. Require temporal support."""
    points = np.array([p for p in track["samples"] if start <= p[0] <= end],float)
    if not len(points):
        return dict(visible=0,status="unknown")
    ref=track.get("reference",0)
    ids=points[:,0].astype(int)
    uv=cam.project(pose_mm[indices[ids]])
    delta=uv-cam.project(pose_mm[indices[ref]:indices[ref]+1])
    diff=np.linalg.norm(delta-points[:,1:3],axis=1)
    j=int(diff.argmax())
    span=float(ids[-1]-ids[0])/max(1,end-start)
    enough=len(ids)>=2 and span>=.55 and np.diff(ids).max()<=max(2*STEP,.40*(end-start))
    status="fail" if (diff>LIMIT_PX).sum()>=2 else ("pass" if enough and diff[j]<=LIMIT_PX else "unknown")
    result=dict(visible=len(ids),frames=[int(ids[0]),int(ids[-1])],reference=ref,
                max_residual_px=round(float(diff[j]),3),frame=int(ids[j]),span_fraction=round(span,3),
                observed_delta_px=points[j,1:3].tolist(), simulated_delta_px=delta[j].round(3).tolist(),
                tolerance_px=LIMIT_PX,status=status)
    if ref:
        # A static object in a completely wrong location must not earn credit
        # for having the right displacement. Use a broad, declared pixel band.
        absolute=np.linalg.norm(uv-(np.array(track["reference_uv_px"])[0]+points[:,1:3]),axis=1)
        result.update(max_position_error_px=round(float(absolute.max()),3),position_tolerance_px=12.)
        if np.count_nonzero(absolute>12.)>=2 or (ids[0]==ref and absolute[0]>12.):
            result.update(status="fail",frame=int(ids[np.flatnonzero(absolute>12.)[0]]))
        elif absolute.max()>12. and status=="pass":
            result["status"]="unknown"
    return result
