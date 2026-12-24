"""V9 calibration evidence from a verified RoboDojo snapshot, independent of Isaac.

Frame windows are inclusive. Sources are checked against the canonical LFS manifest.
Pixel and depth measurements describe fixed image regions, never hidden contact or a
tracked object's 3D motion. No test outcomes or simulated state enter this module.
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import os
import subprocess
import sys

import numpy as np
from experiments.io import ROOT, digest, load, plain, sha
from experiments.new_press import REVISION, video

LFS_DIGEST = "47cb7fbea0359532bf27c760aebc7fe11b6f218f7f6cdcd20b58dbb096783163"
MODALITIES = ("action", "state", "velocity", "effort", "raw", "rgb", "wrist", "depth")
SIGNALS = ("observation.state", "action", "observation.velocity", "observation.effort", "timestamp")
NOTES = [
    "Only real observations. Inclusive start and end frames at 30 Hz. All feature values are derived.",
    "Tracking gap pairs leader action[t-1] with follower state[t] for the six arm joints. Grippers are normalized.",
    "Effort proxy is follower J2 minus J3 joint torque. It is not contact force, stroke or switch state.",
    "Raw sampling is irregular. Use the recorded timestamp and gap, never the nominal sample index.",
    "Image measurements use the first, anchor and last frame. Region changes include arm motion, lighting and occlusion.",
    "Wrist and depth track the central camera region (x=192:448, y=90:270). Depth is camera range in mm, not world height.",
    "Top image region is x=120:520, y=100:340. Optional cap color shifts are visible image proxies, not base poses.",
]


def _parquet():
    try:
        import pyarrow.parquet as pq
    except ImportError:
        deps = ROOT.parent / "robodojo-replay/.deps"
        if not (deps/"pyarrow").is_dir():
            raise RuntimeError("Install pyarrow in the controller environment to verify raw sources")
        sys.path.append(str(deps))
        import pyarrow.parquet as pq
    return pq


def _index(dataset):
    if load(dataset/".local/repo.json")["sha"] != REVISION:
        raise ValueError("Wrong dataset revision")
    entries = {v["path"]: v["lfs"]["oid"] for v in load(dataset/".local/tree.json") if "lfs" in v}
    if digest(entries) != LFS_DIGEST:
        raise ValueError("Changed video or telemetry manifest")
    return entries


def _checked(path, expected):
    if sha(path) != expected:
        raise ValueError("Changed source " + path.name)
    return path


def _verify_signals(pq, dataset, index, case):
    ep, task = case["episode"], case["task"]
    key = "meta/episodes/chunk-000/file-000.parquet"
    where = [("episode_index", "=", ep)]
    table = pq.read_table(_checked(dataset/key,index[key]),filters=where)
    if len(table)!=1:
        raise ValueError("Missing or duplicated recording")
    meta=table.select([c for c in table.column_names if not c.startswith("stats/")]).to_pylist()[0]
    if meta["task_family"]!=f"ROBODOJO-REAL-{task:02d}":
        raise ValueError("Episode and task do not match")
    name = f"data/chunk-{meta['data/chunk_index']:03d}/file-{meta['data/file_index']:03d}.parquet"
    fields = pq.read_table(_checked(dataset/name,index[name]),columns=[*SIGNALS,"frame_index"],filters=where)
    path=Path(case["obs"])
    with np.load(path,allow_pickle=False) as obs:
        z={k:obs[k] for k in "qavet"}
    n=meta["length"]
    if not np.array_equal(np.arange(n),fields["frame_index"].to_numpy()):
        raise ValueError("Recorded signal order changed")
    for key2,column in zip("qavet",SIGNALS,strict=True):
        expected=np.asarray(fields[column].to_pylist())
        if (expected.shape!=((n,) if key2=="t" else (n,14)) or
                not np.isfinite(z[key2]).all() or not np.array_equal(z[key2],expected)):
            raise ValueError("Signal does not match pinned episode "+column)
    if not np.allclose(z["t"],np.arange(n)/30,atol=1e-5,rtol=0):
        raise ValueError("Invalid camera clock")
    return z,meta,{key:index[key],name:index[name],"obs.npz":sha(path)}


def _raw(pq, dataset, index, ep):
    name=f"raw/episode_{ep:06d}.parquet"
    path=dataset/name
    if not path.is_file():
        path=ROOT/"outputs/analysis/task17-evidence"/name
    if not path.is_file():
        return name,None
    data=pq.read_table(_checked(path,index[name]),columns=["timestamp","position","velocity","effort","arm"])
    labels=np.asarray(data["arm"].to_pylist())
    streams={}
    for arm in ("left","right"):
        raw={k:np.asarray(data[k].to_pylist(),dtype=float)[labels==arm]
             for k in ("timestamp","position","velocity","effort")}
        t=raw["timestamp"]
        if len(t)<2 or np.any(np.diff(t)<=0) or any(not np.isfinite(x).all() for x in raw.values()):
            raise ValueError("Invalid raw arm time or samples")
        if any(raw[k].shape!=(len(t),7) for k in ("position","velocity","effort")):
            raise ValueError("Invalid raw channel dimensions")
        streams[arm]=raw
    return name,streams


def _window(w,n):
    a,b=w["start"],w["end"]
    if type(a)!=int or type(b)!=int or not 0<=a<=b<n or w["arm"] not in ("left","right","both"):
        raise ValueError("Invalid arm or observation window")
    m=w.get("peak_frame", (a+b)//2)
    if type(m)!=int or not a<=m<=b:
        raise ValueError("Invalid window anchor")
    return a,m,b


def _arms(w):
    return ("left","right") if w["arm"]=="both" else (w["arm"],)


def _rms(x):
    return round(float(np.sqrt(np.mean(x*x))),5)


def _features(z,arm,frames,raw):
    start,center,end=frames
    s=0 if arm=="left" else 7
    cols=slice(s,s+6)
    f=slice(start,end+1)
    effort=z["e"][f,s+1]-z["e"][f,s+2]
    q=z["q"][f,cols]
    grip=z["q"][f,s+6]
    first=max(start,1)
    action=z["a"][f,cols]
    values={
        "action":dict(leader_joint_change_rms_rad=_rms(action[-1]-action[0]),
                      grip_cmd_range_01=round(float(np.ptp(z["a"][f,s+6])),4)),
        "state":dict(joint_change_rms_rad=_rms(q[-1]-q[0]),grip_min_01=round(float(grip.min()),4),
                     grip_max_01=round(float(grip.max()),4)),
        "velocity":dict(speed_rms_rad_s=_rms(z["v"][f,cols]),
                        max_abs_rad_s=round(float(np.abs(z["v"][f,cols]).max()),4)),
        "effort":dict(j2_minus_j3_max_Nm=round(float(effort.max()),4),
                      peak_frame=int(start+np.argmax(effort)),range_Nm=round(float(np.ptp(effort)),4))}
    if first<=end:
        values["action"]["tracking_rms_rad"]=_rms(z["a"][first-1:end,cols]-z["q"][first:end+1,cols])
    if raw is None:
        return values
    t=raw["timestamp"]
    idx=np.where((t>=start/30)&(t<=end/30))[0]
    if len(idx)<2:
        return values
    tr=t[idx]
    effort_r=raw["effort"][idx,1]-raw["effort"][idx,2]
    peak=int(np.argmax(effort_r))
    # Compare the same follower positions at actual frame timestamps only.
    ft=z["t"][f]
    inside=(ft>=t[0]) & (ft<=t[-1])
    if not np.any(inside):
        return values
    measured=np.stack([np.interp(ft[inside],t,x) for x in raw["position"][:,:6].T],axis=1)
    values["raw"]=dict(n=len(idx),max_gap_ms=round(float(np.diff(tr).max()*1000),3),
        joint_interp_rms_rad=_rms(q[inside]-measured),
        max_abs_rad_s=round(float(np.abs(raw["velocity"][idx,:6]).max()),4),
        effort_peak_Nm=round(float(effort_r[peak]),4),effort_peak_s=round(float(tr[peak]),6),
        peak_shift_ms=round(float(1000*(tr[peak]-values["effort"]["peak_frame"]/30)),3))
    return values


def _decode(path,offset,frames,depth):
    """One contiguous decode per stream. Output contains selected frames only."""
    frames=sorted(set(frames))
    if not frames:
        return {}
    select="select="+"+".join("eq(n\\,"+str(i-frames[0])+")" for i in frames)
    cmd=["ffmpeg","-nostdin","-v","error","-threads","2","-ss",f"{offset+frames[0]/30:.9f}","-i",str(path),
         "-vf",select,"-vsync","0","-frames:v",str(len(frames)),"-pix_fmt","gray16le" if depth else "rgb24",
         "-threads","1","-f","rawvideo","-"]
    result=subprocess.run(cmd,stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=160)
    if result.returncode:
        raise RuntimeError("Decoding failed for "+path.name)
    size=(len(frames),360,640) if depth else (len(frames),360,640,3)
    samples=np.frombuffer(result.stdout,dtype="<u2" if depth else np.uint8)
    if samples.size!=np.prod(size):
        raise ValueError("Frame sequence truncated")
    return dict(zip(frames,samples.reshape(size),strict=True))


def _images(dataset,index,meta,windows):
    requested={}
    for w in windows:
        frames=_window(w,meta["length"])
        for key in ["topdown_left",*["wrist_"+a+"_"+v for a in _arms(w) for v in ("left","depth")]]:
            requested.setdefault(key,set()).update(frames)
    def stream(key):
        name,offset=video(meta,key)
        if not (dataset/name).is_file():
            return key,name,{},False
        path=_checked(dataset/name,index[name])
        return key,name,_decode(path,offset,requested[key],key.endswith("_depth")),True
    images={};sources={};offsets={}
    with ThreadPoolExecutor(max_workers=3) as pool:
        for key,name,frames,present in pool.map(stream,sorted(requested)):
            images[key]=frames
            if present:
                sources[name]=index[name]
                offsets[key]=round(float(video(meta,key)[1]),8)
    return images,sources,offsets


def _image_features(images,frames,wrist):
    if not images:
        return {}
    roi=(slice(90,270),slice(192,448)) if wrist else (slice(100,340),slice(120,520))
    x=np.stack([images[i][roi].astype(np.int16) for i in frames])
    diffs=np.abs(np.diff(x,axis=0))
    return dict(approach_mad_rgb8=round(float(diffs[0].mean()),2),
                exit_mad_rgb8=round(float(diffs[1].mean()),2),
                endpoint_change_pct=round(float((np.abs(x[-1]-x[0]).max(axis=2)>25).mean()*100),2))


def _depth_features(images,frames):
    if not images:
        return {}
    # Sampled region need not belong to the manipulated object.
    vals=[];valid=[]
    for f in frames:
        roi=images[f][90:270,192:448]
        m=(roi>0)&(roi<=5000)
        valid.append(float(m.mean()))
        if valid[-1]<.15:
            return {}
        vals.append(round(float(np.median(roi[m])),2))
    return dict(start_mm=vals[0],anchor_mm=vals[1],end_mm=vals[2],min_valid_pct=round(100*min(valid),2))


def _cap_shift(images,frames,button):
    if button not in (0,1,2) or not images:
        return {}
    u=[244,317,388][button]
    centers=[]
    for f in set(frames):
        r,g,b=images[f][202:251,u-22:u+23].astype(float).transpose(2,0,1)
        masks=[(g-r>12)&(g-b>8),(g-r>30)&(np.abs(g-b)<29),(b-r>40)&(b-g>12)]
        y,x=np.where(masks[button])
        if 250<=len(x)<=720 and 16<=np.ptp(x)<=35 and 15<=np.ptp(y)<=35:
            centers.append((f,x.mean(),y.mean(),len(x)))
    ret=dict(cap_valid_samples=len(centers))
    pts={x[0]:x[1:] for x in centers}
    if frames[0] in pts and frames[-1] in pts:
        a,b=pts[frames[0]],pts[frames[-1]]
        if .85<=a[2]/b[2]<=1.15:
            ret.update(cap_dx_px=round(float(b[0]-a[0]),2),cap_dy_px=round(float(b[1]-a[1]),2))
    return ret


def extract(case):
    """Assemble concrete real evidence and explicit missingness for every stage."""
    try:
        pq=_parquet()
    except ImportError:
        # A host configured for USD/SciPy may force NumPy 1 while Arrow needs NumPy 2.
        # Keep the interpreter used by the solver unchanged.
        if os.environ.get("R2S_SENSOR_CHILD") or not os.environ.get("PYTHONPATH"):
            raise
        env=dict(os.environ,R2S_SENSOR_CHILD="1")
        env.pop("PYTHONPATH",None)
        req={k:case[k] for k in ("task","episode","windows")}
        req["obs"]=str(Path(case["obs"]).resolve())
        cmd=[sys.executable,"-B","-m","v11.sensors"]
        run=subprocess.run(cmd,cwd=ROOT,env=env,input=json.dumps(req,allow_nan=False),
                           text=True,stdout=subprocess.PIPE,check=True,timeout=420)
        return json.loads(run.stdout)
    root=Path(os.environ.get("ROBO_HF",ROOT.parents[1]/"hf_datasets/real-robodojo-teleop-500")).resolve()
    index=_index(root)
    z,meta,sources=_verify_signals(pq,root,index,case)
    ep=case["episode"]
    rawname,streams=_raw(pq,root,index,ep)
    if streams:
        sources[rawname]=index[rawname]
    windows=case["windows"]
    if not windows or len(set(w["id"] for w in windows))!=len(windows):
        raise ValueError("At least one unique window required")
    images,cams,offsets=_images(root,index,meta,windows)
    sources.update(cams)
    records=[]
    for i,w in enumerate(windows,1):
        frames=_window(w,meta["length"])
        arms=_arms(w)
        values={m:{} for m in MODALITIES}
        missing={m:[] for m in MODALITIES}
        values["rgb"]=_image_features(images["topdown_left"],frames,False)
        if case["task"]==17:
            name=w["object"].lower()
            button=w.get("button",next((j for j,t in enumerate(("left","middle","confirm")) if t in name),None))
            values["rgb"].update(_cap_shift(images["topdown_left"],frames,button))
        for arm in arms:
            feats=_features(z,arm,frames,streams[arm] if streams else None)
            feats["wrist"]=_image_features(images["wrist_"+arm+"_left"],frames,True)
            feats["depth"]=_depth_features(images["wrist_"+arm+"_depth"],frames)
            pref=arm+"_" if len(arms)==2 else ""
            for m in MODALITIES:
                if m=="rgb":
                    continue
                data=feats.get(m)
                if data:
                    values[m].update({pref+k:v for k,v in data.items()})
                else:
                    missing[m].append(arm)
        for m in MODALITIES:
            reason=""
            src={"raw":rawname,"rgb":"topdown_left","wrist":"active wrist RGB","depth":"active wrist depth"}.get(m,"obs.npz")
            if not values[m]:
                invalid=m=="depth" and any(images["wrist_"+a+"_depth"] for a in arms)
                status="unreliable" if invalid else "missing"
                reason=("Depth ROI has less than 15% valid pixels in a sample" if invalid else
                        "No verified samples in this window or shard unavailable locally")
            elif missing[m]:
                status="unreliable"
                reason="Incomplete synchronized evidence for "+", ".join(missing[m])
            elif m=="raw" and any(v>30 for k,v in values[m].items() if k.endswith("max_gap_ms")):
                status="unreliable"
                reason="Raw timestamp gap exceeds 30 ms"
            else:
                status="available"
                if m in ("rgb","depth","wrist"):
                    reason="Camera-region measurement only. Target visibility and occluded surfaces are unknown."
            records.append(dict(id=f"R{i}.{m}",stage=w["id"],object=w["object"],arm=w["arm"],
                frames=list(frames),modality=m,status=status,values=values[m],source=src,reason=reason))
    return plain(dict(task=case["task"],episode=ep,records=records,sources=sources,notes=NOTES,
                      camera_offsets_s=offsets,revision=REVISION,manifest_digest=LFS_DIGEST))


if __name__=="__main__":
    json.dump(extract(json.load(sys.stdin)),sys.stdout,allow_nan=False)
