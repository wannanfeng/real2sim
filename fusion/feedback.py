"""Compact per-press and per-body evidence for a single calibration episode."""
import numpy as np

from experiments.io import load
from .protocol import NAMES


def feedback(root,row):
    ep=row["episode"]
    if row["error"]:
        return dict(episode=ep,solver_error=True)
    dst=root/"runs"/row["id"]
    obs=load(dst/"observation.json")
    v=obs["values"]
    windows=load(root/"packets"/str(ep)/"anchors.json")["windows"]
    scores=load(dst/"score.json")["stages"]
    with np.load(dst/"substeps.npz",allow_pickle=False) as z:
        p=z["pose"].astype(float)
        stroke=z["stroke"]
    delta=(p[:,:3,:3]-p[:1,:3,:3])*1000.
    drift=np.linalg.norm(delta,axis=2)
    tilt=np.rad2deg(np.arccos(np.clip(1-2*(p[:,:3,3:5]**2).sum(axis=2),-1,1)))
    bodies={}
    for b,name in enumerate(NAMES):
        bodies[name]=dict(max_drift_mm=round(float(drift[:,b].max()),3),
                          end_shift_mm=delta[-1,b].round(3).tolist(),
                          max_tilt_deg=round(float(tilt[:,b].max()),3),
                          attempts=sum(w["button"]==b for w in windows),
                          triggers=v["sequence"].count(b))
    presses=[]
    for i,(w,s) in enumerate(zip(windows,scores,strict=True),1):
        a,end=s["window"]
        lo=(a-1)*8+1
        hi=end*8+1
        b=w["button"]
        presses.append(dict(arm="LR"[w["side"]],target=NAMES[b],real_frame=w["peak_frame"],
                 tip_z_mm=round(w["follower_tip_mm"][2],2),off_center_mm=round(w["xy_residual_mm"],2),
                 load_proxy=round(w["effort_proxy"],3),
                 contacts=[[pair,round(t,2)] for pair,t in s["observed"]],
                 triggers=[NAMES[j] for j in v[f"press_{i}_triggers"]],
                 travel_mm=round(float(stroke[lo:hi,b].max()),3),
                 shift_xy_mm=(delta[hi-1,b,:2]-delta[lo-1,b,:2]).round(3).tolist(),
                 max_tilt_deg=round(float(tilt[lo:hi,b].max()),3)))
    return dict(episode=ep,score=round(row["score"],4),passed=row["accepted"],failed=row["failed"],
                reset=v["reset_after_each"],unexpected=v["outside_pad_events"],bodies=bodies,presses=presses)
