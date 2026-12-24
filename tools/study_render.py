"""Render the full untouched largest-budget test motion from USD, with both arms and a switching wrist camera."""
import argparse
from pathlib import Path
import shutil
import sys
from experiments.io import ROOT,load,sha,write


def cameras(windows):
    cuts=[]
    for i,w in enumerate(windows):
        start=0 if not i else (windows[i-1]["peak_frame"]+w["peak_frame"])//2
        if not i or w["side"]!=cuts[-1][2] or w["button"]!=cuts[-1][1]:
            cuts.append((start,w["button"],w["side"]))
    return cuts


def sources(root,ep,mode):
    plan=load(root/"protocol.json")
    k=max(plan.get("shots",[3]))
    primary=plan["control"] if "shots" in plan else "replay"
    name=f"test-k{k}" if mode==primary else "control-"+mode
    return (root/"runs"/f"{name}-ep{ep}",
            root/"visuals"/(str(ep) if mode=="replay" else f"{mode}-{ep}"))


def capture(app,root,ep,mode):
    from pxr import Usd
    from multidemo.press_data import digit_factory
    import make_scene,common,views
    src,folder=sources(root,ep,mode)
    packet=root/"packets"/str(ep)
    windows=load(packet/"anchors.json")["windows"]
    cam=cameras(windows)
    folder.mkdir(exist_ok=True,parents=True)
    if sha(src/"states.npz")!=load(src/"score.json")["diagnostics"]["source"]["states.npz"]:
        raise ValueError("Recorded motion changed")
    shutil.copyfile(src/"config.json",folder/"config.json")
    if (src/"replay.usdc").exists():
        shutil.copyfile(src/"replay.usdc",folder/"replay.usdc")
    else:
        profile=load(packet/"digits.json")
        make_scene.digits=digit_factory(profile)
        make_scene.NAMES=common.NAMES[:-2]+[f"numeral_{i}_{k}" for i,k in enumerate(profile["labels"])]
        shutil.copyfile(src/"states.npz",folder/"states.npz")
        make_scene.export(folder)
        st=Usd.Stage.Open(str(folder/"replay.usdc"))
        st.GetPrimAtPath("/World").SetCustomDataByKey("episode",f"RoboDojo 17 episode {ep} {mode}")
        st.GetRootLayer().Save()
        del st
    info=dict(cuts=cam,input_sha256=sha(folder/"replay.usdc"),states_sha256=sha(src/"states.npz"),mode=mode)
    if not (folder/"camera.json").exists():
        write(folder/"camera.json",info)
    elif load(folder/"camera.json")["cuts"]!=cam:
        raise ValueError("Camera cuts changed")
    views.CUTS=cam
    views.KEYS=[0]+sorted({w["peak_frame"]+j for w in windows for j in (-6,0,6)})
    for view in ("top","wrist"):
        views.capture(app,folder,view)


def render(root,episodes,gpu,mode):
    sys.argv=sys.argv[:1]
    import torch
    from isaacsim import SimulationApp
    app=SimulationApp(dict(headless=True,active_gpu=gpu,physics_gpu=gpu,multi_gpu=False,
        width=1280,height=720,renderer="RaytracedLighting",anti_aliasing=2,
        extra_args=["--/app/hangDetector/timeout=1800","--/app/asyncRendering=false"]))
    try:
        sys.path.insert(0,str(ROOT/"scripts/real2sim"))
        for ep in episodes:
            capture(app,root,ep,mode)
    finally:
        app.close()


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--episode",type=int,nargs="+",default=[171])
    p.add_argument("--mode",choices=["direct","measured","replay"],default="replay")
    p.add_argument("--gpu",type=int,default=0)
    args=p.parse_args()
    render(args.out.resolve(),args.episode,args.gpu,args.mode)
