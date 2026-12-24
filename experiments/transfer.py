"""Trusted single-case solver for the additional registered recordings."""
import argparse
import csv
from pathlib import Path
import sys

from .io import EXAMPLES, ROOT, load, write, sha


def press(src, out, mode):
    import common, adapt, press_env
    from replay import solve
    from .trial_inputs import numeral_factory
    profile=load(src/"digits.json")
    adapt.W=src
    press_env.digits=numeral_factory(profile, common.digits)
    stream="replay" if mode=="physics" else mode
    solve(out,mode=stream,layout=load(src/"layout.json"),extend=False)
    write(out/"numerals.json", profile)
    from make_scene import export
    import make_scene
    make_scene.digits=press_env.digits
    make_scene.NAMES=common.NAMES[:-1]+["four" if 4 in profile["labels"] else "two"]
    export(out)


def watch(src, out, mode, geometry, friction, app):
    import numpy as np
    from .trial_inputs import PointLog, isolated_pad_material
    core=ROOT/"scripts/flex39c"
    if not core.exists():
        core=ROOT/"projects/39/sim/core"
    sys.path.insert(0,str(core))
    from .case_parts import split_geometry
    from .tip_geometry import install
    from .priors import propose
    from .cooked import snapshot
    import env39 as E
    import adapt39,replay39
    par=load(core/"world39.json")
    inertia=load(src/"inertia.json")
    layout=load(src/"layout.json") if (src/"layout.json").exists() else load(core/"layout39.json")
    episode=int(src.name.split("-")[1])
    z=np.load(src/"obs.npz",allow_pickle=False)
    q=z["q"]
    cfg={}
    if mode=="measured" or (episode==486 and mode in ("physics","replay")):
        stream="measured"
        commands=q[1:].copy()
    elif mode=="direct":
        stream="direct"
        commands=z["a"][:-1].copy()
    else:
        stream="replay"
        cfg=load(core/"demo39.json")
        adapt39.obs=lambda: dict(z)
        _,commands=adapt39.targets(cfg)
        commands=adapt39.back_home(commands,q[0])
        if mode=="open":
            commands[832:1005,13]=1.
            stream="open"
        if mode=="stiff":
            par["strap_k_Nm_per_rad"]=[8*x for x in par["strap_k_Nm_per_rad"]]
            par["lug_spring"]*=8
            par["black_lug"]["lug_spring"]*=8
    if geometry in ("cases","cases-and-tips","housing-4","housing-8"):
        E.Core=split_geometry(E,inertia,slabs=int(geometry[-1]) if geometry.startswith("housing-") else 1)
    if geometry=="cases-and-tips":
        install(E,inertia,128)
    if friction:
        suggestion=propose("pad_pair_static_mu",current=par["grip_mu"])
        write(out/"friction_probe.json",suggestion)
        par["grip_mu"]=suggestion["candidates"][0]
    cfg.update(mode=stream,initial=layout,params=par,geometry=geometry,episode=episode)
    with (out/"pad_points.csv").open("x", newline="") as f:
        class ObservedBatch(E.Batch):
            lane_type=isolated_pad_material(E) if friction else E.Shape

            def __init__(self,*args,**kwargs):
                super().__init__(*args,**kwargs)
                snapshot(self.st,self.sid.ToLongInt(),out)
                self.sim=PointLog(self.sim,self.lookup,self.st,csv.writer(f))
        E.Batch=ObservedBatch
        if mode=="construct":
            env=E.World(par)
            try:
                initial=env.reset(layout,q[0],out/"construction.usdc")
                write(out/"recipe.json",cfg)
                np.savez_compressed(out/"states.npz",pose=initial["pose"][None],q=q[:1],tcp=initial["tcp"][None])
            finally:
                env.close()
        else:
            replay39.run(out,cfg,full=True,commands=(q[0],commands),extra=60 if len(commands)>=len(q) else 0)
    from export39 import export
    export(out)
    if mode=="construct":
        (out/"replay.usdc").rename(out/"initial_visual.usdc")
    elif mode=="replay":
        from render39 import capture
        capture(app,out,"wide")
        if episode==487:
            for key in ("top","profile","wrist"):
                capture(app,out,key,0,len(q))


def main():
    p=argparse.ArgumentParser()
    p.add_argument("case")
    p.add_argument("mode")
    p.add_argument("out",type=Path)
    p.add_argument("--gpu",type=int,default=0)
    p.add_argument("--geometry",choices=["legacy","cases","cases-and-tips","housing-4","housing-8"],default="legacy")
    p.add_argument("--pad-probe",action="store_true")
    a=p.parse_args()
    if a.case not in ("17-197","17-180","39-487","39-486"):
        p.error("Unsupported trial")
    src=EXAMPLES/a.case
    spec=load(src/("annotations.json" if a.case.startswith("39") else "reference.json"))
    if sha(src/"obs.npz")!=spec["obs_sha256"]:
        raise ValueError("Observation pin mismatch")
    for k,v in load(src/"inputs.json").items():
        if sha(src/k)!=v:
            raise ValueError("Changed input "+k)
    sys.argv=sys.argv[:1]
    import torch
    from isaacsim import SimulationApp
    app=SimulationApp(dict(headless=True,active_gpu=a.gpu,physics_gpu=a.gpu,multi_gpu=False,
        width=1280,height=720,renderer="RaytracedLighting",anti_aliasing=2,
        extra_args=["--/app/hangDetector/timeout=1800","--/app/asyncRendering=false"]))
    try:
        import carb
        carb.settings.get_settings().set_bool("/physics/updateToUsd",False)
        sys.path.insert(0,str(ROOT/"scripts/real2sim"))
        if a.case.startswith("17"):
            press(src,a.out,a.mode)
        else:
            watch(src,a.out,a.mode,a.geometry,a.pad_probe,app)
        print("TRIAL_COMPLETE",a.case,a.mode,flush=True)
    finally:
        app.close()


if __name__=="__main__":
    main()
