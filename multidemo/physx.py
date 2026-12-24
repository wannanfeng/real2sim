"""Trusted simulator process. No agent code, evaluation targets or phase-dependent object controls."""
from pathlib import Path
import os
import sys
import time
import traceback
from experiments.io import ROOT, load, write, sha, digest


def job(root, item):
    import numpy as np
    from .press_data import digit_factory, SCRIPTS
    from .contract import validate_model
    from .sampling import panel
    from experiments.extract import extract
    from experiments.metric import score
    import common, adapt, press_env
    from replay import solve
    ep = item["episode"]
    split = panel(root, 17)
    if ep not in split["order"]:
        raise ValueError("Unregistered episode")
    source = root/"packets"/str(ep)
    out = root/"runs"/item["id"]
    if not out.resolve().is_relative_to((root/"runs").resolve()):
        raise ValueError("Unexpected destination")
    model = validate_model(item["model"])
    params = load(SCRIPTS/"world.json")
    params.update(model)
    layout = load(source/"layout.json")
    profile = load(source/"digits.json")
    press_env.digits = digit_factory(profile)
    adapt.W = source
    mode = item["control"]
    if mode not in ("replay","direct","measured"):
        raise ValueError("Unknown robot stream")
    start=time.monotonic()
    solve(out,mode=mode,recipe=load(SCRIPTS/"demo.json"),params=params,layout=layout,extend=False)
    cfg=load(out/"config.json")
    if cfg["params"]!=params or cfg["layout"]!=layout or cfg["adapter"]!=load(SCRIPTS/"demo.json"):
        raise RuntimeError("Model, adapter or reset changed")
    # The solver has finished. Only now may the trusted observer load the contact windows.
    ref=load(source/"reference.json")
    observation=extract(out,ref,source/"obs.npz")
    result=score(ref,observation)
    if observation["diagnostics"]["obs_sha256"]!=ref["obs_sha256"]:
        raise RuntimeError("Robot measurement substitution")
    if mode!="replay":
        with np.load(source/"obs.npz") as recorded, np.load(out/"states.npz") as simulated:
            expected=recorded["a"][:-1] if mode=="direct" else recorded["q"][1:]
            np.testing.assert_array_equal(simulated["commands"],expected)
    if item["visual"]:
        import make_scene
        make_scene.digits=press_env.digits
        make_scene.NAMES=common.NAMES[:-2]+[f"numeral_{i}_{k}" for i,k in enumerate(profile["labels"])]
        make_scene.export(out)
        from pxr import Usd
        st=Usd.Stage.Open(str(out/"replay.usdc"))
        st.GetPrimAtPath("/World").SetCustomDataByKey("episode", f"RoboDojo 17 episode {ep}")
        st.GetRootLayer().Save()
        del st
    write(out/"observation.json",observation)
    write(out/"score.json",result)
    return dict(id=item["id"],episode=ep,control=mode,model_sha256=digest(model),
                score_sha256=sha(out/"score.json"),observation_sha256=sha(out/"observation.json"),
                elapsed_s=time.monotonic()-start)


def serve(root, inbox, gpu, idle):
    from .press_data import SCRIPTS
    sys.argv=sys.argv[:1]
    os.environ.pop("PRESS_DIR",None)
    import torch
    from isaacsim import SimulationApp
    app=SimulationApp(dict(headless=True,active_gpu=gpu,physics_gpu=gpu,multi_gpu=False,
        width=960,height=540,renderer="RaytracedLighting",anti_aliasing=2,
        extra_args=["--/app/hangDetector/timeout=1800","--/app/asyncRendering=false"]))
    try:
        import carb
        carb.settings.get_settings().set_bool("/physics/updateToUsd",False)
        sys.path.insert(0,str(SCRIPTS))
        from pxr import Usd
        write(inbox/"ready.json",dict(gpu=gpu,usd=list(Usd.GetVersion()),python=sys.version))
        deadline=time.monotonic()+idle
        index=0
        while time.monotonic()<deadline:
            f=inbox/f"request-{index}.json"
            if (inbox/"stop").exists():
                break
            if not f.exists():
                time.sleep(.4)
                continue
            request=load(f)
            results=[]
            for item in request["jobs"]:
                try:
                    results.append(job(root,item))
                    print("MEASURED",item["id"],flush=True)
                except Exception as exc:
                    traceback.print_exc()
                    results.append(dict(id=item["id"],error=str(exc)[:500]))
            tmp=inbox/f".result-{index}"
            write(tmp,dict(request_sha256=sha(f),jobs=results))
            tmp.rename(inbox/f"result-{index}.json")
            index+=1
            deadline=time.monotonic()+idle
        print("STUDY_WORKER_COMPLETE",index,flush=True)
    finally:
        app.close()


if __name__=="__main__":
    serve(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4]))
