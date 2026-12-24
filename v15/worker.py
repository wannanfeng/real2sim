"""Isolated Isaac transport. Only whitelisted constructors and measured FK enter the solver."""
from pathlib import Path
import sys
import os
import time
import traceback
import importlib

from experiments.io import load,write,sha,plain,digest
from v11.worker import adapter,atomic


def install(job):
    import v15
    names=["construction","geometry","screen","cooking","contact","adapters","audit","sweep"]
    for key in list(sys.modules):
        if key.startswith("v15.") and any(key[4:].startswith(n) for n in names):
            del sys.modules[key]
            if hasattr(v15,key[4:]):delattr(v15,key[4:])
    importlib.invalidate_caches()
    root=Path(__file__).resolve().parent
    for f,h in job["implementation"].items():
        if Path(f).name!=f or sha(root/f)!=h:raise ValueError("Constructor code changed")
    from . import construction
    if construction.implementation()!=job["implementation"]:raise ValueError("Constructor pin mismatch")
    return construction


def perform(task,req):
    if req["task"]!=task:raise ValueError("Wrong worker")
    from v11 import strict,environment
    mod=adapter(task)
    for key,module in (("adapter",mod),("lock",strict)):
        if req[key]!=sha(Path(module.__file__)):raise ValueError("Adapter or strict-motion implementation changed")
    construction=install(req)
    ep,out=req["episode"],Path(req["out"])
    kind=req["action"]
    start=time.monotonic()
    print("START",task,ep,kind,out.name,flush=True)
    if kind=="screen":
        from .screen import run
        out.mkdir(parents=True,exist_ok=False)
        run(task,mod,ep,out,req["settings"])
    elif kind=="solve":
        out.mkdir(parents=True,exist_ok=False)
        data=construction.solve(task,mod,ep,out,req["environment"],req["recipe"])
        write(out/"measurement.json",data)
    elif kind=="probe":
        from v13.solver import run_probes
        run_probes(task,mod,ep,out,Path(req["dest"]),req["factors"])
        out=Path(req["dest"])
    elif kind=="export":
        if (out/"replay.usdc").exists():raise FileExistsError("Timeline already exists")
        mod.export_visual(ep,out)
        environment.export_table(out,task)
        return dict(visual=sha(out/"replay.usdc"))
    else:raise ValueError("Unknown solver operation")
    traces={p.name:sha(p) for p in sorted(out.iterdir()) if p.is_file()}
    print("SOLVED",kind,out.name,round(time.monotonic()-start,3),flush=True)
    return dict(traces=traces)


def work(box,task,gpu,ttl):
    sys.argv=sys.argv[:1]
    import torch
    from isaacsim import SimulationApp
    app=SimulationApp(dict(headless=True,active_gpu=gpu,physics_gpu=gpu,multi_gpu=False,
        width=960,height=540,renderer="RaytracedLighting",anti_aliasing=2,
        extra_args=["--/app/hangDetector/timeout=1800","--/app/asyncRendering=false"]))
    try:
        import carb
        from pxr import Usd
        carb.settings.get_settings().set_bool("/physics/updateToUsd",False)
        atomic(box/"ready.json",dict(pid=os.getpid(),task=task,gpu=gpu,usd=list(Usd.GetVersion()),worker=sha(Path(__file__))))
        deadline=time.monotonic()+ttl
        index=0
        while time.monotonic()<deadline and not (box/"stop").exists():
            path=box/f"query-{index}.json"
            if not path.exists():
                time.sleep(.2)
                continue
            start=time.monotonic()
            result=dict(request=sha(path))
            try:result.update(perform(task,load(path)))
            except Exception as exc:
                traceback.print_exc()
                result.update(error=f"{type(exc).__name__} {str(exc)[:500]}")
            result["seconds"]=round(time.monotonic()-start,4)
            atomic(box/f"reply-{index}.json",result)
            index+=1
            deadline=time.monotonic()+ttl
    finally:
        app.close()


if __name__=="__main__":
    work(Path(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4]))
