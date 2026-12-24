"""Persistent headless Isaac worker. Each job constructs an independent world."""
from pathlib import Path
import sys
import os
import time
import traceback
import importlib

from experiments.io import load, write, sha, plain, digest

MODULES={5:"hang",17:"press",39:"watch"}

def adapter(task):
    return importlib.import_module("v11."+MODULES[task])

def atomic(path,payload):
    temp=path.with_name("."+path.name)
    write(temp,plain(payload))
    temp.rename(path)

def work(box,task,gpu,ttl):
    sys.argv=sys.argv[:1]
    from v11 import environment
    import torch
    from isaacsim import SimulationApp
    app=SimulationApp(dict(headless=True,active_gpu=gpu,physics_gpu=gpu,multi_gpu=False,
        width=960,height=540,renderer="RaytracedLighting",anti_aliasing=2,
        extra_args=["--/app/hangDetector/timeout=1800","--/app/asyncRendering=false"]))
    try:
        import carb
        carb.settings.get_settings().set_bool("/physics/updateToUsd",False)
        from pxr import Usd
        atomic(box/"ready.json",dict(pid=os.getpid(),gpu=gpu,task=task,usd=list(Usd.GetVersion()),worker=sha(Path(__file__))))
        deadline=time.monotonic()+ttl
        index=0
        while time.monotonic()<deadline and not (box/"stop").exists():
            file=box/f"query-{index}.json"
            if not file.exists():
                time.sleep(.3)
                continue
            req=load(file)
            start=time.monotonic()
            result=dict(request=sha(file))
            try:
                if req["task"]!=task:raise ValueError("Wrong worker")
                out=Path(req["out"])
                from v11 import strict
                if sha(Path(strict.__file__)) != req["lock"]: raise ValueError("Motion version changed")
                # The worker can stay warm across independent registrations.
                strict=importlib.reload(strict)
                mod=importlib.reload(adapter(task))
                if sha(Path(mod.__file__))!=req["adapter"]:raise ValueError("Adapter version changed")
                importlib.reload(environment)
                ep=req["episode"]
                job=req.get("environment")
                if job is not None:
                    if job["model"]!=req["model"]:raise ValueError("Different environment and job model")
                print("START",task,ep,out.name,flush=True)
                if req.get("export"):
                    mod.export_visual(ep,out)
                    environment.export_table(out,task)
                    result["visual"]=sha(out/"replay.usdc")
                else:
                    out.mkdir(parents=True,exist_ok=False)
                    if job is not None:write(out/"environment.json",job)
                    model=req["model"]
                    from .assets import capture_run
                    with capture_run(task, ep, out):
                        mod.solve(ep,out,model)
                    data=plain(strict.measure(task,mod,ep,out,model))
                    write(out/"measurement.json",data)
                    result["measurement"]=sha(out/"measurement.json")
                    result["model"]=digest(model)
                    result["traces"]={p.name:sha(p) for p in out.iterdir() if p.is_file() and
                        p.suffix in (".csv",".npz",".json",".usdc") and p.name not in ("measurement.json","replay.usdc")}
                    print("MEASURED",out.name,flush=True)
            except Exception as exc:
                traceback.print_exc()
                result["error"]=f"{type(exc).__name__} {str(exc)[:500]}"
            result["seconds"]=round(time.monotonic()-start,4)
            atomic(box/f"reply-{index}.json",result)
            index+=1
            deadline=time.monotonic()+ttl
        print("V12_WORKER_STOP",index,flush=True)
    finally:
        app.close()

if __name__=="__main__":
    work(Path(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4]))
