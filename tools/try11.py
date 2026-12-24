"""One development solve on a dedicated, pre-warmed Isaac worker."""
from pathlib import Path
import re, argparse, fcntl, os, time
from experiments.io import ROOT,load,write,digest,sha,plain
from v11.driver import Isaac,adapter,priors,metric
from v11 import environment

RUN=ROOT/'outputs/rebuild11'

def run(task,ep,candidate,name,lane=1):
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*",name):raise ValueError("Unsafe trial ID")
    key=environment.NAMES[task]
    folder=RUN/key/name
    case=adapter(task).case(ep)
    env=environment.validate(task,ep,candidate)
    prior=priors.catalogue(case)
    model=env["model"]
    priors.validate(prior,model)
    b=RUN/'runtime'/(key+('' if lane==1 else str(lane)))
    if folder.exists():raise ValueError("Use a new trial ID")
    with (b/"submit.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        for _ in range(1200):
            if (b/'ready.json').exists():break
            time.sleep(.5)
        else:raise TimeoutError("Isaac startup incomplete")
        with Isaac(task,b,1,1200) as worker:
            rec=worker.execute(ep,folder,model,environment=env)
    write(folder/'receipt.json',dict(id=name,episode=ep,environment=digest(env),solver=rec))
    if rec.get("error"):raise RuntimeError(rec["error"])
    obs=load(folder/'measurement.json')
    if obs["registration"]["environment_sha256"]!=digest(env):raise ValueError("Reset registration changed")
    v=metric.evaluate(obs,case)
    write(folder/'verdict.json',v)
    print(name,round(v["score"],6),v["status"],v["failed"][:12],v["invalid"],v["missing"],flush=True)
    return v

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task",type=int,required=True)
    p.add_argument("--episode",type=int,required=True)
    p.add_argument("--candidate",type=Path,required=True)
    p.add_argument("--name",required=True)
    p.add_argument("--lane",type=int,choices=[1,2],default=1)
    a=p.parse_args()
    run(a.task,a.episode,load(a.candidate),a.name,a.lane)
