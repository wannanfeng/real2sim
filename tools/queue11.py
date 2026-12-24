"""Queue a verified developmental or frozen trace for visualization."""
import argparse
from pathlib import Path
from experiments.io import load,write,sha
from v11.worker import adapter,atomic
from v11.environment import export_table


def schedule(run,box,task,ep,**kwargs):
    run,box=Path(run).resolve(),Path(box).resolve()
    check=load(run/"verdict.json")
    if not check.get("strict_verified"):raise ValueError("An unverified trajectory cannot be rendered")
    if check["strict"]["episode"]!=ep:raise ValueError("Recording mismatch")
    for k,v in load(run/"receipt.json")['solver']['traces'].items():
        if sha(run/k)!=v:raise ValueError("Trace changed "+k)
    dst=run/"replay.usdc"
    if not dst.exists():
        adapter(task).export_visual(ep,run)
        export_table(run,task)
    if (box/"job.json").exists():raise FileExistsError(box)
    atomic(box/"job.json",dict(task=task,episode=ep,run=str(run),out=str(box),sha256=sha(dst),**kwargs))
    print("QUEUED",box.name,run.name,sha(dst))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("run",type=Path)
    p.add_argument("box",type=Path)
    p.add_argument("task",type=int)
    p.add_argument("episode",type=int)
    p.add_argument("--step",type=int,default=1)
    p.add_argument("--views",nargs="*",default=["top","wide","profile","wrist"])
    a=p.parse_args()
    schedule(a.run,a.box,a.task,a.episode,step=a.step,views=a.views)
