"""Run a 10-episode Real2Sim study with fresh Codex modeling and a trusted PhysX evaluator."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
from experiments.io import ROOT,sha,load
from .controller import Service,init,verify_plan,baseline,authorize,fit,evaluate,verify_freeze,note


def prepare(a):
    if a.dataset is None:
        raise ValueError("--dataset is required when preparing from raw data")
    env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    for command in ("select","signals","anchors"):
        if command=="select" and (a.out/"allocation.json").exists():
            continue
        if command=="signals" and (a.out/"packets").exists():
            continue
        if command=="anchors" and (a.out/"evidence.json").exists():
            continue
        child=env.copy()
        if command!="anchors":
            cmd=["-m","multidemo.sampling",command,"--dataset",str(a.dataset.resolve()),
                 "--out",str(a.out),"--seed",str(a.seed)]
            deps=ROOT.parent/"robodojo-replay/.deps"
            if deps.exists() and Path(sys.executable).resolve().parent==Path("/usr/bin"):
                child["PYTHONPATH"]=str(deps)
        else:
            cmd=["-m","multidemo.press_data",str(a.out)]
            if os.environ.get("R2S_ANCHOR_PATH"):
                child["PYTHONPATH"]=os.environ["R2S_ANCHOR_PATH"]
        subprocess.run([sys.executable]+cmd,cwd=ROOT,env=child,check=True)


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=["prepare","run","issue","fit","test","report","audit"])
    p.add_argument("--out",type=Path,required=True,help="Study directory with stage receipts")
    p.add_argument("--dataset",type=Path,default=os.environ.get("ROBO_HF"))
    p.add_argument("--task",type=int,choices=[17],default=17)
    p.add_argument("--seed",type=int,default=20261223)
    p.add_argument("--gpu",type=int,default=0)
    p.add_argument("--timeout",type=int,default=1800)
    p.add_argument("--model",help="An explicit Codex model. Otherwise use the CLI default.")
    p.add_argument("--agent-seconds",type=int,default=240)
    p.add_argument("--backend",choices=["codex","exchange"],default="codex",
                   help="codex starts three fresh metered sessions. exchange consumes independently supplied proposals.")
    p.add_argument("--expect",help="Freeze digest for test, audit or report")
    p.add_argument("--attach",type=Path,help=argparse.SUPPRESS)
    a=p.parse_args(argv)
    a.out=a.out.resolve()
    root=a.out
    if a.timeout<=0 or a.agent_seconds<=0 or a.gpu<0:
        p.error("Positive timeouts and nonnegative GPU index required")
    if a.action in ("run","issue","prepare") and not (root/"evidence.json").exists():
        prepare(a)
    if a.action=="prepare":
        from .contract import validate_inputs
        print("Verified",validate_inputs(root)["order"])
        return 0
    if a.action in ("report","audit"):
        from tools.study_report import audit, save_report
        verify_freeze(root,a.expect)
        rows=audit(root)
        if a.action=="report":
            save_report(root,rows)
        return 0
    if not (root/"protocol.json").exists():
        init(root)
    else:
        verify_plan(root)
    with Service(root,a.gpu,a.timeout,a.attach.resolve() if a.attach else None) as sim:
        if a.action in ("run","issue"):
            baseline(root,sim)
        if a.action in ("run","fit"):
            authorize(root,a.backend,a.model,a.agent_seconds)
            fit(root,sim)
        if a.action in ("run","test"):
            evaluate(root,sim,a.expect)
    return 0
