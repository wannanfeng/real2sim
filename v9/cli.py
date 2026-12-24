"""Evidence-aware runner for registered RoboDojo mechanisms."""
import argparse
import json
import os
from contextlib import ExitStack
from pathlib import Path
from tempfile import mkdtemp
from experiments.io import ROOT,load,write,sha
from .driver import VERSION,TASKS,Run,Isaac,schedule,configuration,check
from . import evidence
from tools.study_driver import cli_environment


def dispatch(argv):
    from tools.fusion_driver import main as old
    if "--v8" in argv:
        return old([x for x in argv if x!="--v8"])
    if not argv or argv[0] in ["prepare","archive","fusion-archive","issue","fit","test"] or any(
        v in argv for v in ("--same-bank","--reuse-proposals","--legacy","--backend=exchange","exchange")):
        return old(argv)
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False,
        epilog="Use --v8 for the previous study runner. The original study archive and regression remain accessible.")
    p.add_argument("action",choices=["plan","run","resume","collect","audit","report","export","review"])
    p.add_argument("--task",type=int,choices=[5,17,39],default=17)
    p.add_argument("--shots","--shot",type=int,nargs="+",choices=[1,2,3])
    p.add_argument("--out",type=Path)
    p.add_argument("--example",action="store_true",help="Use registered source recordings (the default).")
    p.add_argument("--known",type=Path,help="Provenanced official or measured scalar locks in SI.")
    p.add_argument("--gpu",type=int,default=0)
    p.add_argument("--lanes",type=int,choices=[1,2,3],default=1)
    p.add_argument("--timeout",type=int,default=1800)
    p.add_argument("--model")
    p.add_argument("--backend",choices=["codex"],default="codex")
    p.add_argument("--agent-seconds",type=int,default=300)
    p.add_argument("--deep",action="store_true",help="Re-extract the physical observations on CPU")
    p.add_argument("--expect")
    p.add_argument("--trial",nargs="+",help="Trial IDs for visualization USD export")
    p.add_argument("--attach",nargs="+",type=Path,help=argparse.SUPPRESS)
    a=p.parse_args(argv)
    if a.action=="review" and not a.out:
        for t in TASKS:
            verify(ROOT/"examples"/"v9"/f"task{t}",archive=True)
        return 0
    shots=sorted(a.shots or ([1,2,3] if a.task==17 else [1]))
    if a.action=="plan":
        print(json.dumps(schedule(a.task,shots),indent=2))
        return 0
    if not a.out:p.error("--out is required")
    root=a.out.resolve()
    if a.action in ("audit","report","review","export"):
        if load(root/"protocol.json")["version"]!=VERSION:return old(argv)
        summary=verify(root,a.deep,a.expect,a.action=="review")
        if a.action=="report":
            from tools.v9_report import save
            save(root,summary)
        if a.action!="export":return 0
        a.task=summary["task"]
    check(a.gpu>=0 and a.timeout>0 and a.agent_seconds>0,"Invalid GPU or timeout")
    if a.action=="collect":
        evidence.prepare(root,a.task,TASKS[a.task])
        return 0
    if a.action in ("run","resume"):
        if a.action=="resume":
            plan=load(root/"protocol.json")
            a.task=plan["task"]
            if (root/"testing-started.json").exists():p.error("Test set already opened. Use audit.")
        else:
            if any((root/f).exists() for f in ("protocol.json","agents","runs","testing-started.json","freeze.json")):
                p.error("Use a fresh directory to start or resume for a registered interrupted calibration")
            plan=configuration(root,a.task,shots,load(a.known) if a.known else {},collect=True)
            write(root/"protocol.json",plan)
            write(root/"registration.json",dict(protocol=sha(root/"protocol.json")))
            write(root/"priors.json",plan["priors"])
            print("REGISTERED",plan["roles"],sha(root/"protocol.json"),flush=True)
    with ExitStack() as stack:
        boxes=([f.resolve() for f in a.attach] if a.attach else
               [Path(mkdtemp(dir=root,prefix="worker-")) for i in range(a.lanes)])
        check(len(set(boxes))==len(boxes),"Repeated worker")
        services=[stack.enter_context(Isaac(a.task,b,a.gpu,a.timeout)) for b in boxes]
        if a.action=="export":
            ids={r["id"]:r for r in summary["rows"]}
            for name in a.trial or []:
                row=ids[name]
                out=root/"runs"/name
                check(not (out/"replay.usdc").exists(),"Visualization already exists")
                reply=services[0].execute(row["episode"],out,row["model"],True)
                check("visual" in reply,"Export failed "+str(reply.get("error","")))
                print("USD",name,reply["visual"])
            return 0
        with cli_environment():
            runner=Run(root,plan,services,model=a.model,seconds=a.agent_seconds)
            runner.run()
    summary=verify(root,False,runner.lock)
    from tools.v9_report import save
    save(root,summary)
    return 0


def verify(root,deep=False,expect=None,archive=False):
    check(not (deep and archive),"Trace extraction requires local results")
    plan=load(root/"protocol.json")
    run=Run(root,plan,archive=archive,deep=deep)
    summary=run.run()
    if expect:check(expect==run.lock,"External freeze digest mismatch")
    print("VERIFIED",summary["task"],len(run.threads),"threads",len(run.calls),"turns",
          len(run.trials),"trials","freeze",run.lock)
    for k,v in summary["selected"].items():
        tests=[r["verdict"] for r in run.trials if r["owner"]=="k"+k and r["split"]=="test"]
        print("K",k,"calibration",v["passes"],"/",k,"test",sum(x["accepted"] for x in tests),"/",len(tests))
    for row in run.trials:
        if row["split"]=="control":print(row["owner"],row["verdict"]["status"],round(row["verdict"]["score"],3))
    return summary
