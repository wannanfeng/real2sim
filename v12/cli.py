"""Evidence-aware runner for registered RoboDojo mechanisms."""
import argparse
import json
import os
from contextlib import ExitStack
from pathlib import Path
from tempfile import mkdtemp
from experiments.io import ROOT,load,write,sha
from .driver import VERSION,TASKS,Run,Isaac,schedule,configuration,check
from v11 import evidence
from . import quality
from tools.study_driver import cli_environment


def dispatch(argv):
    from v11.cli import dispatch as old
    if "--v11" in argv:return old([x for x in argv if x!="--v11"])
    if any(x in argv for x in ("--v8","--v9","--v10","--legacy")) or (argv and argv[0] in ("archive","fusion-archive","prepare")):
        return old(argv)
    if argv and argv[0] in ("preflight","regrade"):
        from .review import utility
        return utility(argv)
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False,
        epilog="Default replay uses measured 14-channel follower state. Scene review is mandatory. See study preflight --help or study regrade --help. Use --v11 for historical results.")
    p.add_argument("action",choices=["plan","run","replay","resume","collect","audit","report","export","review"])
    p.add_argument("--task",type=int,choices=[5,17,39],default=17)
    p.add_argument("--episode",type=int,help="Single episode for a replay or a one-shot development fit")
    p.add_argument("--environment",type=Path,help="Single immutable reset manifest, with independent FK and USD readback")
    p.add_argument("--nominal",action="store_true",help="Use the original registration instead of a saved development fit")
    p.add_argument("--panel",action="store_true",help="Replay all registered episodes with a single nominal or locked world")
    p.add_argument("--usd",action="store_true",help="Export solved visual USD for each single-mode replay")
    p.add_argument("--require-pass",action="store_true",help="Exit with status 2 on a rejected fixed replay")
    p.add_argument("--physical-reference",type=Path,help="Withheld independent physical measurements for evaluation only")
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
    if a.action not in ("replay","plan","run") and a.episode is not None:p.error("Episode is not applicable to this operation")
    if a.environment and a.nominal:p.error("Use either --environment or --nominal")
    if a.action!="replay" and any([a.environment,a.nominal,a.panel,a.usd,a.require_pass]):
        p.error("Use replay for --episode, --panel, --usd or --require-pass")
    if a.action not in ("run","replay") and (a.known or a.physical_reference):
        p.error("References can only be registered before a new study or fixed replay")
    only=None
    if a.action=="replay":
        if a.shots or a.model or (a.episode is not None and a.panel):
            p.error("Fixed replay takes one episode or the complete panel and does not fit a model")
        only=TASKS[a.task] if a.panel else [a.episode if a.episode is not None else TASKS[a.task][0]]
        if any(ep not in TASKS[a.task] for ep in only):
            p.error("No strict reference for that episode. Registered episodes: "+str(TASKS[a.task]))
    if a.action=="export" and not a.trial:
        p.error("Provide at least one --trial to export")
    if a.trial and a.action!="export":p.error("Use --trial with export")
    if a.action=="review" and not a.out:
        print("Historical v11 examples. Use study regrade for current scene gates on complete traces.")
        return old(argv)
    focus=a.episode if a.action in ("plan","run") else None
    if focus is not None and focus not in TASKS[a.task]:p.error("No registration for this episode")
    shots=sorted(a.shots or ([1,2,3] if a.task==17 and focus is None else [1]))
    if a.action=="plan":
        from v11.strict import RULES
        print(json.dumps(dict(**schedule(a.task,shots,focus=focus),version=VERSION,quality=quality.RULES,motion=RULES,metric="CRF-v3.1",score_range=[0,1],calibrate="Static support, object XY and supported yaw, physical coefficients"),indent=2))
        return 0
    if not a.out:p.error("--out is required")
    root=a.out.resolve()
    if a.action=="resume" and load(root/"protocol.json")["version"]!=VERSION:return old(argv)
    if a.action in ("audit","report","review","export"):
        if load(root/"protocol.json")["version"]!=VERSION:return old(argv)
        summary=verify(root,a.deep,a.expect,False)
        if a.action=="report":
            from .review import save
            save(root,summary)
        if a.action!="export":return 0
        a.task=summary["task"]
    check(a.gpu>=0 and a.timeout>0 and a.agent_seconds>0,"Invalid GPU or timeout")
    if a.action=="collect":
        evidence.prepare(root,a.task,TASKS[a.task])
        return 0
    if a.action in ("run","resume","replay"):
        if a.action=="resume":
            plan=load(root/"protocol.json")
            a.task=plan["task"]
            if (root/"testing-started.json").exists():p.error("Test set already opened. Use audit.")
        else:
            if any((root/f).exists() for f in ("protocol.json","agents","runs","testing-started.json","freeze.json")):
                p.error("Use a fresh directory to start or resume for a registered interrupted calibration")
            reset=None
            if only and len(only)==1:
                saved=ROOT/"examples/v11/resets"/f"{a.task:02d}-{only[0]}.json"
                if a.environment:reset=load(a.environment)
                elif not a.nominal and not a.known and saved.is_file():
                    reset=load(saved)
                    print("DEVELOPMENT FIT",saved.name,"on its calibration recording",flush=True)
                else:print("NOMINAL REGISTRATION",flush=True)
            elif a.environment:p.error("An explicit reset requires one episode")
            plan=configuration(root,a.task,[] if only else shots,load(a.known) if a.known else {},collect=True,
                               only=only,focus=focus,reset=reset,labels=load(a.physical_reference) if a.physical_reference else None)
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
                reply=services[0].execute(row["episode"],out,row["environment"]["model"],True,environment=row["environment"])
                check("visual" in reply,"Export failed "+str(reply.get("error","")))
                print("USD",name,reply["visual"])
            return 0
        with cli_environment():
            runner=Run(root,plan,services,model=a.model,seconds=a.agent_seconds)
            result=runner.run()
        if a.usd:
            for row in result["rows"]:
                if not row["verdict"].get("strict_verified"):continue
                out=root/"runs"/row["id"]
                reply=services[0].execute(row["episode"],out,row["environment"]["model"],True,environment=row["environment"])
                check("visual" in reply,"USD export failed "+str(reply.get("error","")))
                print("USD",out/"replay.usdc",reply["visual"])
    summary=verify(root,False,runner.lock)
    from .review import save
    save(root,summary)
    print("Report",root/"report/index.html")
    if any(r["verdict"]["status"]=="invalid" for r in summary["rows"]):return 1
    if a.require_pass and any(not r["verdict"]["accepted"] for r in summary["rows"]):return 2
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
        if row["split"]=="replay":print(row["id"],"CRF-v3.1",round(row["verdict"]["score"],3),row["verdict"]["status"],row["verdict"].get("quality",{}).get("sections"))
        if row["split"]=="control":print(row["owner"],row["verdict"]["status"],round(row["verdict"]["score"],3))
    return summary
