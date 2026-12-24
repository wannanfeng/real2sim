"""Object-centric, measured-state Real2Sim repair and verification."""
import argparse
from contextlib import ExitStack
from pathlib import Path
from tempfile import mkdtemp
from unittest.mock import patch
import json

from experiments.io import ROOT,load,write,sha,plain,digest
from v11 import environment,priors
from v11.metric import check
from v11.driver import schedule
from v11.evidence import TASKS
from v11.worker import adapter
from v12 import driver as legacy
from tools.study_driver import cli_environment
from . import lab,solver,calibration,manager,viewer
from .transport import Isaac

VERSION="EvidenceReplay-13.2"
BASE=Path(__file__).resolve().parent
POLICY=dict(version=VERSION,bootstrap="One support search with at most two smaller steps following contact gains and protected regressions",motion="Original 30 Hz observation.state. Full FK for each solver clock.",
    units=["gravity","sliding","passive drape for bands"],eligibility="Source and settled pose, active colliders, all interaction and object observations, fixture checks, numerical reproducibility, strict CRF",
    immutable=["measured robot motion","SDK source meshes","registered evaluation","time alignment","free objects"],
    operators=["support calibration","static registration","contact search","convex partition","passive band profiles","physical sensitivity","iteration refinement"],
    rollback="Preserve every earlier verified object, event phase and numerical witness. Retest the complete sequence.")


def old_dispatch(argv):
    """Audit a pinned v12 study against its exact archived v12 entry script."""
    from v12.cli import dispatch as previous
    args=[s for s in argv if s!="--v12"]
    if args and args[0] in ("audit","review","report","export","resume") and "--out" in args:
        folder=Path(args[args.index("--out")+1])
        if (folder/"protocol.json").exists():
            prot=load(folder/"protocol.json")
            archived=BASE/"archive/pipeline.py"
            if prot["version"]==legacy.VERSION and prot["code"]["pipeline.py"]==sha(archived):
                original=legacy.pins
                def historical():
                    records=original()
                    records["pipeline.py"]=sha(archived)
                    return records
                print("Using the archived, byte-identical v12 entry script for its historical pin.")
                with patch.object(legacy,"pins",historical):return previous(args)
    return previous(args)


def pins():
    return {str(f.relative_to(ROOT)):sha(f) for f in sorted([*BASE.glob("*.py"),BASE/"viewer.html",
               ROOT/"tools/study_driver.py",ROOT/"v12/viewer.html"])}


def protocol(root,opts,collect=False,deep=False):
    t=opts["task"];ep=opts["episode"]
    base=legacy.configuration(root,t,opts["shots"],opts["known"],collect=collect,focus=ep,
                              labels=opts["labels"],deep=deep)
    solver.validate_factors(opts["factors"])
    base["code"].update(pins())
    if opts["start_env"]:
        check(ep is not None,"Explicit environment requires a single recording")
        environment.validate(t,ep,opts["start_env"])
        priors.validate(base["physical_prior"],opts["start_env"]["model"])
    check(opts["mode"] in ("repair","replay","run") and opts["backend"] in ("python","codex"),"Unsupported experiment")
    check(type(opts["budget"]) is int and 0<=opts["budget"]<=24,"Use 0 to 24 interventions per role")
    if opts["mode"]=="replay":
        c=opts["fixed"]
        check(c is not None and ep is not None and not opts["budget"],"Replay must be fixed")
        lab.before(t,ep,c)
    base.update(version=VERSION,options=opts,policy=POLICY,backend=opts["backend"],budget=opts["budget"],
                factors=opts["factors"],mode=opts["mode"],start_env=opts["start_env"],fixed=opts["fixed"],
                turns="Adaptive, one authorized choice per round",selection=POLICY["rollback"])
    return plain(base)


def verify_protocol(root,deep=False):
    root=Path(root).resolve()
    p=load(root/"protocol.json")
    check(p["version"]==VERSION and sha(root/"protocol.json")==load(root/"registration.json")["protocol"],
          "Protocol registration changed")
    check(p==protocol(root,p["options"],deep=deep),"Sources, program or experiment changed")
    check(load(root/"priors.json")==p["priors"],"Priors changed")
    return p


def verify(root,deep=False,expect=None):
    p=verify_protocol(root,deep)
    result=manager.Manager(lab.Lab(root,p,deep=deep)).run()
    check(not expect or result["freeze"]==expect,"Changed external freeze receipt")
    print("VERIFIED",len(result["rows"]),"trials",len(result["calls"]),"Codex calls",result["freeze"],flush=True)
    return result


def preflight(args):
    t,e=args.task,args.episode
    env=load(args.environment) if args.environment else lab.reset(t,e,priors.default(adapter(t).case(e)))
    prior=priors.catalogue(adapter(t).case(e),{})
    priors.validate(prior,env["model"])
    fit=calibration.fit(t,e,env)
    raw=lab.before(t,e,lab.configuration(env))
    checked=lab.before(t,e,lab.configuration(env,fit))
    options=[dict(environment=x,review=lab.before(t,e,lab.configuration(x,fit)))
             for x in calibration.propose(t,e,env,fit)]
    write(args.out,dict(raw=raw,calibration=fit,preflight=checked,options=options))
    print("Calibration",fit["status"],"pose",checked["initial"]["status"],"source",checked["inventory"]["status"],
          "proposals",len(options),args.out)
    return 2 if args.require_pass and checked["mode"]!="candidate" else 0


def launch(root,a,p):
    if a.action=="resume":
        check(p==verify_protocol(root),"Interrupted protocol changed")
    with ExitStack() as stack:
        boxes=([b.resolve() for b in a.attach] if a.attach else
               [Path(mkdtemp(dir=root,prefix="kit-")) for _ in range(a.lanes)])
        check(len(set(boxes))==len(boxes),"Repeated simulator queue")
        services=[stack.enter_context(Isaac(p["task"],b,a.gpu,a.timeout)) for b in boxes]
        if a.action=="export":
            summary=verify(root,a.deep,a.expect)
        else:
            with cli_environment():
                controller=lab.Lab(root,p,services)
                controller.reuse=a.reuse_physics
                summary=manager.Manager(controller,a.model,a.agent_seconds).run()
            check(sha(root/"protocol.json")==load(root/"registration.json")["protocol"] and
                  all(p["code"].get(k)==v for k,v in pins().items()),
                  "Registration changed during solve")
        ids={r["id"]:r for r in summary["rows"]}
        chosen={i for group in summary["selected"].values() for i in group}
        if a.usd or a.action=="export":
            for name in sorted(set(a.trial or chosen)):
                row=ids[name]
                dest=root/"runs"/row["run"]
                if not (dest/"replay.usdc").exists():
                    services[0].request("export",row["episode"],dest)
                print("PLAYBACK",dest/"replay.usdc",flush=True)
    if a.action!="export":
        summary=verify(root,False,summary["freeze"])
    print("REPORT",viewer.save(root,summary),flush=True)
    selected=[r for r in summary["rows"] if r["id"] in chosen or r["split"]=="test"]
    for r in selected:
        v=r["verdict"]
        print("FINAL",r["id"],v["status"],"CRF",round(v["score"],4),"events",v["quality"]["counts"]["interaction"],
              "numerical",v["inspection"]["numerical"],flush=True)
    if any(x["verdict"]["status"]=="invalid" for x in selected):return 1
    return 2 if a.require_pass and any(not x["verdict"]["accepted"] for x in selected) else 0


def original_v13(argv,version):
    """Reproduce the initial v13 protocol with its archived controller and exact old pins."""
    initial=version=="EvidenceReplay-13"
    if initial:
        from .archive.initial import cli as old
    else:
        from .archive.reach import cli as old
    def original_files():
        records=pins()
        if initial:del records["v13/support_search.py"]
        for f in ("manager.py","cli.py"):
            records["v13/"+f]=sha(old.BASE/f)
        return records
    print("Using the archived policy and verification code for",version,flush=True)
    with patch.object(old,"pins",original_files):return old.dispatch(argv)


def dispatch(argv):
    if any(x in argv for x in ("--v12","--v11","--v10","--v9","--v8","--legacy","--panel")) or (
       argv and argv[0] in ("archive","fusion-archive","prepare","collect","regrade")) or argv==["review"]:
        return old_dispatch(argv)
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False,
          epilog="Use --v12 for the historical controller. Regrade reads v11 records. Repair and run operate only on training data.")
    p.add_argument("action",choices=["plan","preflight","repair","run","replay","resume","audit","report","export","review"])
    p.add_argument("--task",type=int,choices=sorted(TASKS),default=17)
    p.add_argument("--episode",type=int)
    p.add_argument("--shots","--shot",type=int,nargs="+",choices=[1,2,3])
    p.add_argument("--out",type=Path)
    p.add_argument("--backend",choices=["codex","python"])
    p.add_argument("--model")
    p.add_argument("--agent-seconds",type=int,default=300)
    p.add_argument("--budget",type=int,help="Maximum repair experiments for each role, up to 24")
    p.add_argument("--gpu",type=int,default=0)
    p.add_argument("--lanes",type=int,choices=[1,2,3],default=1)
    p.add_argument("--timeout",type=int,default=1800)
    p.add_argument("--reuse-physics",type=Path,help="Opt-in reuse of identical full diagnostic traces from a completed repair experiment")
    p.add_argument("--convergence",type=int,choices=[2,4],default=2)
    p.add_argument("--attach",nargs="+",type=Path,help=argparse.SUPPRESS)
    p.add_argument("--known",type=Path)
    p.add_argument("--physical-reference",type=Path)
    p.add_argument("--environment",type=Path)
    p.add_argument("--configuration",type=Path,help="Replay a previously selected environment including its constructor")
    p.add_argument("--nominal",action="store_true")
    p.add_argument("--require-pass",action="store_true")
    p.add_argument("--deep",action="store_true")
    p.add_argument("--expect")
    p.add_argument("--trial",nargs="+")
    p.add_argument("--usd",action="store_true")
    p.add_argument("--example",action="store_true")
    a=p.parse_args(argv)
    if a.reuse_physics and a.action not in ("repair","resume"):p.error("Only a development repair may reuse physical traces")
    if a.episode is not None and a.episode not in TASKS[a.task]:p.error("Unregistered episode")
    if a.action=="plan":
        shots=sorted(a.shots or ([1,2,3] if a.task==17 and a.episode is None else [1]))
        print(json.dumps(dict(**schedule(a.task,shots,focus=a.episode),policy=POLICY,
                         metric="CRF-v3.1",score_range=[0,1],budget=a.budget if a.budget is not None else 4),indent=2))
        return 0
    if not a.out:p.error("Provide --out")
    root=a.out.resolve()
    if a.action in ("audit","review","report","resume","export"):
        plan=load(root/"protocol.json")
        if plan["version"] in ("EvidenceReplay-13","EvidenceReplay-13.1"):return original_v13(argv,plan["version"])
        if plan["version"]!=VERSION:return old_dispatch(argv)
        if a.action=="resume":
            if (root/"testing-started.json").exists():p.error("A sealed test cannot be retried")
            return launch(root,a,plan)
        if a.action=="export":return launch(root,a,plan)
        result=verify(root,a.deep,a.expect)
        if a.action=="report":print(viewer.save(root,result))
        ids={i for group in result["selected"].values() for i in group}
        if a.require_pass and any(not r["verdict"]["accepted"] for r in result["rows"]
                                  if r["id"] in ids or r["split"]=="test"):return 2
        return 0
    if a.task not in TASKS:p.error("Unknown reference")
    if a.action!="run" and a.episode is None:a.episode=TASKS[a.task][0]
    if a.environment and (a.nominal or a.configuration):p.error("Use a single source of initial conditions")
    if a.action=="preflight":return preflight(a)
    if a.gpu<0 or a.agent_seconds<=0 or a.timeout<=0:p.error("Invalid GPU or time budget")
    if a.configuration and a.action!="replay":p.error("Use --configuration only with fixed replay")
    if a.action=="replay" and a.budget:p.error("Fixed replay never repairs")
    if a.action=="run" and (a.environment or a.configuration):p.error("A fresh study starts at the source registration")
    if any((root/f).exists() for f in ("protocol.json","runs","agents","selection.json","reviews","freeze.json")):
        p.error("Use a new directory or resume an interrupted study")
    root.mkdir(parents=True,exist_ok=True)
    shots=sorted(a.shots or ([1,2,3] if a.task==17 and a.episode is None else [1]))
    preset=ROOT/f"examples/v11/resets/{a.task:02d}-{a.episode}.json"
    start=load(a.environment) if a.environment else None
    if not (start or a.nominal or a.known or a.configuration) and a.action!="run" and preset.is_file():
        start=load(preset)
        print("Starting at the existing development registration",preset.name,flush=True)
    fixed=None
    if a.action=="replay":
        if a.configuration:
            from v11.strict import source,signature
            manifest=load(a.configuration)
            check((manifest["task"],manifest["episode"])==(a.task,a.episode) and
                  manifest["trajectory"]==signature(source(adapter(a.task).case(a.episode)["obs"])[1:]),
                  "Configuration belongs to another trajectory")
            fixed=manifest["config"]
            check(set(fixed)=={"environment","calibration","recipe","policy"},"Invalid frozen scene format")
        else:
            if start is None:
                prior=priors.catalogue(adapter(a.task).case(a.episode),load(a.known) if a.known else {})
                start=lab.reset(a.task,a.episode,priors.default(prior))
            fixed=lab.configuration(start)
    options=dict(mode=a.action,task=a.task,episode=a.episode,shots=shots,
        known=load(a.known) if a.known else {},labels=load(a.physical_reference) if a.physical_reference else None,
        start_env=start,fixed=fixed,budget=0 if fixed else 4 if a.budget is None else a.budget,
        backend=a.backend or ("codex" if a.action=="run" else "python"),factors=[2,4] if a.convergence==4 else [2])
    plan=protocol(root,options,collect=True)
    write(root/"protocol.json",plan)
    write(root/"registration.json",dict(protocol=sha(root/"protocol.json")))
    write(root/"priors.json",plan["priors"])
    print("REGISTERED",VERSION,a.task,options["backend"],options["budget"],flush=True)
    return launch(root,a,plan)
