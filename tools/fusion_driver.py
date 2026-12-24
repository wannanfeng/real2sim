"""Hierarchical calibration. One expert per recording. A joint master only for K > 1."""
import argparse
from contextlib import ExitStack
from pathlib import Path

from experiments.io import ROOT,load
from multidemo.controller import Service
from multidemo.cli import prepare
from tools.study_driver import stage,cli_environment,EXAMPLE
from fusion.engine import Engine,make_plan,register,verify
from fusion.protocol import CONTROLS,VERSION,require


def recheck(root,archive=False,expect=None):
    spec=verify(root,archive)
    engine=Engine(root,spec,archive=archive,expected=expect)
    freeze,rows=engine.run()
    print("Verified",len(engine.threads),"threads,",len(engine.calls),"turns,",len(engine.trials),"physical trials")
    return engine,freeze,rows


def main(argv):
    from tools.study_driver import main as legacy
    if "--legacy" in argv:
        return legacy([x for x in argv if x!="--legacy"])
    if argv[:1] in (["prepare"],["issue"],["fit"],["test"]) or any(x in argv for x in ("--reuse-proposals","--same-bank","--backend=exchange")) or ("--backend" in argv and "exchange" in argv):
        if "--shots" in argv or "--shot" in argv:
            raise SystemExit("Use study run --shots for hierarchical calibration. Legacy options are separate.")
        return legacy(argv)
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False,
          epilog="Use study archive to verify both hierarchical studies offline. Add --legacy for the original split runner.")
    p.add_argument("action",choices=["run","plan","audit","report","archive","fusion-archive"])
    p.add_argument("--out",type=Path)
    p.add_argument("--task",type=int,choices=[17],default=17)
    p.add_argument("--example",action="store_true",help="Use the ten verified episode inputs, with fresh experts.")
    p.add_argument("--dataset",type=Path)
    p.add_argument("--seed",type=int,default=20261223)
    p.add_argument("--shots","--shot",type=int,nargs="+",default=[1,2,3],choices=[1,2,3],
                   help="Budgets. For 1 the sole expert owns the final model and no master runs.")
    p.add_argument("--control",choices=CONTROLS,default="direct",help="Fixed fitting and primary test command stream.")
    p.add_argument("--no-controls",action="store_true",help="Omit the two additional action controls at the largest K.")
    p.add_argument("--gpu",type=int,default=0)
    p.add_argument("--lanes",type=int,choices=[1,2,3],default=1,help="Parallel Isaac workers. Each uses Kit memory.")
    p.add_argument("--timeout",type=int,default=1800)
    p.add_argument("--backend",choices=["codex"],default="codex")
    p.add_argument("--model",help="Optional explicit model. By default the current Codex CLI selects it.")
    p.add_argument("--agent-seconds",type=int,default=240)
    p.add_argument("--expect",help="External freeze SHA-256 receipt for audit or report")
    p.add_argument("--attach",type=Path,nargs="+",help=argparse.SUPPRESS)
    a=p.parse_args(argv)
    if a.action in ("archive","fusion-archive"):
        from tools.fusion_archive import verify_archive
        return verify_archive()
    if a.action=="plan" and a.example:
        a.out=EXAMPLE
    if not a.out:
        p.error("--out is required except for plan --example and archive")
    root=a.out.resolve()
    a.out=root
    if a.action in ("audit","report"):
        if load(root/"protocol.json")["version"]!=VERSION:
            return legacy(argv)
        engine,freeze,rows=recheck(root,expect=a.expect)
        if a.action=="report":
            from tools.fusion_report import save
            save(engine,freeze,rows)
        return 0
    if len(set(a.shots))!=len(a.shots) or a.timeout<=0 or a.agent_seconds<=0 or a.gpu<0:
        p.error("Use unique shot counts, nonnegative GPU index and positive timeouts")
    if a.example and (a.dataset or a.seed!=20261223):
        p.error("The ten example inputs use a pinned seed")
    if a.attach and len(a.attach)!=a.lanes:
        p.error("Provide one inbox per lane")
    if a.action=="run":
        if a.example:
            stage(root)
        elif not (root/"evidence.json").exists():
            prepare(a)
    elif not (root/"evidence.json").is_file():
        p.error("Use plan --example or --out with an existing prepared panel")
    if a.action=="run" and (root/"testing-started.json").exists():
        p.error("The test panel is sealed. Use audit for the original results.")
    from fusion.protocol import topology
    from multidemo.contract import validate_inputs
    shots=sorted(a.shots)
    if a.action=="plan":
        import json
        split=validate_inputs(root)
        print(json.dumps(dict(graph=topology(shots,split["order"]),splits={str(k):split["splits"][str(k)] for k in shots},
                              control=a.control,controls=not a.no_controls),indent=2))
        return 0
    plan=make_plan(root,shots,a.control,not a.no_controls,a.lanes,a.model)
    if not (root/"protocol.json").exists():
        register(root,plan)
    else:
        require(plan==verify(root),"Use a new directory for changed study settings")
    with ExitStack() as stack:
        sims=[stack.enter_context(Service(root,a.gpu,a.timeout,a.attach[i].resolve() if a.attach else None))
              for i in range(a.lanes)]
        with cli_environment():
            engine=Engine(root,plan,sims,a.agent_seconds)
            engine.run()
    from tools.fusion_report import save
    save(*recheck(root,expect=engine.frozen))
    return 0
