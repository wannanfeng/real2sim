"""Convenience entry point for the registered nested study and its optional shared proposal bank."""
import argparse
from contextlib import contextmanager
import os
from pathlib import Path
import shutil

from experiments.io import ROOT,load,sha,write
from multidemo import cli
from multidemo.contract import check_plan,validate_inputs

EXAMPLE=ROOT/"examples/study17"
PINS={"allocation.json":"b9a8d78219560ad73424ef5059c077de9156deb02d015bbf38908219e123dcad",
      "evidence.json":"8ec386495abf1cc0fbe08c0fec217ebde430845209284f6f325664ed96c73833",
      "proposals.json":"a20b39171883b880361ad0d7808c2d43e64af06d56edaf8829a69b38dfe102de"}


def stage(folder,reuse=False):
    if folder.exists() and any(folder.iterdir()):
        raise FileExistsError("Use a new empty study directory for --example")
    for f,h in PINS.items():
        if f=="proposals.json" and not reuse:
            continue
        if sha(EXAMPLE/f)!=h:
            raise ValueError("Example fingerprint changed "+f)
    validate_inputs(EXAMPLE)
    folder.mkdir(parents=True,exist_ok=True)
    for name in ("allocation.json","allocation-receipt.json","evidence.json"):
        shutil.copyfile(EXAMPLE/name,folder/name)
    shutil.copytree(EXAMPLE/"packets",folder/"packets")
    validate_inputs(folder)
    if reuse:
        for k,v in load(EXAMPLE/"proposals.json").items():
            write(folder/"author"/("k"+k)/"model.json",check_plan(v))


@contextmanager
def cli_environment():
    # Some managed CLI launchers reconstruct their config directory from HOME.
    # Honor the active user's existing CODEX_HOME without copying credentials.
    original=os.getenv("HOME")
    root=os.getenv("AI_PFS_ROOT")
    home=os.getenv("CODEX_HOME")
    adjust=bool(root and home and original and Path(home).is_dir()
                and Path(home).resolve()==(Path(root)/"state/codex-chatgpt").resolve())
    try:
        if adjust:
            os.environ["HOME"]=root
        yield
    finally:
        if adjust:
            os.environ["HOME"]=original


def main(argv):
    p=argparse.ArgumentParser(add_help=False,allow_abbrev=False)
    p.add_argument("--example",action="store_true",help="Stage the ten pinned episodes in an empty directory.")
    p.add_argument("--reuse-proposals",action="store_true",help="With run --example, use the archived proposals without a Codex call.")
    p.add_argument("--same-bank",action="store_true",help="Also calibrate from one common proposal set before testing.")
    opts,rest=p.parse_known_args(argv)
    if rest[:1]==["archive"]:
        argparse.ArgumentParser(description="Recompute the pilot from compact measurements without a simulator.").parse_args(rest[1:])
        from tools.study_recheck import check
        check()
        return 0
    if "-h" in rest or "--help" in rest:
        print("Run 'python pipeline.py study archive' for the CPU-only recheck of the recorded pilot.")
        print(p.format_help().split("options:")[-1])
        return cli.main(rest)
    q=argparse.ArgumentParser(add_help=False,allow_abbrev=False)
    q.add_argument("action")
    q.add_argument("--out",type=Path,required=True)
    q.add_argument("--gpu",type=int,default=0)
    q.add_argument("--timeout",type=int,default=1800)
    q.add_argument("--task",type=int,choices=[17],default=17)
    q.add_argument("--dataset")
    q.add_argument("--seed",type=int)
    q.add_argument("--backend")
    a,_=q.parse_known_args(rest)
    folder=a.out.resolve()
    if opts.reuse_proposals and (not opts.example or a.action!="run" or a.backend):
        q.error("Use --reuse-proposals only with run --example and no --backend")
    if opts.same_bank and (a.action!="run" or rest[0]!="run"):
        q.error("Use study run --same-bank")
    if opts.example:
        if a.action not in ("prepare","issue","run") or a.dataset or a.seed is not None:
            q.error("The example is a fixed input for prepare, issue or run")
        stage(folder,opts.reuse_proposals)
    if opts.reuse_proposals:
        rest+=["--backend","exchange"]
    if a.action=="run" and a.backend!="exchange" and not opts.reuse_proposals and any((folder/"author").glob("k*/model.json")):
        raise ValueError("Fresh studies must start without model files. Use fit or request exchange explicitly.")
    with cli_environment():
        if not opts.same_bank:
            return cli.main(rest)
        # Finish every model selection before any test feedback is displayed.
        from tools.study_bank import run
        from multidemo.controller import Service,init,verify_plan
        if a.gpu<0 or a.timeout<=0:
            q.error("Invalid GPU or timeout")
        if not (folder/"evidence.json").exists():
            cli.main(["prepare",*rest[1:]])
        if not (folder/"protocol.json").exists():
            init(folder)
        verify_plan(folder)
        with Service(folder,a.gpu,a.timeout) as sim:
            args=rest[1:]+["--attach",str(sim.box)]
            cli.main(["issue",*args])
            cli.main(["fit",*args])
            run(folder,a.gpu,a.timeout)
            return cli.main(["test",*args,"--expect",sha(folder/"freeze.json")])
