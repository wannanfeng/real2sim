#!/usr/bin/env python3
"""Run internal Real2Sim development experiments with independent numerical verification."""
import argparse
import os
from pathlib import Path
import sys

from experiments.io import load, write
from experiments.metric import score
from experiments.report import report
from experiments import runner


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    subs = p.add_subparsers(dest="cmd", required=True)
    for name, help_text in [
        ("demo", "Rescore ten archived numerical observations on CPU"),
        ("prepare", "Stage public inputs only, no Codex or Isaac calls"),
        ("generate", "Generate candidates and freeze a receipt"),
        ("verify", "Verify an existing frozen run in fresh Isaac processes"),
        ("run", "Generate, freeze, then verify all conditions"),
        ("score", "Score a trusted reference/observation pair offline"),
    ]:
        q = subs.add_parser(name, help=help_text)
        if name in {"run", "prepare", "generate"}:
            q.add_argument("plan", type=Path)
            q.add_argument("--model", help="Override and record a specific Codex model")
            if name != "prepare":
                q.add_argument("--allow-codex", action="store_true",
                               help="Permit metered CLI calls using public packets")
        if name in {"run", "verify"}:
            q.add_argument("--gpu", type=int, default=int(os.environ.get("REPLAY_GPU", "0")))
            q.add_argument("--timeout", type=int, default=1200, help="Seconds per Isaac case batch")
        if name == "verify":
            q.add_argument("--run", dest="out", type=Path, required=True)
            q.add_argument("--expect", help="Expected SHA-256 from the generation host")
        else:
            q.add_argument("--out", type=Path, required=True, help="A fresh output directory")
        if name == "score":
            q.add_argument("reference", type=Path)
            q.add_argument("observation", type=Path)
        if name in {"verify", "run", "demo", "score"}:
            q.add_argument("--strict", action="store_true", help="Also return 2 on any failed criterion")
    a = p.parse_args(argv)
    out = a.out.resolve()
    if a.cmd in ("run", "verify") and (a.gpu < 0 or a.timeout <= 0):
        p.error("Expected a nonnegative GPU index and a positive timeout")
    if a.cmd == "score":
        result = score(load(a.reference), load(a.observation))
        out.mkdir(parents=True)
        write(out/"score.json", result)
        print(f"{result['case']} {result['score']:.2f} {'PASS' if result['accepted'] else 'FAIL'}")
        return 2 if a.strict and not result["accepted"] else 0
    if a.cmd in {"run", "prepare", "generate"}:
        plan = load(a.plan)
        if a.model:
            plan["model"] = a.model
        runner.generate(plan, out, getattr(a, "allow_codex", False), a.cmd == "prepare")
        if a.cmd == "prepare":
            return 0
        if a.cmd == "generate":
            return int(any(r["error"] for r in load(out/"freeze.json")["records"]))
    if a.cmd == "demo":
        rows, receipt = runner.demo(out)
        origin = "Archived physics observations"
    else:
        rows, receipt = runner.verify(out, a.gpu, a.timeout, getattr(a, "expect", None))
        origin = "Frozen candidates · fresh Isaac Sim replay"
    report(out, rows, receipt, origin)
    if any(r["error"] for r in rows):
        return 1
    return 2 if a.strict and not all(r["accepted"] for r in rows) else 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, TypeError, KeyError, RuntimeError) as e:
        sys.exit(f"Experiment error: {e}")
