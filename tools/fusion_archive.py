"""Portable numerical audit. The archive deliberately excludes raw session IDs, assets and motions."""
import argparse
from pathlib import Path
import shutil

from experiments.io import ROOT,load,write,sha
from fusion.protocol import require
from tools.fusion_driver import recheck
from tools.fusion_report import results

EXAMPLES=ROOT/"examples/fusion17"
PATTERNS=("allocation.json","allocation-receipt.json","evidence.json","protocol.json","registration.json",
          "events.jsonl","freeze.json","freeze-receipt.json","testing-started.json","complete.json",
          "stages/*.json","agents/*/session.json","agents/*/experience.json","agents/*/r*/input.json",
          "agents/*/r*/answer.json","agents/*/r*/receipt.json","feedback/*.json",
          "runs/*/observation.json","runs/*/config.json","packets/*/layout.json",
          "packets/*/reference.json","report/*.json","report/*.csv","report/*.html","report/models/k*/*.json")


def check(path):
    pin=load(path/"manifest.json")
    for filename,h in pin["files"].items():
        f=(path/filename).resolve()
        require(f.is_relative_to(path.resolve()) and sha(f)==h,"Archive checksum mismatch "+filename)
    engine,freeze,rows=recheck(path,archive=True,expect=pin["freeze"])
    stats,_=results(engine,freeze,rows)
    require(load(path/"report/results.json")==stats,"Archived summaries differ")
    for k,m in stats["models"].items():
        dest=path/"report/models"/("k"+k)
        require(all(load(dest/"world.json")[field]==x for field,x in m.items()),"Incorrect environment export")
    for r in stats["summary"]:
        print(f"{r['group']:20s} K={r['k']}    {r['accepted']}/{r['episodes']} passes    "
              f"{r['correct_windows']}/{r['expected_windows']} correct windows    {r['crf_mean']:.3f} CRF")
    return stats


def build(source,path):
    path.mkdir(parents=True,exist_ok=False)
    recheck(source)
    files={}
    for pattern in PATTERNS:
        for filename in source.glob(pattern):
            p=filename.relative_to(source)
            require(filename.is_file() and not filename.is_symlink(),"Expected regular file")
            data=filename.read_text(encoding="utf-8")
            require(not any(value in data for value in ("/mnt/","/home/","OPENAI_API_KEY","CODEX_HOME","BEGIN PRIVATE")),
                    "Private path or key in "+str(p))
            (path/p).parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(filename,path/p)
            files[str(p)]=sha(path/p)
    write(path/"manifest.json",dict(freeze=sha(path/"freeze.json"),files=files))
    check(path)


def verify_archive():
    for case in ("joint","single"):
        print("RE-SCORE",case)
        check(EXAMPLES/case)
    return 0


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path)
    p.add_argument("destination",type=Path)
    a=p.parse_args()
    build(a.source.resolve(),a.destination.resolve())
