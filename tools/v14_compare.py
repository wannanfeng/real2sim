"""Assemble source views and verified RTX output for a v14 repair trial."""
import argparse
import os
from pathlib import Path
from unittest.mock import patch
from experiments.io import ROOT,load,write,sha
from tools import compare11


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("render",type=Path)
    p.add_argument("output",type=Path)
    args=p.parse_args()
    m=load(args.render/"manifest.json")
    src=Path(m["run"])
    verdict=load(src/"verdict.json")
    prior=compare11.label
    def label(g,xy,txt,*a,**kw):
        if xy==(46,39):
            prior(g,xy,txt,compare11.WHITE,25,True)
            state="ACCEPTED" if verdict["accepted"] else "PROVISIONAL"
            return prior(g,(320,40),state,compare11.GLOW if verdict["accepted"] else compare11.CORAL,16,True)
        if xy==(834,40):txt="V14   /   FOLLOWER   ·   30 Hz"
        return prior(g,xy,txt,*a,**kw)
    path=Path(os.getenv("ROBO_HF",ROOT.parents[1]/"hf_datasets/real-robodojo-teleop-500"))
    with patch.object(compare11,"label",label):compare11.compose(args.render,args.output,path)
    write(args.output.with_suffix(".json"),dict(task=m["task"],episode=m["episode"],trial=m["trial"],
        freeze=m["freeze"],playback=m["sha256"],movie=sha(args.output),frames=m["frames"],
        selected_score=verdict["score"],accepted=verdict["accepted"],quality=verdict["quality"]["sections"],
        note="Synchronous recorded views and solved poses. Nominal wrist rendering is illustrative. Numerical calibration is assessed separately."))


if __name__=="__main__":main()
