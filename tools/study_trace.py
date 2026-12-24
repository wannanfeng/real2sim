"""Re-extract CRF inputs from 240 Hz states, impulses and construction USD on a CPU."""
import argparse
from pathlib import Path
import numpy as np
from experiments.extract import extract,path_setup
from experiments.io import load
from experiments.metric import score
from multidemo.controller import verify_freeze
from tools.study_report import audit


def verify_traces(root,expect=None):
    if load(root/"protocol.json")["version"]=="R2S-Fusion-1":
        from tools.fusion_driver import recheck
        recheck(root,expect=expect)
    else:
        verify_freeze(root,expect)
        audit(root)
    path_setup()
    import adapt
    ids=set()
    count=0
    errors=0
    for stage in sorted((root/"stages").glob("*.json")):
        data=load(stage)
        for job,r in zip(data["jobs"],data["rows"],strict=True):
            if job["id"] in ids or r["id"]!=job["id"]:
                raise ValueError("Duplicate or misidentified job")
            ids.add(job["id"])
            if r.get("error"):
                errors+=1
                continue
            dest=root/"runs"/r["id"]
            packet=root/"packets"/str(job["episode"])
            ref=load(packet/"reference.json")
            obs=extract(dest,ref,packet/"obs.npz")
            if obs!=load(dest/"observation.json") or score(ref,obs)!=load(dest/"score.json"):
                raise ValueError("Re-extracted measurements differ for "+r["id"])
            old=adapt.W
            try:
                adapt.W=packet
                q0,u=adapt.commands(job["control"])
            finally:
                adapt.W=old
            with np.load(dest/"states.npz",allow_pickle=False) as s:
                np.testing.assert_array_equal(s["q"][0],q0)
                np.testing.assert_allclose(s["commands"],u,rtol=0,atol=1e-10)
            count+=1
    print("TRACE AUDIT |",count,"independent extractions |",errors,"solver failures")
    if errors:
        raise RuntimeError("No traces available for failed solver jobs")
    return count


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--expect")
    args=parser.parse_args()
    verify_traces(args.out.resolve(),args.expect)
