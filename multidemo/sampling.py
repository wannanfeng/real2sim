"""Metadata-only episode allocation. Never inspect outcomes when selecting the panel."""
from collections import defaultdict
from pathlib import Path
import argparse
from experiments.io import digest, load, write, sha
from experiments.new_press import REVISION, checked, signals

# Known historical development episodes. Other families are proposals pending a provenance audit.
HISTORY = {3:[35,38], 5:[99], 13:[130], 17:[170,180,197], 20:[238],
           21:[277], 34:[390], 35:[434], 39:[486,487]}


def allocate(entries, task, seed, excluded):
    pool = sorted(((int(e["length"]),int(e["episode_index"])) for e in entries
                   if e["episode_index"] not in excluded))
    if len(pool)<10 or len(set(i for _,i in pool))!=len(pool):
        raise ValueError("Need ten distinct eligible episodes")
    buckets=[[] for _ in range(3)]
    for rank,(_,ep) in enumerate(pool):
        buckets[3*rank//len(pool)].append(ep)
    for b in buckets:
        b.sort(key=lambda i:digest([seed,task,i]))
    # The first three include the middle, shortest and longest thirds.
    ranks = (1,0,2,1,0,2,1,0,2,1)
    order = [buckets[k].pop(0) for k in ranks]
    return dict(task=task, excluded=excluded, order=order, frame_counts={str(i):n for n,i in pool if i in order},
                common_test=order[3:], splits={str(k):dict(calibration=order[:k],test=order[k:])
                                             for k in [3,2,1]})


def validate(panel):
    ids=panel["order"]
    if (len(ids)!=10 or len(set(ids))!=10 or set(ids)&set(panel["excluded"])
            or panel["common_test"]!=ids[3:]):
        raise ValueError("Invalid panel")
    if set(panel["splits"])!={"1","2","3"}:
        raise ValueError("Need all three nested splits")
    for k in (1,2,3):
        if panel["splits"][str(k)] != dict(calibration=ids[:k], test=ids[k:]):
            raise ValueError("Split is no longer nested")


def plan(dataset, out, seed):
    import pyarrow.parquet as pq
    meta=checked(dataset,"meta/episodes/chunk-000/file-000.parquet")
    data=pq.read_table(meta,columns=["task_family","episode_index","length"])
    groups=defaultdict(list)
    for r in data.to_pylist():
        groups[int(r["task_family"].rsplit("-",1)[-1])].append(r)
    panels = {str(t): allocate(rows,t,seed,HISTORY.get(t,[])) for t,rows in sorted(groups.items())}
    for p in panels.values():
        validate(p)
    allocation = dict(version=1, seed=seed, revision=REVISION, metadata_sha256=sha(meta),
                      selection="Sort eligible episodes by frame count and ID. Split into thirds. Within each third sort by SHA-256 of compact JSON [seed,task,id]. Cycle middle, short, long.",
                      status="Task 17 pilot. Other families pending eligibility and adapter review.",
                      panels=panels)
    write(out/"allocation.json",allocation)
    write(out/"allocation-receipt.json",dict(sha256=sha(out/"allocation.json")))
    return allocation


def panel(out,task):
    if sha(out/"allocation.json")!=load(out/"allocation-receipt.json")["sha256"]:
        raise ValueError("Allocation receipt mismatch")
    x=load(out/"allocation.json")["panels"][str(task)]
    validate(x)
    return x


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("operation",choices=["select","signals"])
    p.add_argument("--dataset",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--seed",type=int,default=20261223)
    a=p.parse_args()
    if a.operation=="select":
        plan(a.dataset,a.out,a.seed)
        print("Frozen",sha(a.out/"allocation.json"),panel(a.out,17))
    else:
        for ep in panel(a.out,17)["order"]:
            dst=a.out/"packets"/str(ep)
            signals(a.dataset,ep,dst)
            print("Signals",ep,flush=True)
