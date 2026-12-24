"""Extract time-resolved contact edges from the solver's native records.

An edge records impulse magnitude. It cannot identify a cause or a signed
force. Sleeping, unreported surfaces are not presumed to be contact-free.
"""
from collections import defaultdict
import csv

import numpy as np

from v12.tracking import groups

PADS = ("left_0", "left_1", "right_0", "right_1")
BOUNDARY = (*PADS, "robot_shell", "table")
# Coincidence interval for contact propagation hypotheses, in source frames.
CHAIN_WINDOW = 6


def _sorting_impulses(run, totals, sub):
    """Per-substep sorting contacts, except table pairs recorded only at 30 Hz."""
    n, size, _ = totals.shape
    with (run/"contacts.csv").open(newline="") as stream:
        data = np.array([(int(r["frame"]), int(r["step"]), int(r["i"]), int(r["j"]),
                          float(r["impulse_Ns"])) for r in csv.DictReader(stream)],float).reshape(-1,5)
    f, k, i, j = data[:, :4].astype(int).T
    v = data[:, 4]
    if (not np.isfinite(v).all() or (v <= 0).any() or (f < 1).any() or (f >= n).any()
            or (k < 0).any() or (k >= sub).any() or (i < 0).any() or (j < 0).any()
            or (i >= size).any() or (j >= size).any() or (i == j).any()):
        raise ValueError("Invalid sorting contact record")
    sums = np.zeros_like(totals, dtype=float)
    np.add.at(sums, (f, i, j), v)
    np.add.at(sums, (f, j, i), v)
    # The logging callback excludes table pairs other than the four pads.
    missing = np.zeros((size, size), bool)
    missing[-2, :] = missing[:, -2] = True
    missing[-2, 11:15] = missing[11:15, -2] = False
    if ((sums[:,missing] > 0).any() or not np.allclose(
            sums[:,~missing], totals[:,~missing], rtol=1e-4,atol=5e-8)):
        raise ValueError("Contact history and independent frame sums disagree")
    tick = (f-1)*sub+k+1
    for a,b in zip(*np.where(np.triu(np.any(totals>0,axis=0),1))):
        if missing[a,b]:
            yield a,b,totals[:,a,b],1
        else:
            pair = ((i==a)&(j==b)) | ((i==b)&(j==a))
            yield a,b,np.bincount(tick[pair],v[pair],minlength=(n-1)*sub+1),sub


def _intervals(values):
    active=values>0
    changes=np.diff(np.r_[False,active,False].astype(np.int8))
    return zip(np.flatnonzero(changes==1),np.flatnonzero(changes==-1),strict=True)


def extract(task, run, imp, sub):
    """Merge simultaneous part impulses, keeping every contiguous loaded interval."""
    if (not np.array_equal(imp,imp.transpose(0,2,1)) or
            imp.diagonal(axis1=1,axis2=2).any() or (imp<0).any() or not np.isfinite(imp).all()):
        raise ValueError("Malformed impulse matrix")
    components=groups(task)
    owners={i:name for name,ids in components.items() for i in ids}
    if len(owners)!=imp.shape[1]:
        raise ValueError("Unregistered solver body")
    if task==39:
        records=_sorting_impulses(run,imp,sub)
    else:
        records=((i,j,imp[:,i,j],sub)
                 for i,j in zip(*np.where(np.triu(np.any(imp>0,axis=0),1))))
    pairs=defaultdict(list)
    for i,j,v,step in records:
        x,y=owners[i],owners[j]
        if x>y:x,y,i,j=y,x,j,i
        pairs[x,y,step].append((int(i),int(j),v))
    out=[]
    for (x,y,step),rows in pairs.items():
        data=np.stack([v for i,j,v in rows]).astype(float)
        total=np.sum(data,axis=0)
        for a,b in _intervals(total):
            span=total[a:b]
            peak=a+span.argmax()
            parts=[[rows[k][0],rows[k][1],float(v)] for k,v in enumerate(data[:,a:b].sum(1)) if v>0]
            kind=("internal" if x==y else "table" if "table" in (x,y)
                  else "robot" if x in BOUNDARY or y in BOUNDARY else "between_objects")
            out.append(dict(a=x,b=y,kind=kind,start=float(a/step),end=float((b-1)/step),
                            hz=step*30, active_samples=int(b-a),impulse_Ns=float(span.sum()),
                            peak_frame=float(peak/step),peak_Ns=float(total[peak]),parts=parts))
    out.sort(key=lambda r:(r["start"],r["a"],r["b"]))
    for k,r in enumerate(out):r["id"]=k
    return out


def incident(edges):
    index=defaultdict(list)
    for r in edges:
        index[r["a"]].append(r)
        if r["b"]!=r["a"]:
            index[r["b"]].append(r)
    return index


def peer(edge,name):
    return edge["a"] if name==edge["b"] else edge["b"]


def overlap(edge,start,end):
    return start-1 < edge["end"] and edge["start"]<=end


def chains(edges):
    """Temporal hypotheses only. Exclude table and self-link paths.

    Paths begin at a loaded robot-object contact. The second edge requires
    a subsequent load onset or peak. A simultaneous history is unordered.
    """
    index=incident(edges)
    result=[]
    for start in edges:
        if start["kind"]!="robot":continue
        a,b=start["a"],start["b"]
        if a not in BOUNDARY:a,b=b,a
        if b in BOUNDARY:continue
        for second in index[b]:
            if second["kind"]!="between_objects":continue
            ticks=[t for t in (second["start"],second["peak_frame"])
                   if start["start"]<=t<=start["end"]+CHAIN_WINDOW]
            if not ticks:continue
            t=ticks[0]
            result.append(dict(path=[a,b,peer(second,b)],edges=[start["id"],second["id"]],
                      input_frame=start["start"],response_frame=t,
                      order="coincident" if start["start"]==t else "ordered",
                      relation="observed impulse sequence only"))
    return result

