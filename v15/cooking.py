"""Offline asset-only cook stability experiment. No observations or physical actions."""
from v13.build_geometry import order_trial,_order
from v12.asset_geometry import support_error,bounds
from .geometry import simplify,poly
from experiments.io import write
import numpy as np
from functools import lru_cache

def select(p,allv):
    seen=set()
    for tolerance in [.35,.45,.52,.63,.7,.8,.9,1.,1.1,1.2,1.3,1.4,1.6]:
        for reverse in (False,True):
            q=simplify(-p if reverse else p,tolerance)
            if q is None:continue
            if reverse:q=-q
            if q.tobytes() in seen:continue
            seen.add(q.tobytes())
            v,t=poly(q)
            idx,errors=order_trial(v.astype('<f4').tobytes(),t.astype('<i4').tobytes(),255)
            yield dict(tolerance=tolerance,reverse=reverse,order=idx,
                envelope_error_mm=support_error(p,q),extent_error_mm=float(abs(bounds(np.vstack((allv,q)))-bounds(np.vstack((allv,p)))).max()),
                count=len(q),live_error_mm=errors[idx])

def diagnose(out):
    from experiments.case_parts import parts,partition
    result={}
    for i in [5,6,7]:
        sec=partition(parts(i),4) if i==5 else parts(i)
        for tag,(v,t) in sec.items():
            if tag not in ('housing','back','glass'):continue
            others=np.vstack([pts.astype(float)*1000 for label,(pts,_) in sec.items() if label!=tag])
            candidates=list(select(v.astype(float)*1000,others))
            result[str(i)+tag]=candidates
            write(out/(str(i)+tag+'.json'),candidates)

def key(p):
    import hashlib
    return hashlib.sha256(np.round(p,6).astype('<f8').tobytes()).hexdigest()

def conditioned(p):
    from pathlib import Path
    from experiments.io import load
    path=Path(__file__).parent/'cook-plan.json'
    item=load(path).get(key(p)) if path.is_file() else None
    if item is None:return simplify(p,.63)
    if item['order']!=0:raise ValueError("Unregistered vertex permutation")
    sign=-1 if item['reverse'] else 1
    return sign*simplify(sign*p,item['tolerance'])

def compile_plan(folder):
    from experiments.case_parts import parts,partition
    from experiments.io import load
    result={}
    for i in (5,6,7):
        sec=partition(parts(i),4) if i==5 else parts(i)
        for tag,(v,_) in sec.items():
            file=folder/(str(i)+tag+'.json')
            if not file.is_file():continue
            valid=[q for q in load(file) if q['extent_error_mm']<=.05 and q['live_error_mm']<=.5 and q['order']==0 and q['envelope_error_mm']<=1.5]
            if valid:result[key(v.astype(float)*1000.)]=min(valid,key=lambda q:q['envelope_error_mm'])
    return result

