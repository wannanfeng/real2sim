"""Screen tabletop trials for complete loss of an object before full logging.

Some changes give a plausible pinch at the recorded physics rate but eject the
object on refinement. Use the outer extent of the entire object, including all
links. A single overhanging free strap may legitimately pass below the table.
"""
from pathlib import Path
import numpy as np
from experiments.io import load,sha
from v11 import strict
from v11.metric import check
from v12.tracking import names,groups

def bounds(task,file):
    from pxr import Usd,UsdGeom
    stage=Usd.Stage.Open(str(file))
    cache=UsdGeom.BBoxCache(Usd.TimeCode.Default(),[UsdGeom.Tokens.default_,UsdGeom.Tokens.render,UsdGeom.Tokens.proxy])
    root='/World/E000/'
    worktop=cache.ComputeWorldBound(stage.GetPrimAtPath(root+'Floor')).ComputeAlignedRange()
    check(not worktop.IsEmpty(),'Support not found')
    shape={}
    for obj in names(task):
        shape[obj]={}
        for index in groups(task)[obj]:
            body=stage.GetPrimAtPath(root+f'D{index:02d}')
            bb=cache.ComputeUntransformedBound(body).ComputeAlignedRange()
            check(not bb.IsEmpty(),'Empty object bounds')
            limit=np.maximum(np.abs(bb.GetMin()),np.abs(bb.GetMax()))
            shape[obj][index]=float(np.linalg.norm(limit))
    return float(worktop.GetMin()[2]),shape

def missing(poses,floor,objects):
    check(poses.ndim==3 and poses.shape[2]==7 and len(poses)>0 and np.isfinite(poses).all()
          and np.isfinite(floor),'Missing pose evidence')
    out=[]
    for obj,parts in objects.items():
        ids=list(parts)
        check(ids and all(0<=i<poses.shape[1] and 0.<parts[i]<np.inf for i in ids),'Missing extent')
        z=(poses[:,ids,2].astype(float)+np.array([parts[i] for i in ids])).max(1)
        lost=np.flatnonzero(z<floor)
        if len(lost):
            k=int(lost[0])
            out.append(dict(object=obj,frame=k,seconds=k/30,clearance_below_support_mm=float((floor-z[k])*1000)))
    return sorted(out,key=lambda a:a['frame'])

def assess(task,folder):
    lower,parts=bounds(task,folder/'construction.usdc')
    result={}
    for name in ('screen','finer'):
        file=folder/(name+'.npz')
        with np.load(file,allow_pickle=False) as z:
            p=z['pose']
            if name=='screen':p=p[:,0]
            check(p.shape[1:]==(strict.BODIES[task],7),'Different body map')
            result[name]=dict(trace=sha(file),missing=missing(p,lower,parts))
    ok=not any(x['missing'] for x in result.values())
    return dict(folder=folder.name,eligible=ok,table_bottom_m=lower,clocks=result,
                construction=sha(folder/'construction.usdc'))
