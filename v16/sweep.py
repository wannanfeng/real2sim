"""A two-finger geometric sweep over a static contactable part at the measured load.

The finite support-direction set approximates distance, not collision proof.
The signed value is positive for separation. Keep disconnected regions separate.
"""
from functools import lru_cache
from pathlib import Path
import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation
from experiments.io import load
from v15 import geometry
from v13.contact import _axes

@lru_cache(maxsize=4)
def pad(k):
    v,t=geometry.source.fingers()[k]
    v=1000.*v.astype(float)
    # Select the terminal pad, excluding the crossing racks. Bound it by
    # clipping actual triangles at the first vendor fingertip joint region.
    pts=geometry.source.clip(v[t.reshape(-1,3)],[0,0,1],-4.5).reshape(-1,3)
    pts=np.unique(pts,axis=0)
    return pts[ConvexHull(pts).vertices]

def sections(run,index,part):
    """Read local support vertices submitted to the current physics scene."""
    if part in ('post','wall'):
        prefix=f'D{index:02d}_{part}'
        source=load(run/'cooked.json')
        items=[v for k,v in source.items() if k==prefix or k.startswith(prefix+'_')]
    else:
        prefix=f'/World/E000/D{index:02d}/'
        source=load(run/'asset-cooked.json')['meshes']
        items=[v for k,v in source.items() if k.startswith(prefix)]
    parts=[1000.*np.asarray(v,dtype=float) for v in items]
    if not parts or any(p.ndim!=2 or p.shape[1]!=3 or not np.isfinite(p).all() for p in parts):
        raise ValueError('Missing contact surfaces')
    return parts

def samples(event):
    f=event['load'];r=event['arrest']
    return sorted({max(0,f-d) for d in (10,6,4,2,1,0)}|{r,r+1})

def axes(m):
    """World, pad and approximately uniform axes for an orientation-dependent support test."""
    return np.vstack([_axes()[::2],np.eye(3),m.T])

def clearance(points,transforms,shifts,side):
    """Nearest separating-axis bound for each finger against a union of convex pieces."""
    axes3=axes(transforms[0,:3,:3])
    result=[]
    # Cull pieces with an AABB lower bound greater than an available upper bound.
    low=np.array([x.min(0) for x in points])
    high=np.array([x.max(0) for x in points])
    mins,maxs=shifts.min(0),shifts.max(0)
    offsets=shifts@axes3.T
    for j,mat in enumerate(transforms):
        tip=pad(2*side+j)@mat[:3,:3].T+mat[:3,3]*1000.
        lo=tip.min(0)
        hi=tip.max(0)
        gap=np.maximum(low+mins-hi,lo-(high+maxs)).max(1)
        footprint=tip@axes3.T
        floor=footprint.min(0);roof=footprint.max(0)
        best=np.full(len(shifts),np.inf)
        for k in np.argsort(gap):
            if gap[k]>best.max():break
            x=points[k]@axes3.T
            best=np.minimum(best,np.maximum((x.min(0)-roof+offsets).max(1),(floor-x.max(0)-offsets).max(1)))
        result.append(best)
    return np.array(result).T

def sweep(plan,event,parts,pose,shifts):
    """Evaluate closure and the preceding sweep, once per possible static reset."""
    indices=[k for k in samples(event) if k<len(plan.q)]
    j=event['arm']
    r=Rotation.from_quat(pose[3:]).as_matrix()
    shapes=[x@r.T+pose[:3]*1000. for x in parts]
    distances=np.stack([clearance(shapes,plan.transforms[k,j*2:j*2+2],shifts,j) for k in indices])
    return np.array(indices),distances

def cost(ticks,distance,event):
    """Prefer balanced support near load onset, with no deep approach interference."""
    if len(ticks)!=len(distance) or distance.ndim!=3 or distance.shape[-1]!=2 or not np.isfinite(distance).all():
        raise ValueError('Invalid geometry sweep')
    early=distance[ticks<event['load']-1]
    prior=np.maximum(-early-.65,0.).max(axis=(0,2)) if len(early) else 0.
    catch=distance[(ticks>=event['load']) & (ticks<=event['arrest']+1)]
    if not len(catch):raise ValueError('No sample at load onset')
    # The first inward pair is a stronger observation than the subsequent
    # static proxy, which ignores natural sliding once touched.
    slack=np.maximum(catch-.35,0.)+np.maximum(-catch-1.05,0.)
    score=slack.max(2)+.22*np.abs(catch[:,:,0]-catch[:,:,1])
    return .8*score.min(0)+.2*score.mean(0)+.75*prior
