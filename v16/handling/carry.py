"""An unintended single-pad carry is still a foreign object pickup."""
import numpy as np
from pathlib import Path
from scipy.spatial.transform import Rotation
from v11 import strict
from v11.metric import check
from v12.interaction import LIMITS
from v12.tracking import groups,names
from v15.windows import events

def witness(poses,impulses,ids,pads,first,last,reference):
    """Require sustained direct contact and rise on a non-target physical root."""
    check(0<=reference<=first<=last<len(poses) and len(poses)==len(impulses),'Unaligned carry window')
    band=slice(first,last+1)
    rel=poses[band,ids[0],:3]*1000.
    rise=rel[:,2]-poses[reference,ids[0],2]*1000.
    pad=poses[band,pads]
    local=Rotation.from_quat(pad[:,0,3:]).inv().apply(rel-pad[:,:,:3].mean(1)*1000.)
    hits=impulses[band][:,pads][:,:,ids].sum(2)
    contact=(hits>1.e-6).any(axis=1)
    active=contact&(rise>LIMITS['min_clearance_mm'])
    required=int(np.ceil(LIMITS['min_airborne_ms']*30./1000.))
    n=0
    indices=set()
    for j in range(len(active)):
        n=n+1 if active[j] else 0
        if n<required:continue
        k=j+1-required
        drift=np.linalg.norm(local[k:j+1]-local[k],axis=1)
        if drift.max()<=LIMITS['max_relative_p95_mm']:
            indices.update(range(k,j+1))
    if not indices:return None
    k=sorted(indices)
    return dict(first_frame=first+k[0],last_frame=first+k[-1],frames=len(k),
                fingers=np.flatnonzero((hits[k]>1.e-6).any(0)).tolist(),
                contact_frames=int(contact.sum()),peak_root_rise_mm=float(max(rise[k])))

def inspect(task,ep,folder):
    folder=Path(folder)
    trace=folder/'hits.npz'
    with np.load(folder/'states.npz',allow_pickle=False) as z:
        positions=z['pose'].astype(float)
    count=len(positions)
    with np.load(trace if trace.is_file() else folder/'substeps.npz',allow_pickle=False) as z:
        impulses=z['imp'].astype(float)
    if not trace.is_file():
        sub=strict.STEPS[task]
        n=impulses.shape[-1]
        impulses=np.concatenate([impulses[:1],impulses[1:].reshape((count-1,sub,n,n)).sum(1)])
    check(len(positions)==len(impulses) and np.isfinite(impulses).all() and (impulses>=0).all()
        and np.isfinite(positions).all(),'Missing carry evidence')
    labels=names(task)
    mapping=groups(task)
    out=[]
    for w in events(task,ep):
        if not w.carry or w.expect!='transport':continue
        start=strict.FINGERS[task]+2*w.arm
        for i,name in enumerate(labels):
            if i==w.obj:continue
            result=witness(positions,impulses,mapping[name],[start,start+1],*w.carry,max(0,w.close[0]-1))
            if result:out.append(dict(stage=w.name,target=labels[w.obj],bystander=name,arm=w.arm,**result))
    return dict(status='fail' if out else 'pass',unexpected=out,
                scope='One intended asset per grasp. Frame-integrated impulses, root rise and hand-relative motion. This check does not establish a correct intended grasp.')

def apply(verdict,evidence):
    flags=dict(verdict['inspection'],foreign_carry=evidence['status'])
    updated=dict(verdict,inspection=flags)
    if evidence['status']!='pass':
        updated.update(accepted=False,failed=verdict['failed']+['inspection.foreign_carry.fail'])
        if verdict['status']!='invalid':updated['status']='provisional'
    return updated
