"""One bounded retry for a measured loss of overhead evidence after settling."""
from copy import deepcopy
import numpy as np
from v11 import environment
from ..guarded.registration import losses,margin

def compensate(before,initial,settled,env):
    """Project an initial XY using the observed center error after a free settle.

    Use only the signed overhead residual at frame zero. Recover the smallest
    tested step with interior support for both predicted center limits. The
    prediction cannot count as a measurement. An independent solve is required.
    """
    nominal=before['settled']['rows']
    blocked=losses(nominal,settled)
    if not blocked or losses(before['initial']['rows'],initial):return None,[]
    candidate=deepcopy(env)
    edits=[]
    for i,(a,b,c) in enumerate(zip(nominal,initial,settled,strict=True)):
        if not losses([a],[c]):continue
        data=c['metrics']
        limit=data.get('limits',{})
        if not all(k in limit for k in ('overhead_px','overhead_xy_mm')):continue
        center={k:data[k] for k in ('overhead_px','overhead_xy_mm') if k in data}
        if len(center)!=2 or margin(center)<=1.:continue
        residual=np.asarray(data.get('residual_xy_mm',[]),float)
        if residual.shape!=(2,) or not np.isfinite(residual).all():continue
        if not np.isclose(np.linalg.norm(residual),center['overhead_xy_mm'],atol=.001,rtol=0):
            raise ValueError('The overhead residual disagrees with its magnitude')
        # The reserve is used only for choosing an initial step. No gate changes.
        alpha=next((k/16. for k in range(1,17) if margin(center)*(1-k/16.)<=.9),None)
        if alpha is None:continue
        shift=-residual*alpha
        if np.linalg.norm(shift)>limit['overhead_xy_mm']:continue
        row=candidate['layout'][i]
        row[:2]=(np.asarray(row[:2])+shift).round(5).tolist()
        edits.append(dict(object=b['object'],index=i,residual_mm=residual.tolist(),fraction=alpha,
                          shift_mm=shift.round(6).tolist()))
    if not edits:return None,[]
    candidate['evidence']+=' A signed post-settling overhead center residual adjusts only the initial XY before an independent restart.'
    return candidate,edits

def propose(guard,before,observation,env):
    result,changes=compensate(before,observation['initial'],observation['settled'],env)
    if result is None:return None,changes
    try:environment.validate(guard.task,guard.ep,result,guard.base)
    except ValueError:return None,changes
    if losses(before['initial']['rows'],guard.read(result)):return None,changes
    return result,changes
