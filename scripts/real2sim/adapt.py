"""Offline mapping of the robot targets. No access to any simulated body."""
from common import *
from arm21 import forward
from policy17 import adjust
def commands(mode='replay',recipe=None):
    rec=recipe if recipe is not None else load(J/'demo.json')
    z=np.load(W/'obs.npz')
    q=z['q'];a=z['a'][:-1].copy()
    if mode=='direct':return q[0],a
    if mode=='measured':return q[0],q[1:].copy()
    u=q[1:].copy()
    # Estimate command following under load using one common coefficient near the work surface.
    tcp=forward(u,load(J/'world.json')['offset'])[0]
    input_tcp=forward(a,load(J/'world.json')['offset'])[0]
    for j in [0,1]:
        height=tcp[:,j,2,3]*1000
        w=np.clip((rec['fade_end_mm']-height)/(rec['fade_end_mm']-rec['fade_start_mm']),0,1)
        w=w*w*(3-2*w)
        ids=slice(7*j,7*j+6)
        if rec.get('axis')=='Z':
            # Only track excess downward motion; no lateral target inferred from the objects.
            dz=np.minimum(input_tcp[:,j,2,3]*1000-height,0.)*rec['blend']*w
            dz=np.maximum(dz,-rec.get('limit_mm',50.))
            knots=[[n+1,0.,0.,float(z),0.,0.,0.] for n,z in enumerate(dz)]
            adjust(u,j,knots)
        else:
            u[:,ids]+=(a[:,ids]-u[:,ids])*(w*rec['blend'])[:,None]
    if mode=='skip':
        adjust(u,1,[[117,0,0,0,0,0,0],[131,0,0,33,0,0,0],[148,0,0,33,0,0,0],[161,0,0,0,0,0,0]])
    return q[0],u
def return_home(a,q0):
    # A separately labelled extension. The start sample serves as the local origin reference.
    n=72
    x=np.linspace(0.,1.,n+1)[1:,None]
    s=x**3*(10-15*x+6*x*x)
    return np.concatenate([a,a[-1]+s*(q0-a[-1]),np.tile(q0,(18,1))])
