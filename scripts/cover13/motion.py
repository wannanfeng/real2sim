"""External adapter for robot joint and grip targets, no access to the world state."""
from base13 import *
from policy17 import adjust
from arm21 import TRAVEL
def commands(kind='replay',recipe=None,custom=None):
    z=np.load(W/'obs.npz')
    q=z['q'];a=z['a'][:-1].copy()
    if custom is not None:return q[0],np.asarray(custom,float).copy()
    if kind=='direct':return q[0],a
    u=q[1:].copy()
    if kind=='measured':return q[0],u
    rec=recipe if recipe is not None else load(HERE/'recipe.json')
    for j in range(2):
        k=7*j+6
        # Turn measured opening into an unloaded target with preload, while keeping free motion.
        w=np.clip((80-u[:,k]*2000*TRAVEL)/17,0.,1.)
        u[:,k]-=rec.get('preload_mm',0.)*(w*w*(3-2*w))/(2000*TRAVEL)
        for knots in rec.get('ik',{}).get(str(j),[]):adjust(u,j,knots)
    if kind=='open':u[958:1054,13]=q[958,13]
    return q[0],u
