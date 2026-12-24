"""External YAM control adapter."""
from base20 import *
from policy17 import adjust
from arm21 import TRAVEL
def commands(kind='replay',recipe=None,custom=None):
    z=np.load(W/'obs.npz');q=z['q'];a=z['a'][:-1].copy()
    if custom is not None:return q[0],np.asarray(custom,float).copy()
    if kind=='direct':return q[0],a
    u=q[1:].copy()
    if kind=='measured':return q[0],u
    rec=recipe if recipe is not None else load(HERE/'recipe.json')
    for j in range(2):
        k=7*j+6
        w=np.clip((62-u[:,k]*2000*TRAVEL)/17,0.,1.)
        u[:,k]-=rec.get('preload_mm',0.)*(w*w*(3-2*w))/(2000*TRAVEL)
        for knots in rec.get('ik',{}).get(str(j),[]):adjust(u,j,knots)
    if kind=='open':
        u[227:497,13]=q[227,13]
    if kind=='skip':
        adjust(u,0,[[145,0,0,0,0,0,0],[169,0,0,49,0,0,0],[218,0,0,49,0,0,0],[248,0,0,0,0,0,0]])
    return q[0],u
