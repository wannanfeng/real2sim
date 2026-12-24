"""Offline controller, targets only. Each delta is keyed to a follower goal frame."""
from common import *
from policy17 import adjust,basis
from arm21 import YAW21
from scipy.interpolate import PchipInterpolator

def commands(mode,recipe=None):
    data=np.load(D/'obs.npz')
    q=data['q'];a=data['a'][:-1]
    if mode=='direct':return q[0],a.copy()
    u=q[1:].copy()
    if mode=='measured':return q[0],u
    for rec in recipe or []:
        j=rec['arm']
        if 'translate' in rec:
            k=np.array(rec['translate'])
            z=k[:,1:]@basis(YAW21[j])
            adjust(u,j,np.c_[k[:,0],z,np.zeros_like(z)])
        if 'grip' in rec:
            k=np.array(rec['grip'])
            ids=np.arange(k[0,0],k[-1,0]+1).astype(int)
            u[ids-1,7*j+6]=np.clip(u[ids-1,7*j+6]+PchipInterpolator(k[:,0],k[:,1])(ids)/93.9,0,1)
    if mode=='open':u[99:,13]=u[98,13]
    if mode=='hold':u[665:,7:]=u[664,7:]
    return q[0],u
