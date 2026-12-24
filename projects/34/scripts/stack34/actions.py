"""Stored arm channels and smooth, translation-only Cartesian adjustments."""
from common import *
from arm21 import forward,YAW21
from policy17 import adjust
from scipy.interpolate import PchipInterpolator
def commands(mode='measured',recipe=None):
    z=np.load(W/'obs.npz');q=z['q'];a=z['a'][:-1].copy()
    if mode=='direct':return q[0],a
    u=q[1:].copy()
    if mode=='measured':return q[0],u
    if mode=='rest':return q[0],np.tile(q[0],(60,1))
    rec=recipe or load(J/'best.json')
    for window in rec['edits']:
        s=window['side'];idx=7*s+6
        if 'xyz' in window:
            knots=np.asarray(window['xyz'],float)
            xyz=knots[:,1:4]@Rot.from_euler('z',YAW21[s]).as_matrix()
            adjust(u,s,np.c_[knots[:,0],xyz,np.zeros_like(xyz)])
        if 'grip' in window:
            knots=np.asarray(window['grip'],float)
            ids=np.arange(int(knots[0,0]),int(knots[-1,0])+1)
            u[ids-1,idx]+=PchipInterpolator(knots[:,0],knots[:,1])(ids)/93.9
    if mode=='open':
        change=rec['control'];j=change['side']*7+6
        first=change['start'];end=change['end']
        u[first:end,j]=u[first-1,j]
    return q[0],u
