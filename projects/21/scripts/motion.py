"""Commands only. No object state, replay time or target position is delivered to the simulator."""
from tubes import *
from arm21 import TRAVEL,YAW21
from policy17 import adjust
from scipy.interpolate import PchipInterpolator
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
        for knots in rec.get('ik',{}).get(str(j),[]):
            knots=np.array(knots,float)
            knots[:,1:]=knots[:,1:]@Rot.from_euler('z',YAW21[j]).as_matrix()
            adjust(u,j,np.c_[knots,np.zeros((len(knots),3))])
        for knots in rec.get('preload',{}).get(str(j),[]):
            fi=np.arange(1,len(u)+1);knots=np.array(knots)
            u[:,k]-=np.nan_to_num(PchipInterpolator(*knots.T,extrapolate=False)(fi))/(2e3*TRAVEL)
    if kind=='open':u[120:379,13]=u[119,13]
    return q[0],u
