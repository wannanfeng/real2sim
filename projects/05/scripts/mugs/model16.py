import numpy as np,copy
from yam import xf
from station import BASES,TRAVEL,CHAINS,LIMITS
from scipy.spatial.transform import Rotation as Rot
HZ=480
SUB=16
def basis(a):
    c,s=np.cos(a),np.sin(a)
    return np.array([[c,-s,0],[s,c,0],[0,0,1.]])
def encode(m):
    q=Rot.from_matrix(m[...,:3,:3].reshape(-1,3,3)).as_quat().reshape(*m.shape[:-2],4)
    return np.concatenate([m[...,:3,3],q],axis=-1).astype('f4')
def drive(q0,commands,params):
    """Causal filter. Each target affects only the next SUB substeps."""
    vel=np.tile([params['rate']]*6+[1.],2)
    vel[[6,13]]=params['grip_rate']
    alpha=np.repeat(params['follow'],7);alpha[[6,13]]=1.
    q0=np.clip(q0,*LIMITS.T)
    if not np.isfinite(commands).all() or commands.shape[1]!=14:raise ValueError('Expected finite [time,14] targets')
    goals=np.clip(commands,*LIMITS.T)
    x=np.empty((len(commands)+1,14));x[0]=q0
    for i,a in enumerate(goals):
        x[i+1]=x[i]+np.clip((a-x[i])*alpha,-vel/30,vel/30)
    return x
