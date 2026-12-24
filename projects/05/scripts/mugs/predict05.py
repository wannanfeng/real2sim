"""Offline diagnostic only. Closest handle/axis approach at an independently specified rack pose."""
from common import *
from threading05 import threading
import sys
def estimate(key,i,traj='measured'):
    z=np.load(ROOT/'outputs'/traj/'states.npz')
    p=z['pose'].copy()
    if key=='real':
        p[:,0,:3]=[.588,.312,0.];p[:,0,3:]=Rot.from_euler('z',190,degrees=True).as_quat()
    elif key!='own':
        p[:,0]=np.load(ROOT/'outputs'/key/'states.npz')['pose'][-1,0]
    k=(0 if i==1 else 4)
    M=matrices(p[:,i]);r=matrices(p[:,0])
    center=p[:,i,:3]*1000+M@[49,0,54]
    mount,tip=pegs()[k]
    B=r@tip+p[:,0,:3]*1000
    axis=r@(tip-mount);axis/=np.linalg.norm(axis,axis=1,keepdims=True)
    u=threading(p,i)
    print(key,i,traj,'peg tip',B[-1].round(1))
    for n in (range(505,583,5) if i==1 else range(840,920,5)):
        if n>=len(p):break
        err=B[n]-center[n];along=np.dot(err,axis[n]);dx=err-axis[n]*min(0,along)
        print(n,'exact hole centre',center[n].round(1),'tip in mug',u['tip'][n,k].round(1),'distance signed',round(along,1),'closest shift',dx.round(1),'local xyz',u['local'][n,k].round(1),'angle',round(u['tilt'][n,k],1))
if __name__=='__main__':estimate(sys.argv[1],int(sys.argv[2]),*sys.argv[3:])
