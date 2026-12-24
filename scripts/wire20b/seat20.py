"""Convert a fixed, measured socket alignment and the approach stroke into arm-only IK calibration."""
from base20 import *
from arm21 import forward,YAW21,basis
from motion20 import commands
from model16 import drive
from scipy.interpolate import PchipInterpolator
def probe(center,yaw,lead=3.4,down=.65,dx=0.,dy=0.,deg=0.,tilt=(0.,0.),motion=None):
    q=np.load(W/'obs.npz')['q']; T=forward(q,load(HERE/'world.json')['offset'])[0][:,0]
    strip=basis(np.deg2rad(yaw))
    goal=np.asarray(center)+strip[:2,:2]@[SLOTS[2]+dx,dy]
    R=basis(np.deg2rad(yaw+deg))@Rot.from_euler('xy',tilt,degrees=True).as_matrix()@np.diag([1.,-1.,-1.])
    profile=motion or [[518,125],[532,96],[544,74],[553,70.2],[562,68.8],[570,65.6],[581,60.0],[591,50+lead-down],[620,50+lead-down],[634,50+lead],[651,50+lead],[659,50+lead+.3],[664,70.]]
    interp=PchipInterpolator(*np.asarray(profile).T)
    knots=[[506,0,0,0,0,0,0]]
    turn=basis(-YAW21[0])
    for n in range(518,665):
        w=np.clip((n-518)/26,0,1.)
        if n>660:w=1.-.35*(n-660)/4.
        tr=turn@(np.r_[goal,interp(n)]-T[n,:3,3]*1e3)
        rv=turn@Rot.from_matrix(R@T[n,:3,:3].T).as_rotvec()*180/np.pi
        knots.append([n,*np.round(tr*w,6),*np.round(rv*w,6)])
    knots.append([680,0,0,0,0,0,0])
    return knots
if __name__=='__main__':
    k=probe([554,275],-24.7)
    cfg=dict(preload_mm=4,ik={'0':[k]})
    params=load(HERE/'world.json')
    q0,u=commands(recipe=cfg);q=drive(q0,u,params);t=forward(q,params['offset'])[0]
    for n in [530,544,560,570,581,591,605,621,634,651,658,660,664,670]:
        print(n,'pos',np.round(t[n,0,:3,3]*1e3,2),'axis',t[n,0,:3,2].round(3),q[n,:6].round(2))
