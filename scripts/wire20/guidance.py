"""Offline robot control generators. These functions cannot change physics state."""
from base20 import *
from seat20 import probe
from scipy.interpolate import PchipInterpolator
from arm21 import basis,YAW21
def trace(center,angle,shift=((572,0,0),(600,19,17),(622,19,17),(649,5,3),(664,5,3)),dx=.06,dy=.76):
    # A fixed lateral wrist gesture during insertion, based on measured follower displacement.
    knots=probe(center,angle,dx=dx,dy=dy)
    turn=basis(-YAW21[0])
    fun=PchipInterpolator(np.array(shift)[:,0],np.array(shift)[:,1:],axis=0)
    for line in knots:
        i=line[0]
        if shift[0][0]<=i<=shift[-1][0]:
            line[1:4]=np.round(np.array(line[1:4])+turn@np.r_[fun(i),0],6).tolist()
    return knots

def turn(knots,degree,rest=0):
    result=[]
    fn=PchipInterpolator([578,600,618,645,664],[0.,degree,degree,rest,rest])
    for f,x,y,z,a,b,c in knots:
        if 578<=f<=664:
            rot=Rot.from_euler('z',fn(f),degrees=True)*Rot.from_rotvec(np.radians([a,b,c]))
            a,b,c=np.degrees(rot.as_rotvec())
        result.append([f,x,y,z,a,b,c])
    return result
