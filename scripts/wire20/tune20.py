"""Offline candidate control settings. Millimetres and world-frame rotation-vector degrees."""
from base20 import *
def knots(points):
    return [list(row)+[0.]*(7-len(row))for row in points]
def trial(name,params,left=None,right=None,grip=4,stop=None):
    from simulate20 import solve
    cfg=dict(preload_mm=grip,ik={'0':[knots(x)for x in left or []],'1':[knots(x)for x in right or []]})
    return solve(D/name,recipe=cfg,params=params,stop=stop)
def pickup(x=30,y=-24,z=-13,yaw=9):
    return [[208,0,0,0],[236,24,-4,0,0,0,yaw],[251,24,-5,0,0,0,yaw],[266,x,y,z,0,0,yaw],[274,x,y,z,0,0,yaw],[287,x,y,-2,0,0,yaw],[332,20,-14,0,0,0,4],[394,16,-7,0],[478,16,-7,0],[516,0,0,0]]
