"""Generate contact surfaces from the YAM meshes. Local frame is the corresponding pad."""
from functools import lru_cache
import numpy as np
from scipy.spatial import ConvexHull
from station import TRAVEL

def hull(points):
    h=ConvexHull(points)
    t=h.simplices.copy()
    a,b,c=points[t].transpose(1,0,2)
    rev=(np.cross(b-a,c-a)*h.equations[:,:3]).sum(1)<0
    t[rev]=t[rev,::-1]
    ids,tri=np.unique(t,return_inverse=True)
    return points[ids].astype('f4'),tri.ravel().astype('i4')

@lru_cache(None)
def finger_mesh():
    from yam import robot
    from station import BASES
    q=np.zeros((1,14));q[0,[6,13]]=1.
    frames,paths,tips=robot(q,BASES)
    out=[]
    for arm in ('left','right'):
        for s,k in enumerate(['left','right']):
            name=arm+'_tip_'+k
            v=np.fromfile(paths[name],offset=84,dtype=[('n','<f4',3),('v','<f4',(3,3)),('f','<u2')])['v'].astype(float)
            m=np.linalg.inv(tips[arm][0])@frames[name][0]
            v=(v@m[:3,:3].T+m[:3,3])
            v-=np.array([(2*s-1)*(TRAVEL+.0027),0,-.013])
            out.append(v)
    return out

