"""Top-view pixel diagnostics of unoccluded or partly occluded mug landmarks."""
from common import *
import sys
def project(v):
    diag=load(D/'registration.json');K=np.array(load(J/'station.json')['topdown_K'])
    d=load(J/'station.json')['topdown_distortion']
    x,y,z=(np.asarray(v)@np.array(diag['world_to_camera_R']).T+diag['world_to_camera_t_mm']).T
    x=x/z;y=y/z;r=x*x+y*y;b=1+r*(d[0]+r*(d[1]+d[4]*r))
    u=x*b+2*d[2]*x*y+d[3]*(r+2*x*x)
    v=y*b+2*d[3]*x*y+d[2]*(r+2*y*y)
    return np.c_[u*K[0,0]+K[0,2],v*K[1,1]+K[1,2]]
if __name__=='__main__':
    for name in sys.argv[1:]:
        f=ROOT/'outputs'/name
        if not (f/'config.json').exists():continue
        p=np.load(f/'states.npz')['pose'];m=matrices(p)
        print(name)
        for i,n in [(1,650),(1,983),(2,983)]:
            if len(p)<=n:continue
            a=m[n,i];t=p[n,i,:3]*1e3
            uv=project(np.r_[[[0,0,0],[0,0,95],[66,0,60]],mesh(i)[0]]@a.T+t)
            print('obj',i,n, 'foot/rim/handle',uv[:3].round(1).ravel(),'aabb',uv.min(0).round(1),uv.max(0).round(1),'axis',a[:,2].round(2))
