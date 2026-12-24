"""Compare anomalous PhysX point.separation to independent SAT of cooked convexes around that substep."""
from common import *
from scipy.spatial import ConvexHull
import sys
def sat(a,b):
    def normals(v):
        h=ConvexHull(v)
        t=v[h.simplices];e=(np.roll(t,1,axis=1)-t).reshape(-1,3)
        return h.equations[:,:3],e
    A,x=normals(a);B,y=normals(b)
    cross=np.cross(x[:,None,:],y[None,:,:]).reshape(-1,3)
    n=np.vstack([A,B,cross]);d=np.linalg.norm(n,axis=1)
    n=n[d>1e-7]/d[d>1e-7,None]
    ap=a@n.T;bp=b@n.T
    return max((ap.min(0)-bp.max(0)).max(),(bp.min(0)-ap.max(0)).max())
def discrepancies(key,cooked=None,maxrows=10):
    f=Path(key)
    if not f.is_dir():f=ROOT/'outputs'/key
    parts=load(f/'config.json')['parts'];s=np.load(f/'substeps.npz');p=s['pose']
    c=load(cooked or ROOT/'outputs/rest/cooked.json')
    points=s['points'];res=[]
    for k in np.argsort(points[:,4])[:maxrows]:
        n,i,j,u,d,*xyz=points[k]
        def pos(a,t):
            obj,section=parts[int(a)]
            v=np.array(c['D%02d_'%obj+section]);m=p[int(t),obj]
            return (v@matrices(m).T+m[:3])*1000.
        try:r=[sat(pos(i,t),pos(j,t)) for t in (n-1,n)]
        except KeyError:continue
        res.append([n/16,parts[int(i)],parts[int(j)],d*1000,*r])
    return res
if __name__=='__main__':
    for row in discrepancies(sys.argv[1]):print(row[:3],np.round(row[3:],3))
