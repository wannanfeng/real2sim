"""Read original SDK geometry, split the independent pieces and derive swept walls."""
from common import *
from scipy.sparse.csgraph import connected_components
from scipy.sparse import csr_matrix
from scipy.spatial import ConvexHull
from geometry19 import hull
@lru_cache(None)
def catalog():
    with zipfile.ZipFile(SDK) as z:
        data=json.loads(gzip.decompress(z.read('se3labs/sdk/eval/tasks/rests.json.gz')))['ROBODOJO-REAL-34']
    return data
def original(k):
    a=catalog()[k];s=a['solid'];r=a['rests'][0]
    assert np.allclose(r['rotation'],np.eye(3)) and np.allclose(r['position'],[0.,0.,.001])
    return np.asarray(s['vertices'])*[1000,-1000,1000],np.array(s['triangles'])[:,::-1],np.array(s['colors'])
@lru_cache(None)
def parts():
    v,t,c=original('five_peg_base')
    m=csr_matrix((np.ones(t.size),(t.ravel(),np.roll(t,1,axis=1).ravel())),shape=(len(v),len(v)))
    n,l=connected_components(m,directed=False)
    assert n==11
    result=[]
    for i in range(11):
        ids,tri=np.unique(t[l[t[:,0]]==i],return_inverse=True)
        pos=[SPOTS[i-6],0,19] if i>=6 else [0,0,0]
        result.append((v[ids]-pos,tri.reshape(-1,3),c[ids]))
    return result
@lru_cache(None)
def mesh(i):
    if i==0:
        a=parts()[:6];n=np.cumsum([0]+[len(v) for v,t,c in a])
        return np.vstack([v for v,t,c in a]),np.vstack([t+j for (_,t,_),j in zip(a,n)]),np.vstack([c for _,_,c in a])
    if 1<=i<=5:return parts()[5+i]
    return original(['red_square','orange_square','green_square','blue_triangle'][i-6])
def slice_plane(v,t,z):
    p=v[t];q=p[:,[1,2,0]]
    m=(p[:,:,2]<=z)&(q[:,:,2]>z)
    x,y=p[m],q[m]
    return x+(y-x)*((z-x[:,2])/(y[:,2]-x[:,2]))[:,None]
def inner(i,z=5):
    v,t,c=mesh(i);p=slice_plane(v,t,z)[:,:2];r=np.linalg.norm(p,axis=1)
    return p[r<8]
def walls(i,n=16):
    v,t,c=mesh(i)
    p=v[ConvexHull(v[:,:2]).vertices,:2]
    a=inner(i);r=np.median(np.linalg.norm(a,axis=1))
    # A fan with shared endpoints on the sampled median wall radius, unscaled boundary.
    for j in range(n):
        phi=(np.arange(2)+j)*2*np.pi/n
        ray=np.stack([np.cos(phi),np.sin(phi)],1)
        def cross(x,y):return x[...,0]*y[...,1]-x[...,1]*y[...,0]
        def edge(d):
            e=np.roll(p,-1,axis=0)-p
            with np.errstate(divide='ignore',invalid='ignore'):
                q=-cross(p,d)/cross(e,d)
            ok=(q>=-1e-6)&(q<=1+1e-6);q=p[ok]+e[ok]*q[ok,None]
            return q[(q@d).argmax()]
        outline=p[(cross(ray[0],p)>0)&(cross(p,ray[1])>0)]
        ring=np.vstack([ray*r,edge(ray[0]),edge(ray[1]),outline])
        yield np.vstack([np.c_[ring,np.full(len(ring),z)] for z in [0.,10.]])
def plate():
    # PhysX discards opposite bevel edges on a single long convex. Preserve
    # matching upper/lower support planes by clipping into shorter spans.
    v,t,c=parts()[0];p=v[t]
    def cut(x):
        m=p[:,[1,2,0]]
        a=(p[:,:,0]<x)&(m[:,:,0]>=x)
        u,w=p[a],m[a]
        return u+(w-u)*((x-u[:,0])/(w[:,0]-u[:,0]))[:,None]
    for h in [-104.5,104.5]:
        full=v[(v[:,0]-h)*np.sign(h)>=0]
        yield np.unique(np.round(np.vstack([full,cut(h)]),6),axis=0)
    yield np.array([[x,y,z] for x in [-104.5,104.5] for y in [-20.,20.] for z in [0,16]])
    for sign in [-1,1]:
        yield np.array([[x,sign*y,z]for x in [-104.5,104.5]for y,z in [(20.,0.),(23.8,0.),(24.5,.7),(24.5,15.3),(23.8,16.),(20.,16.)]])
@lru_cache(None)
def collider(i):
    seq=list(plate())+[p[0] for p in parts()[1:6]] if i==0 else walls(i)
    return [hull(np.round(x,6)*.001) for x in seq]
def report():
    data={}
    for i,k in enumerate(NAMES[:10]):
        v,t,c=mesh(i);ch=collider(i);vs=np.vstack([a for a,_ in ch])*1000
        row=dict(visual_minmax_mm=[v.min(0),v.max(0)],collision_minmax_mm=[vs.min(0),vs.max(0)],triangles=len(t),hulls=len(ch),hull_vertices=[len(a) for a,b in ch])
        if i:
            for z in [.05,.15,.35,5,9.5,9.9]:
                radii=np.linalg.norm(inner(i,z),axis=1)
                row['bore_radius_mm_z'+str(z)]=np.percentile(radii,[0,50,100])
            row['nominal_clearance_mm']=row['bore_radius_mm_z5'][1]-4
            row['sector_sag_mm']=row['bore_radius_mm_z5'][1]*(1-np.cos(np.pi/len(ch)))
        else:
            row['peg_x_mm']=SPOTS;row['peg_top_mm']=TOP
            row['peg_bounds_mm']=[[v.min(0),v.max(0)] for v,_,_ in parts()[1:6]]
        data[k]=row;print(k,np.round(np.ptp(v,0),3),row.get('bore_radius_mm_z5'),len(ch),max(row['hull_vertices']))
    dump(META/'geometry.json',data)
if __name__=='__main__':report()
