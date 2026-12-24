"""Read the pinned SDK originals. Only the contact layer is derived."""
from pathlib import Path
from functools import lru_cache
import json, gzip, hashlib, zipfile, os
import numpy as np
from scipy.spatial.transform import Rotation as Rot
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from geometry19 import hull
J=Path(__file__).resolve().parent
ROOT=J.parents[1]
D=ROOT/'data'
NAMES=['wooden_mug_tree_six_pegs','white_mug','pink_mug','L0','L1','R0','R1','table','shell']
WHL=ROOT/'assets/se3labs/0.0.4/se3labs-0.0.4-py3-none-any.whl'
def load(f):return json.loads(Path(f).read_text())
def dump(f,x):
    Path(f).parent.mkdir(exist_ok=True,parents=True)
    Path(f).write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False,default=lambda x:x.tolist())+'\n')
def sha(f):
    with Path(f).open('rb')as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()
@lru_cache(None)
def catalog():
    assert sha(WHL)=='99c0a1e212579daa097697104904c58ad17cc158e5f1eb1dba379c6dd8e7387f'
    z=zipfile.ZipFile(WHL)
    return json.loads(gzip.decompress(z.read('se3labs/sdk/eval/tasks/rests.json.gz')))['ROBODOJO-REAL-05']
@lru_cache(None)
def mesh(i):
    src=catalog()[NAMES[i]]
    assert np.array_equal(src['rests'][0]['rotation'],np.eye(3))
    s=src['solid'];v=1000*np.array(s['vertices']);t=np.array(s['triangles'])[:,::-1]
    a=coo_matrix((np.ones(t.size),(t.ravel(),np.roll(t,1,axis=1).ravel())),shape=(len(v),len(v)))
    n,c=connected_components(a,directed=False)
    assert n==(10 if i==0 else 2)
    return v,t,np.array(s['colors']),c
def cut(tris,n,h=0):
    s=tris@np.array(n)-h
    inside=s>=-1e-10
    ans=[tris[inside.all(1)]]
    # Triangulate clipped source polygons. No widening or radial re-fitting.
    for v,d,m in zip(tris[inside.any(1)&~inside.all(1)],s[inside.any(1)&~inside.all(1)],inside[inside.any(1)&~inside.all(1)]):
        p=[]
        for j in range(3):
            if m[j]!=m[j-1]:p.append(v[j-1]+(v[j]-v[j-1])*d[j-1]/(d[j-1]-d[j]))
            if m[j]:p.append(v[j])
        for j in range(2,len(p)):ans.append(np.array([p[0],p[j-1],p[j]])[None])
    return np.vstack(ans)
def sectors(tris,angles,centre,axis):
    dt=tris-centre
    line=np.array([[0.,0.,0.] for _ in angles])
    line[:,0]=-np.sin(np.deg2rad(angles))
    line[:,axis]=np.cos(np.deg2rad(angles))
    for a,b in zip(line,line[1:]):
        tri=cut(cut(dt,a),-b)
        if len(tri):yield (tri+centre).reshape(-1,3)
@lru_cache(None)
def collision_data(i):
    v,t,c,comp=mesh(i);geos=[]
    def add(part,pts):
        verts,tri=hull(pts*.001)
        geos.append((part,verts,tri))
    if i==0:
        for k,name in [(0,'base'),(1,'post')]+[(i+3,'peg_%d'%i) for i in range(1,7)]:
            add(name,v[comp==k])
    else:
        cup=v[t[comp[t[:,0]]==0]]
        # Closed foot plus two wall bands. The rim and handle opening stay open.
        add('foot',cut(cup,[0,0,-1],-9.8).reshape(-1,3))
        for n,(z1,z2,segs) in enumerate([(9.8,32,24),(32,96,48)]):
            band=cut(cut(cup,[0,0,1],z1),[0,0,-1],-z2)
            for k,x in enumerate(sectors(band,np.linspace(-180,180,segs+1),[0,0,0],1)):
                add(f'wall_{n}_{k}',x)
        handle=v[t[comp[t[:,0]]==1]]
        for k,x in enumerate(sectors(handle,np.linspace(-128,128,15),[42,0,50],2)):
            add('handle_%d'%k,x)
    return geos
def matrices(p):
    p=np.asarray(p)
    return Rot.from_quat(p[...,3:].reshape(-1,4)).as_matrix().reshape((*p.shape[:-1],3,3))
def pegs():
    v,t,c,comp=mesh(0);out=[]
    for k in range(4,10):
        x=v[comp==k]
        axis=0 if k in (4,5,8,9) else 1
        hi=x[np.abs(x[:,axis])>60]
        lo=x[np.abs(x[:,axis])<15]
        # Centre of the two end rings, including the bevel as measured.
        p=[.5*(u.min(0)+u.max(0))for u in (lo,hi)]
        out.append(p)
    return np.array(out)
if __name__=='__main__':
    for i in range(3):
        v,t,c,ids=mesh(i);tri=v[t];print(NAMES[i],np.ptp(v,0),len(t),len(collision_data(i)))
        print('component mm',[(k,v[ids==k].min(0),v[ids==k].max(0)) for k in np.unique(ids)])
        print([(a,len(b))for a,b,c in collision_data(i)][-16:])
    print('pegs',pegs())
