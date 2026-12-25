"""Geometry for a depth-tested review, separate from the unanimated input stage."""
from pathlib import Path
import ctypes as ct
import tempfile
import subprocess
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.spatial import ConvexHull
from .registration import distort
from .source import PKG,load


def primitive(s):
    k=s['form']
    if k=='box':
        v=np.indices((2,2,2)).reshape(3,-1).T-.5
        v=v*s['size']
    elif k=='round':
        r,h=s['size']
        a=np.arange(36)*np.pi/18
        v=np.c_[r*np.cos(a),r*np.sin(a),np.full(len(a),h/2)]
        v=np.r_[v,v*[1,1,-1]]
    elif k=='ball':
        az,el=np.meshgrid(np.arange(22)*np.pi/11,np.linspace(-np.pi/2,np.pi/2,13))
        v=np.stack([np.cos(az)*np.cos(el),np.sin(az)*np.cos(el),np.sin(el)],axis=-1).reshape(-1,3)*s['size']
    else:
        raise ValueError(k)
    v=v@Rotation.from_quat(s['quat']).as_matrix().T+s['pos']
    return v,ConvexHull(v).simplices


def cad(prim,spacing):
    """Cluster vertices for display only. The solver retains the full input mesh."""
    verts=np.array(prim.GetAttribute('points').Get())
    faces=np.array(prim.GetAttribute('faceVertexIndices').Get()).reshape(-1,3)
    cells=np.rint(verts/spacing).astype(np.int64)
    code=cells@np.array([1,10000,100000000],np.int64)
    _,ix,n=np.unique(code,return_inverse=True,return_counts=True)
    ix=ix.reshape(-1)
    v=np.column_stack([np.bincount(ix,weights=w)/n for w in verts.T])
    f=ix[faces]
    return v,f[(f[:,0]!=f[:,1])&(f[:,0]!=f[:,2])&(f[:,1]!=f[:,2])]


def glyph(number,base):
    # Printed numbers have no physical thickness in the solve.
    mapping=('abcdef','bc','abdeg','abcdg','bcfg','acdfg','acdefg','abc','abcdefg','abcdfg')
    shape={'a':(0,1),'b':(1,.5),'c':(1,-.5),'d':(0,-1),'e':(-1,-.5),'f':(-1,.5),'g':(0,0)}
    for key in mapping[int(number)]:
        x,y=shape[key]
        w,h=base['size'][:2]
        yield dict(form='box',pos=[w*x*.28,h*y*.35,.0021],quat=[0,0,0,1],
                   size=[.006,h*.33,.0001] if x else [w*.58,.006,.0001],color=[.23,.13,.08])


def geometry(run,info,meta):
    from pxr import Usd
    stage=Usd.Stage.Open(str(run/'construction.usdc'))
    labels=info['labels']
    rows=info['station']['robot_rows']
    lab={o['id']:o['label'] for o in meta['layout']['objects']}
    for s in info['shapes']:
        name=s['path'].split('/')[-2]
        idx=0 if name=='Worktop' else 1+labels.index(name)
        color=s['color']
        if name=='Worktop':
            color=[.94,.92,.88]
        if '_card_root' in name:
            for g in glyph(lab[name[:-5]].strip()[-1],s):
                yield idx,*primitive(g),g['color']
        yield idx,*primitive(s),color
    for j,name in enumerate(rows):
        prim=stage.GetPrimAtPath('/World/E000/'+name+'/CAD')
        v,f=cad(prim,.0015 if j<4 else .003)
        color=(.135,.18,.22) if j not in (5,6,10,11) else (.84,.88,.93)
        if j<4:
            color=(.16,.22,.28)
        yield 1+len(labels)+j,v,f,color


def undistort_grid(cam,w,h):
    # Map each distorted output pixel back to a rectilinear rendered pixel.
    v,u=np.indices((h,w))
    k=np.asarray(cam['K'])
    scale=w/640
    center=k[:2,2]*scale
    focal=k.diagonal()[:2]*scale
    target=(np.c_[u.ravel(),v.ravel()]-center)/focal
    ray=target.copy()
    for _ in range(7):
        ray+=target-distort(ray,cam['distortion'])
    margin=48
    x,y=np.rint(ray*focal+center+margin).astype(int).T
    if x.min()<0 or x.max()>=w+2*margin or y.min()<0 or y.max()>=h+2*margin:
        raise ValueError('Distortion exceeds overscan margin')
    return (np.r_[focal,center+margin],(x+y*(w+2*margin)).reshape(h,w),margin)


class Review:
    keys=['topdown','wrist_left','wrist_right']

    def __init__(self,run,meta):
        self.info=info=load(run/'construction.json')
        with np.load(run/'states.npz') as z:
            self.bodies=np.concatenate([z['pose'],z['robot']],axis=1)
        vertices,tri,colors=[],[],[]
        offset=0
        groups={}
        for idx,v,f,col in geometry(run,info,meta):
            groups.setdefault(idx,[]).append((v,f,col))
        self.parts=[]
        for i in sorted(groups):
            start=offset
            for v,f,col in groups[i]:
                vertices.append(v)
                tri.append(f+offset)
                colors.append(np.tile(col,(len(f),1)))
                offset+=len(v)
            self.parts.append((i-1,slice(start,offset)))
        self.v=np.ascontiguousarray(np.vstack(vertices),np.float32)
        self.faces=np.ascontiguousarray(np.vstack(tri),np.int32)
        self.colors=np.ascontiguousarray(np.vstack(colors)*255,np.uint8)
        self.mappings=[undistort_grid(meta['intrinsics'][key],640,360) for key in self.keys]
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'view.so'
            subprocess.run(['g++','-O3','-std=c++17','-fPIC','-shared',str(PKG/'raster.cpp'),'-o',str(path)],check=True)
            lib=ct.CDLL(str(path))
            self.frame=lib.frame
            self.shadow=lib.shadow
            self.shade=lib.shade
            self.shadow.restype=self.shade.restype=None
            self.shadow.argtypes=[ct.c_int]*2+[ct.c_void_p]*3
            self.shade.argtypes=[ct.c_int]*2+[ct.c_void_p]*4
            self.frame.restype=None
            self.frame.argtypes=[ct.c_int]*4+[ct.c_void_p]*6

    def images(self,i):
        p=self.bodies[i]
        R=Rotation.from_quat(p[:,3:]).as_matrix().astype('f')
        v=self.v.copy()
        for j,k in self.parts:
            if j>=0:
                v[k]=self.v[k]@R[j].T+p[j,:3]
        shadow=np.zeros((464,736),'f')
        self.shadow(len(v),len(self.faces),v.ctypes.data,self.faces.ctypes.data,shadow.ctypes.data)
        for k,(intrinsic,uv,margin) in enumerate(self.mappings):
            if k==0:
                c=self.info['calibration']['camera']
                view=np.c_[c['R'],c['t']]
            else:
                j=len(self.info['labels'])+(8 if k==1 else 13)
                view=np.c_[R[j].T,-R[j].T@p[j,:3]]
            cam=np.ascontiguousarray(np.r_[view.ravel(),intrinsic],np.float32)
            w,h=640+margin*2,360+margin*2
            img=np.full((h,w,3),[71,87,104],dtype='u1')
            depth=np.zeros((h,w),'f')
            self.frame(w,h,len(v),len(self.faces),*[a.ctypes.data for a in (v,self.faces,self.colors,cam,img,depth)])
            self.shade(w,h,*[a.ctypes.data for a in (cam,img,depth,shadow)])
            yield img.reshape(-1,3)[uv]
