"""Independent visual reconstruction from unfiltered PhysX states."""
from base39 import *
from geometry39 import geo,links,segment_ids
from studio39 import Scene
from pxr import Usd,UsdGeom as G,Gf,Vt
from arm21 import BASES,TRAVEL,robot
import sys
def mats(p):
    a=np.tile(np.eye(4),(len(p),1,1));a[:,:3,3]=p[:,:3]
    a[:,:3,:3]=Rot.from_quat(p[:,3:]).as_matrix()
    return a
def flex(p,i):
    # World-space skinning: each vertex rigidly follows its physical strip
    # segment. The original triangle topology spans neighboring sections.
    v=geo(i)[0]*.001
    out=np.empty((len(p),len(v),3),'f4')
    keep=np.ones(len(v),bool)
    for idx,(s,j,l,r,m) in zip(segment_ids(i),links(i)):
        mask=(s*v[:,0]>s*l*.001)&(s*v[:,0]<=s*r*.001+1e-10)
        M=mats(p[:,idx])
        out[:,mask]=(v[mask]-[m*.001,0.,0.])@M[:,:3,:3].transpose(0,2,1)+M[:,None,:3,3]
        keep[mask]=False
    M=mats(p[:,i])
    out[:,keep]=v[keep]@M[:,:3,:3].transpose(0,2,1)+M[:,None,:3,3]
    return out
def export(folder):
    folder=Path(folder)
    s=Scene();st=s.stage
    z=np.load(folder/'states.npz');p=z['pose'];q=z['q']
    cfg=load(folder/'recipe.json')['params']
    st.SetEndTimeCode(len(p)-1)
    s.studio()
    for prim in st.GetPrimAtPath('/World/Lab').GetChildren():
        key=prim.GetName();o=prim.GetAttribute('xformOp:translate')
        if key.startswith(('Worktop','Bench','Edge','Post')):
            x,y,z0=o.Get();o.Set(Gf.Vec3d(.6+(x-.6)*1194/1200,y*610/650,z0))
            if key.startswith(('Worktop','Bench')):
                attr=prim.GetAttribute('xformOp:scale');x,y,z0=attr.Get()
                attr.Set(Gf.Vec3f(x*1194/1200,y*610/650,z0))
        if key.startswith(('Plate','Bolt')):
            j=int(key[5] if key.startswith('Plate') else key[4]);x,y,h=np.array(BASES[j])+cfg['offset'][j]
            if key.startswith('Bolt'):
                _,k,l=key.split('_');x+=(int(k)*2-1)*.09;y+=(int(l)*2-1)*.033
            o.Set(Gf.Vec3d(float(x),float(y),.001 if key.startswith('Bolt') else -.003))
        if key=='BaseRail':o.Set(Gf.Vec3d(.6,-.05,-.027))
    frames,files,T=robot(q,np.array(BASES)+cfg['offset'])
    for j,side in enumerate(['left','right']):
        np.testing.assert_allclose(T[side],z['tcp'][:,j],atol=1e-6)
        for k,finger in enumerate(['left','right']):
            nominal=T[side].copy()
            nominal[:,:3,3]+=(-1 if k==0 else 1)*(q[:,7*j+6,None]*TRAVEL+.0027)*nominal[:,:3,0]-.013*nominal[:,:3,2]
            name=side+'_tip_'+finger
            frames[name]=mats(p[:,11+j*2+k])@np.linalg.inv(nominal)@frames[name]
    s.robot(q,frames,files)
    for i,name in enumerate(NAMES):
        v,t,c=geo(i);path='/World/Objects/'+name
        s.animation(path,mats(p[:,i]))
        mesh=G.Mesh.Define(st,path+'/solid')
        mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(t),3,'i4')))
        mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(t.astype('i4').ravel()))
        mesh.CreateDoubleSidedAttr(True);mesh.CreateSubdivisionSchemeAttr('none')
        mesh.CreateDisplayColorPrimvar(G.Tokens.vertex).Set(Vt.Vec3fArray.FromNumpy(((c/255.)**2.1).astype('f4')))
        if 5<=i<=7:
            # Rigid case motion shares the same Xform update path as the fingers.
            # Only relative strap deformation is sampled through the mesh buffer.
            world=flex(p,i)
            pose=mats(p[:,i])
            allv=np.ascontiguousarray((world-pose[:,None,:3,3])@pose[:,:3,:3],dtype='f4')
            for n,pts in enumerate(allv):
                restored=pts@pose[n,:3,:3].T+pose[n,:3,3]
                if np.max(np.abs(restored-world[n]))>2.e-7:
                    raise ValueError("Watch export changed world geometry")
                mesh.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(pts),n)
            bounds=allv.reshape(-1,3)
        else:
            bounds=v*.001;mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(bounds.astype('f4')))
        mesh.CreateExtentAttr([Gf.Vec3f(*k.tolist())for k in (bounds.min(0)-.001,bounds.max(0)+.001)])
    C=load(J/'station39.json')
    for key in ['Registered','Wide']:
        cam=G.Camera.Define(st,'/World/'+key)
        if key=='Registered':
            K=np.asarray(C['topdown_K']);A=np.asarray(C['desk_cameras']['C']['world_to_camera_R'])
            t=np.asarray(C['desk_cameras']['C']['world_to_camera_t_mm'])
            m=np.eye(4);m[:3,:3]=A.T@np.diag([1.,-1.,-1.]);m[:3,3]=-A.T@t*.001
            cam.AddTransformOp().Set(Gf.Matrix4d(m.T.tolist()))
            cam.CreateFocalLengthAttr(17.)
            cam.CreateHorizontalApertureAttr(float(17.*640/K[0,0]))
            cam.CreateVerticalApertureAttr(float(17.*360/K[1,1]))
            cam.CreateHorizontalApertureOffsetAttr(float(17.*(320-K[0,2])/K[0,0]))
            cam.CreateVerticalApertureOffsetAttr(float(17.*(K[1,2]-180)/K[1,1]))
        else:
            cam.AddTransformOp().Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(.47,-1.31,1.05),Gf.Vec3d(.60,.227,.167),Gf.Vec3d(0.,0.,1.)).GetInverse())
            cam.CreateFocalLengthAttr(21.);cam.CreateHorizontalApertureAttr(21.);cam.CreateVerticalApertureAttr(21.*9/16)
        cam.CreateClippingRangeAttr((.002,25.))
    assert st.GetRootLayer().Export(str(folder/'replay.usdc'))
    print('USD',folder,len(p),flush=True)
if __name__=='__main__':export(sys.argv[1])
