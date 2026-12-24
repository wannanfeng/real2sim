"""The visual stage is derived solely from the integrated physics states and YAM FK."""
from base20 import *
from scipy.spatial.transform import Rotation as Rot
from studio import Scene
from pxr import Usd,UsdGeom as G,Gf,Vt
from arm21 import BASES,TRAVEL,robot
import sys
def mats(p):
    a=np.tile(np.eye(4),(len(p),1,1));a[:,:3,3]=p[:,:3]
    a[:,:3,:3]=Rot.from_quat(p[:,3:]).as_matrix()
    return a
def export(folder):
    folder=Path(folder)
    s=Scene();st=s.stage
    z=np.load(folder/'states.npz');p=z['pose'];q=z['q']
    cfg=load(folder/'config.json')['params']
    st.SetEndTimeCode(len(p)-1)
    s.studio()
    st.GetPrimAtPath('/World/Looks/Stone/PBR').GetAttribute('inputs:diffuseColor').Set(Gf.Vec3f(.25,.262,.27))
    s.world.SetCustomDataByKey('episode','se3labs/real-robodojo-teleop-500 · ROBODOJO-REAL-20 / 238')
    s.world.SetCustomDataByKey('provenance','Time-sampled YAM and free-body Isaac PhysX 240 Hz, no live dynamics.')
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
            frames[name]=mats(p[:,PAD+j*2+k])@np.linalg.inv(nominal)@frames[name]
    s.robot(q,frames,files)
    for i,name in enumerate(OBJECTS):
        path='/World/Objects/'+name
        s.animation(path,mats(p[:,i]))
        if 2<=i<PLUG:
            points=np.array(load(folder/'config.json')['layout']['wire'])*.001
            segment=G.Capsule.Define(st,path+'/sheath')
            segment.CreateAxisAttr('X');segment.CreateRadiusAttr(cfg['radius_mm']*.001)
            segment.CreateHeightAttr(float(np.linalg.norm(points[i-1]-points[i-2])))
            segment.CreateDisplayColorAttr([Gf.Vec3f(.67,.63,.57)])
            continue
        if i==0:
            from deck20 import face
            face(st,path)
        v,t,c=mesh(i);v=(v*.001).astype('f4')
        m=G.Mesh.Define(st,path+'/surface')
        m.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(t),3,'i4')))
        m.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(np.ascontiguousarray(t.flatten(),dtype='i4')))
        m.CreateDoubleSidedAttr(True);m.CreateSubdivisionSchemeAttr('none')
        colors=np.median(c[t],axis=1)
        if i==0:
            # Vertex colours in the SDK are shared by the slot edges and the surrounding face.
            # Use a uniform shell colour on that face, keeping the recessed metal contacts dark.
            deck=(v[t][:,:,2].min(1)>.0128)&(v[t][:,:,0].max(1)<.072)
            colors[deck]=[236,233,223]
        m.CreateDisplayColorPrimvar(G.Tokens.uniform).Set(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(((colors/255)**2.1)*.91,dtype='f4')))
        m.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(v))
        m.CreateExtentAttr([Gf.Vec3f(*v.min(0).tolist()),Gf.Vec3f(*v.max(0).tolist())])
    if (folder/'probe.npz').is_file():
        probe=np.load(folder/'probe.npz')['rod'][::8]
        v=np.tile(np.eye(4),(len(probe),1,1));v[:,:3,3]=probe
        s.animation('/World/Instrument',v)
        rod=G.Capsule.Define(st,'/World/Instrument/Probe')
        rod.CreateAxisAttr('Z');rod.CreateRadiusAttr(.008);rod.CreateHeightAttr(.048)
        rod.CreateDisplayColorAttr([Gf.Vec3f(.95,.17,.02)])
    C=load(J/'station.json')
    for key in ['Registered','Wide']:
        cam=G.Camera.Define(st,'/World/'+key)
        if key=='Registered':
            K=np.asarray(C['topdown_K']);ext=load(HERE/'camera.json');A=np.asarray(ext['R'])
            t=-A@ext['eye_mm']
            m=np.eye(4);m[:3,:3]=A.T@np.diag([1.,-1.,-1.]);m[:3,3]=-A.T@t*.001
            cam.AddTransformOp().Set(Gf.Matrix4d(m.T.tolist()))
            cam.CreateFocalLengthAttr(17.)
            cam.CreateHorizontalApertureAttr(float(17.*640/K[0,0]))
            cam.CreateVerticalApertureAttr(float(17.*360/K[1,1]))
            cam.CreateHorizontalApertureOffsetAttr(float(17.*(320-K[0,2])/K[0,0]))
            cam.CreateVerticalApertureOffsetAttr(float(17.*(K[1,2]-180)/K[1,1]))
        else:
            cam.AddTransformOp().Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(.31,-1.225,1.235),Gf.Vec3d(.60,.183,.121),Gf.Vec3d(0.,0.,1.)).GetInverse())
            cam.CreateFocalLengthAttr(21.);cam.CreateHorizontalApertureAttr(21.);cam.CreateVerticalApertureAttr(21.*9/16)
        cam.CreateClippingRangeAttr((.002,25.))
    # Separate cameras do not change the stage physics. Perspective views remain fixed within each event.
    for key,eye,aim,focal in [
        ('Bench',(.509,.233,1.45),(.509,.291,0.),25.),
        ('Cable',(.453,.211,1.25),(.453,.234,0.),28.2),
        ('Lift',(1.055,.92,.36),(.961,.48,.053),45.),
        ('Pass',(.66,.88,.415),(.591,.295,.267),50.),
        ('Socket',(.735,.593,.173),(.554,.282,.047),41.),
        ('Detail',(.679,.488,.13),(.548,.276,.041),42.)]:
        cam=G.Camera.Define(st,'/World/'+key)
        cam.AddTransformOp().Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye),Gf.Vec3d(*aim),Gf.Vec3d(0.,0.,1.)).GetInverse())
        cam.CreateFocalLengthAttr(focal);cam.CreateHorizontalApertureAttr(24.);cam.CreateVerticalApertureAttr(24.*9/16)
        cam.CreateClippingRangeAttr((.002,25.))
    assert st.GetRootLayer().Export(str(folder/'replay.usdc'))
    print('USD',folder,len(p),flush=True)
if __name__=='__main__':export(sys.argv[1])
