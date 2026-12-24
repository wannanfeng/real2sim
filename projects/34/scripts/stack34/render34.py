"""The visual stage is derived solely from the integrated physics states and YAM FK."""
from common import *
from geometry import mesh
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
            frames[name]=mats(p[:,10+j*2+k])@np.linalg.inv(nominal)@frames[name]
    s.robot(q,frames,files)
    for i,name in enumerate(NAMES):
        if i>=10:continue
        path='/World/Objects/'+name
        s.animation(path,mats(p[:,i]))
        v,t,c=mesh(i);v=(v*.001).astype('f4')
        m=G.Mesh.Define(st,path+'/surface')
        m.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(t),3,'i4')))
        m.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(np.ascontiguousarray(t.flatten(),dtype='i4')))
        m.CreateDoubleSidedAttr(True);m.CreateSubdivisionSchemeAttr('none')
        m.CreateDisplayColorAttr(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray((c/255.)**2.1,dtype='f4')))
        G.PrimvarsAPI(m.GetPrim()).GetPrimvar('displayColor').SetInterpolation('vertex')
        m.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(v))
        m.CreateExtentAttr([Gf.Vec3f(*v.min(0).tolist()),Gf.Vec3f(*v.max(0).tolist())])
    C=load(J/'station.json')
    for key in ['Registered','Wide']:
        cam=G.Camera.Define(st,'/World/'+key)
        if key=='Registered':
            K=np.asarray(C['topdown_K']);E=load(J/'camera.json');A=np.asarray(E['R'])
            t=-A@np.asarray(E['eye_mm'])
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

KEYS=[0,152,184,225,262,304,360,390,472,516,534,574,605,710,719,750,770,910,925,940,973,1036,1066,1107,1151,1219,1257,1329,1341,1378,1406,1425,1475,1512,1540,1648,1662,1686,1705,1740]
def capture(app,folder,preview=False,angles=None):
    from PIL import Image
    import omni.usd,omni.replicator.core as rep,carb
    from pxr import Sdf
    import subprocess,time
    folder=Path(folder);src=folder/'replay.usdc'
    carb.settings.get_settings().set_bool('/physics/updateToUsd',True)
    ctx=omni.usd.get_context()
    if not ctx.open_stage(str(src)):raise OSError(src)
    for _ in range(8):app.update()
    st=ctx.get_stage();st.SetEditTarget(st.GetSessionLayer())
    count=int(st.GetEndTimeCode())+1
    frames=[n for n in KEYS if n<count] if preview else range(count)
    attrs=[a for p in st.Traverse() for a in p.GetAttributes() if a.GetNumTimeSamples()==count and a.GetName().startswith('xformOp:')]
    states={i:[a.Get(Usd.TimeCode(i))for a in attrs]for i in frames}
    print('STAGE',count,len(attrs),flush=True);assert len(attrs)>=50
    def eye(name,xyz,target,fov):
        c=G.Camera.Define(st,'/World/'+name)
        c.CreateClippingRangeAttr((.002,25.));c.CreateFocalLengthAttr(25.)
        c.CreateHorizontalApertureAttr(25*fov);c.CreateVerticalApertureAttr(25*fov*9./16.)
        c.AddTransformOp().Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(*xyz),Gf.Vec3d(*target),Gf.Vec3d(0,0,1)).GetInverse())
    eye('Side',(.603,-.115,.164),(.607,.275,.043),.81)
    eye('High',(.61,.457,.48),(.61,.262,.02),.705)
    # Independent fixed close cameras, selected by event. The high-angle view stays on the board.
    eyes={}
    cuts=[(0,(.696,.477,.04)),(218,(.691,.360,.051)),(244,(.610,.266,.043)),(318,(1.087,.495,.031)),(386,(.343,.355,.044)),(532,(.427,.352,.045)),(597,(.606,.268,.043)),(969,(.616,.450,.042)),(1127,(.625,.26,.043)),(1433,(.53,.17,.035)),(1530,(.609,.268,.043))]
    def profile(n):
        c=next(x for f,x in reversed(cuts) if n>=f)
        eye=(c[0]+.25,c[1]-.22,c[2]+.18) if 386<=n<597 else (c[0]-.01,c[1]-.38,c[2]+.13)
        return Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye),Gf.Vec3d(*c),Gf.Vec3d(0,0,1)).GetInverse()
    op=G.Xformable(st.GetPrimAtPath('/World/Side')).GetOrderedXformOps()[0]
    eyes['side']=(op,{n:profile(n) for n in frames})
    flip=Gf.Matrix4d(1.,0.,0.,0.,0.,-1.,0.,0.,0.,0.,-1.,0.,0.,0.,0.,1.)
    for key in ['L','R']:
        cam=G.Camera.Define(st,'/World/'+key)
        cam.CreateClippingRangeAttr((.005,25.));cam.CreateFocalLengthAttr(15.)
        cam.CreateHorizontalApertureAttr(29.2);cam.CreateVerticalApertureAttr(29.2*9./16.)
        op=cam.AddTransformOp()
        src=G.Xformable(st.GetPrimAtPath('/World/YAM/'+('left' if key=='L' else 'right')+'/camera'))
        eyes[key]=(op,{n:flip*src.ComputeLocalToWorldTransform(Usd.TimeCode(n))for n in frames})
    products={'wide':('Wide',960,540),'top':('Registered',640,360),'side':('Side',960,540),'high':('High',960,540),'wl':('L',512,288),'wr':('R',512,288)}
    outputs={};rep.orchestrator.set_capture_on_play(False)
    snaps=folder/'frames';snaps.mkdir(exist_ok=True)
    if angles:products={k:products[k] for k in angles}
    started=time.monotonic()
    try:
        for key,(name,w,h) in products.items():
            rp=rep.create.render_product('/World/'+name,(w,h))
            an=rep.AnnotatorRegistry.get_annotator('rgb',do_array_copy=True)
            an.attach([rp]);enc=None
            if not preview:
                enc=subprocess.Popen(['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s',f'{w}x{h}','-r','30','-i','-','-threads','1','-c:v','libx264','-crf','15','-g','15','-preset','veryfast','-pix_fmt','yuv420p','-movflags','+faststart',str(folder/(key+'.part.mp4'))],stdin=subprocess.PIPE)
            outputs[key]=(rp,an,enc,w,h)
        for n in frames:
            with Sdf.ChangeBlock():
                for a,m in zip(attrs,states[n]):a.Set(m)
                for op,m in eyes.values():op.Set(m[n])
            for _ in range(6 if n==0 else 2 if preview else 1):
                rep.orchestrator.step(delta_time=0.,rt_subframes=2,pause_timeline=True)
            for key,(rp,an,enc,w,h) in outputs.items():
                img=np.ascontiguousarray(np.asarray(an.get_data())[:,:,:3])
                assert img.shape==(h,w,3),(key,img.shape)
                if n in KEYS:
                    Image.fromarray(img).save(snaps/f'{key}_{n:04}.jpg',quality=95)
                    if img.std()<=2:print('OCCLUDED',key,n,img.std(),flush=True)
                if enc:enc.stdin.write(img.tobytes())
            if n in KEYS or n%100==0:print('RTX',folder.name,n,round(time.monotonic()-started,2),flush=True)
    finally:
        for k,(rp,an,enc,w,h) in outputs.items():
            if enc:enc.stdin.close();assert enc.wait()==0
        # All encoders must close first. A shared graph may already be deactivated by Kit.
        for k,(rp,an,enc,w,h) in outputs.items():
            try:an.detach([rp.path])
            except TypeError as exc:
                if 'Invalid NodeObj' not in str(exc):raise
                print('Replicator graph already detached',k,flush=True)
        for rp,an,enc,w,h in outputs.values():rp.destroy()
        carb.settings.get_settings().set_bool('/physics/updateToUsd',False)
    if not preview:
        for k in products:(folder/(k+'.part.mp4')).replace(folder/(k+'.mp4'))
