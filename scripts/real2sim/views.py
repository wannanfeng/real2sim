"""Read-only Isaac RTX views. Cuts, stabilization and camera selection are for visualization only."""
from common import *
from pxr import Usd,UsdGeom as G, Sdf,Gf
from PIL import Image
import subprocess
from scipy.ndimage import gaussian_filter1d
CUTS=[(0,1,1),(159,2,1),(207,0,0),(252,2,1)]
KEYS=[0,40,85,102,105,108,112,119,123,136,140,146,156,170,185,189,193,214,226,232,239,247,263,275,278,283,295,309,380,399]
def active(n):
    return next((i,j)for k,i,j in reversed(CUTS) if n>=k)
def look(eye,aim):
    return Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye),Gf.Vec3d(*aim),Gf.Vec3d(0.,0.,1.)).GetInverse()
def capture(app,folder,key,start=0,end=None,preview=False):
    import omni.usd,omni.replicator.core as rep,carb
    carb.settings.get_settings().set_bool('/physics/updateToUsd',True)
    src=folder/'replay.usdc';ctx=omni.usd.get_context()
    if not ctx.open_stage(str(src)):raise OSError(src)
    for _ in range(6):app.update()
    st=ctx.get_stage();st.SetEditTarget(st.GetSessionLayer())
    n=int(st.GetEndTimeCode())+1
    if end is None:end=n
    assert 0<=start<end<=n and st.GetTimeCodesPerSecond()==30
    ts=[i for i in KEYS if start<=i<end] if preview else range(start,end)
    name={'top':'Registered','wide':'Wide'}.get(key,'Inspect')
    path='/World/'+name
    moving=name=='Inspect'
    if moving:
        cam=G.Camera.Define(st,path)
        cam.CreateClippingRangeAttr((.002,25.))
        f,a=(15.,32.) if key=='wrist' else (28.,20.)
        cam.CreateFocalLengthAttr(f);cam.CreateHorizontalApertureAttr(a);cam.CreateVerticalApertureAttr(a*9/16)
        op=cam.AddTransformOp()
        anchors=np.array(load(folder/'config.json')['layout'])[:3,:3]*.001
        wrist=[G.Xformable(st.GetPrimAtPath('/World/YAM/'+s+'/camera')) for s in ('left','right')]
        flip=Gf.Matrix4d(1.,0.,0.,0.,0.,-1.,0.,0.,0.,0.,-1.,0.,0.,0.,0.,1.)
        track={}
        for i in ts:
            obj,j=active(i)
            if key=='wrist':
                track[i]=flip*wrist[j].ComputeLocalToWorldTransform(Usd.TimeCode(i))
            elif key=='profile':
                aim=anchors[obj].copy()
                aim[2]=.04
                offset=np.array([-.088,-.210,.075])
                track[i]=look(aim+offset,aim)
            else:raise ValueError(key)
    attrs=[a for p in st.Traverse() for a in p.GetAttributes() if a.GetNumTimeSamples()==n and (a.GetName().startswith('xformOp:') or a.GetName()=='points')]
    states={i:[a.Get(Usd.TimeCode(i))for a in attrs]for i in ts}
    assert (len(attrs)>35 or n==1) and st.GetPrimAtPath('/World/YAM').IsActive()
    rp=rep.create.render_product(path,(1280,720))
    rgb=rep.AnnotatorRegistry.get_annotator('rgb')
    rgb.attach([rp]);rep.orchestrator.set_capture_on_play(False)
    tmp=folder/(key+'.tmp.mp4');snaps=folder/'frames';snaps.mkdir(exist_ok=True)
    enc=None
    if not preview:enc=subprocess.Popen(['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1280x720','-r','30','-i','-','-c:v','libx264','-threads','4','-crf','15','-g','15','-preset','veryfast','-pix_fmt','yuv420p','-movflags','+faststart',str(tmp)],stdin=subprocess.PIPE)
    try:
        for i in ts:
            with Sdf.ChangeBlock():
                if moving:op.Set(track[i])
                for a,v in zip(attrs,states[i]):a.Set(v)
            warm=6 if i==ts[0] else 2 if preview or (moving and i in [a for a,_,_ in CUTS]) else 0
            for _ in range(1+warm):rep.orchestrator.step(delta_time=0.,rt_subframes=2,pause_timeline=True)
            im=np.ascontiguousarray(np.asarray(rgb.get_data())[:,:,:3])
            assert im.shape==(720,1280,3)
            if i in KEYS or i==start:
                assert im.std()>3
                Image.fromarray(im).save(snaps/(key+'_%04d.jpg'%i),quality=96)
                print('RTX',folder.name,key,i,flush=True)
            if enc:enc.stdin.write(im.tobytes())
    finally:
        if enc:enc.stdin.close();assert enc.wait()==0
        rgb.detach([rp.path]);rp.destroy()
    if enc:tmp.replace(folder/(key+'.mp4'))
    print('DONE',folder.name,key,flush=True)
