"""Frame-locked RTX inspection. Only the cameras have cuts, every prop follows its raw simulated state."""
from common import *
from pxr import Usd,UsdGeom as G,Sdf,Gf
from PIL import Image
import subprocess,time
KEYS=[0,70,120,125,148,165,180,200,225,256,300,350,394,420,424,439,458,486,510,535,548,555,568,575,585,593,610,650,680,715,731,755,780,800,825,840,855,875,886,891,898,906,914,920,931,949,968,983]
CUTS=[
    (0,(.892,.433,.248),(-.27,-.435,.154),.94),
    (155,(.735,.362,.229),(-.32,-.645,.185),1.14),
    (193,(.590,.311,.190),(-.225,-.591,.148),1.09),
    (328,(.287,.337,.103),(.112,-.343,.121),.93),
    (449,(.461,.326,.136),(-.094,-.43,.134),1.08),
    (491,(.524,.327,.128),(-.34,-.205,.090),.76),
    (616,(.586,.306,.185),(-.215,-.554,.215),1.25),
    (649,(.802,.234,.097),(-.181,-.321,.113),.92),
    (763,(.681,.270,.264),(-.14,-.536,.196),1.17),
    (829,(.532,.320,.283),(-.316,-.214,.098),.85),
    (945,(.560,.315,.164),(-.042,-.535,.096),1.23)]
def active(i):return 0 if 304<=i<615 else 1
def look(eye,aim):
    return Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye),Gf.Vec3d(*aim),Gf.Vec3d(0.,0.,1.)).GetInverse()
def capture(app,folder,preview=False,keys=None):
    import omni.usd,omni.replicator.core as rep,carb
    carb.settings.get_settings().set_bool('/physics/updateToUsd',True)
    ctx=omni.usd.get_context()
    if not ctx.open_stage(str(folder/'replay.usdc')):raise OSError(folder)
    for _ in range(8):app.update()
    st=ctx.get_stage();st.SetEditTarget(st.GetSessionLayer())
    n=int(st.GetEndTimeCode())+1
    assert n>=984 and st.GetTimeCodesPerSecond()==30
    wrist=[G.Xformable(st.GetPrimAtPath('/World/YAM/'+s+'/camera'))for s in ('left','right')]
    flip=Gf.Matrix4d(1.,0.,0.,0.,0.,-1.,0.,0.,0.,0.,-1.,0.,0.,0.,0.,1.)
    tracks=[flip*wrist[active(i)].ComputeLocalToWorldTransform(Usd.TimeCode(i))for i in range(984)]
    ops={}
    for name in ['Wrist','Profile']:
        cam=G.Camera.Define(st,'/World/'+name)
        cam.CreateClippingRangeAttr((.002,25.))
        cam.CreateHorizontalApertureAttr(32.);cam.CreateVerticalApertureAttr(18.)
        cam.CreateFocalLengthAttr(16.5 if name=='Wrist' else 31.)
        ops[name]=cam.AddTransformOp()
    attrcam=G.Camera.Get(st,'/World/Profile').GetFocalLengthAttr()
    attrs=[a for p in st.Traverse()for a in p.GetAttributes()if a.GetNumTimeSamples()==n and a.GetName().startswith('xformOp:')]
    assert len(attrs)>35 and st.GetPrimAtPath('/World/YAM').IsActive()
    rp={};rgb={};enc={}
    specs={'top':('Registered',960,540),'wide':('Wide',1280,720),'wrist':('Wrist',960,540),'profile':('Profile',1280,720)}
    if keys:specs={k:specs[k]for k in keys}
    snaps=folder/'frames';snaps.mkdir(exist_ok=True)
    rep.orchestrator.set_capture_on_play(False)
    start=time.monotonic()
    try:
        for key,(name,w,h) in specs.items():
            rp[key]=rep.create.render_product('/World/'+name,(w,h))
            rgb[key]=rep.AnnotatorRegistry.get_annotator('rgb')
            rgb[key].attach([rp[key]])
            if not preview:
                enc[key]=subprocess.Popen(['ffmpeg','-loglevel','error','-filter_threads','1','-y','-f','rawvideo','-pix_fmt','rgb24','-s',f'{w}x{h}','-r','30','-i','-','-c:v','libx264','-threads','1','-crf','15','-g','30','-preset','veryfast','-pix_fmt','yuv420p','-movflags','+faststart',str(folder/(key+'.tmp.mp4'))],stdin=subprocess.PIPE)
        shot=None
        for i in (KEYS if preview else range(984)):
            if i==0:state={a:[a.Get(Usd.TimeCode(j))for j in range(984)]for a in attrs}
            cut,aim,offset,aspect=next(x for x in reversed(CUTS)if i>=x[0])
            with Sdf.ChangeBlock():
                ops['Wrist'].Set(tracks[i])
                if cut!=shot:
                    ops['Profile'].Set(look(np.array(aim)+offset,aim))
                    attrcam.Set(32./aspect)
                for a in attrs:a.Set(state[a][i])
            nsteps=8 if i==0 else 3 if cut!=shot or preview or i in (304,615) else 1
            shot=cut
            for _ in range(nsteps):rep.orchestrator.step(delta_time=0.,rt_subframes=2,pause_timeline=True)
            for key,(name,w,h) in specs.items():
                im=np.ascontiguousarray(np.asarray(rgb[key].get_data())[:,:,:3])
                assert im.shape==(h,w,3),(key,im.shape)
                if i in KEYS:
                    assert im.std()>1.,(key,i,float(im.std()))
                    Image.fromarray(im).save(snaps/(key+'_%04d.jpg'%i),quality=96)
                if key in enc:enc[key].stdin.write(im.tobytes())
            if i in KEYS:print('RTX',i,round(time.monotonic()-start,2),flush=True)
    finally:
        for key,e in enc.items():
            e.stdin.close();assert e.wait()==0
        # This is the last operation in its own Kit process. Keep the four
        # annotators alive until app.close(), which releases their shared graph.
        # Destroying each product in turn invalidates the other nodes in Kit 5.
        global _active_views
        _active_views=(rp,rgb)
    for key in enc:(folder/(key+'.tmp.mp4')).replace(folder/(key+'.mp4'))
    print('DONE RTX',list(specs),flush=True)
