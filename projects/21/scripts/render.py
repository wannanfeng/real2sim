"""Isaac RTX. Only read the integrated poses. No interpolation between video frames."""
from tubes import *
import subprocess,time
from pxr import Usd,UsdGeom as G,Sdf,Gf
from PIL import Image
from render_keys import active,close,KEYS
def capture(app,folder,views=('top','wide','wrist','profile'),preview=False,begin=0,end=None):
    import omni.usd,omni.replicator.core as rep,carb
    carb.settings.get_settings().set_bool('/physics/updateToUsd',True)
    src=folder/'replay.usdc';ctx=omni.usd.get_context()
    if not ctx.open_stage(str(src)):raise OSError(src)
    for _ in range(8):app.update()
    st=ctx.get_stage();st.SetEditTarget(st.GetSessionLayer())
    n=int(st.GetEndTimeCode())+1
    if end is None:end=n
    assert 0<=begin<end<=n and st.GetTimeCodesPerSecond()==30
    ts=[i for i in KEYS if begin<=i<end] if preview else range(begin,end)
    if not ts:raise ValueError('empty render range')
    cam=G.Camera.Define(st,'/World/Wrist')
    cam.CreateClippingRangeAttr((.002,25.))
    cam.CreateFocalLengthAttr(15.);cam.CreateHorizontalApertureAttr(32.);cam.CreateVerticalApertureAttr(18.)
    op=cam.AddTransformOp()
    wrists=[G.Xformable(st.GetPrimAtPath('/World/YAM/'+s+'/camera')) for s in ('left','right')]
    flip=Gf.Matrix4d(1.,0.,0.,0.,0.,-1.,0.,0.,0.,0.,-1.,0.,0.,0.,0.,1.)
    track={i:flip*wrists[active(i)].ComputeLocalToWorldTransform(Usd.TimeCode(i)) for i in ts}
    detail=G.Camera.Define(st,'/World/Detail')
    detail.CreateClippingRangeAttr((.002,25.))
    detail.CreateFocalLengthAttr(27.)
    detail.CreateHorizontalApertureAttr(22.);detail.CreateVerticalApertureAttr(22.*9/16)
    dop=detail.AddTransformOp()
    views0={name:G.Xformable(st.GetPrimAtPath('/World/'+name)).ComputeLocalToWorldTransform(0.) for name in set(close(i)for i in ts)}
    attrs=[a for p in st.Traverse()for a in p.GetAttributes()if a.GetNumTimeSamples()==n and a.GetName().startswith('xformOp:')]
    states={i:[a.Get(Usd.TimeCode(i))for a in attrs]for i in ts}
    assert len(attrs)>35 and st.GetPrimAtPath('/World/YAM').IsActive()
    products={}
    snaps=folder/('preview' if preview else 'frames');snaps.mkdir(exist_ok=True)
    rep.orchestrator.set_capture_on_play(False)
    try:
        for k in views:
            path='/World/'+{'top':'Registered','wide':'Wide','profile':'Detail','wrist':'Wrist'}[k]
            w,h=(960,540) if k in ('profile','wide') else (768,432)
            rp=rep.create.render_product(path,(w,h))
            ann=rep.AnnotatorRegistry.get_annotator('rgb')
            ann.attach([rp])
            tmp=folder/(k+'.tmp.mp4')
            enc=None
            if not preview:
                enc=subprocess.Popen(['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s',f'{w}x{h}','-r','30','-i','-','-c:v','libx264','-threads','1','-crf','15','-g','15','-preset','veryfast','-pix_fmt','yuv420p','-movflags','+faststart',str(tmp)],stdin=subprocess.PIPE)
            products[k]=(rp,ann,w,h,tmp,enc)
        t0=time.monotonic()
        for i in ts:
            with Sdf.ChangeBlock():
                op.Set(track[i]);dop.Set(views0[close(i)])
                for a,v in zip(attrs,states[i]):a.Set(v)
            warm=5 if i==ts[0] else 2 if preview or (i>0 and (active(i)!=active(i-1) or close(i)!=close(i-1))) else 0
            for _ in range(1+warm):rep.orchestrator.step(delta_time=0.,rt_subframes=2,pause_timeline=True)
            for k,(rp,ann,w,h,tmp,enc) in products.items():
                im=np.ascontiguousarray(np.asarray(ann.get_data())[:,:,:3])
                assert im.shape==(h,w,3),(k,im.shape,w,h)
                if i in KEYS or i in (begin,end-1):
                    assert im.std()>3,(k,i)
                    Image.fromarray(im).save(snaps/(k+'_%04d.jpg'%i),quality=96)
                if enc:enc.stdin.write(im.tobytes())
            if i in KEYS or i%60==0:print('RTX',folder.name,i,round(time.monotonic()-t0,2),'s',flush=True)
    finally:
        for k,(rp,ann,w,h,tmp,enc) in products.items():
            if enc:enc.stdin.close()
        for k,(rp,ann,w,h,tmp,enc) in products.items():
            if enc:assert enc.wait()==0
            try:ann.detach([rp.path])
            except TypeError as exc:
                # Kit 5.0 may have already released a shared annotation node.
                if 'Invalid NodeObj' not in str(exc):raise
        for rp,*_ in products.values():rp.destroy()
    if not preview:
        for k,(_,_,_,_,tmp,_) in products.items():tmp.replace(folder/(k+'.mp4'))
    print('RENDERED',folder.name,len(ts),views,flush=True)
