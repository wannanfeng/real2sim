"""Frame-accurate multi-view RTX rendering of a solved PhysX replay. No physics is run here."""
from pathlib import Path
import json,os,subprocess,time
import numpy as np

def segments(task,ep):
    from experiments.io import ROOT,load
    if task==17:
        windows=load(ROOT/"examples/study17/packets"/str(ep)/'anchors.json')["windows"]
        out=[]
        for i,w in enumerate(windows):
            start=0 if i==0 else (windows[i-1]['peak_frame']+w['peak_frame'])//2
            if i==0 or out[-1][1:]!=[w["button"],w["side"]]:out.append([start,w['button'],w['side']])
        return out
    if task==5:
        return [[0,0,1],[155,0,1],[193,0,1],[304,1,0],[449,1,0],[491,1,0],[615,2,1],[650,2,1],[763,2,1],[829,2,1],[945,2,1]]
    return [[0,2,1],[186,0,0],[265,1,1],[320,0,0],[392,1,1],[443,2,0],[494,3,1],[522,2,0],
            [549,3,1],[598,3,0],[665,4,1],[701,3,0],[732,4,1],[786,4,0],[843,5,1],[993,7,0],
            [1092,6,1],[1147,7,0],[1186,6,1],[1250,7,0]]

def capture(app,job):
    import omni.usd,omni.replicator.core as rep,carb
    from pxr import Usd,UsdGeom as G,Sdf,Gf
    from PIL import Image
    from experiments.io import sha,load
    from scipy.ndimage import gaussian_filter1d
    task,ep=job["task"],job["episode"]
    folder=Path(job['out'])
    run=Path(job['run'])
    folder.mkdir(exist_ok=True,parents=True)
    ctx=omni.usd.get_context()
    src=run/'replay.usdc'
    if sha(src)!=job["sha256"]:raise ValueError("Changed USD")
    if not ctx.open_stage(str(src)):raise RuntimeError("Cannot open stage")
    for _ in range(8):app.update()
    st=ctx.get_stage()
    st.SetEditTarget(st.GetSessionLayer())
    n=int(st.GetEndTimeCode())+1
    z=np.load(run/'states.npz')
    assert n==len(z['q']) and st.GetTimeCodesPerSecond()==30
    cuts=segments(task,ep)
    def active(i):return next(k for k in reversed(cuts) if i>=k[0])
    def look(eye,aim):
        return Gf.Matrix4d().SetLookAt(Gf.Vec3d(*map(float,eye)),Gf.Vec3d(*map(float,aim)),Gf.Vec3d(0.,0.,1.)).GetInverse()
    robot=[G.Xformable(st.GetPrimAtPath('/World/YAM/'+s+'/camera'))for s in ('left','right')]
    flip=Gf.Matrix4d(1.,0.,0.,0.,0.,-1.,0.,0.,0.,0.,-1.,0.,0.,0.,0.,1.)
    tracks=[flip*robot[active(i)[2]].ComputeLocalToWorldTransform(Usd.TimeCode(i)) for i in range(n)]
    centers=gaussian_filter1d(z["pose"][:,:,:3].astype(float),2.2,axis=0)
    h=load(run/"environment.json")["table_mm"]*.001
    if task==17:buttons=np.array(load(run/'config.json')['layout'])[:3,:3]*.001
    def profile(i):
        cut,obj,j=active(i)
        if task==17:
            aim=buttons[obj].copy()
            aim[2]+=.048
            off=np.array([-.123 if j else .117,-.217,.074])
            return look(aim+off,aim),36.
        if task==39:
            aim=centers[i,obj].copy()
            if obj>=5:
                aim[2]=max(.044,aim[2]-.025)
                off=np.array([-.145 if j else .13,.38,.19+np.clip((.18-aim[2])*1.8,0.,.29)])
            else:
                aim[2]=max(.062,aim[2]+.03)
                off=np.array([.29 if j else -.27,.32,.315])
            return look(aim+off,aim),32.
        data=[((.890,.433,.26),(-.27,-.435,.154),.94),((.735,.362,.229),(-.32,-.645,.185),1.14),
          ((.59,.311,.19),(-.225,-.591,.148),1.09),((.287,.337,.103),(.112,-.343,.121),.93),
          ((.461,.326,.136),(-.094,-.43,.134),1.08),((.524,.327,.128),(-.34,-.205,.090),.76),
          ((.586,.306,.185),(-.215,-.554,.215),1.25),((.802,.234,.097),(-.181,-.321,.113),.92),
          ((.681,.270,.264),(-.14,-.536,.196),1.17),((.532,.320,.283),(-.316,-.214,.098),.85),
          ((.560,.315,.164),(-.042,-.535,.096),1.23)]
        aim,off,f=data[[v[0] for v in cuts].index(cut)]
        aim=np.array(aim)+[0,0,h]
        return look(aim+off,aim),32./f
    ops={}
    for name in ["Wrist","Profile"]:
        cam=G.Camera.Define(st,"/World/"+name)
        cam.CreateClippingRangeAttr((.002,25.));cam.CreateHorizontalApertureAttr(32.);cam.CreateVerticalApertureAttr(18.)
        cam.CreateFocalLengthAttr(15. if name=='Wrist' else 32.)
        ops[name]=cam.AddTransformOp()
    focal=G.Camera.Get(st,'/World/Profile').GetFocalLengthAttr()
    attrs=[a for p in st.Traverse()for a in p.GetAttributes()if a.GetNumTimeSamples()==n and
           (a.GetName().startswith('xformOp:') or a.GetName()=='points')]
    assert len(attrs)>35 and st.GetPrimAtPath('/World/YAM').IsActive()
    start,end=job.get("start",0),job.get("end",n)
    assert 0<=start<end<=n
    step=job.get('step',1)
    times=range(start,end,step)
    values=[[a.Get(Usd.TimeCode(i)) for a in attrs] for i in times]
    dest=(folder/'frames')
    dest.mkdir(exist_ok=True)
    spec={'top':('Registered',960,540),'wide':('Wide',960,540),'wrist':('Wrist',960,540),'profile':('Profile',960,540)}
    spec={k:v for k,v in spec.items() if k in job.get("views",spec)}
    rp={};rgb={};enc={}
    rep.orchestrator.set_capture_on_play(False)
    def metadata():
        return dict(**job,cuts=cuts,fps=30/step,frames=len(times),first=start,last=times[-1],clock="original")
    (folder/'manifest.json').write_text(json.dumps(metadata(),indent=2))
    try:
        for k,(name,w,height) in spec.items():
            rp[k]=rep.create.render_product('/World/'+name,(w,height))
            rgb[k]=rep.AnnotatorRegistry.get_annotator('rgb');rgb[k].attach([rp[k]])
            enc[k]=subprocess.Popen(['ffmpeg','-nostdin','-loglevel','error','-filter_threads','1','-y','-f','rawvideo',
                '-pix_fmt','rgb24','-s',f'{w}x{height}','-r',str(30/step),'-i','-','-c:v','libx264','-threads','1','-crf','15','-g','30',
                '-preset','veryfast','-pix_fmt','yuv420p','-movflags','+faststart',str(folder/(k+'.tmp.mp4'))],stdin=subprocess.PIPE)
        stamp=time.monotonic()
        for idx,i in enumerate(times):
            eye,fl=profile(i)
            with Sdf.ChangeBlock():
                ops['Wrist'].Set(tracks[i]);ops['Profile'].Set(eye);focal.Set(fl)
                for a,v in zip(attrs,values[idx]):a.Set(v)
            warm=7 if not idx else (3 if active(i)[0]!=active(times[idx-1])[0] else 1)
            for _ in range(warm):rep.orchestrator.step(delta_time=0.,rt_subframes=2,pause_timeline=True)
            save=idx%30==0 or idx==len(times)-1 or i in job.get('snaps',[])
            for key,(name,w,height) in spec.items():
                im=np.ascontiguousarray(np.asarray(rgb[key].get_data())[:,:,:3])
                assert im.shape==(height,w,3)
                if save:
                    if im.std()<1:raise ValueError("Empty view "+key)
                    Image.fromarray(im).save(dest/(key+'_%04d.jpg'%i),quality=97)
                enc[key].stdin.write(im.tobytes())
            if save:print("RTX",i,"of",times[-1],round(time.monotonic()-stamp,2),flush=True)
    finally:
        for e in enc.values():e.stdin.close()
        assert all(e.wait()==0 for e in enc.values())
        global _products
        _products=(rgb,rp)
    for key in spec:(folder/(key+'.tmp.mp4')).replace(folder/(key+'.mp4'))
    print('RENDERED',len(times),flush=True)
