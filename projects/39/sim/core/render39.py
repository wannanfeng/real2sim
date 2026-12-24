"""Read-only Isaac RTX views. Cuts, stabilization and camera selection are for visualization only."""
from base39 import *
from pxr import Usd,UsdGeom as G, Sdf,Gf
from PIL import Image
import subprocess
from scipy.ndimage import gaussian_filter1d
CUTS=[(0,2,1),(186,0,0),(265,1,1),(320,0,0),(392,1,1),(443,2,0),(494,3,1),(522,2,0),(549,3,1),(598,3,0),(665,4,1),(701,3,0),(732,4,1),(786,4,0),(843,5,1),(993,7,0),(1092,6,1),(1147,7,0),(1186,6,1),(1250,7,0)]
KEYS=[230,370,375,377,380,383,386,390,397,405,411,418,425,430,436,442,448,455,514,537,550,558,589,614,621,627,720,732,735,740,744,750,758,770,784,814,845,917,919,923,936,939,947,965,990,886,905,918,921,924,930,960,977,989,1008,1233,1242,1252,1317,1370,0,87,124,173,242,295,365,423,478,566,626,724,831,861,888,911,953,982,1045,1059,1114,1168,1207,1236,1267,1306,1350,1397,1502,1562]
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
        f,a=(15.,32.) if key in ('wrist','right') else (48.,21.) if key=='orange' else (27.,21.) if key=='blue' else (21.,21.)
        cam.CreateFocalLengthAttr(f);cam.CreateHorizontalApertureAttr(a);cam.CreateVerticalApertureAttr(a*9/16)
        op=cam.AddTransformOp()
        poses=np.load(((folder.parent/'final') if key=='paired' else folder)/'states.npz')['pose'][:,:8,:3]
        centers=gaussian_filter1d(poses.astype(float),2.1,axis=0)
        wrist=[G.Xformable(st.GetPrimAtPath('/World/YAM/'+s+'/camera')) for s in ('left','right')]
        flip=Gf.Matrix4d(1.,0.,0.,0.,0.,-1.,0.,0.,0.,0.,-1.,0.,0.,0.,0.,1.)
        track={}
        for i in ts:
            obj,j=active(i)
            if key=='orange':
                track[i]=look([.53,.694,.512],[.53,.443,.025])
            elif key=='blue':track[i]=look([.246,.757,.46],[.24,.46,.045])
            elif key=='right':track[i]=flip*wrist[1].ComputeLocalToWorldTransform(Usd.TimeCode(i))
            elif key=='tray':track[i]=look([.96,.461,.403],[.96,.475,.025])
            elif key=='bridge':track[i]=look([.455,.768,.515],[.38,.467,.063])
            elif key=='wrist':track[i]=flip*wrist[j].ComputeLocalToWorldTransform(Usd.TimeCode(i))
            elif key in ('focus','profile','paired'):
                aim=centers[i,obj].copy()
                if obj>=5:
                    aim[2]=max(.046,aim[2]-.03)
                    offset=np.array([-.06 if j else .09,-.402,.24])
                    offset[2]+=max(0.,.19-aim[2])*.99
                else:
                    aim[2]=max(.062,aim[2]+.03)
                    offset=np.array([-.26 if j else .26,-.285,.306])
                if key in ('profile','paired'):
                    if obj>=5:
                        # From the far edge of the table, clear of the YAM elbows.
                        offset=np.array([-.145 if j else .13,.38,.19+np.clip((.18-aim[2])*1.8,0.,.29)])
                    else:
                        offset=np.array([.29 if j else -.27,.32,.315])
                track[i]=look(aim+offset,aim)
            elif key=='backs':track[i]=look([.82,1.03,.536],[.883,.35,.142])
            elif key=='side':track[i]=look([.872,-.335,.416],[.88,.349,.144])
            else:raise ValueError(key)
    attrs=[a for p in st.Traverse() for a in p.GetAttributes() if a.GetNumTimeSamples()==n and (a.GetName().startswith('xformOp:') or a.GetName()=='points')]
    states={i:[a.Get(Usd.TimeCode(i))for a in attrs]for i in ts}
    assert len(attrs)>35 and st.GetPrimAtPath('/World/YAM').IsActive()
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
            for _ in range(1+max(1,warm)):rep.orchestrator.step(delta_time=0.,rt_subframes=2,pause_timeline=True)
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
