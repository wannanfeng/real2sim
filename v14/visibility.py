"""Recheck unresolved bystander displacement with independent, spatially separated RGB patches.

A measured-arm reach bound is also reported for occlusions. It never converts
missing visual evidence into a passing observation.
"""
from collections import Counter
from functools import lru_cache
from pathlib import Path
import json,hashlib,subprocess,os
import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation
from experiments.io import ROOT,digest,plain
from v11 import press,sensors,strict,environment
from v12 import video,tracking,quality
from v13 import graph_observation as dense
from .geometry import fingers

original=dense.refine

@lru_cache(maxsize=8)
def arm_clearance(ep):
    # A lower bound for separation between world-aligned boxes. The broad
    # phase uses enclosing spheres. Distances refer to the raw registration.
    press.setup(ep)
    from arm21 import forward,ORDER,shells21
    case=press.case(ep)
    q=strict.interpolate(strict.source(case['obs']),8)
    f=np.concatenate([forward(q[j:j+512],case['fixed']['offset'])[1] for j in range(0,len(q),512)])
    layout=np.asarray(environment.baseline(17,ep))
    verts=[v for v,t in fingers()]+[shells21()[k][0] for k in ORDER]
    out=np.full((len(q),len(layout)),70.)
    for i,v in enumerate(verts):
        a=v[ConvexHull(v).vertices].astype(float)*1000.
        for j,(x,y,z,yaw) in enumerate(layout):
            r,h=(45.,40.) if j<3 else (60.,7.)
            off=f[:,i,:3,3]*1000.-[x,y,h/2+z]
            rough=np.maximum(np.linalg.norm(off[:,:2],axis=1)-np.sqrt(2)*r,np.abs(off[:,2])-h/2)-np.linalg.norm(a,axis=1).max()
            ix=np.where(rough<70.)[0]
            for b in range(0,len(ix),192):
                ids=ix[b:b+192]
                pts=off[ids,None]+a@f[ids,i,:3,:3].transpose(0,2,1)
                dist=np.maximum(np.maximum(pts.min(1),-pts.max(1))-[r,r,h/2],0.)
                out[ids,j]=np.minimum(out[ids,j],np.linalg.norm(dist,axis=1))
    # Subtract the entire allowed reset envelope, including vertical registration.
    xy,height,_=environment.LIMITS[17]
    return np.maximum(out-np.hypot(xy,height),0.)

@lru_cache(maxsize=8)
def patches(blob):
    visual=json.loads(blob)
    root=Path(os.environ.get("ROBO_HF",ROOT.parents[1]/"hf_datasets/real-robodojo-teleop-500")).resolve()
    path=root/visual['source']
    sensors._checked(path,visual['sha256'])
    n=visual['real_frames']
    frames=hashlib.sha256()
    cmd=['ffmpeg','-nostdin','-v','error','-threads','2','-ss',f"{visual['offset_s']:.9f}",'-i',str(path),
         '-vsync','0','-frames:v',str(n),'-pix_fmt','rgb24','-threads','1','-f','rawvideo','-']
    tracks=[[] for _ in visual['tracks']]
    templates=[]
    with subprocess.Popen(cmd,stdout=subprocess.PIPE) as stream:
        try:
            for frame in range(n):
                raw=stream.stdout.read(640*360*3)
                if len(raw)!=640*360*3:raise ValueError("Short RGB recording")
                frames.update(raw)
                image=np.frombuffer(raw,np.uint8).reshape(360,640,3)
                if frame==0:
                    for t in visual['tracks']:
                        x,y=np.rint(t['reference_uv_px'][0]).astype(int)
                        rad=min(8,t['patch_half_px'])
                        s=t['search_px']
                        group=[]
                        for dx,dy in ((-7,-6),(7,-6),(-7,6),(7,6),(0,0)):
                            u,v=x+dx,y+dy
                            r=rad+s
                            if r<=u<640-r and r<=v<360-r:
                                group.append((u,v,r,image[v-rad:v+rad+1,u-rad:u+rad+1].copy()))
                        templates.append(group)
                for tr,group in zip(tracks,templates,strict=True):
                    valid=[]
                    for u,v,r,patch in group:
                        m=video.match(patch,image[v-r:v+r+1,u-r:u+r+1])
                        if m is not None:valid.append([u,v,*m])
                    if len(valid)<2:continue
                    result=np.array(valid)
                    if np.linalg.norm(np.ptp(result[:,:2],axis=0))<12:continue
                    mid=np.median(result[:,2:4],axis=0)
                    if np.max(np.linalg.norm(result[:,2:4]-mid,axis=1))>1.5:continue
                    tr.append([frame,*mid.tolist(),float(result[:,4].min()),len(valid)])
            if stream.wait(timeout=10):raise ValueError("Failed camera decode")
        finally:
            if stream.poll() is None:stream.kill()
    return frames.hexdigest(),tracks

def refine(task,ep,run,visual,review):
    result=original(task,ep,run,visual,review)
    matrix=result["gates"]["tracking"]
    rows=[r for r in matrix['rows'] if r['status']=='unknown' and r['reason']=='overhead displacement']
    if not rows:return result
    info=result['reobservation']
    if 'dense_rgb_sha256' not in info:return result
    decoded,tracks=patches(json.dumps(visual,sort_keys=True))
    if decoded!=info['dense_rgb_sha256']:raise ValueError("Different image clock")
    info['patches']=dict(rgb=decoded,detections=digest(tracks),ncc_min=video.MIN_NCC,separation_px=12.,consensus_px=1.5,
        scope='F0 relative image motion only. FK separation cannot resolve missing observations.')
    camera=video.cameras(task,ep)['overhead']
    names=tracking.names(task)
    members=tracking.groups(task)
    with np.load(Path(run)/'states.npz',allow_pickle=False) as src:p=src['pose'].astype(float)
    for row in rows:
        a,b,name=row['start'],row['end'],row['object']
        i=names.index(name)
        tr=visual['tracks'][i]
        if tr.get('reference')!=0 or len(tr['reference_uv_px'])!=1:continue
        if task==17:
            gap=arm_clearance(ep)[max(0,a-1)*8:b*8+1,i]
            row['metrics']['measured_arm_separation_lower_mm']=round(float(gap.min()),3)
        samples=tracks[i]
        if not samples or samples[0][0]!=0:continue
        target=p[:,members[name][0]]
        xyz=1000*target[:,:3]+Rotation.from_quat(target[:,3:]).apply([0,0,tr['landmark_z_mm']])
        test=video.residual(camera,dict(tr,samples=samples),xyz,np.arange(len(p)),a,b)
        support=dense._support([v[0] for v in samples if a<=v[0]<=b],a,b,set(visual['samples']))
        if test['status']=='pass' and not support['adequate']:test['status']='unknown'
        row['metrics']['spatial_consensus']=dict(test,support=support)
        if test['status']=='unknown':continue
        checks=row['metrics']['checks']
        for check in checks:
            if check['test']=='overhead displacement' and check['status']=='unknown':
                check.update(status=test['status'],frame=test['frame'],source='Separated F0 patches in full-rate overhead RGB')
        row.update(status=tracking.severity([c['status'] for c in checks]),reason='Spatial patch displacement',frame=test['frame'])
    matrix['counts']=dict(Counter(r['status'] for r in matrix['rows']))
    matrix['status']=tracking.severity([r['status'] for r in matrix['rows']])
    result['summary']=quality.summarize(result['gates'])
    return plain(result)
