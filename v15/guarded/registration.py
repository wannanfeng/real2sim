"""Project reset proposals onto camera constraints before spending a physics trial.

Geometry and pose measurements come from the registered adapter. This module has
no episode coordinates, frame numbers, part names or task-specific thresholds.
"""
from copy import deepcopy
import numpy as np
from scipy.spatial.transform import Rotation
from experiments.io import digest,plain
from v11 import environment,strict
from v12 import pose,tracking
from v13 import calibration

def losses(old, new):
    """Missing channels, lost passes and new failures all block a proposal."""
    reasons=[]
    for a,b in zip(old,new,strict=True):
        if a['object']!=b['object']:
            raise ValueError('Mismatched object identities')
        if a['status']=='pass' and b['status']!='pass' or a['status']=='unknown' and b['status']=='fail':
            reasons.append(a['object']+'/'+b['status'])
        for k in sorted(set(a['metrics']['limits'])-set(b['metrics']['limits'])):
            reasons.append(a['object']+'/missing/'+k)
    return reasons

def token(c):
    e=c['environment']
    return digest([e['layout'],e['model'],e['table_mm'],c['scale']])

def margin(metrics):
    """Worst normalized overhead residual. Wrist evidence is reserved for a veto."""
    fields=['overhead_px','overhead_xy_mm','feature_px','yaw_error_deg']
    values=[metrics[k]/pose.LIMITS['yaw_deg' if k=='yaw_error_deg' else k] for k in fields if k in metrics]
    if not values or not np.isfinite(values).all():
        return float('inf')
    return max(values)

def blend(a,b,fraction):
    """Interpolate a single static hypothesis in SE(2), leaving the support intact."""
    if a[2]!=b[2] or not 0.<=fraction<=1.:
        raise ValueError('Unsupported static interpolation')
    delta=pose._error(b[3],a[3])
    return [round(float(a[i]+fraction*(b[i]-a[i])),5) for i in range(2)]+[
        a[2],round(float(a[3]+fraction*delta),6)]

class Guard:
    def __init__(self,task,ep,config):
        self.task,self.ep=task,ep
        self.orig=config['environment']
        self.base=environment.baseline(task,ep)
        self.cams,self.levels,_=calibration._resolve(task,ep,config['calibration'])
        _,self.marks,_,_,self.missing=calibration.sources(task,ep)
        self.nominal=self.read(self.orig)
        if [r['object'] for r in self.nominal]!=pose.NAMES[task]:
            raise ValueError('Unregistered reset labels')
        self.anchors={}
        self.history=set()

    def row(self,i,xyz,rot,height,initial=None,settled=None):
        return calibration._check(self.marks[i],self.cams,xyz,rot,i,settled,initial,
                                  self.missing,pose._plane(self.levels,height))

    def read(self,e,frame=None):
        xyz,rot,source,_,_=pose._poses(self.task,e,None)
        settled=None
        if frame is not None:
            bodies=tracking.groups(self.task)
            ids=[bodies[m['name']][0] for m in self.marks]
            if (frame.shape!=(strict.BODIES[self.task],7)
                or not np.isfinite(frame).all()
                or not np.allclose(np.linalg.norm(frame[:,3:],axis=1),1.,atol=1e-4,rtol=0)):
                raise ValueError('Invalid isolated first frame')
            settled=(frame[:,:3].astype(float)*1000.,Rotation.from_quat(frame[:,3:]).as_matrix())
            xyz,rot=settled[0][ids],settled[1][ids]
        return [self.row(i,xyz[i],rot[i],e['table_mm'],source[i],settled) for i in range(len(xyz))]

    def overhead(self,i,line,h):
        r=Rotation.from_euler('z',line[3],degrees=True).as_matrix()
        point=np.array(line[:3],float)+[0,0,h]
        # Do not fit the wrist landmark, even for an originally incorrect pose.
        mark={k:v for k,v in self.marks[i].items() if k!='wrist'}
        return margin(pose._metrics(mark,self.cams,point,r,i,None))

    def project(self,option):
        result=deepcopy(option)
        e=result['environment']
        environment.validate(self.task,self.ep,e,self.base)
        h=e['table_mm']
        if pose._plane(self.levels,h)['status']!='pass':return None,[],['support']
        if h not in self.anchors:
            self.anchors[h]=calibration._register(self.task,self.cams,self.marks,self.base,self.orig['layout'],h)
        edits=[]
        for i,line in enumerate(e['layout']):
            mark=self.marks[i]
            if mark.get('uv') is None:
                e['layout'][i]=deepcopy(self.orig['layout'][i])
                continue
            # Fit only observable directions. Do not infer the yaw of an occluded part.
            if mark.get('missing'):
                line[3]=self.orig['layout'][i][3]
            candidates=[self.anchors[h][i],self.orig['layout'][i]]
            reference=min(candidates,key=lambda a:self.overhead(i,a,h))
            if self.overhead(i,line,h)<=.985:continue
            # A nonlinear target can break a feature constraint even if its center
            # lies inside both disks. Sample along the source-to-proposal arc.
            path=[blend(reference,line,k/16.) for k in range(16,-1,-1)]
            shape=[self.overhead(i,a,h) for a in path]
            idx=next((k for k,s in enumerate(shape) if s<=.985),int(np.argmin(shape)))
            if path[idx]!=line:
                edits.append(dict(object=mark['name'],fraction=(16-idx)/16.,
                                  before=shape[0],after=shape[idx]))
                e['layout'][i]=path[idx]
        environment.validate(self.task,self.ep,e,self.base)
        veto=losses(self.nominal,self.read(e))
        if edits:e['evidence']+=' Static overhead projection followed by independent wrist and support vetoes.'
        return result,edits,veto

    def screen(self,options,limit=18):
        if not 1<=limit<=18:raise ValueError('Invalid physical bank limit')
        accepted=[]
        report=[]
        for option in options:
            source=token(option)
            original=losses(self.nominal,self.read(option['environment']))
            candidate,edits,reasons=self.project(option)
            key=token(candidate) if candidate else None
            if not reasons:
                if key in self.history:reasons=['duplicate']
                elif len(accepted)>=limit:reasons=['capacity']
                else:
                    accepted.append(candidate)
                    self.history.add(key)
            report.append(dict(source=source,projected=key,original_losses=original,edits=edits,
                               admitted=not reasons,rejected=reasons))
        return accepted,plain(report)
