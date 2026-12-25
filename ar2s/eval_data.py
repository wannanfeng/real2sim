"""Immutable reference observations and high-rate contact indexing."""
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
from scipy.signal import find_peaks

from . import diagnostics, registration, source, yam

HANDS=('left','right')
PEPPERS=[c+'_bell_pepper' for c in ('green','yellow','red')]
WATCHES=['black_smartwatch','red_band_watch','yellow_band_watch']
FIGURES=['figurine_1','figurine_2']
STAND='wooden_mug_tree_six_pegs'
CUPS=['white_mug','pink_mug']
BUTTONS=['left_button','middle_button','confirm_button']

# Identity and intent in chronological order per arm. These annotations
# were made on the public RGB, before candidate evaluation. Borders come
# from the measured jaw samples. No simulated poses are used to label them.
ATTEMPTS={
    99: ([(CUPS[0],'hang')],[(STAND,'stand'),(CUPS[1],'hang')]),
    487: ([(FIGURES[1],'sort'),*[(k,'sort') for k in PEPPERS],
           (WATCHES[2],'miss'),(WATCHES[2],'sort')],
          [(PEPPERS[0],'transfer'),(FIGURES[0],'sort'),(PEPPERS[1],'transfer'),
           (PEPPERS[2],'transfer'),(WATCHES[0],'sort'),(WATCHES[1],'sort')])
}

# Additional projected point observations on the public left overhead stream.
# (Frame, asset, x pixel, y pixel, estimated local feature height in metres.)
LANDMARKS={
  99:[(345,STAND,307,228,.012),(641,STAND,307,227,.012),(983,STAND,312,226,.012)],
  487:[(243,PEPPERS[0],259,274,.04),(596,PEPPERS[1],271,270,.04),
       (804,PEPPERS[2],298,259,.04)],
}


def require(ok,msg):
    if not ok:
        raise ValueError(msg)


def rot(p):
    return Rotation.from_quat(p[...,3:].reshape(-1,4)).as_matrix().reshape(*p.shape[:-1],3,3)


def world(p,xyz):
    return p[...,:3]+np.einsum('...ij,...j->...i',rot(p),xyz)


def relative(frame,p):
    return np.einsum('...ji,...j->...i',rot(frame),p-frame[...,:3])


def field(meta,key):
    values,=meta['goal'][key]['values']
    value,=values.values()
    return value


def press_plan(meta):
    return ([field(meta,'count_first')+'_button']*int(field(meta,'n_first'))+['confirm_button']+
            [field(meta,'count_second')+'_button']*int(field(meta,'n_second'))+['confirm_button'])


def tip_frames(q,info):
    bases=np.asarray(info['profile']['mount'])
    tips=yam.robot(q,bases[:,:3])[2]
    for j,key in enumerate(HANDS):
        r=Rotation.from_euler('z',bases[j,3]-90.,degrees=True).as_matrix()
        t=tips[key]
        t[:,:3,3]=(t[:,:3,3]-bases[j,:3])@r.T+bases[j,:3]
        t[:,:3,:3]=r@t[:,:3,:3]
    return [tips[k] for k in HANDS]


class Contacts:
    """Sparse solver witnesses by collider. Repeated events retain their clock."""
    def __init__(self,run,info,n):
        self.scope=info.get('contact_scope','robot')
        self.total=n
        self.shapes=info.get('shapes',[])
        if isinstance(self.shapes,dict):
            self.shapes=[dict(v,path=path) for path,v in self.shapes.items()]
        self.by_path={s['path']:s for s in self.shapes}
        self.labels=info['labels']
        self.owner={self.labels[i]:name for name,ids in info['objects'].items() for i in ids}
        self.prop={k:[] for k in self.owner}
        for s in self.shapes:
            label=s['path'].split('/')[-2]
            if label in self.prop:
                self.prop[label].append(s)
        with np.load(run/'contacts.npz',allow_pickle=False) as f:
            sa,sb,step,w=f['a'],f['b'],f['step'],f['impulse']
            require(step.dtype.kind in 'iu' and step.ndim==1 and step.shape==sa.shape==sb.shape==w.shape and
                    np.isfinite(w).all() and (w>0).all() and ((0<=step)&(step<n)).all(),'Invalid contact record')
            if 'separation' in f:
                depth=f['separation']
                require(depth.shape==step.shape and np.isfinite(depth).all(),'Invalid separation records')
                self.depth_mm=np.maximum(0.,-1000.*depth)
            else:
                self.depth_mm=None
        self.step,self.w=step,w
        self._hits={}
        self.pads=defaultdict(lambda:np.zeros((n,4),dtype=np.float32))
        self.shell=defaultdict(lambda:np.zeros(n,dtype=np.float32))
        self.pairs=defaultdict(lambda:np.zeros(n,dtype=np.float32))
        self.hand_depth=[]
        # Aggregate impulses once while retaining exact partner labels.
        ids,ix=np.unique(np.concatenate((sa,sb)),return_inverse=True)
        labels=[self.key(p) for p in ids]
        self.labels_by_id=labels
        self.ix=ix.reshape(2,-1)
        for index,(a,b) in enumerate(self.ix.T):
            x,y=labels[a],labels[b]
            if y[0]=='robot':
                x,y=y,x
            if x[0]=='robot' and y[0] in info['objects']:
                finger=x[1]
                if finger.startswith('D'):
                    j=int(finger[1:])
                    require(0<=j<4,'Invalid finger ID')
                    self.pads[y[0]][step[index],j]+=w[index]
                    if self.depth_mm is not None:
                        self.hand_depth.append(self.depth_mm[index])
                else:
                    self.shell[y[0]][step[index]]+=w[index]
            elif x[0]!=y[0]:
                self.pairs[tuple(sorted((x[0],y[0])))][step[index]]+=w[index]

    def key(self,path):
        k=path.split('/')[-2]
        if k in self.owner:
            if self.shapes:
                require(path in self.by_path,'Unregistered contact collider '+path)
            return (self.owner[k],k,self.by_path.get(path,{}).get('part') or '')
        if k.startswith(('D','K')) and k[1:].isdigit():
            return ('robot',k,'')
        require(k in ('table_top','Worktop'),'Unknown contact body '+k)
        return ('table',k,'')

    def match(self,x,y,part_x='',part_y='',body_y='',arm=None):
        """Return matched substep indices and optional finger indices."""
        key=(x,y,part_x,part_y,body_y,arm)
        if key not in self._hits:
            a,b=self.ix
            mask_x=np.array([obj==x and (not part_x or part_x==p) and
                             (arm is None or body in [f'D{i:02d}' for i in (2*arm,2*arm+1)])
                             for obj,body,p in self.labels_by_id],bool)
            mask_y=np.array([obj==y and (not part_y or part_y==p) and (not body_y or body_y==body)
                             for obj,body,p in self.labels_by_id],bool)
            ab=mask_x[a]&mask_y[b]
            ba=mask_x[b]&mask_y[a]
            mask=ab|ba
            index=self.step[mask]
            if arm is not None:
                fingers=np.array([body==f'D{2*arm+1:02d}' for _,body,_ in self.labels_by_id],int)
                result=np.zeros((self.total,2),bool)
                result[index,fingers[np.where(ab[mask],a[mask],b[mask])]]=True
            else:
                result=np.zeros(self.total,bool)
                result[index]=True
            self._hits[key]=result
        return self._hits[key]

    def hands(self,obj):
        return self.pads[obj].any(axis=1)|(self.shell[obj]>0)


class Context:
    def __init__(self,data,run,diag):
        data,run=Path(data),Path(run)
        m=self.meta=source.load(data/'episode.json')
        self.info=source.load(run/'construction.json')
        self.cfg=self.info['configuration']['objects']
        self.ids=self.info['objects']
        self.labels=self.info['labels']
        self.t=m['task']
        self.ep=m['episode']
        self.n=int(m['frames'])
        self.diag=diag
        require(m['fps']==30 and self.n>0 and self.ep==diag['episode'] and self.t==diag['task'],
                'Unexpected episode clock or identity')
        expected={x['id'] for x in m['layout']['objects']}
        require(set(self.ids)==set(self.cfg)==expected and len(self.labels)==len(set(self.labels))
                and sorted(sum(self.ids.values(),[]))==list(range(len(self.labels))),'Incomplete physical roster')
        with np.load(data/'observed.npz') as z,np.load(run/'states.npz') as out,np.load(run/'steps.npz') as sub:
            self.obs=z['q'].astype(float)
            self.effort=z['effort']
            self.real_v=z['v'].astype(float)
            self.sim_v=out['velocity'].astype(float)
            require(self.real_v.shape==self.sim_v.shape==self.obs.shape and np.isfinite([self.real_v,self.sim_v]).all(),
                    'Invalid velocities')
            self.q=out['q'].astype(float)
            self.actions=z['action']
            self.hz=int(sub['hz'])
            self.sub=self.hz//30
            self.proof=diagnostics.signal_check(self.actions,out['commands'],sub['inputs'],self.hz)
            require(self.proof==diag['input'] and self.proof['source_sha256']==m['action_sha256'] and
                    self.hz==self.info['hz'] and self.obs.shape==self.q.shape==self.actions.shape==
                    self.effort.shape==(self.n,14) and np.isfinite([self.obs,self.q,self.actions,self.effort]).all() and
                    np.allclose(z['t'],np.arange(self.n)/30.,rtol=0.,atol=1e-5),'Invalid actuator journals')
            arr=sub['pose']
            require(arr.shape==(self.n,self.sub,len(self.labels),7) and
                    np.array_equal(arr[:,-1],out['pose']) and np.isfinite(arr).all() and
                    np.allclose(np.linalg.norm(arr[...,3:],axis=-1),1.,rtol=0.,atol=1e-4),'Invalid pose journal')
            self.steps=arr.reshape(-1,len(self.labels),7)
            self.pose=arr[:,-1]
        self.start_tail=max(0,(self.n-10)*self.sub)
        self.contacts=Contacts(run,self.info,len(self.steps))
        self.ref=tip_frames(self.obs,self.info)
        self.tip=tip_frames(self.q,self.info)
        self.measured_gap=self.obs[:,[6,13]]*93.9
        self.gap=self.q[:,[6,13]]*93.9
        self.clicks=self.info['calibration']['evidence'][1]
        self.camera=self.info['calibration']['camera']

    def root(self,k):
        return self.labels.index(k+'_root')

    def frame(self,i):
        return int(i)/self.sub

    def span(self,a,b):
        """Inclusive source-frame interval."""
        return slice(max(0,a)*self.sub,min(self.n,b+1)*self.sub)


def closures(gap):
    """A measured closure at <90% with nontrivial transit and duration."""
    cuts=np.flatnonzero(np.diff(np.r_[False,gap<.9*93.9,False])).reshape(-1,2)
    return [(int(a),int(b)) for a,b in cuts if b-a>=15 and gap[a:b].min()<.85*93.9]


def grip_windows(ctx):
    if ctx.ep not in ATTEMPTS:
        return [],['unregistered_grasp_annotations']
    windows=[]
    missing=[]
    for j,names in enumerate(ATTEMPTS[ctx.ep]):
        bounds=closures(ctx.measured_gap[:,j])
        if len(bounds)!=len(names):
            missing.append('unresolved_'+HANDS[j]+'_attempts')
            continue
        for (a,b),(name,phase) in zip(bounds,names):
            windows.append(dict(start=a,end=min(ctx.n-1,b+6),open_frame=b,arm=HANDS[j],
                                object=name,stage=name+'_'+phase,kind=phase))
    return sorted(windows,key=lambda w:w['start']),missing


def press_windows(ctx):
    """Estimate predeclared effort anchors independently of cap motion."""
    found=[]
    for j in range(2):
        p=ctx.ref[j][:,:3,3]
        force=ctx.effort[:,7*j+1]-ctx.effort[:,7*j+2]
        xy=np.array([registration.unproject(ctx.camera,ctx.clicks[k][:2],ctx.clicks[k][2]*.001)[0,:2]
                     for k in BUTTONS])
        for peak in find_peaks(force,prominence=1.,distance=15)[0]:
            d=np.linalg.norm(xy-p[peak,:2],axis=1)
            if p[peak,2]<=.066 and d.min()<=.055 and ctx.measured_gap[peak,j]<35:
                found.append(dict(peak=int(peak),arm=HANDS[j],object=BUTTONS[d.argmin()],
                                  effort_nm=float(force[peak]),kind='press'))
    found.sort(key=lambda w:w['peak'])
    for i,w in enumerate(found):
        w.update(stage='press_%02d'%(i+1),
            start=0 if i==0 else (found[i-1]['peak']+w['peak'])//2+1,
            end=ctx.n-1 if i+1==len(found) else (w['peak']+found[i+1]['peak'])//2)
    expected=press_plan(ctx.meta)
    return found,([] if expected==[w['object'] for w in found] else ['incomplete_press_reference'])
