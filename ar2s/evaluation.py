"""Deterministic CPU evaluation of verified public replay journals."""
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from . import registration
from .eval_data import Context, HANDS, LANDMARKS, WATCHES, press_plan, require, rot, world
from .eval_goals import displacement, hanging, sorting, tilt
from .eval_process import process, quality


VERSION='public-crf-1'
WEIGHTS=dict(projection=.10,tracking=.15,contact=.23,timing=.12,motion=.20,retention=.20)


def aggregate(values):
    """Reward the whole sequence while keeping difficult events visible."""
    xs=np.sort(np.array([x for x in values if x is not None],float))
    if not len(xs):
        return None
    require(np.isfinite(xs).all() and xs.min()>=0. and xs.max()<=1.,'Invalid score component')
    return .60*xs.mean()+.25*xs[:int(np.ceil(len(xs)*.2))].mean()+.15*xs[0]


def score(components,task_success,accepted,coverage):
    used={k:w for k,w in WEIGHTS.items() if components[k] is not None}
    mean=sum(components[k]*w for k,w in used.items())/sum(used.values()) if used else 0.
    # Evidence gates only bound the result. No score is assigned to an
    # unmeasured property such as friction, mass or real contact force.
    ceiling=min(.90 if accepted else .69 if task_success else .45,.49 if not coverage else 1.)
    return dict(value=float(min(ceiling,mean*ceiling)),ceiling=ceiling,components=components,
                weights=used,weighted_mean=mean,version=VERSION)


def views(ctx):
    observations=[(0,k,x[0],x[1],x[2]/1000.) for k,x in ctx.clicks.items()]
    result=[]
    for f,k,u,v,z in observations+LANDMARKS.get(ctx.ep,[]):
        # For a displaced round object the visual center is above the
        # support plane even if its original local up axis has rotated.
        p=ctx.pose[f,ctx.root(k)]
        point=world(p,[0.,0.,z]) if f==0 or 'pepper' not in k else p[:3]+[0.,0.,z]
        uv=registration.project(ctx.camera,[point])[0]
        delta=uv-[u,v]
        result.append(dict(frame=f,object=k,observed_uv=[u,v],predicted_uv=uv,
                           estimated_height_m=z,residual_px=np.linalg.norm(delta),
                           source='registration' if f==0 else 'public_rgb_landmark'))
    return result


def tracking(ctx):
    result={}
    credits=[]
    failed=[]
    for arm,k in enumerate(HANDS):
        a,b=ctx.ref[arm],ctx.tip[arm]
        err=1000*np.linalg.norm(a[:,:3,3]-b[:,:3,3],axis=1)
        angle=np.rad2deg(Rotation.from_matrix(a[:,:3,:3].transpose(0,2,1)@b[:,:3,:3]).magnitude())
        jaw=np.abs(ctx.gap[:,arm]-ctx.measured_gap[:,arm])
        idx=slice(arm*7,arm*7+6)
        q=ctx.q[:,idx]-ctx.obs[:,idx]
        v=ctx.real_v[:,idx]-ctx.sim_v[:,idx]
        stats=dict(joint_rms_rad=np.sqrt(np.mean(q**2)),velocity_rms_rad_s=np.sqrt(np.mean(v**2)),
                   tip_peak_mm=err.max(),worst_frame=int(err.argmax()))
        for label,values,scale in [('tip_p95_mm',err,25.),('axis_angle_p95_deg',angle,10.),('jaw_p95_mm',jaw,10.)]:
            val=np.percentile(values,95)
            stats[label]=val
            credits.append(quality(val,scale))
            if val>scale:
                failed.append(k+'.'+label)
        result[k]=stats
    return result,aggregate(credits),failed


def monitors(ctx,events):
    """Record the entire roster for every overlapping attempt and idle interval."""
    regions=[(e['stage'],e['start'],e['end']) for e in events]
    covered=np.zeros(ctx.n,bool)
    for _,a,b in regions:
        covered[a:b+1]=True
    for i,(a,b) in enumerate(np.flatnonzero(np.diff(np.r_[False,~covered,False])).reshape(-1,2)):
        regions.append(('transition_%02d'%(i+1),int(a),int(b)-1))
    c=ctx.contacts
    result=[]
    for stage,a,b in sorted(regions,key=lambda row:row[1]):
        block=ctx.span(a,b)
        entries={}
        for name,ids in ctx.ids.items():
            p=ctx.steps[block,ctx.root(name)]
            angle=np.rad2deg(2*np.arccos(np.clip(np.abs(p[:,3:].astype(float)@p[0,3:].astype(float)),0.,1.)))
            d=displacement(p)
            partners={x if y==name else y:float(sig[block].sum())
                      for (x,y),sig in c.pairs.items() if name in (x,y) and sig[block].any()}
            pad=c.pads[name][block]
            rec=dict(net_mm=1000*(p[-1,:3]-p[0,:3]),max_displacement_mm=d.max(),
                     peak_rotation_deg=angle.max(),peak_tilt_deg=tilt(p).max(),
                     rise_mm=1000*(p[:,2].max()-p[0,2]),finger_impulse_ns=pad.sum(axis=0),
                     shell_impulse_ns=c.shell[name][block].sum(),partner_impulses_ns=partners,
                     contact_scope=c.scope)
            if name in WATCHES:
                # Origins need not be located on the strap. Relative
                # orientation measures bending without a translation proxy.
                angles=[]
                case=rot(p)
                for i in ids:
                    if i!=ctx.root(name):
                        R=case.swapaxes(-1,-2)@rot(ctx.steps[block,i])
                        angles.append(np.rad2deg(np.arccos(np.clip((R.trace(axis1=-2,axis2=-1)-1)/2,-1,1))).max())
                rec['link_peak_angles_to_case_deg']=angles
            entries[name]=rec
        result.append(dict(stage=stage,start=a,end=b,objects=entries))
    return result


def solver_evidence(ctx):
    c=ctx.contacts
    missing=[]
    if c.scope!='all':
        missing.append('prop_contacts')
    if not c.shapes or not all(c.prop.values()):
        missing.append('collider_manifest')
    if c.depth_mm is None:
        missing.append('contact_separation')
    stats=dict(scope=c.scope,rows=len(c.step),colliders=len(c.shapes))
    warnings=[]
    failed=[]
    if len(c.hand_depth):
        values=np.array(c.hand_depth)
        stats.update(pad_separation_depth_peak_mm=values.max(),pad_separation_depth_p99_mm=np.percentile(values,99))
        if values.max()>1.:
            warnings.append('transient_pad_separation_review')
        if np.percentile(values,99)>1.:
            failed.append('repeated_pad_penetration')
    elif c.depth_mm is not None:
        missing.append('pad_contacts')
    return stats,missing,warnings,failed


def reference_evidence(ctx,events,unknown):
    """Keep real evidence conflicts visible independently of model outcomes."""
    report=dict(complete=not unknown,warnings=list(unknown),extracted=[e['object'] for e in events])
    if ctx.t==17:
        plan=press_plan(ctx.meta)
        report['instructed']=plan
        report['method']='Public measured effort peaks, tip geometry and jaw closure'
        if report['extracted']!=plan:
            report['warning']=('The measured recording does not independently support the full requested '
                               'sequence under this detector. Missing peaks are not proof of missing hardware '
                               'activation. Keep this reference separate from a solver count failure.')
    else:
        report['method']='Measured jaw windows with episode-specific public RGB intent annotations'
    return report


def evaluate(data:Path,run:Path,diagnostic:dict):
    """Use verified evidence and original solver journals. No simulated video is needed."""
    ctx=Context(data,run,diagnostic)
    require(ctx.t in (5,17,39),'Unregistered evaluation family')
    events,goals,unknown=process(ctx)
    if ctx.t==5:
        goals=hanging(ctx)
    elif ctx.t==39:
        goals=sorting(ctx)
    motion,track_score,failed=tracking(ctx)
    stats,missing,warnings,solver_failed=solver_evidence(ctx)
    reference=reference_evidence(ctx,events,unknown)
    missing+=unknown
    if unknown:
        warnings.append('reference_incomplete_review_recording')
    failed+=solver_failed
    landmarks=views(ctx)
    if not events:
        missing.append('event_reference')
    for row in [*goals,*events]:
        group=row.get('stage','goal.'+row['object'])
        failed.extend(group+'.'+k for k in row['failed'])
        missing.extend(group+'.'+k for k in row['missing'])
    for e in events:
        if e['kind']=='press':
            m=e['measures']
            if not m['contact_free_reset_observed']:
                warnings.append(e['stage']+'.no_contact_free_reset')
            if m['other_switch_pad_impulse_ns']>1e-4:
                warnings.append(e['stage']+'.incidental_switch_contact')
    for obs in landmarks:
        if obs['residual_px']>10.:
            warnings.append('projection_review.%s.%d'%(obs['object'],obs['frame']))
    goal_checks=all(g['passed'] for g in goals) and bool(goals)
    semantic=goal_checks
    # A matching press count alone could be inertia or a different arm.
    if ctx.t==17:
        semantic=semantic and bool(events) and not unknown and all(
            e['checks']['cap_loaded'] and e['checks']['sustained_return'] for e in events)
    task_success=bool(semantic)
    accepted=task_success and not failed and not missing
    components=dict(projection=aggregate(quality(x['residual_px'],6.) for x in landmarks),
                    tracking=track_score,
                    retention=aggregate(float(not r['failed']) if not r['missing'] or r['failed'] else None
                                        for r in goals))
    for component in ('contact','timing','motion'):
        components[component]=aggregate(r['credit'][component] for r in events)
    crf=score(components,task_success,accepted,not missing)
    record=dict(task=ctx.t,episode=ctx.ep,score=crf['value'],crf=crf,accepted=accepted,
                task_success=task_success,goal_checks_passed=goal_checks,failed=failed+['missing.'+x for x in missing],
                warnings=warnings,reference=reference,events=events,goals=goals,tracking=motion,projection=landmarks,
                input=ctx.proof,solver=stats,object_stages=monitors(ctx,events),
                coverage=dict(required_checks_complete=not missing,missing=missing,
                              measured_attempts=len(events),passed_attempts=sum(r['passed'] for r in events),
                              terminal_frames=10,solver_hz=ctx.hz,
                              visual='Sparse RGB points and annotated intent. F0 registration is in-sample.',
                              unavailable=['real per-frame object poses','real forces at each contact',
                                           'ground-truth friction and mass','hardware switch edges']),
                scope='Local public replay diagnostic. No claim of benchmark, unseen transfer or real-world success.')
    return json.loads(json.dumps(record,allow_nan=False,default=lambda x:x.tolist()))
