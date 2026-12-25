"""Independent checks on the signal path between the recording and the solver."""
from dataclasses import asdict,replace
import hashlib
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from . import diagnostics, robot, yam, source, scene
from .station import profile


def check(condition,message):
    if not condition:
        raise ValueError(message)


def verify_control(info, experiment):
    st=info['station']
    c=robot.Control(jaw_anti_windup=experiment['servo']=='bounded')
    mode=experiment['mode']
    check(info['mode']==mode and info['identification']==experiment['identification'] and
          experiment['profile']==info['profile']==profile(), 'Station or calibration mismatch')
    check(experiment['servo'] in ('reference','bounded') and mode in ('unity','vendor','identified','loaded'),
          'Unregistered motor model')
    loss=st['motor_model'].get('j2_loss')
    check((mode=='loaded')==(loss is not None),'Unexpected arm loss model')
    if loss is not None:
        check(loss['b_max']==6. and loss['gravity_scale']==10. and loss['exponent']==2,'Unregistered arm loss')
    if mode in ('identified','loaded'):
        gains=tuple(experiment['identification']['gravity_factor'])
        check(len(gains)==8 and min(gains)>0 and all(gains[i]==1 for i in (0,4,5,6,7)),
              'Wrong identification axes')
        c=replace(c,gravity_factor=gains)
    if mode=='unity':
        c=replace(c,gravity_factor=(1.,)*8)
    fields={k:list(v) if isinstance(v,tuple) else v for k,v in asdict(c).items()}
    check(st['control']==fields and st['hz']==info['hz']==600,'Unannounced servo settings')
    check(st['mjcf_sha256']==source.sha(yam.XML),'Wrong arm model')
    return c


def verify_motors(commands,q0,control,w,z,loaded=False):
    n=len(commands)
    ctl=robot.Controller(q0,600,control)
    # Reconstruct the entire time series, including references between logged rows.
    feedback=w['feedback']
    pads=w['pads']
    check(feedback.shape==(n,20,2) and pads.shape==(n,20,4,7) and np.isfinite(pads).all(),
          'Missing jaw feedback')
    p=pads.reshape(-1,4,7)[:,:,:3].astype(float)
    clearance=np.linalg.norm(p[:,::2]-p[:,1::2],axis=2)-.0054
    err=np.abs(clearance[:-1]-feedback.reshape(-1,2)[1:]*(2*robot.TRAVEL)).max()
    check(err<.00001,'Feedback is inconsistent with solved jaw poses')
    check(np.allclose(z['robot'][:,:4],pads[:,-1],atol=2.e-6,rtol=0),'Wrong jaw logging order')
    target=np.empty((n,20,14),float)
    for i,row in enumerate(commands):
        for j in range(20):
            target[i,j]=ctl.advance(row,feedback[i,j])
    t=target.astype('f4')
    check(np.array_equal(t,w['target']) and np.array_equal(t[:,-1],z['target']), 'Altered interpolated motor target')
    drive=np.empty((n,20,2,8),'f4')
    target=target.reshape(n,20,2,7)
    drive[...,:6]=target[...,:6]
    drive[...,6:]=target[...,6:7]*robot.TRAVEL
    factor=np.array(control.gravity_factor,'f4')/np.array(control.kp,'f4')
    gravity=w['gravity']
    check(gravity.shape==(n,20,16) and np.isfinite(gravity).all(),'Invalid gravity trace')
    drive+=gravity.reshape(drive.shape)*factor
    check(loaded==('omega2' in w),'Missing or extra damping trace')
    if loaded:
        speed=w['omega2']
        check(speed.shape==(n,20,2) and np.isfinite(speed).all() and
              np.array_equal(speed[1:,0],z['velocity'][:-1,[1,8]]),'Inconsistent J2 velocity')
        weight=np.minimum((gravity[:,:,[1,9]].astype(float)/10.)**2,1.)
        drive[:,:,:,1]=(drive[:,:,:,1].astype(float)-6.*weight*speed/80.).astype('f4')
    check(np.array_equal(drive.reshape(n,20,16),w['drive']), 'Altered final motor setpoint')
    return dict(setpoints=int(drive.size),max_feedback_residual_mm=float(err*1000),
                gravity='Logged PhysX gravity used for drive arithmetic. No independent torque measurement.')


def verify_fk(info,z):
    q=z['q']
    b=np.array(info['profile']['mount'])
    check(np.all(b[:,3]==90),'Unexpected mount orientation')
    frames,_,tcp=yam.robot(q,b[:,:3])
    p=z['robot']
    check(p.shape==(len(q),20,7) and np.isfinite(p).all(),'Invalid arm transforms')
    ref=[frames[k] for k in robot.SHELLS]
    gaps=z['fingers']
    for j in range(4):
        arm=tcp[robot.SIDES[j//2]].copy()
        arm[:,:3,3]+=(arm[:,:3,0]*((gaps[:,j]+.0027)*(1 if j%2 else -1))[:,None]-.013*arm[:,:3,2])
        ref.insert(j,arm)
    mats=np.stack(ref,axis=1)
    err=np.linalg.norm(mats[:,:,:3,3]-p[:,:,:3],axis=2).max()
    r0=Rotation.from_matrix(mats[:,:,:3,:3].reshape(-1,3,3))
    r1=Rotation.from_quat(p[:,:,3:].reshape(-1,4))
    ang=np.rad2deg((r0.inv()*r1).magnitude()).max()
    check(err<.00005 and ang<.02,'Readback and public MJCF forward kinematics disagree')
    return dict(bodies=int(len(ref)),max_internal_position_mm=float(1000*err),max_internal_angle_deg=float(ang))


def verify_source(data,experiment,hf=None):
    meta=source.load(data/'episode.json')
    check(source.sha(data/'episode.json')==experiment['metadata'] and
          source.sha(data/'observed.npz')==experiment['signals'],'Episode fingerprint mismatch')
    check(meta['task']==experiment['task'] and meta['episode']==experiment['episode'] and meta['fps']==30,
          'Unexpected demonstration or clock')
    with np.load(data/'observed.npz') as z:
        check(np.allclose(z['t'],np.arange(meta['frames'])/30,atol=1.e-5,rtol=0),'Wrong source clock')
        check(hashlib.sha256(z['action'].tobytes()).hexdigest()==meta['action_sha256'],'Action checksum mismatch')
        if hf is not None:
            fresh,inputs=source.metadata(hf,meta['task'],meta['episode'])
            check(fresh==meta and all(np.array_equal(z[k],v) for k,v in inputs.items()),'Different public source data')
            from PIL import Image
            for key,st in meta['streams'].items():
                if (data/(key+'.png')).is_file():
                    check(np.array_equal(np.asarray(Image.open(data/(key+'.png'))),source.frame(hf,st)),
                          'Different frame-zero reference')
    return meta


def verify_trial(data,run,experiment):
    meta=verify_source(data,experiment)
    info=source.load(run/'construction.json')
    ref,fit=scene.build_config(meta,experiment['clicks'])
    scene.validate(info['configuration'],ref)
    # Least-squares roundoff differs between the host and Isaac's SciPy builds.
    cal=info['calibration']
    check(cal['evidence']==fit['evidence'] and info['station']['task']==meta['task'] and
          all(np.allclose(cal['camera'][k],x,rtol=0,atol=2e-7) for k,x in fit['camera'].items()) and
          all(np.allclose(cal['poses'][k],x,rtol=0,atol=1.1e-6) for k,x in fit['poses'].items()),
          'Camera or task changed')
    check(info['contact_scope']=='all' and len(info['shapes'])>0,'Insufficient physical evidence')
    ctrl=verify_control(info,experiment)
    with np.load(data/'observed.npz') as x,np.load(run/'states.npz') as z,np.load(run/'steps.npz') as w:
        check(x['q'][0].tolist()==info['station']['q0'],'Wrong joint initialization')
        sig=diagnostics.signal_check(x['action'],z['commands'],w['inputs'],int(w['hz']))
        check(sig['channels']==14 and sig['rows']==meta['frames'] and x['action'].shape[1]==14,'Wrong command log')
        motor=verify_motors(x['action'],x['q'][0],ctrl,w,z,experiment['mode']=='loaded')
        kin=verify_fk(info,z)
    with np.load(run/'contacts.npz') as c:
        count=len(c['step'])
        check(c['point'].shape==(count,3) and np.isfinite(c['point']).all() and
              np.all(np.diff(c['step'])>=0),'Invalid contact witnesses')
        paths={s['path'] for s in info['shapes']}
        for name,n in info['station']['convex_pieces'].items():
            paths.update(f'/World/E000/{name}/convex_{j:02d}' for j in range(n))
        check(set(c['a']).union(c['b'])<=paths,'Unknown contact labels')
    return dict(inputs=sig,motors=motor,kinematics=kin,contacts=count)
