"""Offline arm and object timeline. Require the same physical evidence used by the controller."""
from pathlib import Path
import argparse,base64,io,json,os
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from PIL import Image
from experiments.io import ROOT,load,sha,plain
from experiments.new_press import checked
from v11 import sensors,strict
from v11.metric import check
from v12.tracking import groups
from v15.windows import events
from v16.flight import replay
from v16.trace import examine
from v16.handling import carry
from v16.admission.chain import observations
from tools.v15_review import extract

def stills(root):
    data=load(root/'protocol.json')
    ep,=data['calibration']
    check(data['mode']=='repair' and len(data['roles'])==1,'Use a single calibration recording')
    t=data['task']
    meta=load(ROOT/f'examples/v10/task{t}/evidence/{ep}.json')
    source=load(root/'models/expert-1/robot-only.json')
    check(meta['sources']['obs.npz']==source['source'],'Different robot or video capture')
    mirror=Path(os.getenv('ROBO_HF',ROOT.parents[1]/'hf_datasets/real-robodojo-teleop-500'))
    def wrist(j):
        tag=('wrist_left_left','wrist_right_left')[j]
        need=[x['load'] for x in source['events'] if x['arm']==j]
        if not need:return {}
        label=next(s for s in meta['sources'] if s.startswith('videos/observation.images.'+tag+'/'))
        path=checked(mirror,label)
        frames=sensors._decode(path,meta['camera_offsets_s'][tag],need,False)
        result={}
        for k,frame in frames.items():
            f=io.BytesIO()
            Image.fromarray(frame).save(f,format='JPEG',quality=89)
            result[f'{j}-{k}']='data:image/jpeg;base64,'+base64.b64encode(f.getvalue()).decode('ascii')
        return result
    with ThreadPoolExecutor(max_workers=2) as pool:
        a,b=pool.map(wrist,(0,1))
    return dict(source=source['source'],views={**a,**b})

def precision(x,n=2):
    return np.asarray(x,dtype=float).round(n).tolist()

def matched_clocks(root, row, pose):
    """Bind both physical integrations to the frozen job and measured frame grid."""
    probe = root / 'receipts' / (row['run'] + '-probe.json')
    check(sha(probe) == row['simulation']['probe'], 'Changed integration receipt')
    receipt = load(probe)['response']['traces']
    report = load(root / 'reviews' / row['id'] / 'probe.json')
    base = report['same_clock']['hz']
    check(base > 0 and base % 30 == 0, 'Invalid integration clock')
    eligible = sorted(i['hz'] for i in report['convergence']
                      if i['reference_hz'] == base and i['hz'] > base and i['hz'] % base == 0)
    if not eligible:
        return base, None, None
    def read(rate):
        path = root / 'diagnostics' / row['run'] / f'x{rate // base}.npz'
        check(sha(path) == receipt[path.name], 'Changed integration trace')
        with np.load(path, allow_pickle=False) as data:
            raw = data['pose']
            stride = rate // 30
            check(int(data['hz']) == rate and raw.shape == ((len(pose)-1)*stride+1, *pose.shape[1:])
                  and np.isfinite(raw).all(), 'Clock or pose count mismatch')
            return raw[::stride].astype(float)
    check(np.array_equal(read(base), pose), 'A repeated solve produced a different motion')
    return base, eligible[0], read(eligible[0])


def build(root,media):
    rec=extract(root)
    task=rec['task'];ep=rec['episode']
    model=root/'models/expert-1'
    plan=replay(task,ep)
    arms=load(model/'robot-only.json')
    expected=dict(plan.summary(),channels=plain(plan.channels))
    check(arms==expected and rec['command']==strict.signature(plan.q[1:]),'Arm pass mismatch')
    still=load(media/f'{task}-{ep}.json') if media else stills(root)
    check(still['source']==plan.source,'Wrist evidence from a different recording')
    channel=[dict(tip=precision(row['tip_mm']),gap=precision(row['aperture_mm']),
              axis=precision(row['axis'],4),deg=precision(row['rotation_deg'],3)) for row in arms['channels']]
    trials=[]
    rows={r['id']:r for r in load(root/'summary.json')['rows']}
    nominalID=next(x['id'] for x in rec['attempts'] if x['operator']=='baseline')
    nominal=load(root/'runs'/nominalID/'environment.json')
    windows=events(task,ep)
    for r in rec['attempts']:
        i=r['id'];run=root/'runs'/i
        q=load(root/'reviews'/i/'quality.json')
        info=load(root/'feedback'/(i+'-arm-contact.json'))
        check(info==examine(task,ep,run,q),'Contact record differs from the physical log')
        with np.load(run/'states.npz',allow_pickle=False) as z:
            pose=z['pose'].astype(float)
        hz,hz2,probe=matched_clocks(root,rows[i],pose)
        verified=carry.inspect(task,ep,run)
        if 'foreign_carry' in q:check(q['foreign_carry']==verified,'Foreign-object check mismatch')
        observed=observations(task,plan,run)
        log=root/'feedback'/(i+'-incidents.json')
        if rec['version'] in ('EvidenceReplay-16.1','EvidenceReplay-16.2'):check(log.is_file() and load(log)==observed,'Incorrect pre-grasp incident list')
        env=load(run/'environment.json')
        check(env==load(root/'reviews'/i/'environment.json'),'Different initial scene')
        cases=[]
        for event,w in zip(info['events'],windows,strict=True):
            # A cap is the moving element in a press. Otherwise show the rigid
            # root. A root track is not sufficient to score free band behavior.
            members=groups(task)[event['object']]
            body=members[-1] if w.expect=='press' else members[0]
            begin=max(0,min(event['onset_frame']-20,event['load_frame']-35))
            end=min(len(plan.q)-1,w.release[1]+30)
            trace=pose[begin:end+1,body,:3]*1000
            from scipy.spatial.transform import Rotation
            rotation=Rotation.from_quat(pose[begin:end+1,body,3:])
            start=rotation[event['load_frame']-begin]
            turned=np.degrees((start.inv()*rotation).magnitude())
            pos=event['load_frame']
            row=members[0]
            first=next(j for j in plan.events if j['object']==w.obj)
            incident=next((x for x in observed['events'] if x['object']==event['object'] and first['name']==w.name),None)
            idx=first['object']
            shift=np.subtract(env['layout'][idx][:2],nominal['layout'][idx][:2])
            flagged=[j for j in verified['unexpected'] if j['stage']==event['stage']]
            if flagged:
                note=', '.join(x['bystander']+' ('+str(x['frames'])+' frames)' for x in flagged)
                event=dict(event,outcome='blocked',reason='Additional unintended-carry check failed. Also lifted '+note+'. The original event status was '+event['outcome']+'.')
            alternate=None if probe is None else precision(probe[begin:end+1,body,:3]*1000)
            delta=None if probe is None else precision(np.linalg.norm(trace-probe[begin:end+1,body,:3]*1000,axis=1),3)
            cases.append(dict(event,hz=hz,hz2=hz2,alternate=alternate,separation=delta,incident=incident,shift=precision(shift),initial=precision(env['layout'][idx][:2]),start=begin,end=end,xyz=precision(trace),turn=precision(turned),
                release=w.release[0],press=w.expect=='press',part=w.part,miss=w.expect=='miss',
                still=f'{w.arm}-{pos}',title=event['stage'].replace('_',' ')))
        trials.append(dict(id=i,version=rec['version'].split('-')[-1],table=env['table_mm'],label='Selected' if r['selected'] else ('Rolled back' if r['regressions'] else 'Diagnostic'),
                           score=r['crf'],accepted=r['accepted'],events=cases,numerical=r['numerical'],
                           passCount=r['sections']['interaction'].get('pass',0),total=len(r['events'])))
    return dict(task=task,episode=ep,frames=len(plan.q),trial=next(i for i,r in enumerate(rec['attempts']) if r['selected']),
                trials=trials,arms=channel,stills=still['views'],freeze=rec['freeze'])

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('studies',nargs='+',type=Path)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--media',type=Path)
    p.add_argument('--diagnostics',type=Path,nargs='*',default=[])
    p.add_argument('--stills',action='store_true')
    a=p.parse_args()
    if a.stills:
        a.out.mkdir(parents=True,exist_ok=True)
        for folder in a.studies:
            proto=load(folder/'protocol.json')
            ep,=proto['calibration']
            file=a.out/f"{proto['task']}-{ep}.json"
            file.write_text(json.dumps(stills(folder),allow_nan=False))
            print('Wrist stills',file,flush=True)
        return
    items=[build(folder,a.media) for folder in a.studies]
    for path in a.diagnostics:
        earlier=build(path,a.media)
        dest=next(x for x in items if x['task']==earlier['task'] and x['episode']==earlier['episode'])
        check(earlier['arms']==dest['arms'] and earlier['frames']==dest['frames'],'Different reference paths')
        for record in earlier['trials']:
            if record['label']=='Selected':continue
            record['evidence']=earlier['freeze']
            dest['trials'].append(record)
    template=Path(__file__).with_suffix('.html').read_text()
    dest=json.dumps(items,allow_nan=False,separators=(',',':')).replace('<','\\u003c')
    a.out.write_text(template.replace('/*REPLAYS*/',dest))
    print('Verified',len(items),'recordings',a.out)

if __name__=='__main__':main()
