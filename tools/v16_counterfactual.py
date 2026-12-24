"""Pair two measured replays differing in exactly one initial XY. Never modify their clocks."""
import os,argparse,subprocess,math
from pathlib import Path
from contextlib import ExitStack
import numpy as np
from PIL import Image,ImageDraw
from experiments.io import ROOT,load,sha,write
from experiments.new_press import checked
from v11.metric import check
from v12.tracking import names,groups
from v15.windows import events
from v16.handling import carry
from tools.v15_compare import from_render
from tools.study_compare import reader
from tools.compare11 import label,NAVY,GLOW,WHITE,SURFACE,DIM,CORAL

def intervention(a,b,labels):
    def canonical(config):
        recipe=config['recipe']
        # The original V15 constructor defaults to rigid pads when the
        # multiplier is omitted. The active readbacks are checked below.
        return {**recipe,'build':{'pad_scale':0.,**recipe.get('build',{})}}
    check(canonical(a)==canonical(b),'Changed physical construction')
    for field in ('policy','calibration'):
        check(a[field]==b[field],'Changed '+field)
    x,y=a['environment'],b['environment']
    check(x['table_mm']==y['table_mm'] and x['model']==y['model'],'Changed table or physical parameter')
    delta=np.subtract(y['layout'],x['layout'])
    check(delta.shape==(len(labels),4) and np.isfinite(delta).all(),'Different identities')
    changed=np.flatnonzero(np.any(delta!=0,axis=1))
    check(len(changed)==1 and np.all(delta[:,2:]==0),'Expected one initial XY and nothing else')
    i=int(changed[0])
    return dict(object=labels[i],dx_mm=delta[i,0],dy_mm=delta[i,1])

def main():
    cli=argparse.ArgumentParser(description=__doc__)
    for key in ('study','before','after','stage','movie'):cli.add_argument(key,type=Path)
    cli.add_argument('--event',required=True)
    cli.add_argument('--trial',required=True)
    a=cli.parse_args()
    summary=load(a.study/'summary.json')
    nominal=next(r['id'] for r in summary['rows'] if r['operator']=='baseline')
    x,_,old=from_render(a.study,a.before,a.stage/'before',nominal)
    y,_,new=from_render(a.study,a.after,a.stage/'after',a.trial)
    check(x['command_sha256']==y['command_sha256'] and old['cuts']==new['cuts'],'Different robot inputs or camera schedule')
    t,ep=old['task'],old['episode']
    change=intervention(x['config'],y['config'],names(t))
    for filename in ('active.json','asset-cooked.json','finger-rays.json','inertia.json','shapes.json','cooked.json'):
        files=[a.study/'runs'/r['run']/filename for r in (x,y)]
        if not any(p.is_file() for p in files):continue
        readings=[load(p) for p in files]
        if filename=='asset-cooked.json':
            for d in readings:d.pop('construction_sha256')
        check(readings[0]==readings[1],'Different active physics or geometry in '+filename)
    params='recipe.json' if t==39 else 'config.json'
    cfg=[load(a.study/'runs'/r['run']/params)['params'] for r in (x,y)]
    check(cfg[0]==cfg[1],'Different active simulation parameters')
    window=next(w for w in events(t,ep) if w.name==a.event)
    src=load(a.study/'models/expert-1/robot-only.json')
    anchor=next(v for v in src['events'] if v['name']==a.event)['load']
    lo,hi=max(0,anchor-60),min(old['frames']-1,window.release[-1]+30)
    check(old['frames']==new['frames']==src['frames'] and old['step']==new['step']==1 and old['first']==new['first']==0,'Timeline substitution')
    n=hi-lo+1
    traces=[]
    for trial in (x,y):
        run=a.study/'runs'/trial['run']
        qualification=carry.inspect(t,ep,run)
        check(not any(z['stage']==a.event for z in qualification['unexpected']),
              'Unintended lift during this event. Do not present it as a clean intervention.')
        record=load(a.study/'reviews'/trial['id']/'quality.json')
        result=next(r for r in record['gates']['interaction']['rows'] if r['stage']==a.event)
        obj=result['object']
        with np.load(run/'states.npz',allow_pickle=False) as z:xyz=z['pose'][:,groups(t)[obj][0],:3].astype(float)*1000
        check(obj!=change['object'],'Target itself was moved')
        displacement=np.linalg.norm(xyz[:,:2]-xyz[0,:2],axis=1)
        height=xyz[:,2]-xyz[0,2]
        traces.append(dict(shift=displacement,z=height,event=result['status'],trial=trial['id']))
    pos=change['object'].replace('_',' ').title()
    target=obj.replace('_',' ').title()
    decision=next(d for d in summary['decisions'] if a.trial in d['candidate'])
    status='Retained' if a.trial in summary['selected']['expert-1'] else ('Rolled back' if not decision['promoted'] else 'Diagnostic')
    meta=load(ROOT/f'examples/v10/task{t}/evidence/{ep}.json')
    check(meta['sources']['obs.npz']==src['source'],'Wrong real observation')
    mirror=Path(os.getenv('ROBO_HF',ROOT.parents[1]/'hf_datasets/real-robodojo-teleop-500'))
    def graph(panel,field,left,top,w,h,title,include):
        draw=ImageDraw.Draw(panel)
        label(draw,(left,top-20),title,DIM,19,True)
        low=min(0.,*(np.min(s[field][lo:lo+include]) for s in traces))
        high=max(1.,*(np.max(s[field][lo:lo+include]) for s in traces))
        high=math.ceil(high/10)*10
        low=math.floor(low/10)*10
        X=lambda f:left+w*(f-lo)/max(1,include-1)
        Y=lambda z:top+h*(high-z)/(high-low)
        for bound in (low,high):
            draw.line([left,Y(bound),left+w,Y(bound)],fill='#406179',width=1)
            label(draw,(left-10,Y(bound)),str(bound),DIM,15,False,'rm')
        for s,color in zip(traces,(CORAL,GLOW),strict=True):
            draw.line([(X(k),Y(s[field][k])) for k in range(lo,lo+include)],fill=color,width=3)
        return X
    canvas=Image.new('RGB',(1920,1080),NAVY)
    dg=ImageDraw.Draw(canvas)
    dg.rectangle((15,12,1905,86),fill=SURFACE)
    label(dg,(32,47),f'Controlled replay   /   {target}',WHITE,28,True)
    label(dg,(745,47),f'Only {pos} moves at reset     X {change["dx_mm"]:+.2f}   Y {change["dy_mm"]:+.2f} mm',GLOW,22,True)
    for j,(name,c) in enumerate([('REAL',WHITE),('NOMINAL',CORAL),('ONE XY CHANGE',GLOW)]):
        left=25+630*j
        label(dg,(left,116),name+'   /   OVERHEAD',c,19,True)
        label(dg,(left,508),name+'   /   WRIST',c,19,True)
    dg.rectangle((15,885,1905,1066),fill=SURFACE)
    label(dg,(34,911),'TARGET SHIFT AT REAL ANCHOR',DIM,17,True)
    label(dg,(34,955),f"{traces[0]['shift'][anchor]:.1f}   →   {traces[1]['shift'][anchor]:.1f} mm",WHITE,32,True)
    label(dg,(34,1006),f"Event   {traces[0]['event'].upper()}  →  {traces[1]['event'].upper()}",GLOW,21,True)
    label(dg,(34,1041),'Full trial   /   '+status,CORAL,19,True)
    gx=graph(canvas,'shift',501,940,575,100,'XY shift from reset to the grip anchor · mm',anchor-lo+1)
    gz=graph(canvas,'z',1190,940,670,100,'Object origin rise from reset · mm',n)
    with ExitStack() as stack:
        def stream(tag):
            video=next(s for s in meta['sources'] if s.startswith('videos/observation.images.'+tag+'/'))
            return stack.enter_context(reader(checked(mirror,video),n,meta['camera_offsets_s'][tag]+lo/30))
        overhead=stream('topdown_left')
        cameras=[stream('wrist_'+k+'_left') for k in ['left','right']]
        sims=[stack.enter_context(reader(folder/(view+'.mp4'),n,lo/30))
              for view in ('top','wrist') for folder in (a.before,a.after)]
        args=['ffmpeg','-nostdin','-v','error','-f','rawvideo','-pix_fmt','rgb24','-s','1920x1080','-r','30','-i','-','-an',
              '-filter_threads','1','-threads','4','-c:v','libx264','-crf','17','-preset','veryfast','-pix_fmt','yuv420p','-movflags','+faststart',str(a.movie)]
        with subprocess.Popen(args,stdin=subprocess.PIPE) as pipe:
            for f in range(lo,hi+1):
                image=canvas.copy()
                side=next(r[2] for r in reversed(old['cuts']) if r[0]<=f)
                real=[cam() for cam in cameras][side]
                for k,r in enumerate([overhead(),sims[0](),sims[1](),real,sims[2](),sims[3]()]):
                    image.paste(r.resize((608,342),Image.Resampling.LANCZOS),(25+630*(k%3),134+392*(k//3)))
                draw=ImageDraw.Draw(image)
                label(draw,(1886,47),f'{f/30:.2f} s  ·  F {f}',WHITE,23,True,'rm')
                for tick in (gx(min(anchor,f)),gz(f)):draw.line((tick,934,tick,1047),fill=WHITE,width=2)
                pipe.stdin.write(image.tobytes())
        check(pipe.returncode==0,'Failed to encode the full comparison')
    write(a.movie.with_suffix('.json'),dict(version=summary['version'],freeze=summary['freeze'],command=src['command_sha256'],
          event=a.event,range=[lo,hi],anchor=anchor,intervention=change,decision=status,
          measured_window=[dict(trial=s['trial'],shift_at_anchor_mm=s['shift'][anchor],event=s['event']) for s in traces],
          sha256=sha(a.movie),scope='Sensitivity to the initial placement in simulation. A real-world cause is unconfirmed.'))

if __name__=='__main__':main()
