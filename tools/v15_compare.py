"""Build a comparison only when solved timelines, recorded arrays and source identity match."""
from pathlib import Path
from unittest.mock import patch
import argparse,os,sys,shutil
import numpy as np
from experiments.io import load,write,sha,ROOT
from tools import compare11

def from_render(study,render,stage,trial=None):
    summary=load(study/'summary.json')
    if summary['freeze']!=sha(study/'freeze.json'):raise ValueError('Changed freeze')
    from tools.v15_review import extract
    record=extract(study)
    chosen,=summary['selected']['expert-1']
    tid=trial or chosen
    if not any(row['id']==tid for row in record['attempts']):raise ValueError('Missing calibration trial')
    row=next(r for r in summary['rows'] if r['id']==tid)
    m=load(render/'manifest.json')
    source=study/'runs'/row['run']
    old=Path(m['run'])
    receipt=study/'receipts'/(row['run']+'-solve.json')
    if (not row['verdict']['strict_verified'] or row['simulation']['solve']!=sha(receipt) or
            m['task']!=summary['task'] or m['episode']!=row['episode'] or
            m['sha256']!=sha(source/'replay.usdc') or m['sha256']!=sha(old/'replay.usdc')):
        raise ValueError('Rendered trajectory mismatch')
    for filename,h in load(receipt)['response']['traces'].items():
        if sha(source/filename)!=h:raise ValueError('Changed solver input')
    for file in ('robot.npz','states.npz','substeps.npz'):
        with np.load(source/file) as a,np.load(old/file) as b:
            if set(a)!=set(b) or not all(np.array_equal(a[k],b[k]) for k in a):
                raise ValueError('Different solved arrays')
    for file in ('environment.json','switches.json'):
        if (source/file).exists() and load(source/file)!=load(old/file):raise ValueError('Changed scene')
    stage.mkdir(parents=True,exist_ok=False)
    for file in source.iterdir():
        if file.is_file() and file.name!='verdict.json':(stage/file.name).symlink_to(file.resolve())
    write(stage/'verdict.json',row['verdict'])
    for view in ('top','wide','wrist','profile'):
        (stage/(view+'.mp4')).symlink_to((render/(view+'.mp4')).resolve())
    write(stage/'manifest.json',dict(m,run=str(stage.resolve()),freeze=summary['freeze'],trial=tid))
    return row,summary,m

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('study',type=Path)
    p.add_argument('render',type=Path)
    p.add_argument('work',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--trial',help='Explicit calibration diagnostic. Non-selected trials are marked on every frame.')
    args=p.parse_args()
    row,summary,m=from_render(args.study,args.render,args.work,args.trial)
    prior=compare11.label
    v=row['verdict']
    selected=row['id'] in summary['selected']['expert-1']
    decision=next((d for d in summary['decisions'] if row['id'] in d['candidate']),{})
    label_text=('ACCEPTED' if v['accepted'] else 'PROVISIONAL') if selected else (
        'ROLLED BACK' if decision.get('promoted') is False else 'DIAGNOSTIC')
    def label(g,xy,txt,*a,**kw):
        if not selected and xy==(46,956):txt='NOT SELECTED'
        if xy==(46,39):
            prior(g,xy,txt,compare11.WHITE,25,True)
            state=label_text
            return prior(g,(320,40),state,compare11.GLOW if v['accepted'] else compare11.CORAL,16,True)
        if xy==(834,40):txt='V'+summary['version'].rsplit('-',1)[-1]+'  /  FOLLOWER  ·  30 Hz' 
        return prior(g,xy,txt,*a,**kw)
    path=Path(os.getenv('ROBO_HF',ROOT.parents[1]/'hf_datasets/real-robodojo-teleop-500'))
    with patch.object(compare11,'label',label):compare11.compose(args.work,args.output,path)
    write(args.output.with_suffix('.json'),dict(version=summary['version'],task=m['task'],episode=m['episode'],trial=row['id'],
          study=summary['freeze'],render_freeze=m['freeze'],playback=m['sha256'],movie=sha(args.output),frames=m['frames'],
          trial_score=v['score'],selected=selected,status=label_text,accepted=v['accepted'],quality=v['quality']['sections'],
          note='The four RTX views are reused only for an identical solved USD and all equal recorded-state, substep and kinematic arrays. Wrist framing is illustrative.'))
if __name__=='__main__':main()
