"""Evidence-preserving replay, selection and offline recomputation."""
from copy import deepcopy
from pathlib import Path
import json

from . import diagnostics,evaluation,integrity,scene,register_press
from .source import PKG,load,write,sha,prepare,vendor
from .station import profile

CORE='robot yam station registration scene solve source worker'
AUDIT='integrity diagnostics eval_data eval_goals eval_process evaluation study'
SOLVED=('construction.json','construction.usdc','states.npz','steps.npz','contacts.npz')


def pins(task):
    files=(CORE+' '+AUDIT+' '+{17:'register_press',5:'mugs',39:'sorting'}[task]).split()
    return dict({k:sha(PKG/(k+'.py')) for k in files},pipeline=sha(PKG.parent/'pipeline.py'))


def amend(c,changes):
    new=deepcopy(c)
    if not isinstance(changes,dict) or not changes:
        raise ValueError('Use an object edit map')
    for obj,parameters in changes.items():
        if obj not in new['objects'] or type(parameters)!=dict:
            raise ValueError('Only existing scene members are editable')
        new['objects'][obj].update(parameters)
    scene.validate(new,c)
    if new==c:
        raise ValueError('No scene change')
    return new


def mechanics(cfg):
    return {name:{k:v for k,v in fields.items() if k not in ('pose','kind')}
            for name,fields in cfg['objects'].items()}


def freeze(base,cfg):
    return dict(task=base['task'],profile=base['profile'],mode=base['mode'],servo=base['servo'],
                identification=base['identification'],mechanics=mechanics(cfg),code=base['code'])


def setup(root,hf,task,episode,mode,identification,servo,clicks=None,changes=None,template=None):
    vendor()
    root.mkdir(parents=True,exist_ok=False)
    data=root/'evidence'
    meta,_=prepare(hf,task,episode,data)
    auto=task==17 and clicks is None
    if auto:
        clicks=register_press.detect(data)
    cfg,fit=scene.build_config(meta,clicks)
    if template:
        if changes is not None or task!=template['task'] or not auto:
            raise ValueError('Only automatic frame-zero placement is available in transfer')
        for name,fields in template['mechanics'].items():
            cfg['objects'][name].update(fields)
        scene.validate(cfg,scene.build_config(meta,clicks)[0])
    elif changes:
        cfg=amend(cfg,changes)
    write(data/'registration.json',fit)
    write(data/'analogues.json',load(PKG/'analogues.json'))
    write(data/'initial.json',cfg)
    base=dict(task=task,episode=episode,metadata=sha(data/'episode.json'),signals=sha(data/'observed.npz'),
              clicks=fit['evidence'],profile=profile(),mode=mode,servo=servo,identification=identification,
              registration='auto' if auto else 'annotation',code=pins(task),
              references={p.name:sha(p) for p in data.iterdir() if p.is_file()})
    if template and freeze(base,cfg)!=template:
        raise ValueError('Calibration drift in transfer')
    write(root/'inputs.json',base)
    return load(root/'inputs.json'),cfg


def rank(entry):
    return (int(entry['accepted']),int(entry['task_success']),entry['passed'],entry['goals'],entry['score'])


def select(trials):
    # A failed proposal stays visible. Do not lose a previously validated
    # event or terminal object to a higher average on easy operations.
    winner=None
    history={}
    for key,entry in trials.items():
        if winner is None:
            winner=key
        else:
            top=trials[winner]
            lost=set(top['preserved'])-set(entry['preserved'])
            if not lost and rank(entry)>rank(top):
                winner=key
        history[key]=winner
    return winner,history


def same(record,fresh):
    # Compare recomputed floating point diagnostics across numerical libraries.
    if isinstance(record,dict):
        return type(fresh)==dict and set(record)==set(fresh) and all(same(record[k],fresh[k]) for k in record)
    if isinstance(record,list):
        return type(fresh)==list and len(record)==len(fresh) and all(same(a,b) for a,b in zip(record,fresh))
    if type(record)==float and type(fresh)==float:
        return abs(record-fresh)<=1.e-7*max(1.,abs(fresh))
    return type(record)==type(fresh) and record==fresh


def measure(data,run,base,expected=None,review=False):
    receipt=load(run/'receipt.json')
    if set(receipt['hashes'])!=set(SOLVED) or any(sha(run/k)!=v for k,v in receipt['hashes'].items()):
        raise ValueError('Solver evidence changed or incomplete')
    cfg=load(run/'construction.json')['configuration']
    if expected is not None and cfg!=expected:
        raise ValueError('Solved scene differs from submitted configuration')
    proof=integrity.verify_trial(data,run,base)
    d=diagnostics.evaluate(data,run)
    v=evaluation.evaluate(data,run,d)
    for name,item in [('diagnostic',d),('integrity',proof),('verdict',v)]:
        file=run/(name+'.json')
        if review:
            if not same(load(file),json.loads(json.dumps(item,allow_nan=False,default=lambda t:t.tolist()))):
                raise ValueError('Invalid '+name)
        else:
            write(file,item)
    ok=['goal.'+g['object'] for g in v['goals'] if g['passed']]
    passed=['stage.'+e['stage'] for e in v['events'] if e['passed']]
    return dict(accepted=v['accepted'],task_success=v['task_success'],score=v['score'],
                passed=len(passed),attempts=len(v['events']),goals=len(ok),total_goals=len(v['goals']),
                preserved=passed+ok,failed=v['failed'],warnings=v['warnings'],reference=v['reference']['complete'],
                checksums={f:sha(run/f) for f in ['diagnostic.json','integrity.json','verdict.json','receipt.json']})


def finish(root,base,trials,status,review=False):
    # The previous public station has the same event metric. Only explicitly
    # recorded source hashes are compatible for offline re-evaluation.
    previous=review and base['mode']!='loaded' and base['code']==load(PKG/'previous.json')[str(base['task'])]
    if (not previous and base['code']!=pins(base['task'])) or any(sha(root/'evidence'/k)!=v for k,v in base['references'].items()):
        raise ValueError('Inputs or experiment code changed during replay')
    winner,history=select(trials)
    result=dict(task=base['task'],episode=base['episode'],selected=winner,selection=history,status=status,
                trials=trials,inputs_sha256=sha(root/'inputs.json'),
                scope='Observed-action PhysX replay. Empirical diagnostic with estimated assets and sparse references.')
    if review:
        if not same(load(root/'summary.json'),result):
            raise ValueError('Summary differs from the recomputed trial ledger')
    else:
        write(root/'summary.json',result)
    return result


def review(root,hf=None):
    vendor()
    base=load(root/'inputs.json')
    data=root/'evidence'
    integrity.verify_source(data,base,hf)
    if base['registration']=='auto' and base['clicks']!=register_press.detect(data):
        raise ValueError('Unreproducible automatic frame-zero placement')
    summary=load(root/'summary.json')
    stats={}
    proposal=load(data/'initial.json')
    for i,run in enumerate(sorted((root/'trials').iterdir())):
        if run.name!=f'{i:03d}':
            raise ValueError('Incomplete trial sequence')
        if i:
            note=load(root/f'proposal-{i-1:03d}.json')['reply']
            if note['base'] not in stats:
                raise ValueError('Unknown proposal base')
            proposal=amend(load(root/'trials'/note['base']/'construction.json')['configuration'],note['changes'])
        stats[run.name]=measure(data,run,base,proposal,review=True)
    return finish(root,base,stats,summary['status'],review=True)
