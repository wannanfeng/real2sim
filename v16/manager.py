"""One-owner measured reach localization, dynamic continuation and independent validation."""
from pathlib import Path
import time
import numpy as np
from experiments.io import digest,load,write,plain,sha
from v11 import strict,environment,priors
from v11.metric import check
from v13 import lab,solver
from v15 import windows,runner,construction
from v15.guarded.registration import Guard
from v15.settle.manager import Manager as Parent
from . import flight,locate,explore,trace

PIN=Path(__file__).with_name('worker.py')

def permitted(manager,owner,ep):
    check(not manager.lab.lock and manager.p['roles']=={owner:[ep]} and manager.p['calibration']==[ep],
          'Search requires a single unsealed calibration recording')

def confirm_prefix(inputs,opts,plan,end):
    check(inputs==dict(source=strict.signature(plan.q),last=end,isolated=False,
          candidates=[o['environment'] for o in opts],scale=[o['scale'] for o in opts]),
          'Changed FK prefix, material, command stream or initial transforms')

def paired(task,folder):
    data=load(folder/'paired.json')
    expected=60*strict.STEPS[task]
    with np.load(folder/'screen.npz',allow_pickle=False) as z:x=z['pose'][:,0].astype(float)
    with np.load(folder/'finer.npz',allow_pickle=False) as z:
        y=z['pose'].astype(float)
        check(int(z['hz'])==data['rate']==expected,'Unregistered second integration rate')
    lab.compare_reextraction(data['comparison'],solver.difference(task,x,y))
    for k in ('fk','pads'):
        m,a=data[k]
        check(0.<=m<=strict.RULES['max_position_error_mm'] and 0.<=a<=strict.RULES['max_rotation_error_deg'],
              'Kinematic control mismatch')
    return data['comparison'],x,y

def risk(task,ep,trial,folder):
    comparison,a,b=paired(task,folder)
    # Use the earliest loss of reproducible carry, including repeated attempts.
    # A scene with two identical misses cannot win on numerical stability alone.
    plan=flight.replay(task,ep)
    rows=[]
    from v15.search import delta_score
    for w in windows.events(task,ep):
        one=delta_score(a,plan.transforms,w)
        two=delta_score(b,plan.transforms,w)
        rows.append(dict(name=w.name,regular=one['credit'],finer=two['credit'],
                       lift_mm=one['lift_mm'],finer_lift_mm=two['lift_mm']))
    holds=sum(r['regular']*r['finer'] for r in rows)
    issues=sum(x['status']!='pass' for x in comparison['objects'].values())
    top=max(x['position_peak_mm'] for x in comparison['objects'].values())
    loss=trial['witness'].get('isolated',{}).get('loss')
    if loss is None:loss=2.*sum(1-r['regular'] for r in rows)
    merit=float(loss+1.5*(len(rows)-holds)+.2*issues+min(4.,np.log1p(top/100.)))
    return dict(folder=folder.name,priority=merit,paired_holds=holds,windows=rows,
                peak_mm=top,unstable=issues,record=sha(folder/'paired.json'))

class Manager(Parent):
    def fit(self,owner):
        ep,=self.p['roles'][owner]
        permitted(self,owner,ep)
        plan=flight.replay(self.task,ep)
        self.lab.record(f'models/{owner}/robot-only.json',dict(plan.summary(),channels=plain(plan.channels)))
        if self.lab.live:print('ARM-ONLY FK',ep,len(plan.q),'frames',len(plan.events),'load windows',flush=True)
        return super().fit(owner)

    def issue(self,owner,round_no,configs,operator,split='calibration'):
        names=super().issue(owner,round_no,configs,operator,split)
        if split!='calibration':return names
        for name in names:
            r=self.lab.results[name]
            ep=r['row']['episode']
            summary=trace.examine(self.task,ep,self.lab.root/'runs'/r['row']['run'],r['review'])
            self.lab.record(f'feedback/{name}-arm-contact.json',summary)
        return names

    def physical_screen(self,owner,ep,tag,opts,slot=0,end=None):
        permitted(self,owner,ep)
        isolated=end is None
        check(len(opts)==1 if isolated else 1<=len(opts)<=18,'Invalid physical bank size')
        for opt in opts:
            env=opt['environment']
            environment.validate(self.task,ep,env)
            priors.validate(self.p['physical_prior'],env['model'])
            construction.validate(self.task,runner.candidate_recipe(opt['scale']))
        request=dict(candidates=[o['environment'] for o in opts],scale=[o['scale'] for o in opts],isolated=isolated)
        if not isolated:request['end']=end
        root=self.lab.root
        key=owner+'-'+tag
        dest=root/'screen'/key
        receipt=root/'receipts'/(key+'.json')
        self.lab.record(f'proposals/{key}.json',dict(owner=owner,episode=ep,inputs=request))
        if self.lab.live and not receipt.exists():
            if dest.exists():dest.rename(dest.with_name(dest.name+'.incomplete.'+str(time.time_ns())))
            kwargs=dict(worker16=sha(PIN)) if isolated else {}
            rec=self.lab.services[slot].request('paired' if isolated else 'screen',ep,dest,settings=request,**kwargs)
            write(receipt,dict(inputs=digest(request),response=rec))
        record=load(receipt)
        rec=record['response']
        check(record['inputs']==digest(request),'Changed physical proposal')
        expected={'screen.npz','inputs.json'}
        if isolated:
            expected.update(['construction.usdc','environment.json','asset-cooked.json','finger-rays.json','paired.json',
                             'finer.npz','recipe.json' if self.task==39 else 'config.json'])
            check(rec['worker16']==sha(PIN),'Changed worker')
        check(set(rec['traces'])==expected,'Missing diagnostic trace')
        lab.verify_files(dest,rec)
        if isolated:
            runner.verify_clock(load(dest/'inputs.json'),self.task,ep,opts,True)
            paired(self.task,dest)
        else:confirm_prefix(load(dest/'inputs.json'),opts,flight.replay(self.task,ep),end)
        return dest,sha(receipt)

    def bank(self,ep,owner,tag,options,isolated=False,slot=0):
        if isolated and self.task!=17:
            return self.physical_screen(owner,ep,tag,options,slot)
        return super().bank(ep,owner,tag,options,isolated,slot)

    def screen_grasps(self,owner,ep,config):
        permitted(self,owner,ep)
        guard=Guard(self.task,ep,config)
        plan=flight.replay(self.task,ep)
        first=self.lab.results[f'{owner}-r00-ep{ep}']
        run=self.lab.root/'runs'/first['row']['run']
        book=locate.candidates(guard,plan,run)
        targets=explore.target_set(self.task,first['review']['gates']['interaction']['rows'],book)
        self.lab.record(f'models/{owner}/sweep.json',dict(targets=targets,shapes=sha(run/'asset-cooked.json'),fields=book))
        options,end=explore.prefix(self.task,ep,guard,plan,book,targets)
        if not options:return super().screen_grasps(owner,ep,config)
        path,key=self.physical_screen(owner,ep,'approach',options,end=end)
        with np.load(path/'screen.npz',allow_pickle=False) as data:x=data['pose']
        check(x.shape==(end+1,len(options),strict.BODIES[self.task],7),'Wrong prefix length or object map')
        eligible,table=explore.advance(plan,targets[0],options,x,config['environment'])
        self.lab.record(f'proposals/{owner}-prefix.json',dict(end=end,results=table,parents=eligible,receipt=key))
        if self.lab.live:print('PREFIX',ep,end,len(options),'proposals',len(eligible),'parents',flush=True)
        next_bank=explore.expand(guard,book,targets,eligible)
        if not next_bank:return super().screen_grasps(owner,ep,config)
        return self.evaluate_bank(ep,owner,'continuation',next_bank)

    def shortlist(self,owner,ep,config):
        trials=super().shortlist(owner,ep,config)
        if self.task==17 or not trials:return trials
        scores=[risk(self.task,ep,row,self.lab.root/'screen'/row['witness']['folder']) for row in trials]
        order=sorted(range(len(scores)),key=lambda i:scores[i]['priority'])
        self.lab.record(f'models/{owner}/paired-selection.json',dict(order=order,scores=scores))
        return [trials[i] for i in order]
