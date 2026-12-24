"""One-owner repair engine with independent physical validation of every finalist."""
from collections import Counter
from contextlib import nullcontext
from copy import deepcopy
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time
import numpy as np
from experiments.io import load,write,plain,digest,sha
from v11 import strict,environment,hang,priors
from v11.metric import check
from v12 import pose,interaction
from v13 import lab,operators,calibration,graph,manager as original
from v14 import feedback
from v14.loop.entry import Manager as PriorManager
from . import search,construction,windows

def candidate_recipe(scale):
    return dict(build={**construction.BUILD,'pad_scale':float(scale)},solver={})

def verify_clock(source,task,ep,options,isolated):
    q=windows.measurement(task,ep)[0]
    check(source==dict(source=strict.signature(q),last=len(q)-1,isolated=isolated,
          candidates=[item['environment'] for item in options],scale=[item['scale'] for item in options]),
          'Changed trajectory, parameters, isolation mode or reset order')

def projection(row):
    return {k:row[k] for k in ('index','loss','object_loss','overflow_m','windows') if k in row}

def verify_replay(predicted,actual,task):
    with np.load(predicted/'screen.npz',allow_pickle=False) as z, np.load(actual/'states.npz',allow_pickle=False) as s:
        p=z['pose']
        q=s['pose']
    check(p.shape==(len(q),1,strict.BODIES[task],7) and np.isfinite(p).all(),'Missing isolated trace')
    equal=bool(np.array_equal(p[:,0],q))
    difference=float(np.linalg.norm(p[:,0,:,:3]-q[:,:,:3],axis=-1).max()*1000)
    check(equal,'Isolated trial and logged replay diverged. Refusing promotion.')
    return dict(exact=equal,frames=len(p),max_position_difference_mm=difference,
                screen=sha(predicted/'screen.npz'),actual=sha(actual/'states.npz'))

class Manager(PriorManager):
    def bank(self,ep,owner,tag,options,isolated=False,slot=0):
        check(not self.lab.lock and self.p['roles']=={owner:[ep]} and self.p['calibration']==[ep],
              'Screening outside the calibration recording')
        check((len(options)==1 if isolated else 1<=len(options)<=18),'Invalid bank')
        for item in options:
            e=item['environment']
            environment.validate(self.task,ep,e)
            priors.validate(self.p['physical_prior'],e['model'])
            construction.validate(self.task,candidate_recipe(item['scale']))
        root=self.lab.root
        name=owner+'-'+tag
        out=root/'screen'/name
        request=dict(candidates=[c['environment'] for c in options],scale=[c['scale'] for c in options],isolated=isolated)
        self.lab.record('proposals/'+name+'.json',dict(episode=ep,owner=owner,inputs=request))
        receipt=root/'receipts'/(name+'.json')
        if self.lab.live and not receipt.is_file():
            if out.exists():out.rename(out.with_name(out.name+'.incomplete.'+str(time.time_ns())))
            response=self.lab.services[slot].request('screen',ep,out,settings=request)
            write(receipt,dict(inputs=digest(request),response=response))
        record=load(receipt)
        check(record['inputs']==digest(request) and set(record['response']['traces'])=={'inputs.json','screen.npz'},'Invalid screen receipt')
        lab.verify_files(out,record['response'])
        verify_clock(load(out/'inputs.json'),self.task,ep,options,isolated)
        return out,sha(receipt)

    def evaluate_bank(self,ep,owner,tag,options):
        folder,key=self.bank(ep,owner,tag,options)
        with (hang._modules() if self.task==5 else nullcontext()):
            ranked=search.assess(self.task,ep,folder,options)
        self.lab.record(f'proposals/{owner}-{tag}-scores.json',dict(receipt=key,ranked=ranked))
        if self.lab.live:print('SCREEN',ep,tag,len(options),'best loss',round(ranked[0]['loss'],4),flush=True)
        return ranked

    def screen_grasps(self,owner,ep,config):
        options=search.proposals(self.task,ep,config)
        if not options:return []
        ranked=self.evaluate_bank(ep,owner,'source',options)
        if self.p['budget']>1:
            extra=search.refine(self.task,ep,config,ranked)
            if extra:ranked+=self.evaluate_bank(ep,owner,'pooled',extra)
        return sorted(ranked,key=lambda r:r['loss'])

    def shortlist(self,owner,ep,config):
        if self.p['start_env'] or not config['calibration'].get('validated'):return []
        if self.task==17:
            coarse=self.search(owner,ep,config)
            for row in coarse:row['candidate']=dict(environment=row['environment'],scale=0.)
        else:
            coarse=self.screen_grasps(owner,ep,config)
        keep=[]
        seen=set()
        for row in coarse:
            c=row['candidate']
            token=digest([c['environment']['layout'],c['environment']['table_mm'],c['scale']])
            if token in seen:continue
            seen.add(token);keep.append(row)
            if len(keep)>=min(6,self.p['budget']+2):break
        if not keep:return []
        slots=len(self.lab.services) if self.lab.live else 1
        isolated={}
        def run_slot(slot):
            for j in range(slot,len(keep),slots):
                name=f'isolated-{j:02d}'
                isolated[j]=self.bank(ep,owner,name,[keep[j]['candidate']],True,slot)
        with ThreadPoolExecutor(max_workers=slots) as pool:list(pool.map(run_slot,range(slots)))
        result=[]
        for j,row in enumerate(keep):
            out,receipt=isolated[j]
            c=row['candidate']
            if self.task==17:
                from scripts.real2sim.common import strokes
                with np.load(out/'screen.npz',allow_pickle=False) as z:p=z['pose'][:,0]
                stroke=strokes(p.astype(float))
                failures=0
                for w in windows.events(self.task,ep):
                    segment=stroke[w.close[0]:w.release[1]+1,w.obj]
                    if segment.max()<2.7 or segment.max()>5.5 or abs(segment[-1])>.8:failures+=1
                isolated_score=dict(loss=float(failures),failed_frame_travel_checks=failures)
            else:
                with (hang._modules() if self.task==5 else nullcontext()):
                    isolated_score=projection(search.assess(self.task,ep,out,[c])[0])
            result.append(dict(config=lab.configuration(c['environment'],config['calibration'],candidate_recipe(c['scale'])),
                witness=dict(receipt=receipt,folder=out.name,isolated=isolated_score,coarse=projection(row),rank=j)))
        result.sort(key=lambda z:(z['witness']['isolated']['loss'],z['witness']['rank']))
        self.lab.record(f'models/{owner}/isolation.json',result)
        return result

    def fit(self,owner):
        ep,=self.p['roles'][owner]
        t=self.task
        env=self.base(ep)
        fit=calibration.fit(t,ep,env)
        self.lab.record(f'models/{owner}/support.json',dict(inputs=[fit],bound=fit))
        self.lab.record(f'models/{owner}/measurements.json',windows.evidence(t,ep))
        self.lab.record(f'models/{owner}/initial-{ep}.json',dict(raw=pose.evaluate(t,ep,env),checked=calibration.evaluate(t,ep,env,fit)))
        initial=lab.configuration(env,fit,construction.DEFAULT)
        active=self.issue(owner,0,{ep:initial},'baseline')
        seen={lab.fingerprint(initial)}
        history=[];attempts=Counter();ranked=None
        for step in range(1,self.p['budget']+1):
            r=self.lab.results[active[0]]
            v=r['row']['verdict']
            if v['accepted']:break
            info=feedback.classify(r['review'],r['graph'],v)
            if v['crf_only_accepted'] and set(info['counts'])<= {'reobserve','missing_landmark'}:break
            if ranked is None:ranked=self.shortlist(owner,ep,initial)
            options=[]
            for record in ranked:
                c=record['config']
                if lab.fingerprint(c) in seen:continue
                note='Stationary first contact, one support and one global passive pad law. Preserve all earlier evidence on the continuous recording.'
                item=operators.new_item('support_search','station','all',['station'],note,record['witness'],c)
                item.update(episode=ep,invalidation=graph.invalidate(r['graph'],item['affected']))
                options.append(item)
            if not options:break
            index=self.adviser.choose(owner,[r],options,history)
            pick=options[index]
            self.lab.record(f'models/{owner}/menu-{step}.json',dict(current=active,feedback=info,options=options,selected=index))
            op=pick['operator']
            c=pick['config']
            seen.add(lab.fingerprint(c))
            ids=self.issue(owner,step,{ep:c},op)
            row=self.lab.results[ids[0]]['row']
            witness=pick['evidence']
            proof=verify_replay(self.lab.root/'screen'/witness['folder'],self.lab.root/'runs'/row['run'],t)
            self.lab.record('feedback/'+ids[0]+'-consistency.json',dict(proof,receipt=witness['receipt']))
            active=self.compare(owner,active,ids,op)
            history.append(self.decisions[-1])
        self.selected[owner]=active
        row=self.lab.results[active[0]]['row']
        c=row['config']
        frozen=original.freeze_rule(t,ep,c)
        check(original.identical(original.transfer(t,ep,frozen),c),'Unreproducible freeze rule')
        self.worlds[owner]=frozen
        self.lab.record('selected/'+active[0]+'.json',dict(task=t,episode=ep,trajectory=row['command_sha256'],config=c))
        self.lab.record(f'models/{owner}/selection.json',dict(trials=active,world=frozen,
            changes=[original.summarize_history(x) for x in history],accepted=row['verdict']['accepted']))
