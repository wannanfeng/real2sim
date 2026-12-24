"""Tabletop eligibility before the expensive full contact solve."""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path
import shutil
import numpy as np
from experiments.io import digest,load,sha,write
from v11 import environment
from v11.metric import check
from v12.tracking import names
from v13 import lab
from v15 import runner
from v15.guarded.registration import Guard,losses,token
from ..manager import Manager as Reach,permitted,risk
from .. import flight
from .bounds import assess
from . import chain

def problems(summary,protect,assessment):
    """A positive transport proxy must never compensate for losing a different object."""
    tags=[]
    if not assessment['eligible']:tags.append('an entire object left the supported workspace')
    for w in summary['windows']:
        if w['name'] in protect and any(not w[clock] for clock in protect[w['name']]):
            tags.append('lost protected transport / '+w['name'])
    return tags

def local_options(guard,book,budget):
    """Retreat to a single object's XY at the original station, without editing the other poses."""
    if not book['targets']:return []
    i=book['targets'][0]
    start=guard.orig
    heights=book['fields'][str(i)]['heights']
    center=heights.get(str(float(start['table_mm'])))
    if not center:return []
    options=[]
    seen=set()
    for proposal in center['candidates']:
        for fraction in (1.,.5):
            env=deepcopy(start)
            xy=np.array(start['layout'][i][:2])
            target=np.array(proposal['line'][:2])
            point=(xy*(1.-fraction)+target*fraction).round(5).tolist()
            if point==start['layout'][i][:2]:continue
            env['layout'][i][:2]=point
            env['evidence']='Single first-contact correction. Keep the original desk, all other poses and physical properties.'
            environment.validate(guard.task,guard.ep,env,guard.base)
            c=dict(environment=env,scale=0.)
            if token(c) in seen or losses(guard.nominal,guard.read(env)):continue
            seen.add(token(c));options.append(c)
            if len(options)>=min(6,2*budget+2):return options
    return options

def cache_screen(manager,owner,ep,tag,options,end=None,isolated=False):
    """Opt-in reuse only after importing an exactly matching frozen nominal solve."""
    ctrl=manager.lab
    source=getattr(ctrl,'reuse',None)
    if not ctrl.live or not source or tag.startswith('isolated-local'):return
    permitted(manager,owner,ep)
    if manager.p['mode']!='repair':return
    src=Path(source)
    uid=owner+'-'+tag
    check(Path(uid).name==uid,'Invalid screening name')
    dest=ctrl.root/'receipts'/(uid+'.json')
    folder=ctrl.root/'screen'/uid
    prior=src/'receipts'/dest.name
    if dest.exists() or folder.exists() or not prior.is_file():return
    baseline=load(ctrl.root/'receipts'/f'{owner}-r00-ep{ep}-solve.json')
    if baseline.get('imported',{}).get('freeze')!=sha(src/'freeze.json'):return
    old=load(src/'protocol.json')
    if (old['mode']!='repair' or old['version']!='EvidenceReplay-16.0'
        or old['calibration']!=[ep] or old['roles']!={owner:[ep]}):return
    if any(manager.p['code'].get(k)!=v for k,v in old['code'].items() if k!='pipeline.py'):return
    if old['evidence']!=manager.p['evidence'] or old['motion']!=manager.p['motion']:return
    request=dict(candidates=[o['environment'] for o in options],scale=[o['scale'] for o in options],isolated=isolated)
    if end is not None:request['end']=end
    record=load(prior)
    if record['inputs']!=digest(request):return
    initial=src/'screen'/uid
    check(load(src/'proposals'/(uid+'.json'))==dict(inputs=request,owner=owner,episode=ep),'Changed historical input')
    files=record['response']['traces']
    check(all(Path(k).name==k for k in files),'Wrong trace filename')
    lab.verify_files(initial,record['response'])
    folder.mkdir(parents=True,exist_ok=False)
    for file in files:shutil.copyfile(initial/file,folder/file)
    record['source_screen']=dict(freeze=sha(src/'freeze.json'),receipt=sha(prior))
    write(dest,record)
    print('RECHECK PRIOR SCREEN',uid,flush=True)

class Manager(Reach):
    def physical_screen(self,owner,ep,tag,opts,slot=0,end=None):
        cache_screen(self,owner,ep,tag,opts,end,isolated=end is None)
        return super().physical_screen(owner,ep,tag,opts,slot,end)

    def bank(self,ep,owner,tag,options,isolated=False,slot=0):
        if tag=='continuation' and not isolated:
            cache_screen(self,owner,ep,tag,options)
        return super().bank(ep,owner,tag,options,isolated,slot)

    def issue(self,owner,round_no,configs,operator,split='calibration'):
        ids=super().issue(owner,round_no,configs,operator,split)
        if split=='calibration':
            for trial in ids:
                r=self.lab.results[trial]['row']
                evidence=chain.observations(self.task,flight.replay(self.task,r['episode']),self.lab.root/'runs'/r['run'])
                self.lab.record(f'feedback/{trial}-incidents.json',evidence)
        return ids

    def shortlist(self,owner,ep,config):
        candidates=super().shortlist(owner,ep,config)
        if not candidates or self.task==17:return candidates
        permitted(self,owner,ep)
        model=self.lab.root/'models'/owner
        plan=flight.replay(self.task,ep)
        baseline=self.lab.results[f'{owner}-r00-ep{ep}']['review']['gates']
        passed={x['stage'] for x in baseline['interaction']['rows'] if x['status']=='pass'}
        from v15 import windows,search
        nominal=f'{owner}-r00-ep{ep}'
        protected={}
        for factor,key in ((1,'regular'),(2,'finer')):
            probe=self.lab.root/'diagnostics'/nominal/f'x{factor}.npz'
            if not probe.is_file():continue
            with np.load(probe,allow_pickle=False) as arr:
                stride=int(arr['hz'])//30
                poses=arr['pose'][::stride].astype(float)
            for w in windows.events(self.task,ep):
                if w.expect=='transport' and w.name in passed and search.delta_score(poses,plan.transforms,w)['credit']:
                    protected.setdefault(w.name,[]).append(key)
        kept=[]
        ledger=[]
        def inspect(c):
            out=self.lab.root/'screen'/c['witness']['folder']
            report=assess(self.task,out)
            summary=risk(self.task,ep,c,out)
            rejected=problems(summary,protected,report)
            record=dict(summary=summary,bounds=report,blocked=rejected)
            ledger.append(record)
            return record
        for c in candidates:
            if not inspect(c)['blocked']:kept.append(c)
        if not kept:
            guard=Guard(self.task,ep,config)
            affected=load(model/'sweep.json')
            prior=load(self.lab.root/'feedback'/(nominal+'-incidents.json'))['events']
            affected['targets']=chain.upstream(affected['targets'],names(self.task),prior)
            options=local_options(guard,affected,self.p['budget'])
            self.lab.record(f'models/{owner}/focus.json',dict(prior=prior,
                            order=[names(self.task)[i] for i in affected['targets']],count=len(options)))
            jobs={}
            slots=len(self.lab.services) if self.lab.live else 1
            def launch(slot):
                for j in range(slot,len(options),slots):
                    jobs[j]=self.physical_screen(owner,ep,f'isolated-local-{j:02d}',[options[j]],slot)
            with ThreadPoolExecutor(max_workers=slots) as pool:list(pool.map(launch,range(slots)))
            ordered=[]
            for j,o in enumerate(options):
                out,key=jobs[j]
                w=dict(folder=out.name,receipt=key,mode='local source',rank=j)
                cfg=lab.configuration(o['environment'],config['calibration'],runner.candidate_recipe(0.))
                c=dict(config=cfg,witness=w)
                rec=inspect(c)
                with np.load(out/'screen.npz',allow_pickle=False) as z:frame=z['pose'][0,0]
                rec['blocked']+=losses(baseline['settled']['rows'],guard.read(o['environment'],frame))
                if not rec['blocked']:ordered.append((rec['summary']['priority'],j,c))
            kept=[v for _,_,v in sorted(ordered)]
        self.lab.record(f'models/{owner}/worktop.json',dict(protected=protected,trials=ledger,
                        eligible=[v['witness']['folder'] for v in kept]))
        if self.lab.live:print('WORKTOP',ep,len(kept),'eligible of',len(ledger),flush=True)
        return kept
