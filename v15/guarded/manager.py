"""Protect reset evidence at proposal, isolated replay and promotion time."""
from copy import deepcopy
import numpy as np
from experiments.io import digest
from v11.metric import check
from .. import runner,search,windows
from .registration import Guard,losses,token

def localized(config,options,objects):
    """Change one initially graspable body at the original support and pad law."""
    if not objects or not options:return []
    trials=[]
    seen=set()
    for key in objects:
        for proposal in options:
            c=dict(environment=deepcopy(config['environment']),scale=0.)
            e=c['environment']
            change=proposal['environment']['layout'][key]
            if change==e['layout'][key]:continue
            e['layout'][key]=deepcopy(change)
            e['evidence']='One source-derived initial transform. Preserve the remaining poses, material and global support.'
            if token(c) not in seen:
                seen.add(token(c))
                trials.append(c)
                break
    return trials

class Manager(runner.Manager):
    def screen_grasps(self,owner,ep,config):
        guard=Guard(self.task,ep,config)
        proposed=search.proposals(self.task,ep,config)
        singles=localized(config,proposed,windows.first_closures(self.task,ep))
        def evaluate(tag,items):
            options,report=guard.screen(items)
            self.lab.record(f'proposals/{owner}-{tag}-registration.json',dict(
                nominal=digest(guard.nominal),total=len(report),kept=len(options),candidates=report))
            if self.lab.live:
                print('REGISTER',ep,tag,len(items),'kept',len(options),'original conflicts',
                      sum(bool(r['original_losses']) for r in report),flush=True)
            return self.evaluate_bank(ep,owner,tag,options) if options else []
        # Keep a small number of local repairs in every source search. Larger
        # budgets get a second bank for the remaining independent candidates.
        rows=evaluate('source',singles[:3]+proposed)
        if self.p['budget']>1 and rows:
            extra=search.refine(self.task,ep,config,rows)
            rows+=evaluate('pooled',singles[3:]+extra)
        return sorted(rows,key=lambda row:row['loss'])

    def shortlist(self,owner,ep,config):
        trials=super().shortlist(owner,ep,config)
        if not trials:return []
        guard=Guard(self.task,ep,config)
        before=self.lab.results[f'{owner}-r00-ep{ep}']['review']['gates']
        check(not losses(guard.nominal,before['initial']['rows']) and
              not losses(before['initial']['rows'],guard.nominal),'Preflight and screening disagree')
        keep=[]
        records=[]
        for trial in trials:
            name=trial['witness']['folder']
            e=trial['config']['environment']
            with np.load(self.lab.root/'screen'/name/'screen.npz',allow_pickle=False) as z:
                frame=z['pose'][0,0]
            initial=guard.read(e)
            settled=guard.read(e,frame)
            blocked={label:losses(before[label]['rows'],rows)
                     for label,rows in [('initial',initial),('settled',settled)]}
            eligible=not any(blocked.values())
            if eligible:keep.append(trial)
            records.append(dict(folder=name,eligible=eligible,blocked=blocked,
                                initial=initial,settled=settled))
        self.lab.record(f'models/{owner}/registration.json',dict(trials=records,kept=len(keep)))
        if self.lab.live:print('ISOLATED F0',ep,len(keep),'/',len(trials),flush=True)
        return keep
