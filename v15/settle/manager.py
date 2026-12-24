"""A bounded, calibration-only retry for candidates rejected after free settling."""

from copy import deepcopy
from pathlib import Path
import shutil
import numpy as np
from experiments.io import digest,load,write,sha
from v11.metric import check
from v13 import lab
from .. import runner
from ..guarded.manager import Manager as Protected
from ..guarded.registration import Guard,losses,token
from .operator import propose

def recover_bank(manager,owner,tag,ep,options):
    """Only reuse coarse screens from the same frozen development baseline.

    The underlying laboratory has already compared the source, physics code,
    physical factors, motion and evidence for the imported nominal trial.
    Isolation and post-settling trials always run fresh.
    """
    controller=manager.lab
    source=getattr(controller,'reuse',None)
    if not controller.live or not source or tag not in ('source','pooled'):return
    check(not controller.lock and manager.p['mode']=='repair' and manager.p['roles']=={owner:[ep]}
          and manager.p['calibration']==[ep],'No screening cache for test data')
    name=owner+'-'+tag
    src=Path(source)
    path=controller.root/'receipts'/(name+'.json')
    job=src/'receipts'/path.name
    root=controller.root/'screen'/name
    if path.exists() or root.exists() or not job.is_file():return
    receipt=load(controller.root/'receipts'/f'{owner}-r00-ep{ep}-solve.json')
    if receipt.get('imported',{}).get('freeze')!=sha(src/'freeze.json'):return
    old=load(src/'protocol.json')
    if old['mode']!='repair' or old['calibration']!=[ep] or old['roles']!={owner:[ep]}:return
    if old['version'] not in ('EvidenceReplay-15.1','EvidenceReplay-15.2'):return
    item=load(job)
    request=dict(candidates=[c['environment'] for c in options],scale=[c['scale'] for c in options],isolated=False)
    if item['inputs']!=digest(request):return
    folder=src/'screen'/name
    check(set(item['response']['traces'])=={'screen.npz','inputs.json'},'Incomplete coarse bank')
    lab.verify_files(folder,item['response'])
    runner.verify_clock(load(folder/'inputs.json'),manager.task,ep,options,False)
    root.mkdir(parents=True,exist_ok=False)
    for key in item['response']['traces']:shutil.copyfile(folder/key,root/key)
    item['calibration_cache']=dict(freeze=sha(src/'freeze.json'),receipt=sha(job))
    write(path,item)
    print('REUSED CALIBRATION SCREEN',name,len(options),flush=True)

class Manager(Protected):
    def bank(self,ep,owner,tag,options,isolated=False,slot=0):
        if not isolated:recover_bank(self,owner,tag,ep,options)
        return super().bank(ep,owner,tag,options,isolated,slot)

    def shortlist(self,owner,ep,config):
        eligible=super().shortlist(owner,ep,config)
        root=self.lab.root
        folder=root/'models'/owner
        record=folder/'registration.json'
        if eligible or not record.is_file():return eligible
        check(not self.lab.lock and self.p['roles']=={owner:[ep]} and self.p['calibration']==[ep],
              'Only an assigned calibration trial can recover')
        trials=load(folder/'isolation.json')
        by_id={r['folder']:r for r in load(record)['trials']}
        guard=Guard(self.task,ep,config)
        before=self.lab.results[f'{owner}-r00-ep{ep}']['review']['gates']
        records=[]
        seen=set()
        for original in trials:
            parent=original['witness']['folder']
            data=by_id[parent]
            check(not data['eligible'],'Unexpected eligible candidate in fallback')
            if data['blocked']['initial'] or not data['blocked']['settled']:continue
            config0=original['config']
            candidate,edits=propose(guard,before,data,config0['environment'])
            record=dict(parent=parent,edits=edits,eligible=False)
            records.append(record)
            if candidate is None:
                record.update(reason='No supported overhead correction')
                continue
            opt=dict(environment=candidate,scale=config0['recipe']['build'].get('pad_scale',0.))
            if token(opt) in seen:
                record.update(reason='Duplicate proposal')
                continue
            seen.add(token(opt))
            tag=f'isolated-retry-{len(seen):02d}'
            out,receipt=self.bank(ep,owner,tag,[opt],True)
            with np.load(out/'screen.npz',allow_pickle=False) as z:frame=z['pose'][0,0]
            settled=guard.read(candidate,frame)
            blocked=losses(before['settled']['rows'],settled)
            record.update(folder=out.name,receipt=receipt,blocked=blocked,settled=settled,eligible=not blocked)
            if self.lab.live:print('SETTLE RETRY',ep,parent,'changes',edits,'blocked',blocked,flush=True)
            if blocked:continue
            # Retain the parent's rank. The new solve is an eligibility test,
            # never a replacement for the independent physical evaluation.
            c=deepcopy(config0)
            c['environment']=candidate
            proof=dict(folder=out.name,receipt=receipt,parent=parent,edits=edits,
                       rank=original['witness']['rank'],mode='measured settling residual')
            eligible.append(dict(config=c,witness=proof))
            if len(eligible)>=self.p['budget']:break
        self.lab.record(f'models/{owner}/recovery.json',dict(
            reason='All independent candidates lost evidence at reset',attempts=records,kept=len(eligible)))
        return eligible
