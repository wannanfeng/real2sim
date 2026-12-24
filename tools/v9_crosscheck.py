"""Cross-study checks for the three registered pilot studies, independent of proposal generation."""
from argparse import ArgumentParser
from pathlib import Path
from collections import Counter
import json
import numpy as np
from experiments.io import load, sha
from v9.metric import check
from v9.evidence import CHANNELS, TASKS


def compare(folder,a,b):
    diff={}
    paths=['states.npz','substeps.npz']
    for name in paths:
        with np.load(folder/a/name,allow_pickle=False) as x, np.load(folder/b/name,allow_pickle=False) as y:
            check(set(x.files)==set(y.files),'Trial signal names differ')
            diff[name]=dict(arrays=len(x.files),unequal=[k for k in x.files
                            if x[k].dtype!=y[k].dtype or x[k].shape!=y[k].shape or x[k].tobytes()!=y[k].tobytes()])
    return diff


def verify(top,traces=False):
    threads=set()
    counts=Counter()
    proof={}
    for t in TASKS:
        root=top/f'task{t}'
        p,s=load(root/'protocol.json'),load(root/'summary.json')
        f=load(root/'freeze.json')
        check(f['protocol']==sha(root/'protocol.json') and sha(root/'freeze.json')==s['freeze'],
              'Freeze and summary mismatch')
        check(s['selected']==f['chosen'],'Post-freeze choice changed')
        commands={}
        rows=s['rows']
        file_counts=Counter()
        for r in rows:
            ep=r['episode']
            if r['split']=='test':
                k=r['owner'][1:]
                check(r['model']==f['chosen'][k]['model'] and ep in p['panels'][k],'Test choice or scope changed')
            if r['command_sha256']:
                check(commands.setdefault(ep,r['command_sha256'])==r['command_sha256'],'Different command stream')
            file_counts[r['split']]+=1
            counts['trials']+=1
            counts['invalid']+=r['verdict']['status']=='invalid'
        for ep in TASKS[t]:
            data=load(root/'coverage'/f'{ep}.json')
            counts['windows']+=data['windows']
            counts['available']+=data['available']
            counts['expected']+=data['expected']
        for role,episodes in p['roles'].items():
            folder=root/'agents'/role
            thread=load(folder/'session.json')['thread_digest']
            check(thread not in threads and thread==f['threads'][role],'Agent identity collision')
            threads.add(thread)
            for i in (1,2):
                rr=folder/f'r{i}'
                q,ok,c=[load(rr/(key+'.json')) for key in ('input','accepted','coverage')]
                meta=ok['meta']
                check(meta['thread_digest']==thread and meta['resumed']==(i>1 or ok['attempt']>0)
                      and not meta['tools'],'Thread history')
                check(q['episodes']==episodes and sorted(q['reference'])==sorted(map(str,episodes)) and
                      {v['episode'] for v in q['trials']}==set(episodes) and
                      {int(w.split('.')[0][1:]) for w in q['real']}==set(episodes),'Wrong episode scope')
                check([e['episodes'] for e in q['experts']]==([[e] for e in episodes] if role.startswith('master') else []),
                      'Wrong expert provenance')
                check(len(c['links'])==len(p['priors']['parameters']) and
                      set(c['used'])|set(c['deferred'])==set(CHANNELS),'Insufficient parameter review')
                counts['accepted_turns']+=1
                counts['rejected_turns']+=ok['attempt']
                counts['parameter_links']+=len(c['links'])
                counts['deferred_channels']+=len(c['deferred'])
        entry=dict(freeze=s['freeze'],trials=dict(file_counts),commands=commands)
        if t==17 and s['models']['2']==s['models']['3']:
            entry['equal_worlds']=['2','3']
            if traces:
                entry['pairwise']={e:compare(root/'runs',f'test-k2-ep{e}',f'test-k3-ep{e}') for e in p['tests']}
        if t==5 and traces:
            entry['repeat']=compare(root/'runs',s['selected']['1']['trials'][0],'repeat-k1-ep99')
        proof[str(t)]=entry
    counts['distinct_threads']=len(threads)
    return dict(totals=dict(counts),studies=proof)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('studies',type=Path)
    p.add_argument('--traces',action='store_true')
    a=p.parse_args()
    print(json.dumps(verify(a.studies,a.traces),indent=2))
