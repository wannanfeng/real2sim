"""Apply the active unintended-carry gate to stored calibration contacts without a new solve."""
import argparse,json
from pathlib import Path
from contextlib import ExitStack
from unittest.mock import patch
from experiments.io import load,sha
from v11.metric import check
from v13 import lab,selection
from v16.handling import carry,entry
from tools.v15_review import extract

def assess(folder):
    meta=extract(folder)
    summary=load(folder/'summary.json')
    results={};trials=[]
    with ExitStack() as stack:
        for mod,name,fn in entry.hooks():stack.enter_context(patch.object(mod,name,fn))
        for row in summary['rows']:
            check(row['split']=='calibration','Do not access test trajectories')
            tag=row['id']
            receipt=folder/'receipts'/(row['run']+'-solve.json')
            check(sha(receipt)==row['simulation']['solve'],'Unbound physical trace')
            run=folder/'runs'/row['run']
            lab.verify_files(run,load(receipt)['response'])
            review=folder/'reviews'/tag
            evidence=carry.inspect(meta['task'],meta['episode'],run)
            quality=load(review/'quality.json')
            if 'foreign_carry' in quality:check(quality['foreign_carry']==evidence,'Stored foreign carry mismatch')
            quality['foreign_carry']=evidence
            graph=load(review/'graph.json')
            probe=load(review/'probe.json')
            measured=lab.combine(load(review/'crf.json'),quality,graph,probe,row['config'])
            check(row['verdict']['score']==measured['score'],'Old CRF must stay unchanged')
            results[tag]=dict(row=dict(row,verdict=measured),review=quality,graph=graph,probe=probe)
            trials.append(dict(id=tag,selected=tag in summary['selected'][row['owner']],original_accepted=row['verdict']['accepted'],
                checked_accepted=measured['accepted'],foreign_carry=evidence))
        actions=[]
        for old in summary['decisions']:
            current=selection.compare(old['owner'],old['incumbent'],old['candidate'],results,old['operator'])
            actions.append(dict(candidate=old['candidate'],previously_promoted=old['promoted'],
                promoted=current['promoted'],new_reasons=sorted(set(current['regressions'])-set(old['regressions']))))
    return dict(version=entry.VERSION,recorded_version=meta['version'],task=meta['task'],episode=meta['episode'],
                freeze=meta['freeze'],trials=trials,comparisons=actions)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('studies',nargs='+',type=Path)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    report=[assess(d) for d in a.studies]
    a.out.write_text(json.dumps(report,allow_nan=False,indent=2)+'\n')
    print('Rechecked',sum(len(z['trials']) for z in report),'frozen trials on',len(report),'recordings')
