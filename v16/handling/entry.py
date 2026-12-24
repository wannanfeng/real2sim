"""Public arm-first controller. Archived runs retain their captured entry program."""
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch
from experiments.io import ROOT,load,sha
from v12 import driver
from v13 import cli

from ..admission import entry as previous
from v15.guarded.entry import option
from v13 import lab,selection
from . import carry


HERE=Path(__file__).resolve().parent
VERSION='EvidenceReplay-16.2'
POLICY=dict(previous.POLICY,version=VERSION,
    operators=[*previous.POLICY['operators'],'foreign single-finger carry veto'],
    carry_rule='For registered single-target transports check every other physical asset during the carry. A sustained wrong-body lift prevents promotion.')

def protected(result):
    return {(x['stage'],x['bystander']) for x in result['review']['foreign_carry']['unexpected']}

def hooks():
    original_inspect=lab.inspect
    original_combine=lab.combine
    original_compare=selection.regressions
    def inspect(task,ep,c,run,case,visual,pre):
        raw,review,registry=original_inspect(task,ep,c,run,case,visual,pre)
        extra=carry.inspect(task,ep,run)
        return raw,dict(review,foreign_carry=extra),registry
    def combine(base,review,registry,probe,c):
        return carry.apply(original_combine(base,review,registry,probe,c),review['foreign_carry'])
    def regressions(old,new):
        rows=original_compare(old,new)
        return sorted(set(rows)|{'foreign_carry/'+stage+'/'+obj for stage,obj in (protected(new)-protected(old))})
    return [(lab,'inspect',inspect),(lab,'combine',combine),(selection,'regressions',regressions)]

def dispatch(argv):
    args=list(argv)
    if not args:return previous.dispatch(args)
    inspect=args[0] in ('audit','report','resume','review','export')
    folder=option(args,'--out')
    file=Path(folder)/'protocol.json' if folder else None
    plan=load(file) if inspect and file and file.is_file() else None
    if '--v16-1' in args or inspect and (not plan or plan.get('version')!=VERSION):
        args=[x for x in args if x!='--v16-1']
        archive=HERE/'previous.py'
        if plan and plan.get('code',{}).get('pipeline.py')==sha(archive):
            pins=driver.pins
            def historical():return {**pins(),'pipeline.py':sha(archive)}
            with patch.object(driver,'pins',historical):return previous.dispatch(args)
        return previous.dispatch(args)
    if args[0] not in ('repair','plan','preflight','run','replay') and not inspect:
        return previous.dispatch(args)
    if any(k.startswith(('--v','--panel')) for k in args):return previous.dispatch(args)
    shots=[]
    for i,key in enumerate(args):
        if key in ('--shots','--shot'):
            for val in args[i+1:]:
                if not val.isdigit():break
                shots.append(int(val))
        if key.startswith(('--shots=','--shot=')):shots.append(int(key.split('=')[1]))
    if shots and shots!=[1]:return previous.dispatch(args)
    pins=cli.pins
    def extended():
        return {**pins(),**{str(p.relative_to(ROOT)):sha(p) for p in sorted(HERE.glob('*.py'))}}
    with ExitStack() as ctx:
        for mod,field,value in [(previous,'VERSION',VERSION),(previous,'POLICY',POLICY),
                                (cli,'pins',extended),*hooks()]:
            ctx.enter_context(patch.object(mod,field,value))
        return previous.dispatch(args)
