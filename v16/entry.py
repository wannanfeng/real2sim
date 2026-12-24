"""Public arm-first controller. Archived runs retain their captured entry program."""
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch
from experiments.io import ROOT,load,sha
from v12 import driver
from v13 import cli
from v15 import transport
from v15.settle import entry as previous
from v15.guarded.entry import option
from .manager import Manager
from .transport import Isaac

HERE=Path(__file__).resolve().parent
VERSION='EvidenceReplay-16.0'
POLICY=dict(previous.POLICY,version=VERSION,
    operators=[*previous.POLICY['operators'],'measured two-arm forward pass','temporal surface sweep',
               'physical approach and release','two-clock isolation'],
    bootstrap='Compute the empty-workspace episode from measured follower FK. Read the nominal contact graph. Reopen only the first eligible transform per affected object.',
    screening='Use pre-lift signals, registered camera support and the measured jaw sweep. Verify a physical prefix before pooling. Re-evaluate complete isolated candidates on two integration grids. Preserve the protected ledger.')

def dispatch(argv):
    args=list(argv)
    if not args:return previous.dispatch(args)
    inspect=args[0] in ('audit','report','resume','review','export')
    folder=option(args,'--out')
    file=Path(folder)/'protocol.json' if folder else None
    plan=load(file) if inspect and file and file.is_file() else None
    if '--v15-2' in args or inspect and (not plan or plan.get('version')!=VERSION):
        args=[x for x in args if x!='--v15-2']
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
                                (previous,'Manager',Manager),(cli,'pins',extended),(transport,'Isaac',Isaac)]:
            ctx.enter_context(patch.object(mod,field,value))
        return previous.dispatch(args)
