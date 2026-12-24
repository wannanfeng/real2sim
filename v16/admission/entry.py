"""Public arm-first controller. Archived runs retain their captured entry program."""
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch
from experiments.io import ROOT,load,sha
from v12 import driver
from v13 import cli

from .. import entry as previous
from v15.guarded.entry import option
from .manager import Manager


HERE=Path(__file__).resolve().parent
VERSION='EvidenceReplay-16.1'
POLICY=dict(previous.POLICY,version=VERSION,
    operators=[*previous.POLICY['operators'],'two-clock support boundary','upstream single-object fallback'],
    admission='Before logging, exclude tabletop exits and lost supported carries. Follow pre-approach impulses upstream and retry a single initial XY when no proposal remains.')

def dispatch(argv):
    args=list(argv)
    if not args:return previous.dispatch(args)
    inspect=args[0] in ('audit','report','resume','review','export')
    folder=option(args,'--out')
    file=Path(folder)/'protocol.json' if folder else None
    plan=load(file) if inspect and file and file.is_file() else None
    if '--v16-0' in args or inspect and (not plan or plan.get('version')!=VERSION):
        args=[x for x in args if x!='--v16-0']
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
                                (previous,'Manager',Manager),(cli,'pins',extended)]:
            ctx.enter_context(patch.object(mod,field,value))
        return previous.dispatch(args)
