"""Keep existing protocols reproducible while making a single owner the default."""
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch
from experiments.io import ROOT,load,sha
from v11.metric import RULES
from v12 import driver
from v13 import cli,lab,manager,calibration,calib_planes
from .. import cli as previous,construction,registration,transport,visibility
from . import stability

VERSION='EvidenceReplay-14.1'
HERE=Path(__file__).resolve().parent
POLICY=dict(previous.POLICY,version=VERSION,
    bootstrap='Two batches of at most 18 reset candidates per pressure recording. If an object drifts beyond the guard in every qualifying candidate, allow two additional batches at budget >= 2.',
    recovery='Expand only drifting origins in the registered F0 region. Pool measured per-object response hypotheses, then rerun the whole scene. Prefer stable candidates and keep all promotion checks.')

class Manager(previous.Manager):
    def search(self,owner,ep,config):
        rows=super().search(owner,ep,config)
        if not rows or self.p['budget']<2:return rows
        limit=RULES['press_drift_mm']
        names=self.p['evidence'][str(ep)]['case']['fixed']['button_ids']
        minima={name:min(r['drift_mm'][k] for r in rows) for k,name in enumerate(names)}
        unstable=[key for key,d in minima.items() if d>limit]
        self.lab.record('proposals/'+owner+'-stability.json',dict(limit_mm=limit,minimum_drift_mm=minima,
            persistent=unstable,source='Only this calibration recording and the first two screening batches.'))
        if not unstable:return rows
        original=list(rows)
        for index,propose in enumerate((stability.explore,stability.pool),2):
            envs=propose(ep,config,rows)
            if envs:rows+=self.screen(ep,owner,index,envs)
        # Never promote based on a batch. Diversity between full trials includes
        # the best contact hypothesis from before the safety branch.
        safe=sorted([r for r in rows if max(r['drift_mm'])<=limit],key=lambda r:r['loss'])
        fallback=sorted(rows,key=lambda r:(max(r['drift_mm'])>limit,r['loss']))
        if safe:return [safe[0],original[0],*fallback]
        return fallback

def archived(args,plan):
    entry=HERE.parent/'archive/pipeline.py'
    if plan and plan.get('code',{}).get('pipeline.py')==sha(entry):
        pins=driver.pins
        def original():return dict(pins(),**{'pipeline.py':sha(entry)})
        with patch.object(driver,'pins',original):return previous.dispatch(args)
    return previous.dispatch(args)

def dispatch(argv):
    args=list(argv)
    if not args:return previous.dispatch(args)
    action=args[0]
    root=previous.value(args,'--out')
    inspect=action in ('audit','review','resume','report','export')
    path=Path(root)/'protocol.json' if root else None
    plan=load(path) if inspect and path and path.is_file() else None
    if inspect and (not plan or plan.get('version')!=VERSION):return archived(args,plan)
    if action not in ('repair','replay','plan','run','preflight') and not inspect:return previous.dispatch(args)
    if any(x in args for x in ('--v13','--v12','--v11','--v10','--v9','--v8','--legacy','--panel','--reuse-physics')):
        return previous.dispatch(args)
    shots=[]
    for ix,key in enumerate(args):
        if key in ('--shots','--shot'):
            for val in args[ix+1:]:
                if not val.isdigit():break
                shots.append(int(val))
        if key.startswith(('--shots=','--shot=')):shots.append(int(key.split('=')[1]))
    if shots and shots!=[1]:return previous.dispatch(args)
    task=plan['task'] if plan else int(previous.value(args,'--task') or next((x.split('=')[1] for x in args if x.startswith('--task=')),17))
    if action in ('run','plan') and not shots:args+=['--shots','1']
    if action in ('run','repair') and '--backend' not in args and not any(a.startswith('--backend=') for a in args):
        args+=['--backend','python']
    if action in ('repair','replay') and not any(a.split('=')[0] in ('--nominal','--environment','--configuration') for a in args):
        args.append('--nominal')
    file=previous.value(args,'--configuration')
    if action=='replay' and file:
        config=load(file)['config']
        if task==17 and config['recipe']['build']!=construction.DEFAULT['build']:return previous.dispatch(args)
        if (config.get('calibration') or {}).get('method')==calib_planes.METHOD:return previous.dispatch(args)
    pins=cli.pins
    def extended():
        files=[*HERE.glob('*.py'),*HERE.parent.glob('*.py')]
        return {**pins(),**{str(f.relative_to(ROOT)):sha(f) for f in files}}
    with ExitStack() as ctx:
        def bind(o,k,v):ctx.enter_context(patch.object(o,k,v))
        bind(cli,'VERSION',VERSION)
        bind(cli,'POLICY',POLICY)
        bind(cli,'pins',extended)
        bind(manager,'Manager',Manager)
        bind(lab.graph_observation,'refine',visibility.refine)
        bind(calib_planes,'observations',registration.observations)
        bind(calib_planes,'METHOD','F0 wrist depth and cross-validated worktop edge v2')
        bind(calibration,'NOTE','Depth and rear edge are checked on separate held-out samples. The camera correction does not alter robot motion.')
        calibration._local.cache_clear()
        ctx.callback(calibration._local.cache_clear)
        if task==17:
            default=lab.configuration
            def configuration(env,fit=None,recipe=None,policy='original'):
                return default(env,fit,recipe if recipe is not None else construction.DEFAULT,policy)
            bind(lab,'configuration',configuration)
            bind(cli,'Isaac',transport.Isaac)
            bind(lab,'construction',construction)
            bind(lab,'build',construction)
        return cli.dispatch(args)
