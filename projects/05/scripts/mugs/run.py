import sys,os
from pathlib import Path
mode,destination,gpu,act=sys.argv[1:];gpu=int(gpu);sys.argv=sys.argv[:1]
out=Path(destination)
import torch
from isaacsim import SimulationApp
app=SimulationApp(dict(headless=True,active_gpu=gpu,physics_gpu=gpu,multi_gpu=False,width=1280,height=720,
    renderer='RaytracedLighting',anti_aliasing=2,limit_cpu_threads=3,extra_args=['--/app/hangDetector/timeout=1800','--/app/asyncRendering=false','--/plugins/carb.tasking.plugin/threadCount=3']))
try:
    import carb
    carb.settings.get_settings().set_bool('/physics/updateToUsd',False)
    sys.path.insert(0,str(Path(__file__).resolve().parent))
    from common import *
    from solve import solve
    from world import World
    from adapt import commands
    def run():
        if mode=='listen':
            import time,traceback
            print('READY FOR TRIALS',flush=True)
            d=Path(act).resolve()
            t=time.monotonic()
            while time.monotonic()-t<900:
                jobs=sorted(d.glob('*.pending'))
                if not jobs:
                    time.sleep(.4)
                    continue
                t=time.monotonic()
                f=jobs[0]
                doc=load(f)
                f.rename(f.with_suffix('.json'))
                if doc.get('done'):break
                for name,last,rec in doc['jobs']:
                    try:
                        solve(out/name,doc.get('mode','replay'),rec,last,audit=doc.get('audit',False),extend=doc.get('extend',0),overrides=doc.get('params'))
                    except Exception:
                        traceback.print_exc()
        elif mode=='candidate':
            from verify_online import verify
            rec=load(act);f=out/'final'
            solve(f,'replay',rec,audit=True,extend=30)
            verify(out,f,recipe=rec)
            from make_scene import export
            from views import capture
            export(f);capture(app,f)
        elif mode=='tail':
            solve(out/'tail',mode,load(J/'demo.json'),extend=150)
        elif mode=='baselines':
            solve(out/'rest','rest',audit=True)
            solve(out/'direct','direct')
            solve(out/'measured','measured')
        elif mode=='trials':
            for name,last,rec in load(act):solve(out/name,'replay',rec,last)
        elif mode in ('construct','console'):
            q0,actions=commands('replay',load(J/'demo.json'))
            layout=load(J/'layout.json')
            if mode=='console':
                import code
                env=World()
                try:
                    obs=env.reset(layout,q0,out/'construction.usdc')
                    code.interact('env.reset(layout,q0)  /  env.step(actions[0])  /  Ctrl+D',local=locals())
                finally:env.close()
            else:
                from make_scene import export
                solve(out,mode,last=0,audit=True)
                export(out)
                (out/'replay.usdc').rename(out/'initial_visual.usdc')
        elif mode in ('verify','launch','loop','test','replay','physics','render'):
            from verify_online import verify,online
            f=out/'final' if mode in ('loop','launch','verify','render') else out
            if mode=='loop':
                solve(out/'rest','rest',audit=True)
                solve(out/'direct','direct')
                solve(out/'measured','measured')
            if mode not in ('launch','verify','render'):
                solve(f,mode,load(J/'demo.json'),audit=True,extend=30)
            if mode in ('loop','launch','verify'):verify(out,f)
            if mode=='test':
                online(f,f)
                ref=np.load(ROOT/'outputs/final/substeps.npz')
                chk=np.load(f/'substeps.npz')
                for k in ['pose','vel','imp']:np.testing.assert_array_equal(ref[k],chk[k])
                print('REFERENCE MATCH',flush=True)
            if mode in ('replay','loop','launch','render'):
                from make_scene import export
                from views import capture
                export(f)
                capture(app,f)
        else:
            custom=np.load(act,allow_pickle=False)if mode=='custom' else None
            if custom is not None and (custom.ndim!=2 or custom.shape[1]!=14 or not len(custom) or not np.isfinite(custom).all()):
                raise ValueError('custom actions must be finite [N,14]')
            solve(out,mode,load(J/'demo.json') if mode not in ('measured','direct','rest','custom') else None,audit=True,custom=custom)

    run()
    print('MUGS_OK',mode,flush=True)
except BaseException:
    import traceback
    traceback.print_exc()
    raise
finally:app.close()
