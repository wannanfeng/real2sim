"""Entry point for the disconnected power-strip task inside Isaac Sim 5.0."""
import os,sys
from pathlib import Path
mode,destination,gpu,act=sys.argv[1:];gpu=int(gpu);sys.argv=sys.argv[:1]
out=Path(destination)
import torch
from isaacsim import SimulationApp
app=SimulationApp(dict(headless=True,active_gpu=gpu,physics_gpu=gpu,multi_gpu=False,width=960,height=540,
    renderer='RaytracedLighting',anti_aliasing=2,extra_args=['--/app/hangDetector/timeout=1800','--/app/asyncRendering=false']))
try:
    import carb
    carb.settings.get_settings().set_bool('/physics/updateToUsd',False)
    sys.path.insert(0,str(Path(__file__).resolve().parent))
    from base20 import *
    from world20 import World
    from motion20 import commands
    from simulate20 import solve
    from scene20 import export
    from metrics20 import evaluate
    from verify20 import same,intervention,home
    from experiments20 import variants,controls,sequence
    def online(f):
        saved=np.load(f/'states.npz');cfg=load(f/'config.json')
        same(f,D/'final',693)
        print('REFERENCE MATCH 5544 substeps',flush=True)
        env=World(cfg['params'])
        try:
            x=env.reset(cfg['layout'],saved['q'][0])
            p=saved['pose'];q=saved['q'];t=saved['tcp']
            np.testing.assert_array_equal(x['pose'],p[0])
            for i,a in enumerate(saved['commands'],1):
                obs=env.step(a)
                np.testing.assert_array_equal(obs['pose'],p[i])
                np.testing.assert_array_equal(obs['q'],q[i])
                np.testing.assert_allclose(obs['tcp'],t[i],atol=1e-10)
        finally:env.close()
        dump(f/'consistency.json',dict(identical_substeps=5544,online_steps=i,online_poses='exact',q='exact',tcp_atol=1.e-10))
        print('ONLINE MATCH',i,flush=True)
    def main():
        from probe20 import bench,render_probes
        from render20 import capture
        if mode in ('construct','console'):
            q0,actions=commands();layout=load(HERE/'layout.json');env=World()
            try:
                obs=env.reset(layout,q0,out/'construction.usdc')
                dump(out/'collision.json',env.engine.physics)
                dump(out/'config.json',dict(params=env.params,layout=layout))
                np.savez_compressed(out/'states.npz',q=q0[None],pose=obs['pose'][None],tcp=obs['tcp'][None])
                export(out);(out/'replay.usdc').rename(out/'initial_visual.usdc')
                if mode=='console':
                    import code
                    code.interact('state = env.step(actions[0]) | Ctrl+D exits',local=locals())
            finally:env.close()
            return
        if mode=='custom':
            u=np.load(act,allow_pickle=False)
            if u.ndim!=2 or u.shape[1]!=14 or len(u)==0 or not np.isfinite(u).all():
                raise ValueError('Expected a finite nonempty N by 14 array.')
            solve(out,'custom',custom=u);export(out)
            return
        if mode=='probe':
            bench(out);render_probes(out,app)
            return
        if mode=='home':
            solve(out,'home',custom=sequence())
            dump(out/'home.json',home(out,D/'final'))
            export(out);capture(app,out,views=['wide','cable'],begin=663)
            return
        if mode=='loop':
            logs=[]
            for key,(kind,recipe) in variants().items():
                f=out/key
                solve(f,kind,recipe=recipe)
                m=evaluate(f)
                logs.append(dict(key=key,ledger=m['ledger'],accepted=m['accepted']))
                dump(out/'iterations.json',logs)
                print('AUDIT',key,m['ledger'],m['accepted'],flush=True)
            if not m['accepted']:raise RuntimeError('Final candidate failed. See iterations.json')
            online(f)
            for key,(kind,parameters) in controls().items():
                solve(out/key,kind,params=parameters);evaluate(out/key)
            solve(out/'home','home',custom=sequence());dump(out/'home/home.json',home(out/'home',f))
            bench(out)
            from post20 import diagnostics
            diagnostics(out)
            print('INTERVENTIONS OK',flush=True)
        else:
            f=out
            kind,par=controls().get(mode,(mode,load(HERE/'world.json')))
            solve(f,kind,params=par)
            m=evaluate(f)
            print('AUDIT',m['ledger'],m['accepted'],flush=True)
            if mode in ('physics','replay','test') and not m['accepted']:raise RuntimeError('Physical checks failed')
            if mode=='test':online(f)
        export(f)
        if mode in ('replay','loop'):
            capture(app,f,views=['profile','wide','wrist','top','cable'])
        if mode=='loop':
            render_probes(out,app)
            for tag in ['soft','stiff','skip','open','pass','raw','state']:
                export(out/tag)
                capture(app,out/tag,views=['cable']if tag in ('soft','stiff','skip')else ['profile'])
            export(out/'home');capture(app,out/'home',views=['wide','cable'],begin=663)
    main()
    print('WIRE_OK',mode,flush=True)
except BaseException:
    import traceback
    traceback.print_exc()
    raise
finally:app.close()
