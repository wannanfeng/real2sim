from tubes import *
from motion import commands
from environment import World
from solve import solve
from checks import same,validate_online
from scene import export
from render import capture
def execute(out,app,mode,act):
    if mode=='probe':
        from probes import run as probe
        probe(out,{})
        return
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
                code.interact('state = env.step(actions[0])  |  Ctrl+D exits',local=locals())
        finally:env.close()
        return
    if mode=='render':
        export(out);capture(app,out);return
    if mode=='loop':
        for identity in ('direct','measured','open'):
            solve(out/identity,identity)
    custom=np.load(act,allow_pickle=False) if mode=='custom'else None
    if custom is not None and (custom.ndim!=2 or custom.shape[1]!=14 or len(custom)==0 or not np.isfinite(custom).all()):
        raise ValueError('N×14 finite joint targets required')
    f=out/'final' if mode=='loop' else out
    solve(f,mode,custom=custom)
    if mode in ('loop','test','replay','physics'):
        ref=D/'final'
        if (ref/'states.npz').is_file() and ref!=f:
            comparison=same(f,ref)
            dump(f/'reproduction.json',comparison)
            print('REFERENCE MATCH',comparison,flush=True)
        if mode in ('loop','test'):validate_online(f)
    export(f)
    if mode in ('loop','replay'):capture(app,f)
def research(out,app):
    from time import sleep
    import traceback
    # Process new folders only, retaining every trial, with isolated Isaac Sim state.
    for i in range(2400):
        path=out/'next.json'
        if not path.exists():sleep(.5);continue
        act=load(path); path.rename(out/('request_%04d.json'%i))
        if act['mode']=='exit':return
        try:
            directory=D/act['target'];directory.mkdir(exist_ok=True)
            if act['mode']=='preview':
                export(directory);capture(app,directory,preview=True)
            else:
                execute(directory,app,act['mode'],act.get('act','-'))
        except BaseException:
            traceback.print_exc()
        print('JOB_DONE',act,flush=True)
