"""Isaac Sim 5.0 adapter. Physics uses CPU TGS as in the existing pipeline."""
import os,sys
from pathlib import Path
mode,destination,gpu,act=sys.argv[1:];gpu=int(gpu);sys.argv=sys.argv[:1]
out=Path(destination)
import torch
from isaacsim import SimulationApp
app=SimulationApp(dict(limit_cpu_threads=4,headless=True,active_gpu=gpu,physics_gpu=0,multi_gpu=False,width=960,height=540,
    renderer='RaytracedLighting',anti_aliasing=2,extra_args=['--/app/hangDetector/timeout=1800','--/app/asyncRendering=false','--/plugins/carb.tasking.plugin/threadCount=4','--/plugins/omni.tbb.globalcontrol/maxThreadCount=4','--/physics/numThreads=2']))
try:
    import carb
    carb.settings.get_settings().set_bool('/physics/updateToUsd',False)
    sys.path.insert(0,str(Path(__file__).resolve().parent))
    from tubes import *
    from motion import commands
    from environment import World
    from solve import solve
    def main():
        if mode=='fine':
            import tubes,environment,arm21,model16,physics17,solve as integrator
            for mod in [tubes,environment,arm21,model16,physics17,integrator]:
                mod.HZ,mod.SUB=480,16
            solve(out,mode)
            return
        if mode=='probe':
            from probes import run as probe
            probe(out,{})
            return
        if mode=='job':
            from job import run
            run(out,app,act)
            return
        from runmodes import execute,research
        if mode=='research':research(out,app)
        else:execute(out,app,mode,act)
    main()
    print('TUBES_OK',mode,flush=True)
except BaseException:
    import traceback
    traceback.print_exc()
    raise
finally:
    app.close()
