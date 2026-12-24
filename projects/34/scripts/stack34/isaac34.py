"""Launch a single isolated Isaac instance. Queue mode for local recorded experiments."""
import sys,os,time,json,traceback
from pathlib import Path
mode,out,gpu,act=sys.argv[1:];gpu=int(gpu);sys.argv=sys.argv[:1]
out=Path(out)
import torch
from isaacsim import SimulationApp
app=SimulationApp(dict(headless=True,limit_cpu_threads=4,active_gpu=gpu,physics_gpu=0 if os.environ.get('CUDA_VISIBLE_DEVICES')==str(gpu) else gpu,multi_gpu=False,width=1280,height=720,
    renderer='RaytracedLighting',anti_aliasing=2,extra_args=['--/app/hangDetector/timeout=3600','--/app/asyncRendering=false','--/plugins/carb.tasking.plugin/threadCount=4','--/plugins/omni.tbb.globalcontrol/maxThreadCount=4','--/persistent/physics/numThreads=2']))
try:
    import carb,importlib
    carb.settings.get_settings().set_bool('/physics/updateToUsd',False)
    sys.path.insert(0,str(Path(__file__).resolve().parent))
    print('READY GPU',gpu,flush=True)
    def do_run(m,d,actions):
        importlib.invalidate_caches()
        for name in ('geometry','world','actions','solve','evaluate','render34','job'):
            if name in sys.modules:importlib.reload(sys.modules[name])
        from job import run
        run(app,m,d,actions)
        print('STACK_OK',m,d,flush=True)
    if mode=='queue':
        while True:
            time.sleep(.4)
            jobs=sorted(out.glob('*.request'))
            if not jobs:continue
            request=jobs[0];data=json.loads(request.read_text());request.rename(request.with_suffix('.running'))
            if data[0]=='stop':break
            try:do_run(data[0],Path(data[1]),data[2])
            except BaseException:
                traceback.print_exc()
                request.with_suffix('.failed').write_text(traceback.format_exc())
            else:request.with_suffix('.done').write_text(str(time.time()))
    else:do_run(mode,out,act)
except BaseException:
    traceback.print_exc();raise
finally:
    app.close()
