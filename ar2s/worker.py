"""Standalone Isaac worker. Job files carry immutable inputs and one static configuration."""
from pathlib import Path
import sys,os,time,traceback,json,importlib
from .source import load,write


def start(queue,gpu):
    sys.argv=sys.argv[:1]
    from isaacsim import SimulationApp
    app=SimulationApp(dict(headless=True,multi_gpu=False,active_gpu=gpu,physics_gpu=gpu,
        width=640,height=360,extra_args=['--/app/hangDetector/timeout=1200']))
    try:
        import carb
        carb.settings.get_settings().set_bool('/physics/updateToUsd',False)
        write(queue/'ready.json',dict(pid=os.getpid(),gpu=gpu))
        i=0
        end=time.monotonic()+1800
        while time.monotonic()<end and not (queue/'stop').exists():
            job=queue/('request-%d.json'%i)
            if not job.exists():
                time.sleep(.2)
                continue
            t=time.monotonic()
            try:
                from . import solve,scene,station,robot
                for module in (robot,station,scene,solve):
                    importlib.reload(module)
                result=solve.job(load(job))
            except Exception as exc:
                traceback.print_exc()
                result=dict(error=str(exc))
            result['seconds']=time.monotonic()-t
            tmp=queue/'result.tmp'
            write(tmp,result)
            tmp.rename(queue/('result-%d.json'%i))
            end=time.monotonic()+1800
            i+=1
    finally:
        app.close()


if __name__=='__main__':
    start(Path(sys.argv[1]),int(sys.argv[2]))
