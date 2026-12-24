from solve import *
import time,traceback
def run(out,app,act):
    if out.name.startswith('baseline'):
        for key in ['direct','measured']:
            solve(out/key,key)
    if act!='exit':
        # Research-only asynchronous queue. Each candidate gets a new stage and output folder.
        box=ROOT/'research/jobs';box.mkdir(exist_ok=True)
        idle=0
        while idle<1800:
            paths=sorted(box.glob('*.json'))
            if not paths:
                time.sleep(.5);idle+=1;continue
            idle=0
            for path0 in paths:
                rec=load(path0)
                path0.rename(path0.with_suffix('.running'))
                if rec.get('exit'):return
                try:
                    if rec.get('test'):
                        import probes
                        probes.run(D/path0.stem,rec)
                    else:
                        solve(D/path0.stem,rec.get('mode','trial'),recipe=rec.get('recipe',{}),stop=rec.get('stop'))
                    path0.with_suffix('.running').rename(path0.with_suffix('.done'))
                except BaseException:
                    traceback.print_exc()
                    path0.with_suffix('.running').rename(path0.with_suffix('.failed'))
