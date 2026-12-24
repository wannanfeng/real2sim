"""Start the audited V15 simulator with measured paired-clock isolation enabled."""
import os,sys,subprocess
from pathlib import Path
from experiments.io import ROOT,load,sha
from v15.transport import Isaac as Previous

HERE=Path(__file__).resolve().parent

class Isaac(Previous):
    def __enter__(self):
        if not (self.box/'ready.json').is_file():
            self.box.mkdir(parents=True,exist_ok=True)
            env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
            env.pop('PYTHONPATH',None)
            env.pop('PRESS_DIR',None)
            args=['-u','-m','v16.worker',str(self.box),str(self.task),str(self.gpu),str(self.timeout)]
            binary=env.get('ISAAC_PYTHON')
            activation=ROOT.parent/'RoboLab/activate_robolab.sh'
            cmd=[binary or sys.executable,*args]
            if not binary and activation.is_file():
                cmd=['bash','-c','set -e; source "$1"; cd "$2"; shift 2; exec python "$@"',
                     'isaac',str(activation),str(ROOT),*args]
            with (self.box/'kit.log').open('xb') as log:
                self.proc=subprocess.Popen(cmd,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            self.wait(self.box/'ready.json')
        worker=super().__enter__()
        if load(self.box/'reach.json')!={'worker16':sha(HERE/'worker.py')}:
            raise ValueError('Missing or different paired-screen extension')
        return worker
