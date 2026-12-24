"""Controller-side worker queue with request and response receipts."""
from pathlib import Path
import os
import sys
import subprocess
from experiments.io import ROOT,sha,digest,load
from v11 import driver as core,strict
from v11.worker import adapter,atomic
from v11.metric import check
from .construction import implementation
BASE=Path(__file__).resolve().parent

class Isaac(core.Isaac):
    """Keep the original protocol, but require the worker that captures cooked hulls."""
    def __enter__(self):
        if not (self.box/"ready.json").is_file():
            self.box.mkdir(parents=True,exist_ok=True)
            env=dict(os.environ,PYTHONDONTWRITEBYTECODE="1",OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1")
            env.pop("PYTHONPATH",None)
            env.pop("PRESS_DIR",None)
            binary=env.get("ISAAC_PYTHON")
            args=["-u","-m","v15.worker",str(self.box),str(self.task),str(self.gpu),str(self.timeout)]
            activate=ROOT.parent/"RoboLab/activate_robolab.sh"
            if not binary and activate.is_file():
                cmd=["bash","-c",'set -e; source "$1"; cd "$2"; shift 2; exec python "$@"',
                     "isaac",str(activate),str(ROOT)]+args
            else:cmd=[binary or sys.executable]+args
            with (self.box/"kit.log").open("xb") as out:
                self.proc=subprocess.Popen(cmd,cwd=ROOT,stdout=out,stderr=subprocess.STDOUT,env=env,start_new_session=True)
            self.wait(self.box/"ready.json")
        info=load(self.box/"ready.json")
        check(info["task"]==self.task and info["worker"]==sha(BASE/"worker.py") and
              not (self.box/"stop").exists() and Path("/proc",str(info["pid"])).exists(),"Wrong or inactive simulator")
        self.index=len(list(self.box.glob("query-*.json")))
        check(len(list(self.box.glob("reply-*.json")))==self.index,"Outstanding solver job")
        return self

    def request(self,action,ep,out,**args):
        i=self.index
        self.index+=1
        a=self.box/f"query-{i}.json"
        b=self.box/f"reply-{i}.json"
        job=dict(action=action,task=self.task,episode=ep,out=str(out.resolve()),
                 implementation=implementation(),adapter=sha(Path(adapter(self.task).__file__)),
                 lock=sha(Path(strict.__file__)),**args)
        atomic(a,job)
        self.wait(b)
        rec=load(b)
        check(rec["request"]==sha(a),"Mismatched Isaac response")
        if rec.get("error"):
            raise RuntimeError(rec["error"]+" in "+str(self.box))
        return rec
