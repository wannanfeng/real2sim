"""The restricted build interface shared by the worker and CPU verifier."""
from pathlib import Path
from experiments.io import load,write,sha,plain
from v11 import strict,environment
from v12 import assets
from . import solver


def implementation():
    base=Path(__file__).resolve().parent
    return {p.name:sha(p) for p in sorted(base.glob("*.py")) if p.stem.startswith(("worker","solver","build","construction","flexible"))}


def validate(task,recipe):
    if type(recipe) is not dict or set(recipe) not in ({"build","solver"},{"build","solver","flexible"}) or type(recipe["build"]) is not dict:
        raise ValueError("Only declared construction and integration operators are available")
    solver.validate(task,recipe["solver"])
    if "flexible" in recipe:
        from . import flexible
        if "flex" in recipe["build"]:raise ValueError("Separate damping and structural interventions")
        flexible.validate(task,recipe["flexible"])
    if recipe["build"]:
        from . import build
        build.validate(task,recipe["build"])


def measure(task,mod,ep,run,env,recipe):
    validate(task,recipe)
    if recipe["build"]:
        from . import build
        raw=build.measure(task,mod,ep,run,env["model"],recipe["build"])
    else:
        raw=strict.measure(task,mod,ep,run,env["model"])
    return plain(raw)


def readback(task,ep,run,recipe):
    validate(task,recipe)
    info=solver.readback(task,run,recipe["solver"])
    if recipe["build"]:
        from . import build
        info["construction"]=build.readback(task,ep,run,recipe["build"])
    if task==39:
        from . import flexible
        info["flexible"]=flexible.readback(task,ep,run,recipe.get("flexible"))
    return plain(info)


def solve(task,mod,ep,out,env,recipe):
    from contextlib import nullcontext
    validate(task,recipe)
    environment.validate(task,ep,env)
    write(out/"environment.json",env)
    write(out/"construction.json",recipe)
    ctx=nullcontext()
    if recipe["build"]:
        from . import build
        ctx=build.apply(task,ep,out,recipe["build"])
    fx=nullcontext()
    if recipe.get("flexible"):
        from . import flexible
        fx=flexible.apply(task,ep,out,recipe["flexible"])
    with assets.capture_run(task,ep,out),solver.apply(task,recipe["solver"]),ctx,fx:
        mod.solve(ep,out,env["model"])
    write(out/"active.json",readback(task,ep,out,recipe))
    return measure(task,mod,ep,out,env,recipe)
