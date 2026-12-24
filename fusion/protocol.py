"""Deterministic experiment graph. I/O, agent sessions and simulation live in the runner."""
from experiments.io import load,digest
from multidemo.contract import FIELDS,SCRIPTS,RULE,choose,validate_model
from multidemo.controller import item
from .agents import COMPONENTS

VERSION="R2S-Fusion-1"
TURNS=(2,1)
NAMES=("left","middle","confirm")
CONTROLS=("direct","replay","measured")


def require(value,reason):
    if not value:
        raise ValueError(reason)


def topology(shots,order):
    require(bool(shots) and list(shots)==sorted(set(shots)) and
            all(type(n) is int and n in (1,2,3) for n in shots),"Expected distinct sorted budgets from 1, 2, 3")
    workers={f"expert-{i+1}":[ep] for i,ep in enumerate(order[:max(shots)])}
    masters={f"master-{k}":order[:k] for k in shots if k>1}
    final={str(k):("expert-1" if k==1 else f"master-{k}") for k in shots}
    return dict(experts=workers,masters=masters,final=final)


def nominal():
    params=load(SCRIPTS/"world.json")
    return {k:float(params[k]) for k in FIELDS}


def identity(m):
    return tuple(float(m[k]) for k in FIELDS)


def normalize(answer,count,previous):
    require(type(answer) is dict and set(answer)=={"rationale","evidence","models"},"Invalid answer fields")
    evidence=answer["evidence"]
    require(type(evidence) is dict and set(evidence)==set(COMPONENTS),"Missing component evidence")
    require(all(isinstance(x,str) and 1<=len(x.strip())<=4000 for x in [answer["rationale"],*evidence.values()]),
            "Expected a brief explanation for each component")
    models=answer["models"]
    require(isinstance(models,list) and len(models)==count,"Wrong number of candidates")
    keys={identity(m) for m in previous}
    for m in models:
        validate_model(m)
        require(set(m)==set(FIELDS),"Use all six physical fields")
        key=identity(m)
        require(key not in keys,"Duplicate including nominal or a previous candidate")
        keys.add(key)
    return answer


def world():
    w=load(SCRIPTS/"world.json")
    return dict(task="17 / Press By Number",nominal=nominal(),bounds=FIELDS,selection=RULE,
                fixed={k:w[k] for k in ("table_mu","grip_mu","preload_mm","stroke_mm","threshold_mm",
                       "release_mm","transverse","trans_limit","pad_spring","pad_limit")},
                object_order=list(NAMES),components={"base":["base_mass","base_mu"],"cap":["cap_mass","cap_mu"],
                "drive":["stiffness","damping"]},constraints="Gravity 9.81. Convex SDK hulls. Friction uses max if either coefficient is >=1, product otherwise. Dynamic coefficient is 0.83 times static. Vertical force drive with positive preload. Preserve spring return against cap weight.",
                guards="Exactly one intended trigger in each contact window and release. Timing tolerance 3 frames. Maximum base drift 3 mm, tilt 4 degrees, digit drift 1 mm. No unintended contact or extra events.")


def unique(models):
    seen=set()
    for m in models:
        if identity(m) not in seen:
            seen.add(identity(m))
            yield m


def panel_jobs(spec,folds):
    jobs=[]
    split=spec["split"]
    for k in reversed(spec["shots"]):
        for ep in split["splits"][str(k)]["test"]:
            jobs.append(item(f"test-k{k}",ep,folds[str(k)]["model"],spec["control"],visual=k==max(spec["shots"])))
    key=str(max(spec["shots"]))
    for control in spec["controls"]:
        for ep in split["splits"][key]["test"]:
            jobs.append(item("control-"+control,ep,folds[key]["model"],control))
    return jobs


def experiment(engine,spec):
    """The same graph runs online and during independent replay of the numerical evidence."""
    order=spec["split"]["order"]
    graph=topology(spec["shots"],order)
    workers=graph["experts"]
    masters=graph["masters"]
    cache={}
    def key(ep,m):
        return ep,identity(m)

    def fill(label,requests):
        jobs={}
        for name,episodes,m in requests:
            for ep in episodes:
                k=key(ep,m)
                if k not in jobs and k not in cache:
                    jobs[k]=item(name,ep,m,spec["control"])
        if jobs:
            records=engine.measure(label,list(jobs.values()))
            for k,r in zip(jobs,records,strict=True):
                cache[k]=r
    def results(episodes,m):
        return [cache[key(e,m)] for e in episodes]

    def selection(episodes,models):
        matrix=[[r["row"] for r in results(episodes,m)] for m in models]
        ix=choose(models,matrix,episodes)
        return dict(calibration=episodes,selected=ix,model=models[ix],models=models,
                    calibration_ids=[[r["id"] for r in rows] for rows in matrix])

    def trial(ep,m,detail=True):
        record=cache[key(ep,m)]
        d=record["feedback"]
        return d if detail else {k:v for k,v in d.items() if k!="presses"}

    def candidates(episodes,models,detailed):
        return [dict(model=m,episodes=[trial(e,m,detailed) for e in episodes]) for m in models]

    fill("nominal",[("nominal",order[:max(spec["shots"])],nominal())])
    for ep in order[:max(spec["shots"])]:
        r=cache[key(ep,nominal())]["row"]
        require(not r.get("error") and not r["invalid"] and r["coverage"]==1,"Nominal measurements are invalid")

    def iterate(identities,kind,pools,lessons):
        history={who:[] for who in identities}
        for turn,count in enumerate(spec["turns"],1):
            packets={}
            for who,eps in identities.items():
                models=pools[who]
                packet=dict(version=VERSION,role=kind,episodes=eps,round=turn,count=count,world=world(),
                            action_source=spec["control"],trials=candidates(eps,models,True),
                            current_best=selection(eps,models)["selected"],previous=history[who])
                if kind=="master":
                    packet["independent_experiences"]=[lessons[f"expert-{i+1}"] for i in range(len(eps))]
                packets[who]=packet
            answers=engine.ask(kind,turn,packets)
            require(set(answers)==set(identities),"Incorrect agent set")
            batch=[]
            for who,eps in identities.items():
                reply=normalize(answers[who],count,pools[who])
                history[who].append(reply)
                for j,model in enumerate(reply["models"],1):
                    pools[who].append(model)
                    batch.append((f"{who}-r{turn}-m{j}",eps,model))
            fill(f"{kind}-r{turn}",batch)
        engine.close_agents()
        choices={who:selection(eps,pools[who]) for who,eps in identities.items()}
        for who,eps in identities.items():
            lesson=dict(episodes=eps,rounds=history[who],winner=choices[who]["model"],
                        selected=choices[who]["selected"],trials=candidates(eps,pools[who],kind=="expert"))
            engine.lesson(who,lesson)
            lessons[who]=lesson
        return choices

    lessons={}
    choices=iterate(workers,"expert",{name:[nominal()] for name in workers},lessons)
    # One-shot is already final. It never creates or enters a master session.
    if masters:
        pools={}
        batch=[]
        for who,eps in masters.items():
            winners=[choices[f"expert-{i+1}"]["model"] for i in range(len(eps))]
            pools[who]=list(unique([nominal(),*winners]))
            for j,m in enumerate(pools[who][1:],1):
                batch.append((f"transfer-{who}-m{j}",eps,m))
        fill("transfer",batch)
        choices.update(iterate(masters,"master",pools,lessons))
    folds={k:dict(**choices[name],owner=name) for k,name in graph["final"].items()}
    ready=dict(folds=folds,graph=graph,ranking=RULE,training_digest=digest(lessons))
    engine.freeze(ready)
    rows=engine.test(panel_jobs(spec,folds))
    return ready,rows
