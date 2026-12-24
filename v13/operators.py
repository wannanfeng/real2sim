"""Source-dependent construction operators. A proposal cannot change the evaluator or motion."""
from copy import deepcopy
from math import sqrt
from experiments.io import plain,digest
from v11 import environment,priors
from v12.tracking import names
from . import calibration,build,graph
from .lab import fingerprint


def new_item(kind,owner,target,changes,reason,evidence,config):
    return plain(dict(operator=kind,object=owner,stage=target,affected=changes,reason=reason,
                      evidence=evidence,config=config))


def registration(task,ep,config,analysis):
    env=config["environment"]
    fit=config["calibration"]
    g=analysis["review"]["gates"]
    by_name=names(task)
    options=calibration.propose(task,ep,env,fit) if fit else []
    anchors=[r["object"] for r in g["settled"]["rows"] if r["status"]=="fail"]
    for i,alt in enumerate(options):
        candidate=deepcopy(config)
        candidate["environment"]=alt
        candidate["policy"]="calibrated" if i==len(options)-1 else "compatible"
        move=[n for n,x,y in zip(by_name,env["layout"],alt["layout"],strict=True) if x!=y]
        if alt["table_mm"]!=env["table_mm"]:move=["station"]
        if not move:continue
        if anchors or g["initial"]["status"]!="pass":
            yield new_item("register","station","F0",move,
               "Reproject source landmarks at an independently constrained support height.",
               dict(table_mm=alt["table_mm"],failed=anchors,policy=candidate["policy"]),candidate)
        if "station" in move:continue
        for n in anchors:
            if n not in move:continue
            j=by_name.index(n)
            for fraction in (1.,.5,.25):
                z=deepcopy(config)
                src,dst=env["layout"][j],alt["layout"][j]
                limited=[a+(b-a)*fraction for a,b in zip(src,dst,strict=True)]
                limited[3]=src[3]+((dst[3]-src[3]+180)%360-180)*fraction
                z["environment"]["layout"][j]=limited
                z["environment"]["evidence"]="Static interpolation toward observed F0 anchors for "+n
                try:environment.validate(task,ep,z["environment"])
                except ValueError:continue
                yield new_item("local_pose",n,"F0",[n],"Move the failed pose toward its first-view estimate only.",
                               dict(fraction=fraction,origin=src,target=dst),z)


def contact_options(task,ep,config,analysis):
    from . import contact
    fit=config["calibration"]
    if not fit:return
    env=config["environment"]
    initial=analysis["review"]["gates"]["initial"]
    sources=[env]
    if initial.get("calibration",{}).get("status")!="pass":
        sources=calibration.propose(task,ep,env,fit)[:1]
    for origin in sources:
        for option in contact.propose(task,ep,origin,fit,analysis["review"],analysis["graph"]):
            z=deepcopy(config)
            alt=option["environment"]
            n=option["object"]
            if alt["model"]!=env["model"] or alt["table_mm"]!=origin["table_mm"]:raise ValueError("Invalid pinch repair")
            if any(a!=b and name!=n for a,b,name in zip(alt["layout"],origin["layout"],names(task),strict=True)):
                raise ValueError("Pinch repair changed another object")
            z["environment"]=alt
            shifted=origin["layout"]!=env["layout"] or origin["table_mm"]!=env["table_mm"]
            if shifted:z["policy"]="calibrated"
            yield new_item("contact_pose",n,option["stage"],["station"] if shifted else [n],
                    "Use measured closing geometry on the pre-contact static registration.",
                    dict(measurement=option["evidence"],needs_support_repair=shifted),z)


def construction_options(task,ep,config,analysis):
    recipe=config["recipe"]
    active=recipe["build"]
    for variant in build.variants(task,ep,analysis["review"]):
        field=next(iter(variant))
        if field in active or (field=="flex" and recipe.get("flexible")):continue
        z=deepcopy(config)
        z["recipe"]["build"].update(variant)
        if field=="geometry":
            yield new_item("geometry","station","construction",names(task),
                           "Rebuild derived hulls and verify equivalent source support and cooked surfaces.",
                           variant,z)
        else:
            yield new_item("flex","analog_watches","release",["red_band_watch","yellow_band_watch"],
                           "Test passive damping shared by both analog bands after a supported grasp.",variant,z)
    if task==39 and "flex" not in active and not recipe.get("flexible"):
        from . import flexible
        for setting in flexible.variants(task,ep,analysis["review"]):
            z=deepcopy(config)
            z["recipe"]["flexible"]=setting
            yield new_item("flex_structure","watches","release",names(task)[6:8],
                           "Test the passive band structure independently of material damping.",dict(setting=setting),z)


def eligible_response(analysis,affected,arm):
    # A blocked, unrelated object must not mask an otherwise identified
    # contact, but the complete world must still pass to be released.
    gates=analysis["review"]["gates"]
    names=set(affected)
    partners={arm+"_finger_0",arm+"_finger_1","table"}
    for k in ("initial","settled","inventory","collision"):
        req=names|partners if k in ("inventory","collision") else names
        found={r["object"] for r in gates[k]["rows"] if r["status"]=="pass"}
        if not req<=found:return False
    return analysis["probe"]["status"]=="pass"


def response_options(task,ep,config,analysis,prior):
    g=analysis["review"]["gates"]
    if analysis["probe"]["status"]!="pass":return
    for r in g["interaction"]["rows"]:
        if r["status"]!="fail":continue
        m=r["metrics"]
        name=r["object"]
        carry=m.get("hold",m.get("carry",{}))
        if task==17:
            if not m.get("contact_ms") or m["contact_ms"]<=0:continue
            fields=("stiffness","damping","cap_mass")
            affected=names(task)[:3]
        else:
            if carry.get("dual_fraction",0)<.85:continue
            if task==39:
                if not name.endswith("watch"):continue
                fields=("digital_k",) if name=="black_smartwatch" else ("analog_k","analog_d","analog_lug_k")
                affected=[name] if name=="black_smartwatch" else names(task)[6:8]
            else:
                fields=("rack_mu","rack_mass") if name=="rack" else ("mug_mu","mug_mass")
                affected=["rack"] if name=="rack" else names(task)[1:]
        if not eligible_response(analysis,affected,r["arm"]):continue
        for key in fields:
            bounds=prior["parameters"][key]
            if bounds["locked"]:continue
            center=config["environment"]["model"][key]
            for direction in (-1,1):
                z=deepcopy(config)
                params=z["environment"]["model"]
                step=.1*(bounds["hi"]-bounds["lo"])
                params[key]=min(bounds["hi"],max(bounds["lo"],center+direction*step))
                if params[key]==center:continue
                try:priors.validate(prior,params)
                except ValueError:continue
                yield new_item("dynamics",name,r["stage"],affected,"One-factor response sensitivity after verified geometry and contact.",
                               dict(field=key,old=center,value=params[key],arm=r["arm"],origin=bounds["source"]),z)


def solver_options(task,config,analysis):
    p=analysis["probe"]
    if p["status"]=="pass" or config["recipe"]["solver"]:return
    if p["same_clock"]["status"]!="pass":return
    z=deepcopy(config)
    z["recipe"]["solver"]=dict(iteration_factor=2)
    yield new_item("solver","solver","integration",["solver"],
                   "Double TGS iteration counts while retaining the entire timing and collision model.",
                   dict(max_position_mm=max(x["position_peak_mm"] for x in p["convergence"][0]["objects"].values())),z)


def choices(task,ep,result,prior,seen):
    c=result["row"]["config"]
    alt=[]
    keys=set(seen)
    from . import sweep
    joint=[]
    for candidate in sweep.propose(task,ep,c["environment"],c["calibration"],result["review"]):
        z=deepcopy(c)
        z["environment"]=candidate["environment"]
        if z["environment"]["model"]!=c["environment"]["model"]:raise ValueError("Pose solver changed physical parameters")
        affected=[candidate["object"]] if z["environment"]["table_mm"]==c["environment"]["table_mm"] else ["station"]
        joint.append(new_item("sweep",candidate["object"],candidate["stage"],affected,
                    "Use all measured contact windows and preserve earlier trigger margins.",candidate["evidence"],z))
    for item in [*joint,*registration(task,ep,c,result),*contact_options(task,ep,c,result),
                 *construction_options(task,ep,c,result),*solver_options(task,c,result),
                 *response_options(task,ep,c,result,prior)]:
        key=fingerprint(item["config"])
        if key in keys:continue
        keys.add(key)
        item["invalidation"]=graph.invalidate(result["graph"],item["affected"])
        alt.append(item)
    return alt


def combinations(task,rejected,result,seen):
    # Retain both parent receipts. This branch has no privilege to bypass
    # motion checks, surface checks, or the observed incumbent.
    physical=[p for p in rejected if p["operator"]=="geometry"]
    poses=[p for p in reversed(rejected) if p["operator"] in ("sweep","local_pose","register","contact_pose")]
    for a in physical:
        for b in poses:
            c=deepcopy(b["config"])
            c["recipe"]=deepcopy(a["config"]["recipe"])
            if fingerprint(c) in seen:continue
            if c["environment"]["model"]!=result["row"]["config"]["environment"]["model"]:continue
            item=new_item("combined",b["object"],b["stage"],names(task),
                    "Test interaction between two rejected interventions from the same reset, without committing either.",
                    dict(geometry=fingerprint(a["config"]),registration=fingerprint(b["config"])),c)
            item["invalidation"]=graph.invalidate(result["graph"],item["affected"])
            yield item
