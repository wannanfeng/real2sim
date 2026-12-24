"""Resolve priors before authoring. Analogues are advisory and keep original units and scope."""
from math import isfinite
from experiments.io import digest
from experiments.priors import CATALOG, propose
from .metric import check,finite

BUTTONS=[
    dict(item="AbleNet Jelly Bean Twist",gram_force=71,
         url="https://www.ablenetinc.com/content/html/Downloads/Switch_Downloads/ablenet_switch_grid.pdf"),
    dict(item="AbleNet Buddy Button",gram_force=142,
         url="https://www.ablenetinc.com/content/html/Downloads/Switch_Downloads/ablenet_switch_grid.pdf"),
    dict(item="Origin Instruments Orby",gram_force=100,url="https://orin.com/access/orby/")]

def catalogue(c,known=None):
    task=c["task"]
    associated={17:{"sliding_pair_dynamic_mu","pad_pair_static_mu"},
                39:{"analog_watch_total_g","digital_watch_total_g","pad_pair_static_mu"},
                5:{"stacking_cup_mass_g","solid_wood_density_kg_m3","sliding_pair_dynamic_mu"}}[task]
    links={}
    for code in sorted(associated):
        ref=propose(code)
        links[code]=dict(unit=ref["unit"],observations=ref["observed"],limits=ref["condition"],
                         urls=sorted({r['url'] for r in ref["sources"]}))
    physical=[]
    if task==17:
        links["switch_force_N"]=dict(unit="N",observations=[round(x["gram_force"]*.00980665,4) for x in BUTTONS],
            urls=sorted({x['url'] for x in BUTTONS}),items=[x["item"] for x in BUTTONS],
            limits="Different switches. Compare order of magnitude only. Actuation force cannot identify spring stiffness or cap mass.")
        physical=["Require k times preload to exceed cap weight at rest for this positive-preload model.",
                  "At fixed grip_mu=1.32 the max combiner can make lower cap friction unidentifiable.",
                  "Boundaries are engineering limits. Do not infer true base mass from suppressed drift."]
    elif task==5:
        physical=["Mass estimate uses registered shell volume and assumed density.",
                  "The YCB references are stacking cups and solid blocks. A handle and hollow wall change the mass.",
                  "Rack and table friction may trade off. Check rotation and translation together."]
    else:
        physical=["Assembly mass and collision surfaces are fixed. Retail watch masses are contextual.",
                  "The band coefficients are rotational joint properties. Do not convert linear stiffness to them without geometry.",
                  "Reject changes that obtain compact shape by losing the object or the grasp."]
    fields={}
    known=known or {}
    check(set(known)<=set(c['parameters']),"Prior attempted to edit fixed settings")
    for k,rule in c["parameters"].items():
        entry=dict(**rule,prior_id="P."+k,origin="engineering",locked=False)
        check(all(finite(rule[x]) for x in ("lo","default","hi")) and rule["lo"]<=rule["default"]<=rule["hi"]
              and rule["unit"] and rule["source"],"Bad nominal "+k)
        if k in known:
            evidence=known[k]
            check(type(evidence) is dict and set(evidence)<=set(["measured","official"]) and evidence,
                  "Invalid physical source")
            name="official" if "official" in evidence else "measured"
            z=evidence[name]
            check(finite(z["value"]) and z["unit"]==rule["unit"] and z["source"].strip()
                  and rule["lo"]<=z["value"]<=rule["hi"],"Conflicting bounds or units in "+k)
            entry.update(origin=name,locked=True,default=z["value"],source=z["source"])
        entry["references"]={
           "cap_mass":["switch_force_N"],"stiffness":["switch_force_N"],"base_mu":["sliding_pair_dynamic_mu"],
           "cap_mu":["pad_pair_static_mu"],"mug_mass":["stacking_cup_mass_g"],"rack_mass":["solid_wood_density_kg_m3"],
           "table_mu":["sliding_pair_dynamic_mu"],"rack_mu":["sliding_pair_dynamic_mu"],
           "digital_k":["digital_watch_total_g"],"analog_k":["analog_watch_total_g"]
        }.get(k,[])
        fields[k]=entry
    return dict(task=task,parameters=fields,analogues=links,catalog_sha256=digest(CATALOG),
                policy="Official then independently measured values lock fields. Other values are engineering hypotheses. Analogues cannot override locked settings.",
                assumptions=physical,fixed=c["fixed"])


def default(p):
    return {k:v["default"] for k,v in p["parameters"].items()}


def validate(p,m):
    check(type(m) is dict and set(m)==set(p["parameters"]),"Only complete physical parameter proposals are allowed")
    warnings=[]
    for k,d in p["parameters"].items():
        x=m[k]
        check(finite(x) and d["lo"]<=x<=d["hi"],"Out of range "+k)
        check(not d["locked"] or x==d["default"],"Locked parameter "+k)
        if min(d["hi"]-x,x-d["lo"])<=.01*(d["hi"]-d["lo"]):
            warnings.append(k+" near registered limit")
    from .registration import validate_model
    validate_model(p,m)
    diag={}
    if p["task"]==17:
        f=p["fixed"]
        preload=m["stiffness"]*f["preload_mm"]/1000
        check(preload>9.81*m["cap_mass"],"Preload cannot support the cap at rest")
        diag.update(preload_N=preload,spring_at_trigger_N=m["stiffness"]*(f["threshold_mm"]+f["preload_mm"])/1000,
                    weight_N=9.81*m["cap_mass"],effective_cap_pad_mu=max(m["cap_mu"],f["grip_mu"]))
        if m["cap_mu"]<f['grip_mu']:
            warnings.append("Cap-to-pad friction dominated by pad setting")
    if p["task"]==5:
        diag.update(effective_rack_table_mu=m["rack_mu"]*m["table_mu"],
                    implied_rack_density_kg_m3=m["rack_mass"]/311.803e-6,
                    implied_mug_density_kg_m3=m["mug_mass"]/42.043e-6)
    if p["task"]==39:
        diag.update(analog_joint_Nm_at_30deg=m["analog_k"]*.5235987756,
                    digital_joint_Nm_at_30deg=m["digital_k"]*.5235987756)
    return dict(warnings=warnings,diagnostics=diag)
