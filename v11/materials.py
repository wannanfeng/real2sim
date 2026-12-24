"""Physical coefficient checks. Bind every supported value to its authored USD.

Reading a coefficient from the constructed model confirms implementation only.
An independent measurement manifest is a separate evaluator input.
"""
import math
from pathlib import Path


def readback(task, path, model):
    from pxr import Usd, UsdPhysics as P
    st=Usd.Stage.Open(str(path))
    def prim(name): return st.GetPrimAtPath('/World/E000/'+name)
    def mass(i): return P.MassAPI(prim(f'D{i:02d}')).GetMassAttr().Get()
    def mu(name):
        body=prim(name)
        values=[]
        for c in body.GetChildren():
            if not c.HasAPI(P.CollisionAPI):
                continue
            bound=c.GetRelationship("material:binding:physics").GetTargets()
            if len(bound)!=1:raise ValueError("Missing material "+str(c.GetPath()))
            mat=P.MaterialAPI(st.GetPrimAtPath(bound[0]))
            values.append(mat.GetStaticFrictionAttr().Get())
        if not values or len(set(values))!=1:raise ValueError("Unregistered material mixture")
        return values[0]
    def drive(name,k):
        angular=name.startswith("Bend")
        actuator=P.DriveAPI(prim(name),"angular" if angular else "linear")
        p=actuator.GetStiffnessAttr() if k=="k" else actuator.GetDampingAttr()
        return math.degrees(p.Get()) if angular else p.Get()
    if task==17:
        columns=dict(base_mass=[mass(i) for i in range(3)],cap_mass=[mass(i) for i in range(3,6)],
                     base_mu=[mu(f"D{i:02d}") for i in range(3)],cap_mu=[mu(f"D{i:02d}") for i in range(3,6)],
                     stiffness=[drive(f"Slider{i}","k") for i in range(3)],
                     damping=[drive(f"Slider{i}","d") for i in range(3)])
    elif task==5:
        columns=dict(rack_mass=[mass(0)],mug_mass=[mass(1),mass(2)],
                     rack_mu=[mu("D00")],mug_mu=[mu("D01"),mu("D02")],table_mu=[mu("Floor")])
    elif task==39:
        ids=[i for i in range(15,39) if (i-15)%8 not in (0,5)]
        columns=dict(digital_k=[drive(f"Bend{i}","k") for i in ids if i<23],
                     analog_k=[drive(f"Bend{i}","k") for i in ids if i>=23],
                     analog_d=[drive(f"Bend{i}","d") for i in ids if i>=23],
                     analog_lug_k=[drive(f"Bend{i}","k") for i in (23,28,31,36)])
    else:raise ValueError("Unsupported physical readback")
    if model.keys()!=columns.keys():raise ValueError("Unknown physical parameter")
    for name,values in columns.items():
        if any(not math.isclose(v,model[name],rel_tol=2e-6,abs_tol=1e-11) for v in values):
            raise ValueError("USD coefficient mismatch "+name)
    return {name:float(values[0]) for name,values in columns.items()}


def references(labels,prior):
    """Require a separate, complete validation set in registered units.

    A fit prior or lock cannot double as an independent measurement.
    """
    if labels is None or labels==[]:return []
    if not isinstance(labels,list):raise ValueError("Expected an array of physical references")
    names=set()
    for label in labels:
        if not isinstance(label,dict) or set(label)!={"id","target","tol","unit","source","verified","independent"}:
            raise ValueError("Incomplete physical reference")
        k=label["id"]
        if k in names or k not in prior["parameters"]:raise ValueError("Unknown or duplicate physical label")
        spec=prior["parameters"][k]
        if (not isinstance(label["source"],str) or not label["source"].strip()
                or label["source"].strip()==spec["source"].strip() or label["unit"]!=spec["unit"]
                or label["verified"] is not True or label["independent"] is not True
                or not all(type(label[x]) in (float,int) and math.isfinite(label[x]) for x in ("target","tol"))
                or label["tol"]<=0 or label["target"]<0):
            raise ValueError("Unverified or conflicting physical reference "+k)
        names.add(k)
    if names!=prior["parameters"].keys():raise ValueError("Physical validation needs independent labels for all fitted coefficients")
    return labels
