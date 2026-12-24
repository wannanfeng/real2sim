"""Secondary sensitivity analysis. One proposal bank drawn from the smallest calibration split."""
import argparse
from pathlib import Path
from time import monotonic,sleep
from experiments.io import load,write,sha
from multidemo.author import verify_packet
from multidemo.contract import choose,check_plan,RULE
from multidemo.controller import Service,inspect,item,note,verify_plan,verify_freeze


def setup(root):
    p=verify_plan(root)["split"]
    bank=check_plan(load(verify_packet(root,1)/"model.json"))
    if len(bank["models"])!=3 or bank!=load(root/"proposals.json")["1"]:
        raise ValueError("Expected the sealed one-episode proposal set")
    return dict(source=sha(root/"protocol.json"),proposals_sha256=sha(root/"proposals.json"),
                selection=RULE,models=[{}]+bank["models"],code=sha(Path(__file__)),
                order=p["order"],common_test=p["common_test"],source_episode=p["order"][0],
                policy="Use only the one-episode proposal bank. Reuse identical physical trials. Evaluate the same seven test episodes for each distinct winner.")


def guard(ok):
    if not ok:
        raise ValueError("Invalid matched study evidence")


def recorded(root,label,jobs):
    s=load(root/"stages"/(label+".json"))
    guard(s["jobs"]==jobs)
    rows=[inspect(root,r,j) for r,j in zip(s["records"],jobs,strict=True)]
    guard(rows==s["rows"])
    return rows


def fits(spec):
    return [item(f"bank-fit-m{i}",e,m) for i,m in enumerate(spec["models"]) if i
            for e in spec["order"][1:3]]


def selection(root,spec):
    order=spec["order"]
    models=spec["models"]
    base=recorded(root,"baseline",[item("base",e,{}) for e in order[:3]])
    extra=recorded(root,"bank-fit",fits(spec))
    results=[base]
    for i,m in enumerate(models[1:],1):
        label=f"fit-k1-m{i}"
        first=recorded(root,label,[item(label,order[0],m)])
        rr=first+extra[2*i-2:2*i]
        guard(all(a.get("error") or a["command_sha256"]==b["command_sha256"] for a,b in zip(rr,base,strict=True)))
        results.append(rr)
    return dict(spec=sha(root/"bank/protocol.json"),calibration=results,selected={
        str(k):choose(models,[r[:k] for r in results],order[:k]) for k in range(1,4)})


def held(spec,sel):
    # The one-episode winner already has a registered primary run on all seven.
    return [item(f"bank-test-m{i}",e,spec["models"][i])
            for i in sorted(set(sel["selected"].values())-{sel["selected"]["1"]}) for e in spec["common_test"]]


def run(root,gpu,timeout):
    spec=setup(root)
    if (root/"testing-started.json").exists():
        raise RuntimeError("Register the sensitivity analysis before opening the primary tests")
    dest=root/"bank"
    write(dest/"protocol.json",spec)
    note(root,"bank_registered",sha256=sha(dest/"protocol.json"))
    with Service(root,gpu,timeout) as sim:
        sim.run("bank-fit",fits(spec))
        sel=selection(root,spec)
        write(dest/"freeze.json",sel)
        h=sha(dest/"freeze.json")
        note(root,"bank_frozen",sha256=h,selected=sel["selected"])
        deadline=monotonic()+timeout
        while not (root/"freeze-receipt.json").exists():
            if monotonic()>deadline:
                raise TimeoutError("Primary freeze missing")
            sleep(2.)
        _,f=verify_freeze(root)
        guard(sel["selected"]["1"]==f["folds"]["1"]["selected"])
        jobs=held(spec,sel)
        if jobs:
            sim.run("bank-heldout",jobs)
        guard(sha(dest/"freeze.json")==h)
        write(dest/"complete.json",dict(freeze=h,jobs=len(jobs),primary=sha(root/"freeze.json")))
        note(root,"bank_complete",additional_tests=len(jobs))


def audit_bank(root,primary):
    spec=setup(root)
    folder=root/"bank"
    guard(load(folder/"protocol.json")==spec)
    sel=selection(root,spec)
    guard(load(folder/"freeze.json")==sel)
    jobs=held(spec,sel)
    guard(load(folder/"complete.json")==dict(freeze=sha(folder/"freeze.json"),jobs=len(jobs),primary=sha(root/"freeze.json")))
    guard(sel["selected"]["1"]==load(root/"freeze.json")["folds"]["1"]["selected"])
    ids=spec["common_test"]
    one=[x for x in primary if x["id"].startswith("test-k1-") and x["episode"] in ids]
    extra=recorded(root,"bank-heldout",jobs) if jobs else []
    groups={}
    for k,i in sel["selected"].items():
        rows=one if i==sel["selected"]["1"] else [r for r in extra if r["id"].startswith(f"bank-test-m{i}-")]
        guard([x["episode"] for x in rows]==ids)
        guard(all(a.get("error") or b.get("error") or a["command_sha256"]==b["command_sha256"] for a,b in zip(rows,one,strict=True)))
        groups[k]=rows
    return groups


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--gpu",type=int,required=True)
    parser.add_argument("--timeout",type=int,default=1800)
    args=parser.parse_args()
    run(args.out.resolve(),args.gpu,args.timeout)
