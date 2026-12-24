"""Reports for a selected subset of K=1, 2, 3 with disjoint role scopes."""
from pathlib import Path
from statistics import fmean
from tempfile import mkdtemp

from experiments.io import load,write,sha,digest
from multidemo.contract import SCRIPTS
from fusion.protocol import require,identity,nominal
from tools.study_report import summary,csvfile,detail,seq,check_commands


def origin(name,m,lessons,scope):
    if identity(m)==identity(nominal()):
        return "nominal"
    names=[name]+[n for n,d in lessons.items() if n.startswith("expert-") and d["episodes"][0] in scope]
    for who in names:
        for r,answer in enumerate(lessons[who]["rounds"],1):
            for i,c in enumerate(answer["models"],1):
                if identity(m)==identity(c):
                    return f"{who} / R{r}.{i}"
    raise ValueError("Unknown proposal origin")


def results(engine,freeze,held):
    p=engine.spec
    root=engine.root
    allrows={r["id"]:r for r in engine.trials}
    primary=max(p["shots"])
    lessons={name:load(root/"agents"/name/"experience.json") for name in engine.threads}
    roles=[]
    for name,e in lessons.items():
        y=e["trials"][e["selected"]]["episodes"]
        roles.append(dict(agent=name,episodes=e["episodes"],winner=e["winner"],choice=e["selected"],
                     origin=origin(name,e["winner"],lessons,e["episodes"]),
                     avg_crf=fmean(x["score"] for x in y),passes=sum(x["passed"] for x in y),
                     rounds=e["rounds"],n_candidates=len(e["trials"])))
    groups=[]
    ranking=[]
    for k in reversed(p["shots"]):
        f=freeze["folds"][str(k)]
        for j,(m,ids) in enumerate(zip(f["models"],f["calibration_ids"],strict=True)):
            train=[allrows[r] for r in ids]
            ranking.append(dict(k=k,index=j,owner=f["owner"],origin=origin(f["owner"],m,lessons,f["calibration"]),
                selected=j==f["selected"],passes=sum(r["accepted"] for r in train),episodes=f["calibration"],
                scores=[r["score"] for r in train],mean=fmean(r["score"] for r in train),minimum=min(r["score"] for r in train),
                failed=[r.get("failed",["solver_error"]) for r in train],ids=ids,**m))
        train=[allrows[r] for r in f["calibration_ids"][f["selected"]]]
        test=[r for r in held if r["id"].startswith(f"test-k{k}-")]
        require([r["episode"] for r in test]==p["split"]["splits"][str(k)]["test"],"Test scope mismatch")
        groups.extend([("all_tests",k,test),("common",k,[r for r in test if r["episode"] in p["split"]["common_test"]]),
                       ("calibration",k,train)])
    for mode in p["controls"]:
        controls=[r for r in held if r["id"].startswith(f"control-{mode}-")]
        require([r["episode"] for r in controls]==p["split"]["splits"][str(primary)]["test"],"Control scope mismatch")
        groups.append(("control_"+mode,primary,controls))
    paired=[]
    for ep in p["split"]["common_test"]:
        item=dict(episode=ep)
        for label,k,rows in groups:
            if label=="common" or label.startswith("control_"):
                row=next(r for r in rows if r["episode"]==ep)
                item[f"{label}_k{k}"]=row["score"]
                item[f"{label}_k{k}_accepted"]=row["accepted"]
        if 1 in p["shots"] and 3 in p["shots"]:
            item["delta_3_minus_1"]=item["common_k3"]-item["common_k1"]
        paired.append(item)
    out=[]
    for name,k,rows in groups:
        s=summary(name,k,rows)
        ok=0
        for r in rows:
            if r["error"]:
                continue
            v=load(root/"runs"/r["id"]/"observation.json")["values"]
            ok+=sum(v[f"press_{i}_triggers"]==[b] for i,b in enumerate(r["observed"],1))
        expected=sum(len(load(root/"packets"/str(r["episode"])/"reference.json")["stages"]) for r in rows)
        s.update(correct_windows=ok,expected_windows=expected)
        out.append(s)
    stats=dict(version=p["version"],shots=p["shots"],control=p["control"],primary=primary,
               protocol_sha256=sha(root/"protocol.json"),freeze_sha256=engine.frozen,graph=p["graph"],
               split=p["split"],sessions=len(engine.threads),turns=len(engine.calls),
               solves=len(engine.trials),calibration_solves=len(engine.trials)-len(held),test_solves=len(held),
               summary=out,models={k:v["model"] for k,v in freeze["folds"].items()},
               paired=paired,ranking=ranking,roles=roles,calls=engine.calls)
    return stats,groups


def save(engine,freeze,held):
    root=engine.root
    check_commands(root,engine.trials)
    values,groups=results(engine,freeze,held)
    out=root/"report"
    if out.exists():
        out=Path(mkdtemp(dir=root,prefix="report-"))
    else:
        out.mkdir()
    write(out/"results.json",values)
    for name in ["summary","paired","ranking","calls"]:
        csvfile(out/(name+".csv"),values[name])
    csvfile(out/"trials.csv",engine.trials)
    stages={r["id"]:detail(root,r) for r in engine.trials}
    csvfile(out/"presses.csv",[s for rows in stages.values() for s in rows])
    for k,v in freeze["folds"].items():
        write(out/"models"/("k"+k)/"world.json",dict(load(SCRIPTS/"world.json"),**v["model"]))
        write(out/"models"/("k"+k)/"selection.json",dict(**v,control=values["control"],freeze=engine.frozen))
    from tools.fusion_viewer import render
    (out/"index.html").write_text(render(values,groups,stages),encoding="utf-8")
    print("REPORT",out)
    for r in values["summary"]:
        print(f"{r['group']:20s} K={r['k']}   {r['accepted']}/{r['episodes']} passes   "
              f"CRF {r['crf_mean']:.3f}   {r['correct_windows']}/{r['expected_windows']} windows")
    return out
