"""Opt-in reuse of complete, bit-bound physics for development only.

A cache hit skips only the identical physics job, never a scene check, model
proposal, or test. Re-extract the measurements and all solver checks on CPU.
"""
import shutil
from pathlib import Path
from experiments.io import load,sha,write,digest
from v11.metric import check


def import_solve(root,plan,trial,source):
    if plan["mode"]!="repair" or trial["split"]!="calibration":return False
    source=Path(source).resolve()
    old=load(source/"protocol.json")
    if old["mode"]!="repair" or old["task"]!=plan["task"] or old["calibration"]!=[trial["episode"]]:return False
    if old["factors"]!=plan["factors"] or old["motion"]!=plan["motion"]:return False
    for k,v in old["code"].items():
        if k=="pipeline.py":continue
        if k.startswith("v13/") and not k.startswith(("v13/solver","v13/worker","v13/build","v13/flexible","v13/construction")):continue
        if plan["code"].get(k)!=v:return False
    if old["evidence"]!=plan["evidence"]:return False
    summary=load(source/"summary.json")
    frozen=load(source/"freeze.json")
    check(sha(source/"freeze.json")==summary["freeze"] and frozen["protocol"]==sha(source/"protocol.json")
          and frozen["calibration"]==digest(summary["rows"]),"Unverified cached study")
    match=next((r for r in summary["rows"] if r["split"]=="calibration" and r["id"]==r["run"] and
                all(r["config"][k]==trial["config"][k] for k in ("recipe","environment"))),None)
    if not match:return False
    name=trial["id"]
    records=[]
    for op,folder in (("solve","runs"),("probe","diagnostics")):
        src=source/"receipts"/(match["id"]+"-"+op+".json")
        check(sha(src)==match["simulation"][op],"Changed cached physics receipt")
        rec=load(src)
        check(rec["settings"]==digest(match["config"]) and rec["operation"]==op,"Wrong cached job")
        files=[]
        for filename,h in rec["response"]["traces"].items():
            path=source/folder/match["run"]/filename
            check(Path(filename).name==filename and sha(path)==h,"Changed cache data")
            files.append(path)
        records.append((op,folder,files,dict(rec,id=name,settings=digest(trial["config"]),
              imported=dict(freeze=summary["freeze"],source=match["id"],receipt=sha(src)))))
    for op,folder,files,rec in records:
        dest=root/folder/name
        dest.mkdir(parents=True,exist_ok=False)
        for path in files:shutil.copyfile(path,dest/path.name)
        write(root/"receipts"/(name+"-"+op+".json"),rec)
    print("REUSED VERIFIED PHYSICS",name,match["id"],flush=True)
    return True
