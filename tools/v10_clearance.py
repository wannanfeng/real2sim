"""Diagnostic only. World Z separation of finger hulls and cap hull, sampled at every substep.

A positive gap separates their vertical intervals. An overlapping interval alone
cannot establish contact. The authority for the latter remains the solver impulse.
"""
import argparse
import csv
import numpy as np
from pathlib import Path
from scipy.spatial.transform import Rotation
from scipy.spatial import ConvexHull
from pxr import Usd,UsdGeom,UsdPhysics as P
from experiments.io import load,sha

def per_episode(directory,trial,case):
    f=directory/"runs"/trial["id"]
    receipt=load(f/"receipt.json")["solver"]["traces"]
    for name in ("construction.usdc","substeps.npz"):
        if sha(f/name)!=receipt[name]:raise ValueError("Trace mismatch")
    s=Usd.Stage.Open(str(f/"construction.usdc"))
    with np.load(f/"substeps.npz",allow_pickle=False) as z:
        p=z["pose"].astype(float)
        imp=z["imp"]
        stroke=z["stroke"]
    def height(index,sign):
        body=s.GetPrimAtPath(f"/World/E000/D{index:02d}")
        all_points=[]
        for shape in body.GetChildren():
            if not shape.HasAPI(P.CollisionAPI):continue
            if not shape.IsA(UsdGeom.Mesh) or UsdGeom.Xformable(shape).GetOrderedXformOps():
                raise ValueError("Expected mesh in body frame")
            all_points.append(np.asarray(shape.GetAttribute("points").Get(),float))
        points=np.vstack(all_points)
        hull=points[ConvexHull(points).vertices]
        row=Rotation.from_quat(p[:,index,3:]).as_matrix()[:,2]
        return 1000*(p[:,index,2]+sign*np.max(sign*row@hull.T,axis=1))
    pads=[np.minimum(height(i,-1),height(i+1,-1)) for i in [6,8]]
    caps=[height(i,1) for i in (3,4,5)]
    for w in case["windows"]:
        a=int(w["arm"]=="right")
        k=w["button"]
        j=slice(max(0,(w["start"]-1)*8+1),w["end"]*8+1)
        gap=pads[a][j]-caps[k][j]
        pulse=imp[j,k+3,6+2*a:8+2*a].sum(axis=1)
        out=trial["verdict"]["diagnostics"]["presses"][w["id"]]
        yield dict(episode=trial["episode"],trial=trial["id"],event=w["id"],arm=w["arm"],button=w["object"],
                   peak_frame=w["peak_frame"],min_z_gap_mm=round(float(gap.min()),5),
                   z_gap_at_peak_mm=round(float(pads[a][8*w["peak_frame"]]-caps[k][8*w["peak_frame"]]),5),
                   has_solver_contact=bool((pulse>1e-6).any()),travel_mm=round(float(stroke[j,k].max()),4),
                   trigger=bool(k in out["triggered"]))

def audit(root,out):
    p=load(root/"protocol.json")
    rows=[]
    for t in load(root/'summary.json')['rows']:
        rows.extend(per_episode(root,t,p["evidence"][str(t['episode'])]['case']))
    with Path(out).open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("Windows",len(rows),"separated Z by >1 mm",sum(x['min_z_gap_mm']>1 for x in rows),
          "pad contact",sum(x["has_solver_contact"] for x in rows),"target trigger",sum(x["trigger"] for x in rows))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('csv',type=Path)
    args=p.parse_args()
    audit(args.root,args.csv)
