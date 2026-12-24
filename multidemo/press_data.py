"""Task 17 observations are constructed before any simulation. No feedback from candidates."""
from pathlib import Path
import sys
import numpy as np

from experiments.io import ROOT, load, write, sha, plain, digest
from experiments.new_press import cap_centers, checked, video, sequence, real_cuts, SCRIPTS
from experiments.protocols import press
from .sampling import panel

# 640 x 360 first-frame annotations. Left and middle numeral centers in image order.
CENTERS = {161:[[248,178],[314,176]],159:[[246,178],[312,176]],173:[[251,177],[310,177]],
           171:[[254,187],[312,176]],196:[[253,175],[314,175]],157:[[247,178],[312,178]],
           192:[[253,174],[314,172]],191:[[254,174],[311,173]],164:[[251,173],[312,177]],
           167:[[251,188],[312,178]]}
# The SDK omits the numeral shapes. Approximate passive strokes in mm in a local XY plane.
PATHS = {
 1:[[(-14,21),(4,36),(4,-36)]],
 2:[[(-21,20),(-14,33),(8,35),(21,24),(18,8),(-22,-34),(22,-34)]],
 3:[[(-19,28),(-5,35),(15,31),(19,16),(8,2),(-4,1)],[(8,2),(21,-11),(17,-27),(5,-34),(-15,-32),(-22,-25)]],
 4:[[(11,35),(-22,-10),(22,-10)],[(11,35),(11,-34)]],
 5:[[(17,33),(-15,33),(-19,5),(6,9),(20,0),(21,-20),(8,-34),(-12,-33),(-20,-25)]],
 6:[[(15,31),(0,35),(-17,23),(-21,-13),(-14,-31),(4,-34),(19,-26),(20,-7),(8,4),(-9,3),(-21,-7)]],
 7:[[(-22,33),(21,33),(-6,-34)]],
 8:[[(0,2),(-18,10),(-18,25),(0,35),(18,25),(18,10),(0,2),(-20,-9),(-18,-27),(0,-35),(18,-27),(20,-9),(0,2)]],
 9:[[(-18,-29),(0,-34),(17,-23),(21,13),(14,31),(-4,34),(-19,26),(-20,7),(-8,-4),(9,-3),(21,7)]]}


def digit_config(row):
    seq=sequence(row)
    labels=[seq.count(i) for i in range(2)]
    return dict(labels=labels, paths_mm=[PATHS[k] for k in labels],
                source="F0 overhead location, task count labels. Strokes are passive engineering approximations.")


def digit_factory(profile):
    def digits(i):
        for path in profile["paths_mm"][i-10]:
            for a,b in zip(path,path[1:]):
                delta=np.subtract(b,a)
                yield (np.r_[np.add(a,b)*.5,2.5],np.r_[np.linalg.norm(delta)+4,11.5,5],
                       np.degrees(np.arctan2(delta[1],delta[0])))
    return digits


def detect(q, effort, xyz, xy):
    """Use measured load peaks first. Height-only detection misses shallow repeated presses."""
    from scipy.signal import find_peaks
    events=[]
    for side in (0,1):
        signal=effort[:,7*side+1]-effort[:,7*side+2]
        for n in find_peaks(signal,prominence=1.,distance=13)[0]:
            point=xyz[n,side]
            if point[2]>=55:
                continue
            delta=np.linalg.norm(xy-point[:2],axis=1)
            if delta.min()>=45:
                continue
            events.append(dict(side=side,button=int(delta.argmin()),peak_frame=int(n),
                xy_residual_mm=float(delta.min()),follower_tip_mm=point,effort_proxy=float(signal[n])))
    return sorted(events,key=lambda x:x["peak_frame"])


def build(out, ep):
    sys.path.insert(0,str(SCRIPTS))
    from calibrate import world,tips
    from common import mesh
    p=out/"packets"/str(ep)
    src=load(p/"sources.json")
    for name in ("obs.npz","metadata.json","initial.npy"):
        if src[name.split(".")[0]+"_sha256"]!=sha(p/name):
            raise ValueError("Packet changed "+name)
    meta=load(p/"metadata.json")
    frame=np.load(p/"initial.npy",allow_pickle=False)
    centers=cap_centers(frame)
    z=mesh(3)[0][:,2]
    xy=world(centers,float((z.min()+z.max())/2))[:,:2]
    digit_centers=CENTERS[ep]
    marks=world(digit_centers,3.)[:,:2]
    layout=[[round(float(x),1),round(float(y),1),.4,0.] for x,y in np.vstack([xy,marks])]
    digits=digit_config(meta)
    n=meta["length"]
    with np.load(p/"obs.npz",allow_pickle=False) as stream:
        xyz=tips(stream["q"],load(SCRIPTS/"world.json")["offset"])
        windows=detect(stream["q"],stream["e"],xyz,xy)
    observed=[r["button"] for r in windows]
    requested=sequence(meta)
    match=observed==requested
    # A documented, reviewed source discrepancy. No substitutions or invented trigger time.
    if not match and not (ep==196 and observed==requested[:-1] and requested[-1]==2):
        raise ValueError(f"Manual observation review required on {ep}: {observed} vs {requested}")
    ref=press(windows,case=f"17-{ep}",frames=n,cuts=real_cuts(windows,n))
    ref["digit_colliders"]=[sum(len(t)-1 for t in paths) for paths in digits["paths_mm"]]
    ref["digit_labels"]=digits["labels"]
    ref["obs_sha256"]=sha(p/"obs.npz")
    for stage in ref["stages"]:
        stage["source"]="30 Hz follower effort J2 minus J3 peak with FK cap proximity. Timing proxy."
        stage["response"][0]["source"]="Observed press attempt. Hardware switch state unavailable."
    ref["goal"][0]["source"]="Observed load sequence, independently checked against the instruction"
    ref["instruction_sequence"]=requested
    ref["instruction_supported"]=match
    ref["source_note"]=("All expected load peaks present" if match else
        "No final confirm in recorded motion. Last middle peak at F425. Keep in all denominators and block full acceptance.")
    write(p/"layout.json",layout)
    write(p/"digits.json",digits)
    write(p/"anchors.json",plain(dict(windows=windows,cap_centers_px=centers,numerals_px=digit_centers)))
    write(p/"reference.json",ref)
    return ref


def prepare(root):
    p=panel(root,17)
    records={}
    for ep in p["order"]:
        folder=root/"packets"/str(ep)
        if not (folder/"reference.json").exists():
            build(root, ep)
        ref=load(folder/"reference.json")
        if ref["case"]!=f"17-{ep}" or len(ref["stages"])==0 or ref["frames"]!=p["frame_counts"][str(ep)]:
            raise ValueError("Wrong case or incomplete events")
        records[str(ep)]={name:sha(folder/name) for name in
                           ["obs.npz","layout.json","digits.json","reference.json","anchors.json","initial.npy","metadata.json","sources.json"]}
        print("Evidence",ep,len(ref["stages"]),ref["source_note"], flush=True)
    write(root/"evidence.json",dict(packets=records,allocation_sha256=sha(root/"allocation.json"),
                                   builder_sha256=sha(Path(__file__))))


if __name__=="__main__":
    prepare(Path(sys.argv[1]))
