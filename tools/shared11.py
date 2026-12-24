"""Common-height development fits of two measured-state button demonstrations."""
from pathlib import Path
import argparse

import numpy as np

from experiments.io import ROOT, load, plain, write, sha
from v11 import environment, fit_press, press


OUT = ROOT / "outputs/rebuild11/common"
PRESS = OUT.parent / "press"
BASE = {157: "p157-C", 159: "p159-E"}


def propose(ep, name, height, offsets, prediction):
    press.setup(ep)
    xy = np.asarray(offsets, float).reshape(3, 2)
    base = np.asarray(environment.baseline(17, ep))
    candidate = fit_press._candidate(press.case(ep), base, xy, height, prediction)
    assert all(candidate["model"] == load(PRESS / folder / "environment.json")["model"]
               for folder in BASE.values())
    assert np.array_equal(candidate["layout"][3:], base[3:])
    projection = fit_press._projection(ep, candidate)
    if max(projection["center_residual_px"]) > projection["held_out_p95_px"]["screw"]:
        raise ValueError("Projection outside station screw p95")
    print(name, xy.ravel(), height, projection["center_residual_px"], flush=True)
    if (OUT / f"{name}.json").exists():
        raise ValueError("Duplicate trial")
    write(OUT / f"{name}.json", candidate)
    write(OUT / f"{name}-evidence.json", plain(dict(
        episode=ep, xy_offset_mm=xy, table_mm=height, projection=projection,
        source_sha256=sha(press.case(ep)['obs']), prediction=prediction,
        use="Development calibration. These episodes do not evaluate generalization.")))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("episode", type=int, choices=BASE)
    p.add_argument("name")
    p.add_argument("height", type=float)
    p.add_argument("offsets", type=float, nargs=6)
    p.add_argument("prediction")
    args = p.parse_args()
    propose(args.episode, args.name, args.height, args.offsets, args.prediction)


def first_frame(ep):
    """Second color segmentation on source pixels with no packet center inputs."""
    from scipy.ndimage import label
    src = press.packet(ep) / "initial.npy"
    im = np.load(src, allow_pickle=False).astype(float)
    centers = []
    for i, x in enumerate((240, 320, 390)):
        r, g, b = im[198:244, x-23:x+24].transpose(2, 0, 1)
        mask = [(g-np.maximum(r,b)>16) & (g>80),
                (np.minimum(g,b)-r>40) & (g>75) & (b>75),
                (b-r>32) & (b>50) & (b>g+10)][i]
        tags, _ = label(mask)
        v, u = np.where(tags == np.argmax(np.bincount(tags.ravel())[1:])+1)
        assert len(v) >= 250
        centers.append([u.mean()+x-23, v.mean()+198])
    return dict(source_sha256=sha(src), rgb_centers_px=np.round(centers,4))


def audit():
    """Check motion hashes, stroke traces, registration and F0 for every solve."""
    from v11 import metric
    frames = {ep:first_frame(ep) for ep in BASE}
    rows = []
    for path in [PRESS / k for k in BASE.values()] + sorted(PRESS.glob("shared-*")):
        m = load(path/"measurement.json")
        st = m["strict"]
        ep = st["episode"]
        press.setup(ep)
        case = press.case(ep)
        control = load(PRESS/BASE[ep]/"measurement.json")["strict"]
        assert st["verified"] and all(st[k]==control[k] for k in
            ("obs_sha256","commands_sha256","state_sha256","frames","substeps","hz"))
        e = environment.validate(17,ep,load(path/"environment.json"))
        assert e["model"] == load(PRESS/BASE[157]/"environment.json")["model"]
        diff = np.array(e["layout"]) - np.array(environment.baseline(17,ep))
        assert np.max(np.linalg.norm(diff,axis=1)) <= 15+1e-8
        pr = fit_press._projection(ep,e)
        uv = np.asarray(pr["projected_midheight_px"])
        resid = np.linalg.norm(uv-frames[ep]["rgb_centers_px"], axis=1)
        ver = metric.evaluate(m,case)
        assert ver["failed"]==load(path/"verdict.json")["failed"]
        with np.load(path/"states.npz") as stt, np.load(case["obs"]) as obs:
            np.testing.assert_array_equal(stt["commands"],obs["q"][1:])
        with np.load(path/"substeps.npz") as subs:
            from common import strokes
            a = strokes(subs["pose"].astype(float))
            np.testing.assert_allclose(a,subs["stroke"],atol=.0001)
            peak = [a[(w["start"]-1)*8+1:w["end"]*8+1,w["button"]].max() for w in case["windows"]]
            rows.append(dict(trial=path.name,episode=ep,table_mm=e["table_mm"],
                xy_mm=diff[:3,:2].round(4),f0_rgb_error_px=resid.round(4),
                f0_packet_error_px=pr["center_residual_px"],score=ver["score"],
                status=ver["status"],failed=ver["failed"],strict=st,
                peak_mm=np.round(peak,4),overtravel_mm=round(max(0.,a.max()-5.5),4),
                stroke_F268_mm=round(a[268*8,0],4) if ep==159 else None,
                switch_count=len(load(path/"switches.json")["events"])))
    shared = set.intersection(*[{r["table_mm"] for r in rows if r["episode"]==ep
                                and r["status"]=="pass"} for ep in BASE])
    report = dict(scope="Two calibration examples. Six coefficients fixed. No holdout inference.",
                  method="Second segmentation of first-frame RGB. Reuses camera calibration. "
                         "Center error is a consistency check, not a measured table elevation.",
                  controls=list(BASE.values()), trials=len(rows)-2, first_frames=frames,
                  common_passing_heights_mm=sorted(shared), results=rows)
    write(OUT/"audit.json",plain(report))
    print("Trials",len(rows)-2,"common passes",shared,"largest RGB error",max(max(r["f0_rgb_error_px"]) for r in rows))
