"""Offline static registration for the recorded mug-tree demonstration.

Only the source packet is opened. The measured pose channels are read-only.
The first candidates reproduce reviewed development decisions. The last one
is a direct camera estimate. Neither uses final poses to move objects.
"""
import argparse
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from experiments.io import load, plain, sha, write
from . import environment, hang, priors, strict


# Pixel centers in the unresized first overhead image. See the source
# registration in scripts/mugs/reg.py and calibration.py. These are manual
# landmarks. White handle visibility is poor in the approach wrist stream.
RIMS = np.array([[197.1, 212.5], [392.4, 242.2]])
RACK = np.array([[402., 190.], [434.2, 126.6], [390., 149.],
                 [443., 184.], [402., 112.], [466., 154.]])
CAP_FRAMES = (102, 106, 108, 111, 114)


def _rays(camera, pixels):
    """Invert the supplied Brown distortion. Stereo values are optical Z in mm."""
    k = np.asarray(camera["K"])
    k1, k2, p1, p2, k3 = camera["distortion"]
    u, v = ((np.asarray(pixels)-k[:2, 2])/k.diagonal()[:2]).T
    x, y = u.copy(), v.copy()
    for _ in range(10):
        r = x*x+y*y
        scale = 1+r*(k1+r*(k2+r*k3))
        x, y = ((u-2*p1*x*y-p2*(r+2*x*x))/scale,
                (v-2*p2*x*y-p1*(r+2*y*y))/scale)
    return np.column_stack((x, y, np.ones(len(x))))


def _cap(drivers, camera, sdk_height, sdk_peg):
    """Measure visible cap and peg before the first gripper effort increase."""
    images = np.load(hang.DATA/"wrist_right_left.npy", mmap_mode="r", allow_pickle=False)
    depths = np.load(hang.DATA/"wrist_right_depth.npy", mmap_mode="r", allow_pickle=False)
    from arm21 import ORDER
    index = 4+ORDER.index("right_camera")
    v, u = np.indices(images.shape[1:3])
    rows = []
    for f in CAP_FRAMES:
        cam = drivers[f, index]
        r, g, b = images[f].astype(float).transpose(2, 0, 1)
        d = depths[f]
        valid = (r > 100) & (r-g > 16) & (r-b > 30)
        cap = valid & (u > 249) & (u < 385) & (v > 295) & (v <= 359) & (d > 65) & (d < 95)
        tip = ((r > 130) & (r-g > 20) & (r-b > 38) & (u > 207) & (u < 300)
               & (v > 110) & (v < 200) & (d > 110) & (d < 160))
        if cap.sum() < 250 or tip.sum() < 25:
            raise ValueError("Insufficient right-wrist color and depth support")
        tip &= v <= v[tip].min()+3

        def points(mask):
            rays = _rays(camera, np.column_stack((u[mask], v[mask])))
            return (rays*d[mask, None])@cam[:3, :3].T + cam[:3, 3]*1000

        cp, tp = points(cap), points(tip)
        center = np.median(cp, axis=0)
        end = np.median(tp, axis=0)
        dx, dy = (end-center)[:2]
        rows.append(dict(frame=f, cap_pixels=cap.sum(), tip_pixels=tip.sum(),
                         cap_mm=center, tip_mm=end, cap_p10_p90_mm=np.percentile(cp, [10, 90], axis=0),
                         yaw_deg=np.degrees(np.arctan2(dy, dx)), radius_mm=np.hypot(dx, dy),
                         cap_height_residual_mm=center[2]-sdk_height,
                         tip_height_residual_mm=end[2]-sdk_peg[2]))
    return dict(samples=rows, median_cap_mm=np.median([z["cap_mm"] for z in rows], axis=0),
                median_yaw_deg=np.median([z["yaw_deg"] for z in rows]),
                median_cap_offset_mm=np.median([z["cap_height_residual_mm"] for z in rows]),
                median_peg_offset_mm=np.median([z["tip_height_residual_mm"] for z in rows]),
                note="A visible surface is biased from its centerline. The upper peg has a 3 mm "
                     "radius. Camera mounting, synchronization and depth noise remain uncertain.")


def _overhead(camera, station, height, pegs):
    """Intersect mug rim rays and fit independent rack landmarks at one table height."""
    from photo import project
    rays = _rays(camera, RIMS) @ np.asarray(station["world_to_camera_R"])
    origin = np.asarray(station["eye_mm"])
    rims = origin + rays*((95.+height-origin[2])/rays[:, 2])[:, None]
    local = np.vstack(([0., 0., 10.], [0., 0., 320.], pegs[[0, 1, 4, 5], 1]))

    def residual(x):
        r = Rotation.from_euler("z", x[2], degrees=True).as_matrix()
        return (project(local@r.T + [x[0], x[1], height])-RACK).ravel()

    fit = least_squares(residual, [890., 437., 132.])
    return dict(height_mm=height, rim_xy_mm=rims[:, :2], rack_xy_yaw=fit.x,
                rack_landmark_error_px=fit.fun.reshape(-1, 2),
                rack_rms_px=np.sqrt(np.mean(fit.fun**2)))


def _contacts(q, tips, vendor_travel):
    """Record actual signals at the closing landmarks without changing the clock."""
    rows = {}
    with np.load(hang.DATA/"obs.npz", allow_pickle=False) as obs:
        for key, side, frames in (("rack", 1, [120, 121, 122, 124, 130, 135, 137, 140, 165]),
                                  ("white", 0, [420, 424, 426, 440]),
                                  ("pink", 1, [729, 730, 734, 744])):
            j = 7*side+6
            rows[key] = [dict(frame=f, time_s=obs["t"][f], follower=q[f, j],
                              normalized_leader=obs["a"][f, j], velocity=obs["v"][f, j],
                              measured_effort=obs["e"][f, j],
                              nominal_gap_mm=q[f, j]*vendor_travel*2000,
                              tcp_mm=tips[f, side, :3, 3]*1000,
                              closure_axis=tips[f, side, :3, 0]) for f in frames]
    return rows


def propose(ep):
    """Return static candidate dictionaries and a serializable source-evidence report."""
    case = hang.case(ep)
    nominal = priors.default(case)
    q = strict.source(case["obs"])
    station = load(hang.DATA/"registration.json")
    cameras = load(hang.CORE/"cameras.json")["stations"]["se3-labs-yam-3"]["cameras"]
    with hang._modules():
        from common import mesh, pegs
        from arm21 import TRAVEL, forward
        tips, drivers = forward(q, case["fixed"]["offset"])
        v, _, _, parts = mesh(0)
        post = v[parts == 1]
        poles = pegs()
        cap = _cap(drivers, cameras["wrist_right"]["views"]["left"], post[:, 2].max(), poles[4, 1])
        fits = {z: _overhead(cameras["topdown"]["views"]["left"], station, z, poles)
                for z in (0, 14, 16, 18)}
        contacts = _contacts(q, tips, TRAVEL)

    # The two registration hypotheses differ by a small angular residual and
    # horizontal displacement of the post inside the active jaw segment.
    def candidate(height, variant, evidence):
        xy = fits[height]["rim_xy_mm"]
        rack = [879.3, 435.5, .35, 133.25] if variant == "camera" else [876.8, 437.5, .35, 137.5]
        model = nominal.copy()
        if variant == "traction":
            model.update(rack_mu=.85, table_mu=.85)
        white = [round(float(xy[0, 0]), 2), round(float(xy[0, 1]), 2), .55,
                 -70 if variant == "camera" else -64]
        # The nominal inverted pink rim reaches the right pad during reset.
        # Move within the projected rim error, then audit post-settle drift.
        pink = [round(float(xy[1, 0]), 1), {16: 240.3, 18: 240.8}[height],
                .55, 0 if variant == "camera" else -.66]
        return environment.validate(5, ep, dict(layout=[rack, white, pink], table_mm=height,
                                                 model=model, evidence=evidence))

    candidates = [
        candidate(16, "traction", "Grip F121-140: test lower end of corrected table height at higher wood and desk traction. Wrist cap and first overhead rim centers with clearance from the right initial pad."),
        candidate(18, "traction", "Grip F121-140: test higher wood and desk traction within unmeasured engineering priors against base slide. Wrist cap and first overhead rim centers with clearance from the right initial pad."),
        candidate(16, "nominal", "Same static pose as traction16. Restore nominal materials to check whether the brief bilateral grip identifies desk and post friction."),
        candidate(18, "nominal", "Same static pose as traction18. Restore nominal materials to check whether the brief bilateral grip identifies desk and post friction."),
        candidate(16, "camera", "Wrist cap and peg 5 at F102–114 yield 879.3,435.5 mm and 133.25 degrees. Top and tip elevations support +16 mm. The pre-contact overhead rims constrain both mugs. Right initial pad clearance requires the positive Y edge of pink center uncertainty."),
        candidate(18, "camera", "Height comparison to wrist16 at the upper end of the real cap and peg fit. Rim centers backprojected at +18 mm. The right pad is above the initial pink rim projection, requiring positive Y allowance."),
    ]
    report = dict(task=5, episode=ep, split="Repeated development episode", source_manifest_sha256=hang.SHA,
                  state_sha256=strict.signature(q), calibration_sha256=sha(hang.DATA/"registration.json"),
                  station_led_p50_p90_p95_p99_px=station["led_n_p50_p90_p95_p99_px"],
                  candidates=["traction16", "traction18", "center16", "center18", "wrist16", "wrist18"],
                  wrist=cap, rack_marks_px=RACK, rim_marks_px=RIMS, overhead=list(fits.values()),
                  closing=contacts, raw_clock=load(hang.DATA/"clock.json"),
                  post_sdk_extents_mm=np.ptp(post, axis=0),
                  uncertainty=dict(
                      rack_xy_mm=[[871, 892], [427, 447]], rack_yaw_deg=[126, 139],
                      table_mm=[10, 18], mug_rim_error_mm=12,
                      white_yaw_deg=[-76, -58], pink_yaw_deg=[-9, 10],
                      interpretation="Engineering bounds for local tests, not confidence intervals. "
                      "The overhead reprojection and wrist cap disagree by several mm. A right-arm "
                      "LED error of 5 px is about 12–16 mm depending on depth. A few pixels on a "
                      "projected 83 mm peg correspond to several degrees. The wrist cap and peg "
                      "heights support a positive table offset. A common floor cannot explain every "
                      "depth observation. The wrist at pickup is more useful than overhead stereo, "
                      "whose table depths visibly vary across the episode."),
                  hypotheses="Treat mass and cup friction as unidentifiable from these observations. "
                      "The high table and rack friction pair tests reduced base sliding during "
                      "the first grip. The max combiner keeps pad friction at 1.32. This comparison "
                      "does not measure friction. The two cups use one shared physical model.",
                  review="The right wrist shows the post held between the fingers and raised with "
                      "the hand. The left and right wrists later show separate rim pinches. Check "
                      "both cups through release and compare the post lift against uninterrupted "
                      "480 Hz contacts. Recorded effort is a timing cue and cannot certify a grip.")
    return plain(candidates), plain(report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--episode", type=int, default=99)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    candidates, report = propose(a.episode)
    write(a.out/"report.json", report)
    for name, candidate in zip(report["candidates"], candidates, strict=True):
        write(a.out/(name+".json"), candidate)
