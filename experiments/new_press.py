"""Build independent real Task 17 evaluation packets from a local RoboDojo snapshot.

Run the 'signals' command with pyarrow and ffmpeg, then the 'anchors' command with
the station model, NumPy, SciPy and OpenCV. Neither command reads simulation output.
Only reviewed, manually labelled numeral layouts are supported.
"""
import argparse
from functools import lru_cache
from pathlib import Path
import subprocess
import sys

import numpy as np

from .io import ROOT, load, parse, sha, write
from .protocols import press

REVISION = "648c6ea4ef64a3434be402fd9b149199053c3270"
# Digit centers in the original 640 x 360 overhead image, in body order.
# Body 10 is always numeral 1. Body 11 represents the other printed numeral.
MARKS = {
    180: {1: [248, 177], 4: [312, 174]},
    197: {1: [311, 172], 2: [252, 174]},
}
# Approximate centerline endpoints annotated on the numeral 4 at F0 of 180.
FOUR = [[[313, 162], [302, 179]], [[302, 179], [322, 179]], [[315, 163], [315, 186]]]
SCRIPTS = ROOT / "scripts" / "real2sim"


def sequence(row):
    args = parse(row["parameters"])
    target = []
    for label in ("first", "second"):
        name = args["count_"+label]["values"][0]["text"]
        repeat = int(args["n_"+label]["values"][0]["integer"])
        target.extend([("left", "middle").index(name)] * repeat + [2])
    return target


@lru_cache(None)
def files(path):
    if load(path/".local/repo.json")["sha"] != REVISION:
        raise ValueError("Unexpected RoboDojo revision")
    return {o["path"]: o["lfs"]["oid"] for o in load(path/".local/tree.json") if "lfs" in o}


@lru_cache(None)
def checked(root, name):
    f = root/name
    if sha(f) != files(root)[name]:
        raise ValueError(f"Source hash mismatch: {name}")
    return f


def rgb(path, offset, frame):
    result = subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-ss", f"{offset+frame/30:.9f}",
         "-threads", "2", "-i", str(path), "-frames:v", "1", "-pix_fmt", "rgb24",
         "-f", "rawvideo", "-"], check=True, stdout=subprocess.PIPE)
    return np.frombuffer(result.stdout, np.uint8).reshape(360, 640, 3)


def video(row, name):
    prefix = "videos/observation.images."+name
    path = (prefix + f"/chunk-{row[prefix+'/chunk_index']:03d}"
            + f"/file-{row[prefix+'/file_index']:03d}.mp4")
    return path, row[prefix+"/from_timestamp"]


def signals(dataset, episode, out):
    import pyarrow.parquet as pq
    meta = "meta/episodes/chunk-000/file-000.parquet"
    filt = [("episode_index", "=", episode)]
    t = pq.read_table(checked(dataset, meta), filters=filt)
    if len(t) != 1:
        raise ValueError("Unknown or duplicate episode")
    row = t.select([x for x in t.column_names if not x.startswith("stats/")]).to_pylist()[0]
    if row["task_family"] != "ROBODOJO-REAL-17":
        raise ValueError("Expected Press By Number")
    name = f"data/chunk-{row['data/chunk_index']:03d}/file-{row['data/file_index']:03d}.parquet"
    fields = ["observation.state", "action", "observation.velocity", "observation.effort", "timestamp"]
    data = pq.read_table(checked(dataset, name), columns=fields+["frame_index"], filters=filt)
    arrays = {k: np.array(data[f].to_pylist()) for k, f in zip("qavet", fields)}
    n = row["length"]
    if (not np.array_equal(data["frame_index"].to_numpy(), np.arange(n))
            or not np.allclose(arrays["t"], np.arange(n)/30, atol=1e-5)
            or not all(np.isfinite(a).all() for a in arrays.values())
            or any(arrays[k].shape != (n, 14) for k in "qave")):
        raise ValueError("Invalid frame, trajectory or timing")
    top, offset = video(row, "topdown_left")
    frame = rgb(checked(dataset, top), offset, 0)
    source = [meta, name, top]
    out.mkdir(parents=True, exist_ok=False)
    np.savez(out/"obs.npz", **arrays)
    np.save(out/"initial.npy", frame)
    write(out/"metadata.json", row)
    write(out/"sources.json", dict(revision=REVISION,
                                  files={k: files(dataset)[k] for k in source},
                                  obs_sha256=sha(out/"obs.npz"),
                                  initial_sha256=sha(out/"initial.npy"),
                                  metadata_sha256=sha(out/"metadata.json")))


def cap_centers(frame):
    """Use the three saturated cap regions in the calibrated overhead station."""
    points = []
    for j, u in enumerate([244, 317, 388]):
        roi = frame[202:251, u-22:u+23].astype(float)
        r, g, b = roi.transpose(2, 0, 1)
        masks = [(g-r > 12) & (g-b > 8), (g-r > 30) & (abs(g-b) < 29),
                 (b-r > 40) & (b-g > 12)]
        v, x = np.nonzero(masks[j])
        if not 250 <= len(v) <= 720 or np.ptp(x) > 35 or np.ptp(v) > 35:
            raise ValueError("Ambiguous cap detection. Review initial visibility and calibration.")
        points.append([float(x.mean()+u-22), float(v.mean()+202)])
    return points


def real_presses(q, effort, xy, offset):
    from calibrate import tips
    from scipy.signal import find_peaks
    xyz = tips(q, offset)
    windows = []
    for side in (0, 1):
        force = effort[:, 7*side+1] - effort[:, 7*side+2]
        candidates = find_peaks(-xyz[:, side, 2], distance=13, prominence=4)[0]
        for k in candidates:
            point = xyz[k, side]
            if point[2] > 60:
                continue
            distance = np.linalg.norm(xy-point[:2], axis=1)
            button = int(distance.argmin())
            if distance[button] > 40 or k < 13 or k+8 >= len(q):
                raise ValueError("Near-table action without a unique complete press window")
            peak = int(k-8 + force[k-8:k+9].argmax())
            change = float(force[peak]-np.median(force[k-13:k-8]))
            if change <= 0:
                raise ValueError("No positive effort increment at press")
            windows.append(dict(side=side, button=button, peak_frame=peak,
                                tip_frame=int(k), tip_mm=point, xy_error_mm=distance[button],
                                effort_proxy=force[peak], load_increase=change))
    windows.sort(key=lambda w: w["peak_frame"])
    return windows


def real_cuts(windows, n):
    peaks = [r["peak_frame"] for r in windows]
    if not peaks or any(j-i < 10 for i, j in zip(peaks, peaks[1:])):
        raise ValueError("Press times are ambiguous")
    return ([max(1, peaks[0]-24)] + [(a+b+1)//2 for a,b in zip(peaks, peaks[1:])]
            + [min(n, peaks[-1]+25)])


def packet(dataset, episode, folder):
    sys.path.insert(0, str(SCRIPTS))
    from calibrate import world
    from common import mesh
    from PIL import Image, ImageDraw
    src = load(folder/"sources.json")
    for filename, key in [("obs.npz","obs"), ("metadata.json","metadata"), ("initial.npy","initial")]:
        if sha(folder/filename) != src[key+"_sha256"]:
            raise ValueError(f"Changed packet input {filename}")
    row = load(folder/"metadata.json")
    if row["episode_index"] != episode:
        raise ValueError("Wrong episode")
    n = row["length"]
    image = np.load(folder/"initial.npy", allow_pickle=False)
    centers = cap_centers(image)
    # Single-plane estimate for the painted cap. Bounds quantify depth sensitivity only.
    z = mesh(3)[0][:, 2]
    height = float((z.min()+z.max())/2)
    xy = world(centers, height)[:, :2]
    dz = max(np.linalg.norm(world(centers,h)[:, :2]-xy, axis=1).max()
             for h in [z.min(), z.max()])
    digits = MARKS[episode]
    marks = world(list(digits.values()), 3.)[:, :2]
    layout = [[round(float(x), 1), round(float(y), 1), .4, 0.] for x,y in np.vstack([xy, marks])]
    digit_profile = dict(labels=list(digits), source="Manually marked numeral centers in overhead frame 0")
    if 4 in digits:
        lines = world(np.asarray(FOUR).reshape(-1, 2), 3.)[:, :2].reshape(3, 2, 2)-marks[1]
        digit_profile.update(four_strokes_mm=lines, four_strokes_px=FOUR,
                             approximation="Three passive centerline boxes with the existing stroke thickness")
    config = load(SCRIPTS/"world.json")
    with np.load(folder/"obs.npz", allow_pickle=False) as obs:
        windows = real_presses(obs["q"], obs["e"], xy, np.array(config["offset"]))
    if [r["button"] for r in windows] != sequence(row):
        raise ValueError("Observed press order differs from task instructions. Resolve before scoring.")
    cuts = real_cuts(windows, n)
    spec = press(windows, case=f"17-{episode}", frames=n, cuts=cuts)
    spec["digit_colliders"] = [2, 3 if 4 in digits else 6]
    spec["digit_labels"] = list(digits)
    for s in spec["stages"]:
        s["source"] = "Lowest fingertip FK near cap and peak of 30 Hz follower effort difference J2-J3"
    points = Image.fromarray(image)
    pen = ImageDraw.Draw(points)
    for x, y in centers:
        pen.ellipse((x-13,y-13,x+13,y+13), outline="yellow", width=1)
    for (x,y), label in zip(digits.values(), digits):
        pen.text((x+11, y-12), str(label), fill="black")
    review = Image.new("RGB", (960, 208+len(windows)*117), "#112332")
    review.paste(points.resize((368,207)), (0,0))
    caption = ImageDraw.Draw(review)
    caption.multiline_text((389,44), f"Press By Number  /  episode {episode}  /  {n} frames at 30 Hz\n\n"
        "Left: initial overhead image, cap centers from RGB\n"
        "Below: wrist at F-8, peak effort frame F and F+8\n"
        "Events use measured arm kinematics and 30 Hz effort.\n"
        "Peak timing is a load proxy. Physical switch travel is unobserved.",
        fill="#ffffff", spacing=6)
    for idx, w in enumerate(windows):
        side = ["left", "right"][w["side"]]
        name, offset = video(row, "wrist_"+side+"_left")
        file = checked(dataset, name)
        src["files"][name] = files(dataset)[name]
        for col, delta in enumerate([-8, 0, 8]):
            pic = Image.fromarray(rgb(file, offset, w["peak_frame"]+delta))
            review.paste(pic.resize((206,116)), (col*208,208+idx*117))
        label = ["left", "middle", "confirm"][w["button"]]
        caption.multiline_text((637,221+idx*117),
            f"{idx+1:02d}   {side} hand  /  {label} button\n"
            f"Low fingertip F{w['tip_frame']}  /  effort F{w['peak_frame']}\n"
            f"XY residual {w['xy_error_mm']:.1f} mm\n"
            f"Effort increment {w['load_increase']:.2f}", fill="#ffffff", spacing=6)
    review.save(folder/"real-evidence.jpg", quality=94)
    write(folder/"layout.json", layout)
    write(folder/"digits.json", digit_profile)
    write(folder/"reference.json", spec)
    write(folder/"anchors.json", dict(windows=windows, cuts=cuts, cap_centers_px=centers,
        cap_plane_mm=height, cap_depth_sensitivity_mm=dz, digit_centers_px=digits,
        notes=["No simulation outputs used. Robot calibration and cap geometry reused.",
               "Proxy peaks are measured on the aligned 30 Hz effort channel, not hardware triggers.",
               "Numerals are passive approximations absent from the SDK button meshes."]))
    hashes = {str(p.relative_to(ROOT)):sha(p) for p in [
        SCRIPTS/"station.json", SCRIPTS/"demo.json", SCRIPTS/"world.json",
        SCRIPTS/"calibrate.py", SCRIPTS/"common.py", Path(__file__).resolve(),
        ROOT/"assets/se3labs/0.0.4/se3labs-0.0.4-py3-none-any.whl"]}
    write(folder/"frozen.json", dict(real=src, adapter=hashes,
        packet={p.name:sha(p) for p in sorted(folder.iterdir()) if p.is_file()}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["signals", "anchors"])
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--episodes", nargs="+", type=int, choices=list(MARKS), default=list(MARKS))
    args = parser.parse_args()
    for episode in args.episodes:
        destination = args.out/f"17-{episode}"
        (signals if args.mode == "signals" else packet)(args.dataset, episode, destination)
        print(args.mode, destination, flush=True)


if __name__ == "__main__":
    main()
