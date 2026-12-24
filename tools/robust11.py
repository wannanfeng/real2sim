"""Predeclared Task 17 height sensitivity and offline audit of selected development scenes."""
import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs/rebuild11/robust'
PRESS = OUT.parent / 'press'
SELECTED = {157: 'p157-C', 159: 'p159-E'}
OFFSETS = {'m100': -1., 'm050': -.5, 'p050': .5, 'p100': 1., 'mean': None}


def read(path):
    return json.loads(path.read_text())


def save(path, data):
    with path.open("x") as f:
        json.dump(data, f, indent=2)
        f.write("\n")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def plan():
    trials = []
    baselines = {ep: read(PRESS / name / 'environment.json') for ep, name in SELECTED.items()}
    common = round(sum(c['table_mm'] for c in baselines.values()) / 2., 3)
    if common != 8.05:
        raise ValueError("Selected scenes changed")
    (OUT / "candidates").mkdir(parents=True, exist_ok=True)
    for lane, (ep, base) in enumerate(baselines.items(), start=1):
        for tag, delta in OFFSETS.items():
            name = f"rob-{ep}-{tag}"
            h = common if delta is None else round(base["table_mm"] + delta, 3)
            reason = "shared mean of both selected heights" if delta is None else f"{delta:+g} mm perturbation"
            env = dict(base, table_mm=h, evidence=f"Task 17 E{ep}. Fixed table height sensitivity from "
                       f"{SELECTED[ep]} at {base['table_mm']} mm. Apply {reason}. "
                       "Keep horizontal registration, physics and measured robot motion fixed.")
            candidate = OUT / 'candidates' / (name + '.json')
            save(candidate, env)
            trials.append(dict(episode=ep, lane=lane, name=name, table_mm=h, candidate_sha=sha(candidate),
                               baseline_sha=sha(PRESS / SELECTED[ep] / 'environment.json')))
    save(OUT / "plan.json", dict(
        design="Development sensitivity on two previously fitted Task 17 scenes. No held-out evaluation or selection.",
        prediction="Lower registration may lose triggers. Higher registration may prevent release or increase drift.",
        criteria="Original episode-specific CRF-v3.1 gates and scores. Also check recorded motion, threshold crossings, "
                 "releases and base displacement from raw traces. Retain every run. No retuning.",
        trials=trials))


def submit(lane):
    for row in read(OUT / "plan.json")["trials"]:
        if row["lane"] != lane:
            continue
        name = row["name"]
        candidate = OUT / "candidates" / (name + '.json')
        if sha(candidate) != row['candidate_sha']:
            raise ValueError("Edited trial")
        cmd = [sys.executable, '-m', 'tools.try11', '--task', '17', '--episode', str(row['episode']),
               '--name', name, '--candidate', str(candidate), '--lane', str(lane)]
        with (OUT / (name + ".log")).open("x") as f:
            rc = subprocess.run(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT).returncode
        print(name, "return", rc, flush=True)


def launch():
    plan()
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(submit, (1, 2)))


def require(valid, what):
    if not valid:
        raise ValueError(what)


def packet(ep):
    return ROOT / 'examples/study17/packets' / str(ep)


def verify_parquet():
    """Run separately so Arrow can load its compatible version of NumPy."""
    import pyarrow.parquet as pq
    dataset = Path(os.environ.get("ROBO_HF", ROOT.parents[1] / "hf_datasets/real-robodojo-teleop-500"))
    for ep in SELECTED:
        folder = packet(ep)
        src = read(folder / 'sources.json')
        key, = [key for key in src["files"] if key.startswith("data/")]
        require(sha(dataset / key) == src["files"][key], "Parquet checksum")
        require(sha(folder / 'obs.npz') == src['obs_sha256'], "Observation checksum")
        table = pq.read_table(dataset / key, columns=["frame_index", "observation.state", "timestamp"],
                              filters=[("episode_index", "=", ep)])
        q = np.asarray(table["observation.state"].to_pylist(), dtype=float)
        t = table["timestamp"].to_numpy()
        require(q.shape == (len(t), 14) and np.isfinite(q).all(), "Source shape")
        np.testing.assert_array_equal(table["frame_index"].to_numpy(), np.arange(len(q)))
        with np.load(folder / "obs.npz") as obs:
            np.testing.assert_array_equal(q, obs["q"])
            np.testing.assert_array_equal(t, obs["t"])
        print(f"E{ep} source verified, {len(t)} frames of 14 channels")


def fk_reference(q, offset):
    sys.path.insert(0, str(ROOT / "scripts/real2sim"))
    from arm21 import forward
    samples = np.arange(8 * (len(q)-1) + 1) / 8.
    linear = np.column_stack([np.interp(samples, np.arange(len(q)), v) for v in q.T])
    np.testing.assert_array_equal(linear[::8], q)
    tcp, bodies = forward(linear, offset)
    return tcp[::8], bodies


def pose_error(actual, expected):
    from scipy.spatial.transform import Rotation
    require(actual.shape == (*expected.shape[:2], 7), 'Driver count or clock')
    pos = 1000 * np.linalg.norm(expected[..., :3, 3] - actual[..., :3], axis=2).max()
    ref = Rotation.from_matrix(expected[..., :3, :3].reshape(-1, 3, 3))
    rot = Rotation.from_quat(actual[..., 3:].reshape(-1, 4))
    ang = np.rad2deg((ref.inv()*rot).magnitude().max())
    require(pos <= .01 and ang <= .005, "Kinematic mismatch")
    return pos, ang


def motion(ep, folder, q, t, fk, p, hz_t):
    n = len(t)
    with np.load(folder / "states.npz") as states, np.load(folder / "robot.npz") as robot:
        np.testing.assert_array_equal(states["q"], q)
        np.testing.assert_array_equal(states["commands"], q[1:])
        np.testing.assert_array_equal(states["pose"], p[::8])
        np.testing.assert_allclose(states["t"], np.arange(n)/30., rtol=0, atol=1e-7)
        np.testing.assert_allclose(states["t"], t, rtol=0, atol=1e-5)
        np.testing.assert_allclose(hz_t, np.arange(8*(n-1)+1)/240., rtol=0, atol=1e-7)
        np.testing.assert_allclose(states["tcp"], fk[0], rtol=0, atol=1e-9)
        require(int(robot["episode"]) == ep and int(robot["hz"]) == 240 and
                str(robot["obs_sha256"]) == sha(packet(ep) / 'obs.npz'), 'Robot identity')
        d, r = pose_error(robot['kinematic'], fk[1])
        dp, rp = pose_error(p[:, 6:10], fk[1][:, :4])
        return dict(trial=folder.name, episode=ep, frames=n, physics_samples=len(hz_t),
                    exact_state_values=q.size, exact_target_values=q[1:].size,
                    max_clock_delta_us=1e6*abs(states["t"] - t).max(),
                    max_driver_mm=d, max_driver_deg=r, max_pad_mm=dp, max_pad_deg=rp,
                    state_sha256=hashlib.sha256(q.astype('<f8').tobytes()).hexdigest(),
                    target_sha256=hashlib.sha256(q[1:].astype('<f8').tobytes()).hexdigest())


def buttons(p):
    # Local upward direction of each base. Transform the cap displacement into this frame.
    quat = p[:, :3, 3:]
    x, y, z, w = (quat / np.linalg.norm(quat, axis=-1, keepdims=True)).transpose(2, 0, 1)
    up = np.stack([2*(x*z+w*y), 2*(y*z-w*x), 1-2*(x*x+y*y)], axis=2)
    stroke = 1000 * ((p[:, :3, :3] - p[:, 3:6, :3]) * up).sum(axis=2)
    tilt = np.rad2deg(np.arccos(np.clip(up[:, :, 2], -1., 1.)))
    down = [False] * 3
    events, releases = [], []
    for step, sample in enumerate(stroke[1:], 1):
        for button, travel in enumerate(sample):
            if not down[button] and travel >= 2.7:
                events.append([step, button])
                down[button] = True
            elif down[button] and travel <= .8:
                releases.append([step, button])
                down[button] = False
    return stroke, tilt, events, releases


def physical(ep, folder, ref, p, imp, saved_stroke, values):
    x, tilt, hits, releases = buttons(p)
    np.testing.assert_allclose(saved_stroke, x, rtol=0, atol=.0001)
    require(read(folder / 'switches.json') == dict(events=hits, releases=releases), "Crossing mismatch")
    drift = 1000 * np.linalg.norm(p[:, :, :3] - p[0, :, :3], axis=2)
    np.testing.assert_allclose(drift[:, :3].max(), values["max_base_drift_mm"], rtol=0, atol=1e-8)
    np.testing.assert_allclose(drift[:, 10:].max(), values["max_digit_drift_mm"], rtol=0, atol=1e-8)
    require([k for _, k in hits] == values["sequence"], "Sequence mismatch")
    stages = []
    labels = ['left', 'middle', 'confirm']
    for stage, anchor in zip(ref["stages"], read(packet(ep)/'anchors.json')["windows"], strict=True):
        a, b = stage["window"]
        lo, hi = (a-1)*8+1, b*8+1
        k = anchor['button']
        finger = 6 + 2 * anchor['side']
        impulse = imp[lo:hi, k+3, finger:finger+2].sum(axis=1)
        frames = [step/8 for step, button in hits if lo <= step < hi and button == k]
        observed = [button for step, button in hits if lo <= step < hi]
        require(values[stage['id']+'_triggers'] == observed, 'Stage trigger mismatch')
        released = [step/8 for step, button in releases if lo <= step < hi and button == k]
        peak = x[lo:hi, k].max()
        stages.append(dict(trial=folder.name, episode=ep, stage=stage["id"], target=labels[k],
                           start_frame=a, end_frame=b, effort_frame=anchor["peak_frame"],
                           trigger_frames=' '.join(map(str, frames)), release_frames=' '.join(map(str, released)),
                           correct_triggers=(observed == [k]), peak_travel_mm=peak, margin_mm=peak-2.7,
                           end_travel_mm=x[hi-1, k], reset_all=bool((x[hi-1] <= .8).all()),
                           pad_contact_samples=int((impulse > 1e-6).sum()), pad_impulse_Ns=impulse.sum(),
                           max_base_drift_mm=drift[lo:hi, k].max()))
    reset = all(s['reset_all'] for s in stages) and len(hits) == len(releases)
    require(values["reset_after_each"] == reset, "Reset mismatch")
    groups = []
    for side, pad in enumerate((6, 8)):
        for k, label in enumerate(labels):
            impulse = imp[:, 3+k, pad:pad+2].sum(axis=1)
            steps = np.flatnonzero(impulse > 1e-6)
            if not len(steps):
                continue
            for group in np.split(steps, np.flatnonzero(np.diff(steps) > 12)+1):
                groups.append(dict(trial=folder.name, episode=ep, hand=['left','right'][side], cap=label,
                                   first_frame=group[0]/8, last_frame=group[-1]/8, samples=len(group),
                                   skipped_samples=group[-1]-group[0]+1-len(group),
                                   weighted_frame=np.average(group/8., weights=impulse[group])))
    result = dict(triggers=len(hits), expected=len(stages), releases=len(releases),
                  correct_windows=sum(s['correct_triggers'] for s in stages),
                  sequence_ok=[i for _, i in hits] == ref['instruction_sequence'], reset_all=reset,
                  minimum_margin_mm=min(s['margin_mm'] for s in stages),
                  max_base_drift_mm=drift[:, :3].max(), max_base_tilt_deg=tilt.max(),
                  left_drift_mm=drift[:, 0].max(), middle_drift_mm=drift[:, 1].max(),
                  confirm_drift_mm=drift[:, 2].max(), max_digit_drift_mm=drift[:, 10:].max())
    return result, stages, groups


def write_csv(name, rows):
    with (OUT / name).open("w", newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def audit():
    # Separate the controller's SciPy / NumPy ABI from the Arrow reader.
    py_path = os.pathsep.join(p for p in os.environ.get('PYTHONPATH', '').split(os.pathsep)
                              if p != '/usr/lib/python3/dist-packages')
    subprocess.run([sys.executable, "-c", "from tools.robust11 import verify_parquet; verify_parquet()"],
                   cwd=ROOT, env=dict(os.environ, PYTHONPATH=py_path), check=True)
    plan_rows = read(OUT / 'plan.json')["trials"]
    summaries, stages, paths, contacts = [], [], [], []
    for ep, selected in SELECTED.items():
        base = read(PRESS/selected/'environment.json')
        config = read(PRESS/selected/'config.json')
        ref = read(packet(ep)/'reference.json')
        with np.load(packet(ep)/'obs.npz') as raw:
            q, t = raw['q'], raw['t']
        fk = fk_reference(q, config['params']['offset'])
        trials = [dict(name=selected, table_mm=base["table_mm"])]
        trials.extend(r for r in plan_rows if r['episode'] == ep)
        require(len(trials) == 6, "Incomplete panel")
        for row in trials:
            name = row["name"]
            folder = PRESS / name
            env = read(folder / 'environment.json')
            cfg = read(folder / 'config.json')
            rec = read(folder / 'receipt.json')['solver']
            for file, digest in rec["traces"].items():
                require(sha(folder/file) == digest, 'Trace changed ' + file)
            if name != selected:
                candidate = OUT / "candidates" / (name + ".json")
                require(sha(candidate) == row['candidate_sha'] and read(candidate) == env and
                        sha(PRESS/selected/'environment.json') == row['baseline_sha'], "Manifest changed")
            require(env == dict(base, evidence=env["evidence"], table_mm=row["table_mm"]), "Environment changed")
            expected = [[u, v, z + env['table_mm'], r] for u, v, z, r in base["layout"]]
            require(cfg == dict(config, layout=expected) and cfg["params"]["threshold_mm"] == 2.7 and
                    cfg["params"]["release_mm"] == .8, "Unexpected mechanism or calibration")
            obs = read(folder / 'measurement.json')
            v = read(folder / 'verdict.json')
            require(v['version'] == 'CRF-v3.1' and not v["invalid"] and not v["missing"], "Missing verdict")
            require(obs["registration"]["table_mm"] == env["table_mm"], "Table readback")
            with np.load(folder / 'substeps.npz') as log:
                p = log['pose'].astype(float)
                proof = motion(ep, folder, q, t, fk, p, log["t"])
                require(proof['state_sha256'] == obs['strict']['state_sha256']
                        and proof['target_sha256'] == obs['strict']['commands_sha256'], "Motion hash")
                paths.append(proof)
                phys, sub, groups = physical(ep, folder, ref, p, log['imp'], log['stroke'], obs['data']['values'])
            stages.extend(sub)
            contacts.extend(groups)
            design = "selected" if name == selected else "shared" if name.endswith("-mean") else "offset"
            summaries.append(dict(episode=ep, trial=name, design=design, table_mm=env['table_mm'],
                                  change_mm=round(env['table_mm']-base['table_mm'], 3), status=v["status"],
                                  accepted=v["accepted"], score=v["score"], **phys,
                                  solver_seconds=rec['seconds'], failed_gates=" ".join(v['failed'])))
            print(name, phys["triggers"], phys["max_base_drift_mm"], phys["minimum_margin_mm"], flush=True)
    write_csv("summary.csv", summaries)
    write_csv("stages.csv", stages)
    write_csv("motion.csv", paths)
    write_csv("contacts.csv", contacts)
    return summaries, paths, stages


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--launch', action='store_true', help='Create the panel once and submit both lanes')
    args = parser.parse_args()
    if args.launch:
        launch()
    audit()
