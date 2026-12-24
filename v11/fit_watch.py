"""Offline, static reset calibration for Task 39.

The estimator consumes a measured recording, original mesh vertices, registered
camera landmarks and engineering priors. It never drives the scene. The 487
neighbourhoods are development hypotheses, separate from the source-only seed.
"""
import ast

import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from experiments.io import ROOT, load, plain, sha
from . import environment, priors, strict, watch

SUB = 8


def _rest(points, com):
    """Predict small-angle gravity settling from the actual support function.

    Minimize the height of the fixed centre of mass over the upright basin.
    Each hull face defines a candidate support plane. Its projected COM must
    lie inside the face. Co-planar triangles can share a supporting plane.
    The 20 degree basin excludes the side-lying and upside-down rest classes.
    This is a diagnostic only. Solver initialization remains the SDK rest.
    """
    hull = ConvexHull(points)
    up = -hull.equations[:, :3]
    upright = up[:, 2] >= np.cos(np.deg2rad(20.))
    # For points on a supporting face, up @ points = face.offset.
    heights = up @ com - hull.equations[:, 3]
    for idx in np.argsort(np.where(upright, heights, np.inf)):
        if not upright[idx]:
            break
        n = up[idx]
        foot = com - heights[idx]*n
        a, b, c = points[hull.simplices[idx]]
        weights = np.linalg.lstsq(np.array([b-a, c-a]).T, foot-a, rcond=None)[0]
        if min(*weights, 1-weights.sum()) < -1e-6:
            continue
        return dict(normal_object=n, tilt_deg=np.degrees(np.arccos(n[2])),
                    center_height_mm=heights[idx], upright_height_mm=com[2]-points[:, 2].min(),
                    minimum_z_mm=hull.equations[idx, 3], face=hull.simplices[idx])
    return None


def _marks(ep):
    """Read the first-frame annotation literals without loading older controllers."""
    if ep != 487:
        return None
    path = watch.CORE / "measure39.py"
    names = {"pts", "z0", "bins", "ends"}
    data = {}
    for stmt in ast.parse(path.read_text()).body:
        if isinstance(stmt, ast.Assign) and isinstance(stmt.targets[0], ast.Name):
            name = stmt.targets[0].id
            if name in names:
                data[name] = np.asarray(ast.literal_eval(stmt.value), float)
    if set(data) != names:
        raise ValueError("Missing first-frame registration landmarks")
    station = load(watch.CORE / "station39.json")
    cam = station["desk_cameras"][station["table_group"]]
    K = np.asarray(station["topdown_K"])
    k1, k2, p1, p2, k3 = station["topdown_distortion"]

    def inverse(uv, height, R, t):
        xy = (np.asarray(uv)-K[:2, 2])/K.diagonal()[:2]
        x, y = xy.T
        for _ in range(12):
            r = x*x+y*y
            scale = 1+r*(k1+r*(k2+r*k3))
            x, y = ((xy[:, 0]-2*p1*x*y-p2*(r+2*x*x))/scale,
                    (xy[:, 1]-2*p2*x*y-p1*(r+2*y*y))/scale)
        base = -R.T@t
        rays = np.column_stack((x, y, np.ones_like(x)))@R
        return (base + rays*((height-base[2])/rays[:, 2])[:, None])[:, :2]

    result = dict(source="scripts/flex39c/measure39.py F0 centroids, straps and bin corners",
                  annotation_sha256=sha(path), calibration_sha256=sha(watch.CORE/"station39.json"),
                  landmarks=data, station_screw_p95_px=station["held_out"]["screw"]["p95"],
                  station_led_p95_px=station["held_out"]["led"]["p95"])
    for label, A, t in (
        ("desk", cam["world_to_camera_R"], cam["world_to_camera_t_mm"]),
        ("robot", station["world_to_topdown_left_R"], station["world_to_topdown_left_t_mm"]),
    ):
        def project(pts, height):
            return inverse(pts, height, np.asarray(A), np.asarray(t))
        centers = project(data["pts"], data["z0"])
        rims = project(data["bins"].reshape(-1, 2), 110.).reshape(3, 4, 2)
        ends = project(data["ends"].reshape(-1, 2), 4.).reshape(3, 2, 2)
        direction = ends[:, 1]-ends[:, 0]
        result[label] = dict(xy_mm=np.vstack((centers, rims.mean(axis=1))),
                             strap_yaw_deg=np.rad2deg(np.arctan2(direction[:, 1], direction[:, 0])),
                             rim_corners_mm=rims)
    return result


def _floor_distance(drivers):
    """Lower support value of the union of all imported finger hulls at each knot."""
    from arm21 import fingers21
    heights = np.zeros((len(drivers), 4))
    for i, parts in enumerate(fingers21()):
        mesh = np.vstack([v for v, _ in parts]).astype(float)
        hull = mesh[ConvexHull(mesh).vertices]
        a = Rotation.from_quat(drivers[:, i, 3:]).as_matrix()[:, 2, :]
        heights[:, i] = 1000*(drivers[:, i, 2] + (a @ hull.T).min(axis=1))
    return heights


def _case_check(i, opening, yaw, side_angle):
    from experiments.case_parts import parts
    data = parts(i)
    v = np.vstack([p for p, _ in data.values()]).astype(float)*1000
    # Project every housing, crown, pusher and pin onto the closure direction.
    # The minimum misalignment ignores pad finite width, vertical separation and dynamics.
    angles = np.arange(-90., 90.01, .1)
    rad = np.deg2rad(angles)
    ext = np.ptp(v[:, :2] @ np.vstack((np.sin(rad), np.cos(rad))), axis=0)
    valid = np.abs(angles[ext >= opening])
    delta = (side_angle-yaw+90.) % 180. - 90.
    return dict(full_height_mm=np.ptp(v[:, 2]), centerline_width_mm=np.ptp(v[:, 1]),
                near_parallel_width_max_mm=ext[np.abs(angles) <= 10.01].max(),
                stationary_misalignment_deg=delta,
                stationary_width_mm=np.interp(-delta, angles, ext),
                minimum_flat_yaw_error_deg=float(valid.min()) if len(valid) else None)


def _observations(ep, case):
    """Aperture landmark and FK inspection. The timeline is read only."""
    import arm21
    from geometry39 import geo

    src = watch.source(ep)
    obs = strict.source(case["obs"])
    if obs.shape != (case["fixed"]["source_frames"], 14):
        raise ValueError("Unknown source shape")
    with np.load(case["obs"], allow_pickle=False) as source:
        t = source["t"]
        velocity, effort, leader = (source[k] for k in ("v", "e", "a"))
    layout = np.array(watch.layout(ep), float)
    params = watch.settings(priors.default(case))
    tips, drivers = strict.kinematics(obs, SUB, params["offset"])
    clearance = _floor_distance(drivers)
    temporal = dict(source_sha256=sha(src/"obs.npz"), state_sha256=strict.signature(obs),
                    frames=len(obs), channels=obs.shape[1], source_hz=30, physics_hz=30*SUB,
                    substeps=len(drivers)-1, clock_error_s=float(np.max(np.abs(t-np.arange(len(t))/30))))
    annotations = load(src/"annotations.json")
    first = {}
    windows = []
    for e in annotations["events"]:
        i, side = e["object"], e["side"]
        grip = 7*side+6
        opening = 2000*arm21.TRAVEL*obs[:, grip]
        lo, hi = e["close"]
        a, b = e["carry"] or e["close"]
        gap = np.median(opening[a:b+1])
        ids = np.arange(e["start"], hi+1)
        # Diagnostic landmark only. This cannot move any recorded or scored window.
        found = ids[opening[ids] <= gap+1.]
        frame = int(found[0]) if len(found) else int(ids[np.argmin(opening[ids])])
        tcp = tips[frame, side]
        heading = np.rad2deg(np.arctan2(tcp[1, 1], tcp[0, 1]))
        area = clearance[e["start"]*SUB:hi*SUB+1, side*2:side*2+2]
        w = dict(id=e["id"], item=i, side=side, close=e["close"], carry=e["carry"],
                 aperture_landmark_frame=frame, seconds=t[frame], tcp_mm=tcp[:3, 3]*1000.,
                 tool_axes=tcp[:3, :3], closing_axis=tcp[:3, 0], jaw_heading_deg=heading,
                 median_gap_mm=gap, min_pad_z_mm=area.min(axis=0),
                 min_pad_z_frames=area.argmin(axis=0)/SUB + e["start"],
                 leader_grip_at_landmark=leader[frame, grip],
                 follower_grip_at_landmark=obs[frame, grip],
                 closing_speed_peak=np.max(np.abs(velocity[e["start"]:hi+1, grip])),
                 closing_effort_peak=np.max(np.abs(effort[e["start"]:hi+1, grip])))
        if i in (5, 6, 7) and e["expected_part"] == "case":
            w["flat_case"] = _case_check(i, gap, layout[i, 3], heading)
            w["pad_clearance_to_flat_top_mm"] = area.min(axis=0)-w["flat_case"]["full_height_mm"]
        windows.append(w)
        first.setdefault(i, w)
    com = np.asarray(load(src/"inertia.json")["com"])[:, :3]*1000.
    rest = {watch.NAMES[i]: _rest(geo(i)[0], com[i]) for i in range(5)}
    details = dict(clock=temporal, stages=windows, static_rest=rest,
                   full_trace_pad_z_min_mm=clearance.min(axis=0),
                   rest_method="SDK 0.0.4 Usual pose vertices in mm. Test upright hull facets "
                   "with the frozen mass center vertically above a supporting triangle. "
                   "Smallest COM height predicts the gravity tilt. Actual cooked shapes, "
                   "contact offsets and finite settling can produce different responses.",
                   rest_control="Only standard SDK initialization is sent to PhysX. The computed "
                   "support normals are offline diagnostics. Initial registration tests are unchanged.",
                   gap_method="Median recorded normalized opening times 2 × vendor travel over "
                   "the annotated carry or failed close. The first sample within 1 mm is a "
                   "diagnostic landmark. Impulses and bilateral support require live verification.")
    return first, details


def _sweep(i, pose, first, rest, source_xy):
    """Rank initial XY and yaw by RGB registration and pad coverage at pickup.

    Estimate surface overlap in the actual tip volume using hull vertices.
    Finite tip width matters for the pepper lobes. A position observed while
    the jaws are closing is a soft alignment cue. Earlier one-sided pushes and
    release impulses cannot be determined from this geometric approximation.
    """
    import arm21
    from geometry39 import convex
    p = np.array(pose, float)
    # Compare both views in millimetres. The uncertainty widths account for
    # picking a centre in a low-resolution silhouette and station disagreement.
    center = np.mean(source_xy, axis=0)
    radius = 8. if i < 2 else 16.
    degrees = 10. if i < 2 else 27.
    grid = np.arange(-radius, radius+.1, 2.)
    a, b = np.meshgrid(grid, grid)
    xy = p[:2]+np.stack((a.ravel(), b.ravel()), axis=1)
    xy = xy[np.linalg.norm(xy-p[:2], axis=1) <= radius]
    seed = np.sum((xy-center)**2, axis=1)/radius**2
    points = np.asarray(convex(i)[0], float)*1000
    # Align the lowest supporting face with the table in the *estimator*.
    # No roll, pitch or Z correction is sent to the solver.
    if rest:
        n = rest["normal_object"]
        # Shortest arc only, with no arbitrary yaw around the vertical axis.
        upright = Rotation.from_quat([n[1], -n[0], 0., 1.+n[2]])
        points = upright.apply(points)
    points[:, 2] -= points[:, 2].min()
    T = first["tool_axes"]
    d = (np.column_stack((xy, np.zeros(len(xy)))) - first["tcp_mm"]) @ T
    tips = [np.asarray(arm21.fingers21()[2*first["side"]+j][0][0], float)*1000
            for j in (0, 1)]
    offsets = [tips[0][:, 0].max(), tips[1][:, 0].min()]
    zmin = max(tip[:, 2].min() for tip in tips)-13.
    zmax = min(tip[:, 2].max() for tip in tips)-13.
    ymin = max(tip[:, 1].min() for tip in tips)
    ymax = min(tip[:, 1].max() for tip in tips)
    half = first["median_gap_mm"]/2+2.7
    faces = np.array([-half+offsets[0], half+offsets[1]])
    results = []
    for angle in np.arange(-degrees, degrees+.1, 1.):
        v = Rotation.from_euler("z", p[3]+angle, degrees=True).apply(points)@T
        x, y, z = (v.T[:, None, :] + d.T[:, :, None])
        eligible = (z >= zmin) & (z <= zmax) & (y >= ymin) & (y <= ymax)
        left = faces[0]-np.where(eligible, x, np.inf).min(axis=1)
        right = np.where(eligible, x, -np.inf).max(axis=1)-faces[1]
        width = left+right
        # Score dead space more heavily than mild compression. The term in
        # width suppresses large kinematic overlap, which can eject rigid props.
        loss = (seed + .25*(angle/degrees)**2
                + np.maximum(0., -np.minimum(left, right))**2
                + .25*np.maximum(0., .5-width)**2
                + .04*np.maximum(0., width-2.)**2
                + .015*np.subtract(left, right, out=np.zeros_like(left), where=np.isfinite(width))**2)
        for k in np.flatnonzero(np.isfinite(loss)):
            results.append((float(loss[k]), *xy[k], p[3]+angle, left[k], right[k]))
    if not results:
        return []
    selected = []
    for score, x, y, yaw, left, right in sorted(results):
        if any(abs(yaw-row["yaw_deg"]) < 4. for row in selected):
            continue
        selected.append(dict(xy_mm=[x, y], yaw_deg=yaw, tip_overlap_mm=[left, right],
                             geometric_loss=score))
        if len(selected) == 4:
            break
    return selected


def _sensor_checks(ep, windows):
    """Inspect local imagery and raw timestamps, separately from the registered receipts."""
    folder = ROOT / "outputs/flex39/work" / str(ep)
    files = ["topdown_left", "wrist_left_left", "wrist_right_left",
             "wrist_left_depth", "wrist_right_depth"]
    paths = [folder/(k+".npy") for k in files]
    raw = folder / "raw.npz"
    if not all(p.exists() for p in paths+[raw]):
        return dict(available=False, reason="Decoded review cache unavailable")
    frames = {k: np.load(path, mmap_mode="r", allow_pickle=False) for k, path in zip(files, paths)}
    with np.load(raw, allow_pickle=False) as file:
        times = {side: file[side+"_timestamp"] for side in ("left", "right")}
    readings = []
    for w in windows:
        frame = w["aperture_landmark_frame"]
        side = ("left", "right")[w["side"]]
        region = (frame, slice(180, 340), slice(240, 400))
        depth = frames["wrist_"+side+"_depth"][region]
        valid = depth[(depth > 0) & (depth < 5000)]
        readings.append(dict(event=w["id"], frame=frame,
            nearest_raw_ms=1000*np.min(np.abs(times[side]-w["seconds"])),
            wrist_rgb_average=frames["wrist_"+side+"_left"][region].mean(axis=(0, 1)),
            depth_median_mm=np.median(valid) if valid.size else None,
            depth_valid_fraction=valid.size/depth.size))
    return dict(available=True, source=str(folder.relative_to(ROOT)), readings=readings,
                topdown_shape=frames["topdown_left"].shape,
                raw_sample_counts={k:len(z) for k, z in times.items()},
                use="Supplementary checks in the lower central wrist region. RGB is mixed "
                "foreground and background. Depth is camera range. No physical contact "
                "force, object elevation or time shift is inferred from these channels.")


def _development_487(nominal, marks):
    """Reproduce the bounded, manually reviewed 487 calibration, independent of run folders.

    XY residuals are fitted in mm relative to rounded camera-C unprojections.
    Angles are offsets in degrees from the registered image interpretation.
    Near and far rim back-projections differ by more than the actual bin width.
    Derive the blue center from the visible near edge and physical half-width.
    """
    xy = np.rint(marks["desk"]["xy_mm"]).astype(int)
    # Preserve numeric serialization of the original calibration receipt.
    fitted = np.asarray(nominal, dtype=float).tolist()
    for field in (0, 1, 3):
        if not fitted[4][field].is_integer():
            raise ValueError("Registered red pepper pose changed")
        fitted[4][field] = int(fitted[4][field])
    # Right figurine, green pepper, yellow pepper and black watch respectively.
    # Pepper orientation is weakly observable. These are calibration decisions.
    residuals = {1: (-5, -2, -8.5), 2: (-2, 2, -24), 3: (-9, -13, -14), 5: (3, 3, 2)}
    for i, (dx, dy, da) in residuals.items():
        fitted[i][:2] = [int(xy[i, 0]+dx), int(xy[i, 1]+dy)]
        fitted[i][3] = round(nominal[i][3]+da)
    rim = marks["desk"]["rim_corners_mm"][0, 2:, 1]
    # Residual of two millimetres on an edge picked to a few pixels.
    fitted[8][:2] = [round((marks["desk"]["xy_mm"][8, 0]+marks["robot"]["xy_mm"][8, 0])/2),
                     round(float(np.mean(rim))+85.+2.)]
    return fitted


def propose(ep):
    """Return bounded reset dictionaries and a JSON-serializable evidence report.

    The first 487 proposal reconstructs a choice made on development trials.
    The final proposal is generated directly from the input evidence without
    using solver outcomes. Neither proposal reads a replay or any later pose.
    """
    watch.setup()
    case = watch.case(ep)
    nominal = watch.layout(ep)
    model = priors.default(case)
    first, report = _observations(ep, case)
    marks = _marks(ep)
    geometric = [list(row) for row in nominal]
    scan = {}
    for i in range(5):
        if i not in first:
            continue
        rows = ([marks[key]["xy_mm"][i] for key in ("desk", "robot")]
                if marks else [nominal[i][:2]])
        options = _sweep(i, nominal[i], first[i], report["static_rest"][watch.NAMES[i]], rows)
        if options:
            scan[watch.NAMES[i]] = options
            geometric[i][:2] = options[0]["xy_mm"]
            geometric[i][3] = options[0]["yaw_deg"]
    candidates = []
    if ep == 487:
        fitted = _development_487(nominal, marks)
        candidates.append(dict(layout=fitted, table_mm=0, model=model.copy(),
            evidence="Episode 487. Fix all successful F06 stages and test the black camera midpoint "
            "with a 2 degree wrist azimuth residual as in F19. Retain all measured apertures. "
            "Check transient overlap and support."))
        report["development"] = dict(id="F21", split="repeated calibration only",
            residuals_to_registered_layout=np.asarray(fitted)-np.asarray(nominal),
            hypothesis="Green and yellow azimuth changes determine which lobes contact "
            "the pads. The right figurine lies between first-frame and FK estimates. "
            "For the blue bin the measured near edge plus 85 mm locates the center. "
            "The black housing lies between the two camera estimates.",
            uncertainty="These are fitted static placements, not uniquely recoverable poses. "
            "Use full-trial reruns to test retention, overlap and sensitivity.",
            wrist_review="Black is nearly aligned at pickup. Red is also approximately "
            "parallel with the jaws. Yellow rotates on a failed attempt before the second "
            "grasp. The initial watch stays in its first-frame pose at reset. The later "
            "contact and rotation must be generated by physics.")
    candidates.append(dict(layout=geometric, table_mm=0, model=model.copy(),
        evidence=f"Episode {ep}. Static geometric seed from registered positions, SDK support "
        "planes and fingertip coverage at measured closing landmarks. No solver outcomes."))
    candidates = plain(candidates)
    for candidate in candidates:
        environment.validate(39, ep, candidate)
    report.update(task=39, episode=ep, first_frame=marks, survey=scan,
        supplementary=_sensor_checks(ep, report["stages"]) if ep == 487 else None,
        assets=dict(sdk=watch.WHEEL.name, sdk_sha256=sha(watch.WHEEL),
                    inertia_sha256=sha(watch.source(ep)/"inertia.json")),
        registration="Fingertips are checked over the original 14 channels and all "
        "linearly interpolated 240 Hz substeps. A global vertical shift large enough "
        "to meet a missed case may conflict with another grasp. Keep the original table.",
        parameters="Nominal band and lug constants retained. A missed case pickup "
        "does not identify strap stiffness or damping.",
        geometric_seed="Upright support and limited fingertip coverage are estimates. "
        "Ranking uses local image and overlap penalties. It cannot certify a transfer, "
        "angular response, release or the correct bin. The seed is unvalidated.")
    return candidates, plain(report)
