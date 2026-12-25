# Public replay evaluation

`public-crf-1` is a deterministic CPU diagnostic for an action-driven PhysX replay. The implementation uses NumPy and SciPy. It needs the verified public source evidence, the original run journals and the Python package. It does not need a renderer, the simulator, a network connection or a language model.

## Run the evaluator

Use an evidence directory with `episode.json` and `observed.npz` and the matching trial directory with `construction.json`, `states.npz`, `steps.npz` and `contacts.npz`.

```python
from pathlib import Path
from ar2s import diagnostics, evaluation

root = Path("experiment")
data = root / "evidence"
run = root / "trials" / "000"
diagnostic = diagnostics.evaluate(data, run)
report = evaluation.evaluate(data, run, diagnostic)
print(report["task_success"], report["accepted"], report["score"])
print(report["failed"], report["warnings"])
```

Run the counterexample tests with `python -m unittest discover -s tests -p 'test_eval*.py'`. These tests require no recording.

## Read the report

* `input` verifies all 14 recorded action channels, row order, 30 Hz clock, substep samples and the action digest. The underlying diagnostic checks the fixed station and measured reset. An invalid journal raises an error before scoring.
* `reference` describes the real evidence independently of simulated outcomes. A mismatch between the recorded response detector and the instructed sequence requires source review. For example, episode 196 lacks independent detector support for its requested final confirmation. Both the reference warning and the raw solver count discrepancy stay visible. No confirmation is imputed.
* `goal_checks_passed` summarizes the geometry, support or raw switch tests in `goals`. `task_success` also requires evidence for real press windows, correct cap loading and mechanical reset in a press task. `accepted` additionally requires complete mandatory evidence, passing interaction checks and passing trajectory and solver checks. A retained object after a missed grip can pass a terminal test while the attempt fails.
* `events` gives successes, failed checks, missing checks, timings and continuous measurements. `object_stages` includes every object during every attempt and uncovered transition. Simultaneous attempts overlap by design. Never sum impulses across overlapping windows. Each row reports translation, rotation, rise, contacts and, for watches, individual strap rotations relative to the case.
* `coverage` lists missing evidence. Older runs without the collider manifest, prop contacts or separation records cannot pass full acceptance. A missing observation receives no positive credit.
* `projection` lists sparse pixel residuals. Registration clicks at frame zero are in-sample. Later annotations are manual observations made on the public overhead recording. Camera, landmark height, occlusion, and perspective introduce error. Residuals above 10 px flag review. Per-frame object pose accuracy remains unknown.
* `warnings` includes high transient solver separation estimates, partial touches of a different switch, absent contact-free release samples and incomplete reference signals. A reported contact separation is a solver estimate. Thin-wall cases need an independent mesh check.

## Evidence and acceptance criteria

The object names, intent order and sparse landmarks for episodes 99 and 487 were annotated from the public recordings for this implementation. See `ar2s/eval_data.py`. New grasp episodes require their own labels. Press windows are extracted from each recording. Unknown reference coverage blocks acceptance. The thresholds below are engineering tolerances for a local development study. They have no official benchmark status.

### Physical state and timing

Real and simulated tips use the same calibrated forward kinematics. Per-arm 95th percentiles must stay within 25 mm translation, 10 degrees rotation and 10 mm jaw opening. Velocity and joint RMS are reported separately. Pad separation depth at the 99th percentile must stay within 1 mm. A larger isolated maximum flags an inspection. A single positive impulse is insufficient evidence of a sustained grasp.

The measured jaw must stay below 90% opening for at least 15 frames and reach below 85%. The low-gap interval runs from the first to the last frame within 3 mm of the measured 20th percentile for the attempt. The simulated opening is compared on these same frames, including when the simulation misses the object. Both 90th percentile absolute error and minimum-gap error must stay within 8 mm.

A transport requires simultaneous contact on both fingers of the correct arm with the target root for at least 60% of that low-gap interval including a continuous two-frame span. First and last dual contact must be within ten frames of the measured interval. The mug wall or rack post must receive dual contact at least half the interval. Strap contact alone cannot establish case grasp. The target must rise at least 20 mm while supported. A local point near initial pinch is propagated by the object's measured simulation transform. Its motion relative to the initial pinch is compared with measured tip displacement, with 45 mm limits for the 90th percentile displacement error and peak rise error. This is a slip-sensitive proxy. The actual real grasp point is uncertain. The final three frames of the release window must have no hand contact.

### Task 05

Use the requested peg IDs from the public instruction parameters. Transform each finite peg into the moving cup frame and intersect it with the handle's local XZ plane. Require an interior crossing of the manufactured handle centerline polygon, at least 1 mm from the pin endpoints, with radius and rod clearance to within a 1 mm numerical tolerance. Check near release and continuously during the last ten source frames at solver frequency. Require a matching peg-to-handle contact after the hand lets go. Require no terminal table contact, no hand support and relative drift at most 15 mm. The tree must remain within 15 degrees of upright and finish supported on the table with at most 5 mm terminal drift.

### Task 39

Use the categories in the public goal. Check every recorded primitive of each object for the final ten frames in its moving tray frame. Each primitive's projected bounds must fit between inner walls and above the floor. Its center must be below the rim, allowing 1 mm numerical tolerance. A shape top can protrude. Every watch requires the case and all ten strap links, using collider offsets and orientations. A prop supported by another retained item must have a simultaneous contact path to the tray after release. Earlier reports remain useful for sleeping bodies. The tray tilt must stay below 10 degrees in the final window and object drift relative to the tray must be within 8 mm. A table handoff checks table contact near release. The first yellow-watch attempt is a recorded slip. It must touch, close below 6 mm and avoid a 25 mm lift before the second pickup.

### Task 17

The physical order uses all rising edges at 2.7 mm after reset at 0.8 mm. There is no debounce, smoothing or alignment to expected counts. The cap moves relative to the switch body's own vertical axis. Require final reset, at most 0.5 mm stroke overshoot and at most 5 mm base displacement. Estimate independent real press anchors from joint 2 minus joint 3 effort peaks with prominence 1 Nm, minimum spacing 15 frames, measured tip within 55 mm of a registered switch and below 66 mm, and jaw opening below 35 mm. Compare the sequence with the public goal.

Each interval between peak midpoints must contain one edge on the expected switch. The intended arm must load the cap near threshold crossing. The impulse-weighted time must be within five frames of the effort peak. Other loaded buttons must stay below threshold. Require at least one source-frame duration of mechanical return before the next edge. Contact-free return duration is reported separately because a cap may rearm under light touch. Real switch electrical edges and calibrated contact force are unavailable.

## CRF

For errors, use `1 / (1 + (error / scale) ** 2)`. Aggregate each available component as 60% mean, 25% mean over the lowest fifth rounded up, and 15% worst observation. The weights emphasize contact and motion. Easy assertions such as correct episode identity are prerequisites without points.

| Component | Weight | Evidence |
|---|---:|---|
| Projection | 0.10 | Sparse RGB residuals at 6 px scale |
| Tracking | 0.15 | Tip, orientation and opening at their acceptance scales |
| Contact | 0.23 | Dual contact fraction times low-gap accuracy at 5 mm scale, slip touch, or supported press |
| Timing | 0.12 | Pinch boundary errors at six frames, slip opening at 5 mm, or effort alignment at three frames |
| Motion | 0.20 | Carry error at 25 mm scaled by supported lift, slip reproduction, or mechanical return |
| Retention | 0.20 | Fraction and worst cases of complete goal checks |

Omit unavailable components and normalize by the sum of used weights. Multiply the aggregate by 0.90 for accepted runs, 0.69 for physical task success with further failures, or 0.45 for failed tasks. Incomplete mandatory evidence bounds this multiplier at 0.49. Unavailable real material parameters or dense object tracks are never assigned perfect scores. The resulting diagnostic lies in [0, 1] with an intentional maximum below one for this data coverage. These factors are design choices. Compare results only within a frozen evaluator version and similar task coverage. Publish raw components, event counts, failures and reference exclusions with the scalar.

## Experimental use

An episode used to inspect failures, choose a controller, identify physical parameters, place objects beyond the declared frame-zero registration rule or tune a metric is development data. Episodes 99 and 487 informed manual intent labels and fitting. Press episodes used to diagnose rebound likewise belong to development. Freeze shared geometry, material parameters, controller, evaluator and registration policy before opening a new test set. Report every attempted test episode and disclose inconsistent real references separately. A high diagnostic score alone does not establish transfer to hardware.
