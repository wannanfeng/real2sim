# Dynamic response audit

Report task completion, final poses, mating constraints and post-contact response separately. Identify the affected target, support, indirectly loaded parts and previously placed objects. Some items need retesting across stages.

## Prepare evidence

1. Mark pre-contact, impact, loading, release, withdrawal, free response and the next disturbance. Preserve source frames, rate, view and synchronization uncertainty. Leave enough time on either side. Inspect short impacts at physics substeps. Real motion between video frames remains unverified.
2. For each event declare the object, reference body, axis, units, noise, visible intervals and constraints. Check stand translation while measuring rotation. Separate mug motion relative to a peg from motion of the stand. Subtract moving support motion for rebound. Compare pixels in the same camera view and retain directional components. Pixel changes alone cannot determine 3D displacement.
3. Set tolerances and peak prominence from independent calibration, noise at rest, repeated runs and time resolution. Freeze required and diagnostic checks. Explain physically inapplicable effects. Retain applicable checks with missing observations. List quantities hidden from the camera as simulation diagnostics.
4. Solve baseline and candidates continuously from the same initial conditions. Project real and simulated measurements onto one clock. Compare executed actions, contact partners, relative states and frame traces. Never time-shift individual events, smooth away jitter or feed observed responses into the world. The offline tool reads aligned signals. Tracking, calibration, causal inference and PhysX execution happen separately.
5. Return to the first difference and inspect contact order, finger recontact and sleep at substeps. Keep rejected trials as negative controls. Rerun from reset and list improvements, regressions and evidence gaps independently. Keep retrospective criteria separate from blind trials and official scores.

## Run the mug example

From the project root, run the following without starting Isaac Sim. By default a new report directory is created under `outputs/dynamics/`.

```bash
python pipeline.py --mode dynamics --task 5 --episode 99
```

From a standalone skill directory, keep the entire folder structure. Use compatible Python 3, NumPy and SciPy versions. Only swing detection requires SciPy. On the original server with mixed system packages, use `PYTHONPATH=/usr/lib/python3/dist-packages /usr/bin/python3` as the interpreter prefix if needed.

```bash
python scripts/audit_dynamics.py assets/dynamics/task05_99.json --out results/05
```

The [plan](../assets/dynamics/task05_99.json) records original source checksums. The [frame table](../assets/dynamics/task05_99.csv) uses feedback.csv and q20/feedback.csv for F500–759, disk.csv for base centers and pink_review.json for F955–983. Unobserved frames are left empty without interpolation.

| Run | Observation |
|---|---|
| old | One prominent white mug peak. The final residual passes but the mug settles too soon. |
| q16 | Four peaks return, while base translation remains excessive. |
| q20 | The pink mug keeps swinging near the end. |

All three versions have mismatches. Check timing, period and individual amplitudes for the first three swings. The fourth amplitude is descriptive because it approaches the noise floor. Automated peak finding, translation, settling time and pink mug thresholds are retrospective examples. Set new limits for other tasks.

## Add a task

Copy the plan and CSV into an experiment directory. Replace the identifiers, signals, windows, tolerances and sources. Substitute the candidate ID for `candidate_a`. For a registered task, `--mode check --task N --episode E --dynamics-spec ...` appends an audit after the original checks pass. Omitting the plan from the original check runs only its existing verification. Match the signals to the actual run. The tool can verify declared task and episode numbers but cannot establish the origin of those signals.

```bash
python pipeline.py --mode dynamics --dynamics-spec experiment/plan.json --out results/candidate_a --strict --candidate candidate_a
```

### Input contract

- Top-level fields are `task`, `episode`, `fps`, `data`, `runs` and `checks`. Include `title`, `scope` and source checksums where useful. Resolve the CSV path in `data` relative to the JSON file. Use one row per unique nonnegative integer `frame`. Leave missing measurements blank or use NaN. A missing frame, missing signal column or nonfinite value anywhere in the window yields `unknown` for that check. Plan visible subwindows in advance and document uncovered periods.
- Each check contains `id`, `stage`, `object`, `event`, `source`, `basis`, `role`, `window`, `metric`, `unit`, `ref` and `sim`. Record the measurement method, reference frame and clock. Windows include both endpoints. Use column names for ref and sim, or ordered lists of two or three axes for translation. The tool replaces `{run}` in simulation column names with each run ID. Register world and support-relative measurements separately. Choose `required` or `diagnostic`.
- Windows, `timing` tolerances and dwell use frames. Convert seconds by multiplying by fps. Value tolerance `tol` uses the input units. Errors exactly at the limit pass. Checks cover only declared windows and signals. Independent failures cannot cancel each other.

### Metrics

| Metric | Signal and settings | Comparison |
|---|---|---|
| turn | Signed degrees. before ends the initial window, after starts the final window, extreme selects the extremum window, direction is +1 or −1. Set onset, tol and timing. | Unwrap angles. Compare signed changes from the initial median to the selected extreme and from there to the final median. Onset is the first frame after the baseline with an absolute change above onset. Report initial offset separately. |
| translation | Matching 2D or 3D axes. Set before, after, tol and excursion_tol. | Subtract each initial mean. Compare final mean displacement vectors by Euclidean distance. Also compare maximum distance from the initial mean across the window. Net shift is the vector length. |
| swing | Signed axis signal. Set direction, prominence, distance, cycles, max_peaks, period, timing, tol and rel_tol. Optional decay_tol. | SciPy find_peaks detects peaks and troughs using prominence and spacing. Compare times of the first cycles same-sign peaks and bound successive periods. For each peak, use the deepest trough before the next peak. Allow the larger of tol and rel_tol times real amplitude. Record successive amplitude ratios and enforce a ratio error only with decay_tol. Total peaks must fall between cycles and max_peaks. |
| rebound | Normal gap from moving support, positive for separation. Set contact_band, timing and tol. | Start during approach. First gap at or below contact_band marks impact. Compare impact time, maximum rebound height, peak time and first recontact after the peak. Use separate windows for multiple impacts. Motion inside the band gives no resolvable rebound. Contact forces can still exist. |
| settle | Scalar relative to rest. Set band, dwell and timing. Supply an independent target when possible. | Use the first frame after the final band exit. All remaining samples must stay inside for at least dwell frames. Without target, use the median of the last dwell frames, measuring relative stability only. If the window starts settled or ends too soon, reject when a bound proves a mismatch and otherwise record uncertainty. |
| residual | Scalar with limit. | Compute maximum minus minimum in the rest window. The real signal must support the rest assumption. Flag simulation excess separately from settling time. |

For hammer rebound, measure the normal gap between the lowest point on the head and the moving support. Write `real_gap_mm` and `{run}_gap_mm` to the CSV and choose a contact band from range uncertainty. Include approach before impact and the return to support.

The [synthetic rebound plan](../assets/dynamics/rebound.json) and [gap table](../assets/dynamics/gap.csv) illustrate three traces ending at zero. The baseline should pass, candidate_a rebounds too little and candidate_b lacks the peak sample. This tests tool behavior only.

```bash
python scripts/audit_dynamics.py assets/dynamics/rebound.json --out results/bounce --strict --candidate baseline
python scripts/test_dynamics.py -v
```

## Interpret results

- Open `curves.html` offline to select checks, components and versions and inspect individual frames. Turns and translations subtract their baseline constants. Residuals subtract their own window medians. Inspect initial alignment separately. Incomplete windows are omitted from plots.
- `report.md` explains each verdict. `audit.csv` contains a row per run and check. `audit.json` retains the plan, checksums, precise measurements and errors. Reusing an output directory replaces same-name reports, so use separate directories for experiments.
- Default mode only writes reports. With `--strict`, a required mismatch, insufficient evidence or no required checks returns 1. Add `--candidate ID` to apply the exit status to just that run while keeping all controls in the reports. Invalid input returns 2. A pass covers only declared required checks.
