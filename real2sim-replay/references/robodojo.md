# RoboDojo walkthrough

All paths, frames and measurements below refer to specific historical examples. For a new episode follow the [iteration guide](loop.md) and establish its own events, units and tolerances. The skill contains methods and tools. Full recordings, simulation archives and Isaac Sim belong to the original research environment. The Task 05 offline audit can also run in the source release.

## 1. Watch the demonstration and select evidence

Open the original project directory, `$REAL2SIM_ROOT`, in VS Code Remote SSH. Paths below are relative to that directory. Download HTML or MP4 files to view locally.

| Question | File or directory | What to inspect |
|---|---|---|
| Which view resolves an occlusion? | topdown, wrist_left and wrist_right in `exports/Task03_fit27_sim/episode/` | Compare the three views at one timestamp. |
| How did Task 35 change? | `outputs/sdk434/review.html` | Left-hand grasp and release at F86, F115, F123 and F150. Transfer, pushing and spacing at F268, F350, F413 and F487. |
| What is the Task 03 contact order? | `outputs/pack03/fit27/review.html` | Switch between wrists and wide view. Step with arrow keys. |
| Why does the hammer wobble? | `outputs/pack03/fit27/hammer.mp4` | Pause at F483. Inspect F478–487 around touchdown of the black end cap. |
| How does withdrawal affect the box? | `outputs/pack03/fit27/intervention.json` | Compare normal exit with an 8 mm higher exit after the same prefix. |

### Task 35 · Align Blocks · Episode 434

- Consult the original asset provenance note numbered 07. The ruler's layout reserves 300 × 25 mm. The SDK 0.0.4 resting footprint is 212 × 12 mm, while the visual bounds are 210 × 10 × 10 mm. Purple cubes occupy 30 mm squares in the layout and have 20 mm mesh edges. Using the layout as collider dimensions changes the first push frame.
- Compare `outputs/sdk434/direct/metrics.json` with the registered run's metrics.json. Direct replay established no bilateral grip on either arm. With corrections, ruler bottom clearance peaked near 11.84 mm during the left grasp and was about 10.83 mm before release. Measure the lowest point. Wrist angle and shadows alone cannot establish contact.
- In `outputs/sdk434/spacing.json`, overhead and right wrist estimates of the final gap between the two left blocks are 18.27 and 18.66 mm. Corrected simulation gives 18.49 mm. These estimates were used in fitting and do not imply 0.01 mm measurement precision. Inspect `cube_imp` at 480 Hz for premature contact. Final horizontal spacing applies only after alignment.
- Peak TCP corrections were about 76 mm left and 88 mm right. This case demonstrates the intended behavior and the sensitivity to station and wrist registration. It cannot establish exact physical parameters.

### Task 03 · Pack Objects into Box · Episode 38

| Stage and frames | Events | Downstream dependency |
|---|---|---|
| Station 0–80 | Settling, flaps and clearance | Initial box yaw affects all relative poses. |
| Shoe 81–343 | Left fingertip location, local compression, laces and rotation of the box corner | Toe height and direction control clearance for the hammer handle and fingers. |
| Hammer 344–507 | Slip relative to the left wrist, twist before release and touchdown at both ends | Head position affects right finger clearance during car placement and final brush spacing. |
| Car 508–699 | Separate body, wheel, right finger and hammer contacts, then post-placement drift | Rear position determines whether the brush can press the spoiler. |
| Brush 700–871 | Rear pressure, nose lift, brush slip, withdrawal contact and car against wall | Separate direct and indirect loading and inspect the full final state. |

The upper uses regional elastic panels. The loose lace includes a moving section. Inspect visual vertices, colliders, constraints and reaction forces in `scripts/fit21/objects21.py` and `solve21.py`. Early teaching variants used assisted grasps. Start with fit27 for interactive replay. In `outputs/pack03/fit27/final/stages.csv` the measured and simulated shoe gaps are about 5.76 and 37.30 mm. Lifting the shoe alone cannot establish compliance or grasp accuracy.

## 2. Diagnose a failure with controlled trials

### Hammer wobble

1. **During transport.** In `outputs/pack03/fit26/ablation.json`, lateral hammer head RMS motion was 0.505 mm initially, 0.620 mm with only the control edit, 0.040 mm with only higher grasp solver precision and 0.032 mm with both changes. Investigate contact convergence first. Current bilateral contact activates the condition independently of episode time.
2. **At placement.** Inspect `outputs/pack03/fit27/release_contact.csv` and `release240.csv`. At F478 the old left finger pressed the shoe toe. The hammer twisted before release. The black end touched down at F485 and rolled back. A local left wrist clearance adjustment preserved both gripper commands and the right arm trajectory.
3. **Cost.** Peak turn per frame decreased after impact, but F482 TCP error rose from 19.95 to 28.87 mm. Final car position and yaw differed by about 5.33 mm and 7.35°. A 1.20 mm gap between brush and hammer heads became light contact. If positive clearance were required, that criterion would still fail. See `outputs/pack03/fit27/report.md`.

### Which body moved the box during brush placement?

If the car pushing the wall were the main cause, preserving that collision while lifting the exiting fingers should leave comparable box motion. The runs shared the prefix through F832. With the exit raised by 8 mm, the car still hit the right wall but the fingers cleared the box. Far-side displacement at F834–846 fell from 5.76 mm to under 0.001 mm. This supports finger contact as the main simulated cause. The real mechanism still needs independent evidence.

## 3. Compare existing logs on the CPU

These exercises require Python 3 and NumPy. The skill directory is under the original project root.

```bash
cd "$REAL2SIM_ROOT"
python real2sim-replay/scripts/compare_runs.py \
  outputs/pack03/fit26/final/38.npz outputs/pack03/fit27/final/38.npz \
  --window 485:487 --bodies 1 --edit 460:504 0,1,2,3,4,5 --same-through 460
```

Body 1 is the hammer. Peak 3D turn between samples is about 25.36° before and 0.99° after. Only rows 460–504 and the first six columns may change. All 23 body poses should agree through F460. Shorten the allowed interval by one row to test the bounds checker. The logs remain unchanged.

```bash
python real2sim-replay/scripts/compare_runs.py \
  outputs/pack03/fit27/final/38.npz outputs/pack03/fit27/control/38.npz \
  --window 834:846 --bodies 4 --same-through 832
```

Body 4 is the box. The peak synchronized 3D difference between runs is about 5.79 mm. The earlier 5.76 mm value measures net motion along Y within one run.

For other tasks use `pose[T,B,7]`, containing XYZ in meters followed by a unit quaternion in the same order in both logs. T counts samples and B counts bodies. Match coordinate frames, body order, reference points and clocks. Optional `t[T]` is in seconds. Without it, rows are assumed aligned. Edit checks require `commands[T-1,A]`. Indices are zero-based and intervals inclusive. In Task 35, `physics.npz` has 16 substeps per video frame, so F85–123 maps to samples 1360–1968. Task 03 uses 30 Hz in `final/38.npz` and 240 Hz in `final/substeps.npz`. Compare rotations over matching intervals.

`--same-through` verifies poses across all bodies. Check velocity, solver caches and configuration separately. `--max-final-mm` and `--max-final-deg` constrain the last sample of the full logs for selected bodies. `--max-turn-deg` constrains trial step rotation in the chosen window. Set tolerances per task. Exit codes are 0 for passed checks, 1 for exceeded limits and 2 for invalid input. Comparing two simulations does not measure their errors against the real recording.

## 4. Build, replay and change an action

Run the following commands in the original RoboLab project as needed. Inspect resources first and replace GPU 0 with your assigned device.

```bash
cd "$REAL2SIM_ROOT"
bash run27.sh check
nvidia-smi
export REPLAY_GPU=0
bash run27.sh construct
bash run27.sh replay
```

Use `construct` to inspect the initial scene. `replay` solves, renders and composites from reset. Open review.html in the new directory printed in the terminal. Use `bash run27.sh physics` for logs alone. Prior versions remain intact. For Task 35 use `bash run08.sh replay`.

To change an action, run `bash run27.sh console` in the same terminal. Paste the following at the Python prompt. Leave a blank line after the function definition.

```python
def car_shift(hold):
    env.reset(layout, q0)
    xs = []
    for i, command in enumerate(actions):
        obs = env.step(actions[785] if hold and i >= 786 else command)
        if obs['terminated']:
            raise RuntimeError('Object left the table')
        if i + 1 >= 800:
            xs.append(float(obs['pose'][2, 0]) * 1000)
    return max(abs(x - xs[0]) for x in xs)

print(car_shift(False), car_shift(True))
```

The peak X change in `outputs/pack03/fit27/final/online.json` is about 53.53 mm in the normal run and near zero when holding the prior target. This tests a single intervention. Press Ctrl+D to exit. For the standalone package start with README.md and run.py in `exports/Task03_fit27_sim`.

## Task 39 · Object checks

Open `outputs/flex39c/review.html`. At F418 check whether the first bear is lying down. At F758 check that the yellow pepper stem points upward. Verify that the red pepper enters without knocking over the first two peppers. The rear views in the lower row reverse left and right relative to the overhead view. Visible posture categories and simulated angles have different evidence.

`outputs/flex39c/evidence.json` covers 12 stages and 11 objects. Forty-nine cells include real anchors. The rest have guard checks only. Both versions put eight items within the intended bin openings. In version B the first bear stood up and the yellow and red peppers lay sideways. Rejected trial H01 pushed the orange bin early when placing the bear. Check entry, resting orientation and subsequent disturbance separately.

From the extracted historical `exports/Task39_flexC_sim.zip`, run the following commands.

```bash
python audit_objects.py reference/objects_B.csv reference/evidence.json old.csv
python audit_objects.py reference/objects_C.csv reference/evidence.json new.csv --fail-on-mismatch
python run.py custom --actions reference/bear_control/actions.npy
```

The first two commands are read-only. The last runs Isaac Sim from reset to F459 with only the left wrist correction for the first bear placement removed. At F418 the bear stands again. This supports simulated action sensitivity. It cannot establish the correction used in hardware.

## Task 20 · Episode 238 · Unpowered strip

Read the [asset, twist and contact review](task20.md). The original passed 52 object checks yet rotated over 10° during insertion. Inspect source geometry, derived colliders and control deviations. A new test should catch that failure.

## Task 05 · Episode 99 · Hang Mugs

From the project root run `python pipeline.py --task 5 --episode 99 --mode dynamics`. This recomputes the archived measurements. Use the [offline example and metrics](dynamics.md) to inspect early white mug settling, q16 base drift and q20 pink mug movement. Treat this reviewed episode as a regression example.

## Starting another task

Copy the [experiment record](../assets/experiment.md). Replace example objects and thresholds and determine available interfaces and evidence. Suggested requests follow.

> Use $real2sim-replay to reconstruct this episode. Preserve official assets and identify conversions and omissions. Run the raw baseline, freeze the scene and allow only small robot changes supported by data. Check each object and each contact pair in every stage. Rerun continuously from reset and change one action. Provide build, replay and validation commands and synchronized video with the arms visible.

> Use $real2sim-replay to fix only this interval. Preserve the approved run. Locate the earliest divergence and state which controls may change. Compare the shared prefix, local result and downstream effects on every object. List regressions against the original criteria.
