# EvidenceReplay 16.2 · Measured reach and initial registration

Use the single-owner Python controller for a registered tabletop calibration. Keep all 14 measured follower channels and every 30 Hz knot. The arm is a kinematic input. During replay, only PhysX updates the free objects. The optional larger-shot controller and archived audits remain available through their existing entry points.

### Workstation commands

Use the [checkout instructions](../../README.md) to install the Python controller, set ISAAC_PYTHON and prepare the inputs for each command. Use a new output directory for each study. Task 05 uses the bundled projects/05 adapter. Its original public camera calibration and translated annotations have separate checksums. V15.md documents the geometry, pose, frame-equality and rollback contracts. Adjust the GPU number to match the local machine.

    python pipeline.py study plan --task 5
    python pipeline.py study repair --task 5 --episode 99 --budget 2 --gpu 3 --usd --out outputs/mug-arm-first
    python pipeline.py study repair --task 39 --episode 487 --budget 2 --gpu 3 --usd --out outputs/sort-arm-first
    python pipeline.py study audit --deep --out outputs/mug-arm-first
    python pipeline.py study report --out outputs/mug-arm-first
    python -m tools.v16_inspect outputs/mug-arm-first outputs/sort-arm-first --out arm-contact.html
    python -m unittest discover -s tests -v

A successful command means that the job completed. Inspect the acceptance flag or use --require-pass. The budget limits full interventions. The nominal solve, physical screens, secondary integration rates and controls are additional. Eligibility for a full trial and final acceptance are different decisions. A fallback may exhaust the available proposals before the budget is spent.

### What changes during calibration

1. Compute an empty-workspace pass with the recorded follower state and the registered YAM forward kinematics. Record both tools, wrist rotation, jaw changes and point travel. This calculation requires no object trajectory or rendered pixels. Save the result before the nominal physical solve. The initial state is the first sample. The solver commands are the remaining samples. Their two digests cover different arrays.
2. Estimate the start of the final jaw-closing stroke, the first load-compatible slowdown and the aperture plateau. An effort change corroborates timing. Neither the effort reading nor the command represents a calibrated contact force. An unresolved segment has no automatic first-contact fit. The pressure adapter retains its measured press-peak method.
3. Build the nominal scene from registered assets, verify the actual cooked contact shapes and inspect its unforced settling. Keep the same input state for the next trial. Use the first eligible attempt on each object. A later regrasp contributes evidence about the earlier interaction and cannot create a new initial pose. Preserve a recorded miss.
4. At several times around the inferred load, transform each original fingertip patch by the measured FK. For each candidate XY and camera-supported height, compare it to the separate cooked convex pieces of the target part. For every separating direction the larger signed interval gap is a lower bound on separation when positive. A negative value is inconclusive about exact penetration. The finite set of directions, terminal patch and stationary approximation are screening heuristics. Keep the different wall sectors and openings separate. Favor balanced proximity with little early interference. Only a solver contact log can establish a grip.
5. Check overhead features and independent wrist observations. Keep fixed the source yaw if the image cannot resolve orientation. Test a physical prefix from frame zero through the first release and a settling interval. The filter considers pre-approach motion, rise, endpoint tilt, support height and residual motion. Sample compatible initial transforms for other affected objects with a deterministic Halton sequence. Each layout runs from reset with no per-stage object edits.
6. Re-evaluate isolated candidates at the original station coordinates. Recompute robot FK at the finer physics rate. Compare both trajectories at the recorded frame times for screening. After full logging require exact equality with the independent ordinary-rate screen, then use the original substep, fixture, camera, interaction, tracking and numerical checks. Neither the controller nor an agent can choose a favorable solver rate for scoring.
7. In the registered tabletop transfer tasks, identify a lost object only if every member's conservative bounding sphere lies entirely below the bottom of the table. Check both clocks. A single hanging strap end cannot trigger this rule. Protect the transport proxies that the nominal scene successfully demonstrated at their corresponding clock. Failing either screen prevents spending a full trial on that candidate. The proxy is never used in place of the formal contact checks.
8. If no screened transfer survives, inspect unintended movement before an object's first approach. Find the first planar drift over the existing settling threshold and check impulses in the preceding three frames. Group strap links by parent identity. Follow the strongest observed asset contact through strictly earlier changes. A contact path suggests which initial pose to test. It cannot establish causation in the real demonstration. For a local test, restore all nominal settings, change only the candidate upstream object's initial XY and repeat the paired solves. The ordinary and finer-rate traces, surrounding objects and later interactions still have to pass their checks.
9. For each registered single-target transport, inspect all other assets for sustained direct contact with the same gripper during the carry. Sum impulses over each 30 Hz interval and over all links of one asset. Require a finger impulse above 1e-6 N s, root rise over 10 mm since before closure, and no more than 10 mm drift in the gripper frame over three consecutive samples. Count the union of qualifying intervals. The timestamps span the first and last witnesses, including any gaps. One finger is enough to trigger this guard. A positive witness blocks scene acceptance. Introducing a new witness for a stage and object also blocks promotion. Keep the recorded CRF separate. Exclude intentional multi-object grasps from this contract when registering a task. A negative result cannot rule out brief interference, indirect collisions, or motion of a loose strap alone.
10. Preserve the full decision ledger. Compare every candidate to the current incumbent. Any loss of a protected observation or solver result triggers rollback under the existing policy. Do not loosen a threshold, change a motion sample or report a rejected candidate as an accepted reconstruction.

### Evidence to inspect

| Location | Meaning |
|---|---|
| models/OWNER/robot-only.json | Measured-state FK trace, per-arm signals, approach and load anchors |
| models/OWNER/sweep.json | Static two-finger separation estimates and proposed initial coordinates across supported heights |
| proposals/OWNER-prefix.json | Physical prefix tests, early motion, lift, drift, retained parents |
| models/OWNER/paired-selection.json | Motion proxy ranking, both integration clocks and instability |
| models/OWNER/worktop.json | Object exits, earlier carries and full-trial admission for transfer tasks |
| models/OWNER/focus.json | Source of the local correction when all broad candidates were blocked |
| feedback/TRIAL-arm-contact.json | Timing, rotation, lift and actual first finger and bilateral contact witnesses |
| feedback/TRIAL-incidents.json | Earlier displacements and candidate impulse paths |
| feedback/TRIAL-consistency.json | Exact recorded-frame pose verification for a logged intervention |
| reviews/TRIAL/quality.json, foreign_carry | Same-hand bystander pickup witnesses on the primary contact log, starting with 16.2 |
| reviews/TRIAL | All camera, asset, interaction, bystander, solver and CRF records |
| selected and decisions | Final choice and all promotion and rejection reasons |

The displayed wrist still is a real RGB sample at the selected anchor. It is deliberately fixed while the world-space curves advance. The top view displays the reference point, nominal jaw axis and tool paths. It cannot test surface intersection visually. For transfer tasks, read the contact witnesses, full arm video and original substep checks together. A large displacement of an object origin is insufficient to establish a grasp.

To inspect sensitivity to the physics time step, use **Compare rates** with **Robot + object**. The orange curve is the recorded primary solve. A dashed purple curve follows the independent finer integration at the same recorded timestamps. Both vertical curves use the primary object's height at the reference event. The displayed distance uses all three world coordinates of the selected physical root or cap. The comparison does not score the additional joints of an articulated object. The solver report tests all registered links. The primary event badge and the scene-level numerical test are independent.

### Reproducibility and scope

The current registered transfer adapters cover the rack and object-sorting families. Press uses its existing dedicated contact model. New tasks still require registered source identity, windows, shape roles, goals, and a valid support assumption. Tasks that intentionally drop objects below a table need their own admission contract. A moving object hypothesis is never adopted as a kinematic driver.

Use --v16-1 for the controller before the single-finger pickup check, --v16-0 for the arm-first controller before the worktop guard, or --v15-2 for the previous single-owner controller. --reuse-physics is opt-in for calibration. Reuse requires matching registered sources, implementation, motion, environment settings and trace receipts. A 16.1 or 16.2 calibration can also recheck identical 16.0 screening jobs after a verified nominal import. Focused single-object retry screens always run fresh. Test episodes are excluded. An audit regenerates decisions from the stored measurements. It is distinct from another physical solve.

    python -m tools.v15_suite --baseline outputs/old-mug outputs/old-sort --current outputs/mug-arm-first outputs/sort-arm-first --out comparisons
    python -m tools.v15_divergence outputs/mug-arm-first outputs/sort-arm-first --out convergence.csv
    python pipeline.py study lessons outputs/mug-arm-first outputs/sort-arm-first --out failure-bank.json

For a diagnostic movie, export the specific trial under its original study, capture its four camera views in Isaac and composite with the local dataset. A candidate that was rolled back remains marked on every frame. Verify the capture produced the done marker and all four streams before composition.

    python pipeline.py study export --out outputs/mug-arm-first --gpu 3 --trial expert-1-r01-ep99
    "$ISAAC_PYTHON" -Bu -m tools.v13_movie outputs/mug-arm-first outputs/capture-mug --id expert-1-r01-ep99 --gpu 3
    python -Bu -m tools.v15_compare outputs/mug-arm-first outputs/capture-mug outputs/composite-mug mug.mp4 --trial expert-1-r01-ep99

### How to interpret the development examples

The four development studies were recorded with 16.1. Recheck frozen calibration traces with the 16.2 guard without rewriting the earlier selection or spending another simulation budget. Run this command on the original study directories. The Git checkout omits the full raw study directories.

    python -m tools.v16_recheck outputs/mug-arm-first outputs/sort-arm-first --out carry-check.json

For one controlled intervention, first export and render both the nominal and modified trials. The two capture directories must correspond to the same study. The movie builder checks the original motion, construction and single XY change and rejects unintended co-lifts in the chosen window.

    python -m tools.v16_counterfactual outputs/sort-arm-first outputs/capture-before outputs/capture-after outputs/video-work watch.mp4 --event black_right --trial expert-1-r02-ep487

In recording 487, trial r02 only changes the initial red pepper XY by (+4.75, -1.25) mm. At frame 859 the simulated watch origin has moved 5.17 mm in XY from its own settled location, compared with 77.26 mm in the nominal run. This is a within-simulation displacement. The watch transport passes, but earlier and neighboring object observations regress. Trial r01 also carries the red pepper with one finger during the watch grasp. Use r02 for the controlled diagnostic. Neither intervention replaces the retained scene. In recording 99 multiple initial locations and the support plane change together. The rack grip and final mug support improve, but the checks on penetration, placement and sensitivity to integration rate remain binding.

The 16.2 entry point also repeated recording 99 using the verified 16.0 physical cache and ran a fresh fixed replay of recording 487 r02 from the original starting configuration. Both passed their deep integrity audits. For recording 487 the new solve reproduced all four state and contact arrays and both independent rate probes byte for byte. The two integrations themselves disagree. At frames 859 and 1015 the distances between the simulated watch case origins at 240 and 480 Hz are 3.98 and 427.47 mm. Use **black right**, **r02**, **Compare rates**, **Real anchor** and **Window end** to inspect this in the viewer. See examples/v16/independent-repeat.json in the checkout.

Only measurements on independently sealed recordings support transfer claims. Calibration trials and their diagnostic videos are development evidence.
