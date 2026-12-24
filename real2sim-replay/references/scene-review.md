# EvidenceReplay 12

The main pipeline now requires scene and interaction evidence for acceptance. The measured 14-channel follower state, original gripper openings, 30 Hz timestamps and strict replay lock remain unchanged. PhysX controls all movable assets. The recorded frames and annotations are for initialization and inspection only. The score is still CRF-v3.1 on [0, 1]. Read the final **SCENE** decision and the combined verdict. The earlier **TRIAL** line reports just the underlying CRF.

## Workstation

The update archive is an overlay for the complete Real2Sim checkout used in v11. The shared checkout already contains the update. Keep the existing v11 modules, original project scripts, SDK wheel, YAM files, dataset mirror, local observation packets, auxiliary mug project and Isaac environment. The minimal source overlay excludes those dependencies. Use a controller environment with NumPy, SciPy, USD Python bindings, PyArrow and ffmpeg. Use the separate Isaac interpreter for simulation as described in V11.md. A diagnostic report opens locally without Isaac or a network connection.

Run commands in the project root. Use a new destination for each experiment.

    python pipeline.py study plan --task 39 --episode 487
    python pipeline.py study preflight --task 39 --episode 487 --environment examples/v11/resets/39-487.json --out outputs/check-487.json --require-pass
    python pipeline.py study replay --task 39 --episode 487 --out outputs/check-487 --gpu 1 --require-pass
    python pipeline.py study audit --out outputs/check-487 --deep
    python pipeline.py study report --out outputs/check-487

Preflight without an environment checks the nominal registration. Replay without an explicit environment can use a saved development reset. The short command 'python pipeline.py --task 39 --episode 487' uses the new gates and exports a viewable USD. Add --strict for a nonzero return on rejection. Use --v11 after 'study' to access a historical protocol. The default review without --out still audits the bundled historical examples on their original terms.

**Exit status** 2 with --require-pass means the inspection completed and did not grant acceptance. Read the JSON and report. Status 1 can indicate execution or integrity failure. A blocked preflight still permits an explicitly requested diagnostic replay. No diagnostic can become an accepted scene without the full checks.

## Evaluation order

1. Compare the proposed reset with the actual first overhead and wrist images. Use measured FK, camera intrinsics and distortion, visible landmarks, yaw where observable and two wrist depth planes. Report signed image residuals and XY at the tested height. A height disagreement above 12 mm leaves the calibration unresolved. A projected error is conditional on camera registration.
2. Check the source inventory, hashes, dimensions, scale, signed mesh volume where meaningful, parts and parameter provenance. An open mesh or a sum of overlapping convex volumes does not establish physical material volume. Numeral strokes are derived models. Mass and friction readback compares the authored parameters with the implementation. It cannot identify the real material.
3. Inspect the settled first sample separately. Compare the effective object poses to the same real anchors and measure drift from the requested reset. A consistent write/read cycle alone cannot pass.
4. Capture convex hulls and mass directly in the isolated Isaac worker. Check the active USD, reference surfaces, cooked deviation, support, openings, pad faces, filters, prescribed shell meshes and dynamic roles. Original assets stay unchanged. The engineering bands in v12/asset_geometry.py are conservative. Investigate large residuals before attributing a missed grasp to friction.
5. Check each recorded action. Grasp checks use load on the intended part, opposition, contact continuity, actual lowest-point clearance, hand-relative slip, penetration, supported transport and release. A failed real attempt has its own expectation. Press checks use contact timing, cap travel, return and trigger order. Measured effort is a timing proxy. The source provides no hardware switch or calibrated contact-force labels.
6. Cover all registered intervals and the gaps between them. For every object measure the start and end poses, peak displacement, rotation, vertical excursion, speed, contact partners and relevant cap or band motion. The physical pose stream runs at 240 or 480 Hz. Task 39 contact summaries use 30 Hz aggregates, with substep contact evidence in the interaction checks. Overlapping actions keep separate owners. A partial overlap alone cannot transfer a failure into another interval.

The overhead tracker samples every sixth source frame plus boundaries and landmarks. It uses unique local normalized correlation matches, independent of the simulated object location. A pass needs sufficient temporal spread and no large coverage gap. Explicit source-only post-placement anchors in v12/landmarks.json restart local observation after an intentional move. The absolute anchor and subsequent displacement both matter. An invisible object stays unresolved unless another applicable observation tests the interval. A sampled pass only covers the stated observations.

## Selection and feedback

New expert studies use 'python pipeline.py study run --task 17 --episode 159 --out outputs/new-study --gpu 1'. This starts model sessions. Deterministic geometry seeds keep all physical coefficients at their registered defaults. The Python runner shares only the authorized calibration records for each role. It supplies signed F0 errors, collision discrepancies, first failed events and missing observations. Physics coefficients remain locked for the modeling turn if a selected scene prerequisite fails or lacks evidence. No scene parameter may alter recorded motion. A candidate losing any protected object check from the incumbent is rejected from selection. The chosen provisional candidate and the lost checks remain auditable. The fixed replay path has no modeling feedback.

Hand-eye recalibration, new complete colliders and annotation of previously invisible states still require independent evidence and adapter work. A failed gate does not automatically solve them. Live adapters cover the registered episodes of Tasks 05, 17 and 39. Register first-frame landmarks, calibrated views, an asset and part map, contact semantics and source-only observations for additional tasks. Do not reuse another task's frame numbers or turn the apparent trajectory into simulation targets.

## Regression and evidence

    python pipeline.py study regrade --source outputs/rebuild11/release/task05-99 outputs/rebuild11/release/task39-487 outputs/rebuild11/release/task17-159 outputs/rebuild11/release/task17-157 --out outputs/archived-review --deep
    python -B -m unittest discover -s tests -p 'test_v12*.py'

Regrade computes new checks in a separate directory. Historical files and decisions stay immutable. An optional --video-dir accepts movies with trusted trace-bindings.json. Some older runs lack full hull or mass snapshots. The supplied four-recording viewer uses fresh v12 measurements. The included movies were reused after exact equality checks on every array in states.npz, robot.npz and substeps.npz. See matches.json. Archived movie labels show the earlier CRF. Click any finding to seek to its review frame. Use the detailed metrics to distinguish exact substep timing from the reference window.

| Recording | CRF | Interaction passes | Object intervals passed / failed / unknown | Final decision |
|---|---:|---:|---:|---|
| 05 / 99 | 0.111 | 1 / 12 | 5 / 18 / 13 | Blocked |
| 39 / 487 | 0.121 | 3 / 12 | 70 / 35 / 49 | Blocked |
| 17 / 159 | 0.900 | 10 / 10 | 24 / 0 / 36 | Blocked |
| 17 / 157 | 0.900 | 18 / 18 | 46 / 0 / 54 | Blocked |

These are retrospective development checks. The thresholds are engineering screens and the manual annotations cover selected visible landmarks. They have not been independently calibrated against unseen real-world tasks. All four scenes have unresolved cross-view calibration and collider discrepancies. The successful switch sequences do not establish full scene accuracy.

Each live study retains preflight, image tracks, the per-trial asset-cooked.json, the original crf.json, the full quality.json, the combined verdict.json and the HTML report with CSV. Deep audits verify the source and trace receipts and rerun the extraction. Keep the freeze digest outside the run folder.
