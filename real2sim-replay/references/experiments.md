# Controlled verification

When a project has an experiment runner, use its own protocol. In Auto Real2Sim v5 see EXPERIMENTS.md and run python pipeline.py experiment --help. Keep ordinary interactive adapter development available.

1. Declare the case, split, action source, controls, uncertainty, scorer version, weights, protected objects, success conditions and budget before generation. Include positive contacts, expected absence and unobservable pairs as separate categories.
2. Give Codex the approved evidence packet and public diagnostics. Reserve evaluation references for the verifier. Keep a log of every attempt and its cost. A parameter-only candidate must contain no per-step edits or score claims. Isolate the generator from private data for a blind experiment.
3. Freeze candidates before verification. Use trusted code to reconstruct from the original assets and run each trial continuously from reset. Read the actual collision, joint, substep and robot traces. Check identical action hashes before comparing physical parameters.
4. Report the paired contact and response score per stage, mandatory failures, coverage, command changes, timing and costs. Retain invalid and timed-out runs. Do not select the best hidden result. Treat a changed action as a separate intervention.
5. Use only protocols supported by the recorded observations. The v5 live adapters cover 17/170 and 20/238. Other cases require independent reference and observation adapters. Do not reuse these tasks' thresholds or claim generalization from their development scores.

## Contact evidence and calibration priors

- Run the deterministic verifier after every complete replay. A reset-only scene can receive a structural audit and has no trajectory score. Use the case-specific reference, keep the entire failure ledger and distinguish numerical score from the acceptance decision.
- For parallel-jaw grasps require substep overlap on the correct body or declared subpart, opposition of both witnesses and normals when logged, sustained lift, and release. Check wrong-object pinches and dropped bystanders. A short failed attempt may be a positive real observation. Annotate it separately.
- Check actual authored and cooked shape surfaces against the official geometry. Measure local shape error as well as overall extents. Keep distances from reported impulse points to meshes separate from the physical clearance of the two bodies. Keep every control trajectory identical in geometry or friction comparisons.
- Use documented analogues only to order bounded searches for unknowns. Lock official and measured values. Distinguish complete mass from body mass, static from sliding friction and a material parameter from effective pair friction. Fit on calibration records only. Archive new demonstrations without changing thresholds after a failure.
- In v6, use the verification guide in VERIFICATION.md. The regression suite includes deliberately failing examples. A green regression run means the decisions reproduced.

When a wrist view conflicts with the solver, project the same time sample of the exported USD meshes into the actual render camera. Audit the render path separately. Preserve the contact evidence. A pixel anomaly cannot prove a physical gap.


## Independent reconstruction and joint calibration

When the project provides the hierarchical runner, preview the exact role graph with python pipeline.py study plan --example --shots 1 2 3. Use the FUSION.md guide in that project.

- Give each independent expert one calibration demonstration. Keep its registered inputs, object-level observations, attempted parameters, failures and complete replay traces. Use a new thread per expert and send its own feedback to that same thread.
- For one-shot calibration the single expert owns the final model. Do not launch a master, create an artificial consensus round or expose another episode to that expert.
- For larger budgets, use one separate master per eligible calibration prefix. Cross-replay distinct expert winners on authorized recordings. Reconcile conflicts using the measured behavior of each object. Include failed hypotheses. Do not average parameter estimates blindly.
- Run each new master candidate on every eligible calibration episode. Keep a shared world and the registered command mapping across the split. Physics drives object motion. Preserve the nominal and best expert alternatives as controls.
- Freeze the selected world before tests. Do not reveal later demonstrations or test feedback to an earlier prefix. Report repeated-panel studies separately from first-time evaluations, distinguish performance by action stream, and flag estimates at bounds.

## EvidenceReplay 9

For a registered mechanism in a v9 checkout read V9.md and inspect the study plan. Leave system identification of the robot for a separately authorized study. Keep the motion adapter and the geometric and inertial locks registered by each task. Include traceable prior sources before requesting the first proposal. Reject attempts to alter a lock or any parameter outside the declared units and range.

1. Verify action, follower positions, velocities, effort, raw asynchronous telemetry, overhead color, active wrist color and wrist depth across every registered stage. Keep explicit availability, reasons for unknowns, source times, calibration episode IDs and object identities. Do not equate a camera range with height or joint effort with contact force.
2. Require an observed related window, channel, prior ID and falsifiable prediction for every fitted coefficient on every turn. Require an explicit review or reason for deferring each modality. Cite each eligible episode. Keep generated text out of scoring.
3. Have Python launch independent fresh modeling roles. Use a single expert for one shot. For two or more shots, cross-replay the eligible winners and give a separate master only that prefix. Do not use withheld observations to select candidates. Retain provisional winners with their failed gates.
4. Compute CRF-v2 after every physical trial. Use prespecified hard-case tags, lower-tail aggregation and mandatory gates. Keep structural validity mandatory even at 5% asset weight. Report paired v1 and v2 results on identical trajectories, panel overlap, release and post-contact failures, and all missing signals. Interpret wider score spread as sensitivity. Validate against independent outcomes before claiming fidelity.
5. Use study audit --deep with the external freeze digest. Recheck the decoded source data with tools.v9_recheck_sources. Use study review for compact logical verification. Label repeated episodes, mixed command streams and friction interventions separately from generalization.

## EvidenceReplay 10

Use the strict measured-state runner for registered replay tasks. For each task or episode, inspect V10.md and python pipeline.py --list first. A missing adapter requires an explicit implementation. Never substitute a historical corrected replay.

1. Use the observed follower state for both arms and grippers at every recorded timestamp. Preserve initial and final samples and the exact clock. The leader command is diagnostic. Use only fixed coordinate conversions and joint interpolation between recorded knots. Disable IK corrections, pressure edits, filters, rate clipping, holds, return motions and time warping.
2. Apply FK to kinematic robot shells and all four finger collision bodies. Leave task objects under PhysX. Never drive, attach, reset or animate task objects from the reference recording. Check every recorded row and all physics substeps against actual solver readback. Require the state digest and command digest for each trial, including agents and held-out runs.
3. Keep an eight-channel evidence ledger, independent priors and per-parameter source links. Estimate only admissible physical coefficients. When contact is missing, inspect geometry, gripper calibration, clocks and initial alignment using independent evidence. Identify insensitive parameters and preserve failures. Never move the robot to force contact.
4. Compute CRF-v3. Report motion integrity, task acceptance, source discrepancies and independent physical validation separately. Unknown measurements must remain unknown. Material readback alone cannot verify real friction. Missing conditional witnesses after an observed missed grasp count as physical failures.
5. Use study replay for fixed evaluation, study run for agent calibration and study audit --deep for trace extraction. Freeze before opening tests. Recheck the raw sensors with tools.v10_recheck_sources. Preserve v9 and earlier studies as historical results. Playback USD files contain solved motion and may not serve as dynamic task controllers.

## EvidenceReplay 11

Use V11.md in the project. Use the fixed measured-state replay for reviewing existing scenes. Use study run --task T --episode E for fresh single-recording calibration. Saved demonstration fits are development artifacts. Never feed the saved winner into a blind study.

1. Pin the source, initial landmarks, camera registration, official meshes and actuator frames. Align effort and state at the measured timestamps. Sweep the real FK and finger hulls through each event. Quantify the difference between overhead registration and wrist RGB/depth. State uncertainty. Do not infer contact or force from effort alone.
2. Estimate the support plane relative to the fixed robot. Move the static support and all object origins together. Fit constrained initial XY and supported yaw changes in one reset per scene. Preserve the official shapes, dimensions, object heights above the surface, 14-channel trajectory, clock, gripper, solver and acceptance criteria. Forbid per-stage placements, post-reset corrections and artificial attachments.
3. Run the nominal scene, the source-based geometric candidate and the available physical residual update. For a missed contact inspect first clearance before friction or stiffness. For excessive compression inspect the mechanical stop and reset. Propose alternatives tied to authorized modalities and stages. Rebuild from time zero for every candidate. Verify the actual collision bodies and the USD reset. Count failed and unknown outcomes explicitly.
4. Keep the evidence available to each expert restricted to its own demonstration. Share only the approved prefix with a multi-shot master. Use the same physical coefficients and residual registration on held-out recordings. Keep single-episode calibrations and per-recording table heights separate from shared-environment results.
5. Validate CRF-v3.1 on [0, 1]. Require 0.80 plus all gates. Preserve the 0.90 cap for unverified physical parameters. Check individual failures, proxy residuals, stop travel, small height perturbations, initial-camera discrepancies and target retention. Repeat frozen solves before release. Keep the final rollouts linked to the exact frame-synchronized video and object traces. Clearly label failed demonstrations.
