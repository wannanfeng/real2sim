# EvidenceReplay 13 · Object-centric scene repair

The controller now builds, diagnoses, intervenes, replays and rolls back. The unit of modeling is a persistent asset, the unit of observation is an interaction, and the unit of timing is an inclusive stage window. Every physical intervention rebuilds the scene from its initial state and executes the full measured recording. No physics state is restored from a later frame.

## Run on the original workstation

The update is installed in the shared Real2Sim checkout. The source download is an overlay for that checkout, with the v11 and v12 control modules, official SDK and YAM inputs, local dataset mirror, observation packets and auxiliary mug project retained. A separate controller interpreter needs NumPy, SciPy, PyArrow, USD Python bindings and ffmpeg. Set ISAAC_PYTHON to the existing Isaac interpreter if the adjacent RoboLab activation script is unavailable. The short form starts at the saved development scene if one exists and uses the Python repair policy. Pick a fresh directory for each invocation.

    python pipeline.py --task 17 --episode 159 --budget 4 --gpu 1
    python pipeline.py study preflight --task 39 --episode 487 --out outputs/first-scene.json
    python pipeline.py study repair --task 39 --episode 487 --budget 5 --backend codex --out outputs/watch13 --gpu 1
    python pipeline.py study audit --deep --out outputs/watch13
    python pipeline.py study report --out outputs/watch13

The short form also exports the selected solved USD unless --no-render is set. The explicit repair subcommand can export with --usd. The fixed replay subcommand performs no repair. Replay an exported selection with the same task and episode.

    python pipeline.py study replay --task 39 --episode 487 --configuration outputs/watch13/selected/TRIAL_ID.json --out outputs/verify-watch13 --gpu 1
    python pipeline.py study plan --task 17 --shots 1 2 3
    python pipeline.py study run --task 17 --shots 3 --backend codex --budget 1 --lanes 3 --gpu 2 --out outputs/press13

**Modes.** A fixed replay preserves the supplied world. Repair starts from a development fit or --nominal, with up to four interventions by default. Run starts from the nominal model and uses the registered nested split. It defaults to the Codex backend. Calling that backend starts fresh, tool-free Codex CLI sessions and consumes model usage. Each decision selects one source-authorized experiment and supplies its prediction and rollback condition. The Python backend selects among the same eligible actions in a deterministic order. Increasing --budget adds trials up to the configured limit of 24 per role. The repair loop stops on full acceptance, exhaustion of its authorized candidates, or the budget. Old protocols remain accessible through study --v12 or study --v11. The historical v12 entry script is retained to check old freezes against the exact original bytes.

**Decisions.** Check the final verdict and the dashboard before treating a run as usable. --require-pass returns 2 on a completed but rejected run. A promotion means the intervention improved its targeted objective and survived the protected checks. Only an accepted verdict certifies the complete registered replay contract. All original CRF-v3.1 values remain on [0,1]. Observability and numerical gates are independent of that score.

## What is allowed to change

| Module | Inputs and intervention | Hard constraints |
|---|---|---|
| calibration.py, calib_planes.py | Estimated desk height, wrist plane orientation and normal offset from real F0 measurements, checked on spatially separate regions | No fit to a simulated image. Tangential and other unobservable hand-eye degrees of freedom remain unclaimed. No change to FK. |
| contact.py, sweep.py | Supported XY, yaw and common table height. Compare the first grasp with actual finger surfaces or multiple press windows with measured motion | No per-event pose or trajectory correction. Rest orientation and supported height constrain available degrees of freedom. |
| build.py, build_geometry.py | Partition supported convex shapes or condition original vertex processing. Independently verify surface provenance, assembled support and cooked error. | Original geometry, part identities, motion and surface limits remain locked. No scaling, hidden rigid supports or extra pad width. |
| flexible.py | Passive analog watch stop distribution, buckle-aware profile and distributed angular loss. Separate lug damping alternatives in build.py. | Preserve the 8-link model per band assembly, all 24 joints, source geometry, passive behavior and common parameters across attempts. Missing contact cannot identify stiffness. |
| operators.py | Test bounded physical coefficients one at a time with the registered units, priors, active surface checks, contact evidence and stable numerical response. | Measured or official values remain locked. No blind friction fit to a missing pinch. |
| solver.py | Increase TGS iterations, reopen the same construction and compare a control and finer clock. Add --convergence 4 for both 2x and 4x probes. | Keep nominal scoring times and every 30 Hz follower sample. Independent probes cannot replace the scored trajectory. No modification of PhysX source. |

A new construction mechanism must be implemented as a named, bounded operator in the allow-list. Provide a source-based hypothesis, independent readback and negative tests. The CLI modeler cannot execute arbitrary patches against the evaluator or run a custom robot controller. It can request the controlled constructors. Unrepresentable objects still require adapter development.

## Inspection and repair loop

1. Check source and observation hashes. Fit the effective camera plane once, before proposing scenes. Keep the original and corrected evidence in models/ROLE/initial-EP.json. A failed fit retains the uncalibrated evidence. Candidate selection cannot choose camera transforms based on downstream success.
2. Check the proposed static layout, source geometry, active collisions and post-settle state. Store the prepared stage, relevant USD readback, cooked vertices and solver budgets. Numeric mesh comparisons are engineering guards. They cannot identify real friction or mass.
3. Run the actual measured follower in Isaac with four kinematic fingers and freely simulated props. Check exact 14-channel samples, all robot transforms, substeps and original clock. Compare approaches, contacts, supported lift, hand-relative motion, slip, placement, release, withdrawal and repeated attempts.
4. Run asset diagnostics in independent session layers. Disable cross-object and robot contacts in those fixtures. Test drop and settling, prescribed initial sliding velocity, and gravity drape with a held watch housing. The last two provide sensitivity observations. No diagnostic fixture enters the actual scene or its initial conditions.
5. Reopen the untouched physical construction and independently integrate it at the original rate and at least twice that rate. Preserve the same settling duration and recompute every FK target from the observation stream. Save the trajectories and compare all group members. A failed same-clock control prevents a reliable timestep comparison. Large differences can include discontinuous contact sequences. They do not identify the underlying cause on their own.
6. Construct the object registry and impulse graph. Inspect all objects at every stage, including bystanders and overlap windows. Match simultaneous hands by time. Track repeated handling, cumulative state and the timing of contact edges. Short chains are causal hypotheses. Densely decode previously unknown image windows and recheck confidence. Preserve sparse and dense receipts and retain unresolved cases.
7. Generate authorized experiments from the failed evidence. Test a rejected geometry candidate together with a rejected pose hypothesis when eligible. The baseline stays unchanged during this branch. Evaluate the whole recording again, including all prior stages, then promote or roll back. Stored assets, phases, coverage, successful events and numerical witnesses protect the earlier solution.
8. Freeze selected physical settings and the F0 registration rule before test actions. With three training episodes, independent experts propose hypotheses and one master checks shared candidates against all three. A single expert serves as its own master for one shot. The held-out action is played once per registered split. No test feedback goes to modeling or selection. Calibration roles see only their own assigned recording evidence.

## Inspect a run

| Location | Content |
|---|---|
| report/index.html | Offline dashboard with stage cells, contact intervals, object history, solver controls and decisions |
| report/checks.csv | Machine-readable checks, edges and fixture records |
| models, agents | Authorized menus, registered support estimates, choices, role scope and model receipts |
| runs/TRIAL | Actual solver data, construction.usdc, recipe, source-bound motion and active-surface evidence |
| reviews/TRIAL | Raw and refined measurements, diagnosis, event graph, immutable scene configuration, verdict and CRF |
| diagnostics/TRIAL | Independent gravity and sliding traces, watch drape where relevant, same-clock control and refinement |
| decisions | Candidate, incumbent, measured changes, protected regressions and rollback decision |
| selected | Reconstructible per-recording choices bound to the episode and the recorded command hash |
| freeze.json, testing-started.json | Shared world, training receipts and frozen test jobs |

When a physical job is reused, read the row's run field for the actual solver directory. An optional --reuse-physics flag on development repairs accepts a complete prior repair study. It checks episode, pinned inputs, physical implementation, settings, immutable arrays and solver traces. It re-extracts measurements and evaluates every new review. It never applies to held-out trials. Keep the freeze digest externally and use --expect with a deep audit. A signed receipt identifies the stored data. It does not constitute a new measurement.

Only currently registered adapters for Tasks 05, 17 and 39 implement the full path. New tasks need instance IDs, camera landmarks or other source observations, the physical builder, fixture grouping, measurement and interaction semantics, video and clock registration, and positive and negative controls.

## Version 13.1 and cold starts

The first v13 integration exposed a practical failure mode on the three press training recordings. A contact correction of a fraction of a millimeter cannot bridge a gap of several millimeters. Version 13.1 adds one role-local bootstrap experiment before the budgeted feedback turns when at least 60 percent of observed press windows have a simulated peak below 0.5 mm. Setting the intervention budget to zero disables the bootstrap.

The broad search sweeps measured finger hulls through every training press and estimates clearance using the v11 cap approximation. It screens one common tabletop height and shared button XY residuals against the station limits, the spatially checked camera observations and the trigger, travel and release margins. The fixed geometric screening priors were originally developed with these recordings. Stage labels, switch thresholds, the original source motion, the simulation sampling rate and the underlying physical model stay unchanged. Full physics and the same regression checks decide whether the proposal survives. The separate local search then handles smaller adjustments. The search cannot be invoked from a held-out test.

Three-shot roles see only their own authorized calibration episodes. The master materializes its shared calibration and reset policy on each assigned recording and checks that the policy reproduces the physically tested configurations before it freezes. Conditional millimeter errors depend on the effective camera and plane hypothesis. A validated plane fit does not recover all physical extrinsics or prove exact object pose.

Historical 13.0 audits load the original archived policy files and verify the original signatures. Old study folders remain separate from newer runs. The fixed replay validates the exported command hash. To check the selected scene at 240, 480 and 960 Hz on press tasks, add --convergence 4.

## Playback and review

Use a fresh output directory. Run the first command with the Isaac interpreter and the second with the controller interpreter. The viewer selects the first model by default. Use --id to request a particular verified trial. The camera tracks are for inspection. The original numeric evidence remains authoritative.

    "$ISAAC_PYTHON" -m tools.v13_movie outputs/watch13 outputs/render13 --gpu 1
    python -m tools.v13_compare outputs/render13 outputs/comparison13.mp4

The compositor uses the v11 camera cuts for the four review recordings. Verify recording-specific cuts before using it on additional episodes. Do not publish playback assets without the appropriate permissions.

## Version 13.2 and rollback recovery

Reaching more targets is insufficient if a previously stationary object moves, a pressure window regresses or the finer numerical control becomes unstable. If an initial broad support search improves the interaction count but loses a protected check, retry the common height correction at 80 percent. A second eligible retry at 60 percent is allowed when the same problem persists. Keep the first-view XY hypotheses, the physical coefficients and all original action samples fixed. Check each candidate against every applicable F0 observation before simulation. Each accepted candidate must outperform the retained incumbent and preserve its verified checks across the entire assigned training panel.

These bounded startup attempts precede the requested feedback rounds. The budget counts agent or policy interventions per role, not total physics jobs. Baselines, initial reach search, cross-replays, full-panel restarts, unit fixtures and the numerical second run are additional work. Budget zero skips the startup search as well. A frozen test receives no feedback attempts. The same cohort has been used for development, so repeated test-panel runs are integration regressions rather than a fresh generalization claim.

The 13.0 and 13.1 controllers remain in v13/archive alongside the original v12 command entry script. The study audit command recognizes their manifests and checks their original pinned source versions. Select a fresh output directory for a new protocol. The output package keeps a separate audit for each experiment, including unsuccessful variants. It excludes credentials, CLI session keys, raw sensor files and third-party simulation geometry.
