# EvidenceReplay 15.2 · Shared physical repair

The modeling unit is one owner. The Python backend runs by default. A single owner can request several numerical workers for the same search. Each worker accepts a typed reset, a registered passive pressure law and the immutable recording. The optional panel controller remains available through explicit larger shot counts. No model call is required on the deterministic path.

## Commands

Use a fresh output directory for every independent run. Keep the original project, registered source packets, local dataset mirror, official SDK wheel, I2RT assets, adjacent mug project and Isaac Python installation available. Set ISAAC_PYTHON if the local activation script is missing. The source update is an overlay for that workstation.

    python pipeline.py --task 5 --episode 99 --budget 2 --gpu 1 --out outputs/new-rack
    python pipeline.py study repair --task 39 --episode 487 --budget 2 --gpu 1 --usd --out outputs/new-sort
    python pipeline.py study repair --task 17 --episode 159 --budget 2 --gpu 1 --usd --out outputs/new-press
    python pipeline.py study audit --deep --out outputs/new-press
    python pipeline.py study report --out outputs/new-press
    python pipeline.py study lessons outputs/new-rack outputs/new-sort outputs/new-press --out outputs/recurrence.json

For a fixed reproduction, pass the exact JSON file under the selected directory from that experiment. Use --require-pass to return a nonzero status on a provisional study. The short form accepts --strict. A successful command only confirms that the controller finished. The FINAL line and report contain the actual scientific verdict.

    python pipeline.py study replay --task 17 --episode 159 --configuration outputs/new-press/selected/expert-1-r01-ep159.json --out outputs/check-press --gpu 1 --usd
    python pipeline.py study plan --task 17
    python pipeline.py study plan --task 17 --shots 3
    python pipeline.py study repair --v14 --task 17 --episode 159 --out outputs/previous

The default one-shot panel calibrates only its assigned episode and freezes the inferred rule before any test solve. An explicit episode limits the experiment to that one recording. A separate Codex backend can select from the authorized menu by explicit request. Prior studies retain the historical entry path. An earlier protocol's audit checks the archive pin and the original policy.

## Protect the observed reset

A transfer hypothesis can bring a gripper closer while moving an already correct object outside the camera limits. The Python controller records that conflict before it schedules a full trial. Every proposed transfer preserves the registered support, shape, material bounds and the single initial transform per object. The controller can also try one local initial transform with the original table and unchanged material.

For each proposed height, the projection uses overhead center, angular and feature residuals. It checks 17 fractions along the shortest yaw arc from a registered reset to the proposal. The 0.985 margin is a search heuristic inside the existing camera tolerances. It has no role in scoring. An unobserved axis stays at the reference orientation. Wrist landmarks supply an independent veto. A newly missing check, a lost pass or an unknown turning into a failure blocks the proposal. Previously unresolved failures can remain and are visible in the report. The controller uses the same identities to check the isolated settled frame for every family, including buttons. A rejection here saves the cost of a full trial. A pass here only grants permission to try the candidate.

The original version is available with --v15-0. Use a separate directory when comparing revisions. An optional --reuse-physics PATH on a development repair accepts a matching calibration solve and its probe traces after the registered source, implementation, environment, recipe and file receipts match. All candidate generation, checks, scoring and decisions run again. Only calibration jobs qualify. An imported trace is recorded in the corresponding receipt.

    python pipeline.py study repair --task 5 --episode 99 --budget 2 --gpu 1 --usd --out outputs/guarded-rack
    python pipeline.py study audit --out outputs/guarded-rack --deep --expect "$(sha256sum outputs/guarded-rack/freeze.json | cut -d' ' -f1)"

Use a previously saved digest for an independent integrity check. A digest computed at audit time only identifies the current snapshot.

## Retry after settling

If every isolated candidate loses reset evidence, the manager checks whether any isolated candidate passed the initial gate and lost its overhead center after gravity and contact settled the scene. It compares the initial evidence against nominal initial evidence and settled measurements against nominal settled measurements. Only a newly lost observation can trigger this retry.

Let r be the signed XY displacement of the settled center from the overhead ray at the measured landmark height. Let m be the larger of the overhead pixel and XY residuals divided by their registered limits. Choose the smallest positive sixteenth a such that (1 − a) m is at most 0.9. Propose initial XY minus a times r. The reserve and step grid are search choices. Reject missing or inconsistent residuals, corrections over the registered XY limit and any reset outside prior bounds. Leave yaw, height, geometry, material and robot samples unchanged. Run the entire candidate in a fresh isolated cell. Every candidate must preserve the earlier initial and settled evidence and reproduce the isolated pose trace before promotion. An unknown observation remains unresolved.

Allow one correction per blocked candidate. Stop once enough candidates have survived to fill the declared intervention budget. Retest all stages and solver controls. Inspect models/OWNER/recovery.json for the source residual, signed shifts, independent readback and rejection reasons. The same operator is available for all registered scenes. It is inactive if an isolated finalist already protects the reset.

With explicit --reuse-physics, a matching imported baseline also permits reuse of unchanged coarse transfer screens from a frozen 15.1 or 15.2 repair on the same recording. Each input order, measured command signature, parameter vector and physical trace receipt must match. Every isolation and retry screen runs again. Full physical solves may be reused only under the existing exact-environment rule. Use --v15-1 to reproduce the previous reset guard.

## Closed loop

1. Validate the observation, material and sensor ledger. The complete measured follower state is the only motion driver. Keep 30 Hz knots identical. Interpolate in joint space and apply forward kinematics at the registered solver frequency. No force estimates or action targets rewrite those knots.
2. Compile a source inventory with a contact role and a persistent object identity. Read the SDK triangle surfaces and the YAM robot models. Check every active part against its expected source recipe. Compare actual PhysX surfaces with the official reference. A successful load alone supplies insufficient evidence.
3. Fit the desk and wrist plane from F0 measurements. Keep camera validation separate from the physical trial. Use the first eligible closure per asset for initial registration. Regrasping after a miss or an earlier manipulation cannot initialize a second copy of that object. All subsequent actions start from the preceding solver state.
4. Generate deterministic candidates within the registered pose and material bounds. The same reset transforms and pressure law hold for the entire recording. A pressure event uses peak travel and inter-event release. A transfer uses measured aperture, a local shell section where applicable, vertical rise, hand-relative slip, release and collateral motion. Endpoint and carry tests cover repeated actions on the same object. The screening loss ranks physical experiments and has no role in CRF.
5. Test the proposals in parallel physical cells. Pool compatible **initial** poses by persistent object identity and rerun complete candidates. A large displacement can trigger a wider search for an affected object. Mixed-material snapshots, per-event teleports, forced contacts and changes to the recorded arm are outside the operator interface.
6. Run every shortlisted candidate alone in the original coordinates. Rank again with the isolated solve. A small difference in a batched cell's world coordinates can change a later impact. The complete logged solve must then exactly reproduce every recorded-frame pose of the isolated finalist. A one-element mismatch stops promotion. The screening check is additional to the original independent same-clock, finer-clock and fixture controls.
7. Recompute the contact graph, every event and bystander window, registered CRF and the protection ledger. Preserve failures, unknown observations and rejected attempts. Prefer a candidate only after the independent promotion checks. Never fit to held-out labels. A transfer to a new action requires separate testing.
8. Freeze the evidence, selected configuration and decisions. Use the deep audit to re-extract measurements from the stored traces. A changed program or altered input requires a new study directory.

## Shared operators and remaining adapter roles

| Module | Reusable operation | Evidence or limitation |
|---|---|---|
| v15/windows.py | One vocabulary for closure, transport, miss, release, repeated contact and actuation. Preserve command, velocity and effort summaries separately from state. | Acquisition windows and intended target parts come from registered annotations. |
| v15/geometry.py | Source clipping, cavity detection from surface rays, inscribed convex reduction, vendor triangle pads, checked kinematic mass import and passive pad material. | SDK component identities, support axes and shape families still require an adapter. |
| v15/cooking.py | Test deterministic reduction choices against PhysX support and source extent. | A checked-in plan is keyed by vertex content. The analog watch housing uses a six-slab partition to satisfy the separate section checks. |
| v15/audit.py | Validate actual counts, exact mesh submissions, shape types, runtime finger raycasts, active bodies, materials and provenance. | A passing geometry check describes the registered engineering tolerances. It does not estimate unknown real friction. |
| v15/search.py | Use FK and calibrated F0 evidence for reset hypotheses. Couple all attempts on one object. Score transport, orientation drift, release, retention and bystanders. | The press adapter reuses its travel and stability search. The two grasp adapters share the same closure and transport mechanism. |
| v15/screen.py and v15/runner.py | Two rounds of calibration-only search, independent re-ranking, logged trajectory identity and rollback. | The budget limits final interventions. Candidate screens and the nominal baseline are additional. |
| v15/adapters.py and v15/contact_mug.py | Read true triangle contacts and aggregate compound colliders by physical part. | The raw point clock, goal thresholds, bilateral checks and all existing event rules are retained. |
| v15/guarded/registration.py | Project proposed transforms into camera support. Check retained landmarks, missing evidence and static pose constraints. | Wrist residuals can block admission. They never drive the projection. |
| v15/guarded/manager.py | Add localized reset proposals. Validate frame zero and post-settling across all calibrated families. | The later full-trajectory checks can still roll a candidate back. |
| v15/settle/operator.py | Calculate a bounded initial XY correction from an isolated settled landmark. | Requires a new failure with a measured overhead center. No camera-only assertion can promote it. |
| v15/settle/manager.py | Repeat a rejected reset in isolation, with one trial per blocked candidate and the original promotion checks. | This fallback is restricted to the one assigned calibration recording. |
| tools/v15_review.py | Compare two frozen calibrations for one recording and distinguish retained results from rejected trials. | Require the same episode, command digest, object identities and event windows. Show both budgets. |

The optional pad response uses a common material on four kinematic fingers. Stiffness is a registered multiplier of the underlying pad spring constant. Damping follows the critical-damping formula with the prescribed finger mass. The underlying PhysX solver computes all object impulses. These are engineering hypotheses. They do not identify measured material parameters or generate new robot actions.

## Audit locations

- models/OWNER/measurements.json records the sensor summaries and typed attempts.
- proposals and screen retain candidate definitions, physical measurements and the independent checks.
- proposals/OWNER-*-registration.json records raw transfer proposals, projection repairs, duplicates, bank limits and independent vetoes. models/OWNER/registration.json records each isolated initial and settled pose decision.
- models/OWNER/isolation.json records the batch-to-isolated ranking changes.
- feedback/*-consistency.json records exact frame equality for each logged finalist.
- reviews/TRIAL/quality.json and graph.json retain all failures and unknown observations.
- decisions explains every promotion or rollback. selected contains the retained scene, which may still be provisional.
- runs/TRIAL/construction.usdc contains the physical world. replay.usdc, when exported, is the solved visual timeline. The Python adapter is required to drive the physical scene and normalize imported mass properties.

## Reproducible comparisons

    python -m tools.v15_review --pair outputs/previous outputs/new-press --out outputs/comparison
    python -m unittest discover -s tests -v

For a full-rate RTX comparison, use the Isaac interpreter for the capture. The compositor validates identity against the current snapshot. Reusing existing renders requires the same solved USD hash and exact equality of recorded arrays, robot transforms and substeps.

    "$ISAAC_PYTHON" -m tools.v13_movie outputs/new-press outputs/rtx --gpu 1
    python -m tools.v15_compare outputs/new-press outputs/rtx outputs/composite-work outputs/compare.mp4

For a rolled-back trial, use study export --trial TRIAL_ID on its original study, pass --id TRIAL_ID to tools.v13_movie and --trial TRIAL_ID to tools.v15_compare. The video includes its decision on every frame. Keep its metrics separate from the retained scene.

Recordings used to design or debug these operators are development regressions. They cannot establish independent generalization or real-robot policy transfer.

## Repeat a cross-task regression

Use tools.v15_suite to prepare one job per verified single-recording calibration. Each job receives the task ID, episode ID, a fresh nominal reset and an intervention budget. No fitted values are copied into a new job. The runner executes sequentially, verifies each freeze, and prints the number of accepted environments separately from the number of completed studies.

    python -m tools.v15_suite --baseline outputs/new-rack outputs/new-sort outputs/new-press --plan --out outputs/next
    python -m tools.v15_suite --baseline outputs/new-rack outputs/new-sort outputs/new-press --run --budget 2 --gpu 1 --usd --out outputs/next --require-pass

For completed experiments, use the offline comparison on two corresponding groups. It checks the frozen calibration, measurement digests, intervention decisions and individual isolated poses. Run study audit --deep on each source to re-extract the original measurements. A plan can have a different order of episodes. Duplicate recordings or a panel with test data are rejected.

    python -m tools.v15_suite --baseline outputs/new-rack outputs/new-sort outputs/new-press --current outputs/next/task05-ep99 outputs/next/task39-ep487 outputs/next/task17-ep159 --out outputs/reset-review

Open index.html in a browser. The object motion table reports simulated excursion, rise and turn per window. An unresolved image observation remains unknown. reset-controls.csv applies one common loss-of-evidence check to each historical intervention against the nominal scene. A layout pass carries no credit for physical grasp or support. suite.json and review.json contain the machine-readable results. The suite returns status 2 under --require-pass if any retained result is provisional.

The guard checks every representable object. Single-object seeds first change one source transform. The subsequent projection can also correct a different out-of-bounds overhead landmark. Every admitted scene still has one static transform per asset. The filtered count includes duplicates and the bank limit, listed separately from independent camera vetoes.

## Locate solver sensitivity in a recording

    python -m tools.v15_divergence outputs/new-rack outputs/new-sort outputs/new-press --out first-divergence.csv

The diagnostic verifies the probe receipt, reads both physics clocks and compares synchronized poses for every body in each registered object, including strap links. It checks the reconstructed maxima against the frozen numerical report. The CSV identifies the first substep over a registered peak limit, the preceding recorded frame and the corresponding object window when available. Blank timing means neither peak limit was exceeded. A percentile limit can still fail. Each delta compares two simulations. It does not measure distance to a real object or identify the cause of the discrepancy.
