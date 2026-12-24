# EvidenceReplay 14.1 | Learning from failed demonstrations

Use this guide with the existing EvidenceReplay 13 workstation checkout. The original Lab, object history, PhysX worker contract, CRF-v3.1 and protected regression checks remain in place. The automatic path has one calibration owner. Python chooses from a restricted set of experiments by default. A human or Codex can develop and review operators. The Python backend itself makes zero model calls.

## Run and inspect

Use a fresh output directory for each experiment. The controller needs the project dependencies and the dataset mirror. Set ISAAC_PYTHON to the Isaac interpreter if the adjacent RoboLab activation script is unavailable. The following are independent examples.

    python pipeline.py --task 17 --episode 159 --gpu 1 --budget 2 --out outputs/new159
    python pipeline.py study audit --deep --out outputs/new159
    python pipeline.py study report --out outputs/new159
    python pipeline.py study plan --task 17
    python pipeline.py study lessons outputs/new159 outputs/other_case --out outputs/incidents.json

The short form runs the entire supplied recording from the nominal reset and exports the selected USD. Inspect the printed FINAL status, report/index.html, feedback, proposals, decisions and the selected configuration. A zero process exit signals completed execution. Use --strict on the short form or --require-pass on the study command to require full acceptance. A fixed replay does no scene fitting.

    python pipeline.py study replay --task 17 --episode 159 --configuration outputs/new159/selected/expert-1-r01-ep159.json --out outputs/fixed159 --gpu 1 --usd

Use the actual selected file from the study. A different trial can win. For the full-rate comparison, run the existing RTX renderer with the Isaac interpreter and the compositor with the controller interpreter.

    "$ISAAC_PYTHON" -m tools.v13_movie outputs/new159 outputs/views159 --gpu 1
    python -m tools.v14_compare outputs/views159 outputs/comparison.mp4

The rendering contains an overhead pair, a wrist pair, a side view and the full arms. Wrist framing is illustrative. The camera regression uses recorded F0 measurements, never rendered pixels. The real hardware has no switch-state channel in these packets. Timing uses measured follower effort and FK. Simulated presses use the registered travel and release thresholds.

## Learn without training on the test split

1. Start each modeling case from the source registration. For each body, record source, construction, active shape, settled pose, first and repeated contacts, transfer, release, withdrawal and bystander behavior. The initial world and every variant require a continuous single-cell solve. Each solve is reset from frame zero.
2. Read calibration-only failure counts with study lessons. This checks the referenced review hashes. It excludes held-out records, duplicates and later fitted scenes. Its output is diagnostic. The controller independently regenerates the same failure categories from its own current run. No historical poses or actions are loaded into search.
3. Add a scoped operator and a negative test for a recurring failure. Record which observations justify the experiment, which variables can move and which evidence must be preserved. The failure report is an input to engineering review. Code changes are versioned and tested separately.
4. Treat failed contact measurements and missing visibility differently. Surface mismatch blocks physical identification. A failure in a repeated interaction can be caused by the previous action. Check the intervals between events as well as the events themselves. Do not fit friction to a missed closure. Pose candidates can be pooled across first contacts only when their support and physical parameters agree and there is no recorded earlier object interaction.
5. Retain the incumbent through exploratory trials. Paired pose and geometry experiments can use the two rejected proposals as parents. Every candidate must survive the original protection ledger, contact checks, strict FK verification, numerical probes and CRF. A passed stage does not authorize a scene-level pass. Keep unknowns visible.
6. After selection, freeze the physical configuration before testing. A single-episode repair has no held-out set. A full study without explicit shot counts uses one calibration owner and the remaining registered test episodes. Request the historical panel explicitly with study run --task 17 --shots 3, or use --v13 for the earlier flow. A Codex backend requires an explicit request on the new single-owner path.

## Registered changes

| Evidence from calibration | Pipeline response | Scope and limits |
| --- | --- | --- |
| Competing reset or wrist projections | Fit the tabletop depth plane, then test a fore-aft wrist adjustment against independent strips of the rear desk edge. Preserve the original correction on failed validation. | The registered worktop and cameras only. Keep 14 robot channels unchanged. |
| Large cooked-surface errors or penetration | Compare actual collision surfaces against the source before identifying material coefficients. | The pressure adapter derives shell partitions from SDK triangles. Kinematic fingers use I2RT triangles, explicit mass properties and six-direction live scene queries. Other adapters retain their registered collision constructors and can still fail these checks. |
| Successful local strokes with merged contacts | Score approach, peak load, release and inter-event gaps across every repetition. Rerun each finalist with the full impulse stream. | Pressure adapter. A batch estimates candidates. It cannot certify a solve or replace the full interaction contract. |
| One object consistently exceeds the drift limit | Expand the F0 region only for persistent drift. Recombine low-risk initial poses under one support and material hypothesis. Recheck the whole scene in isolation. | Pressure adapter at budget two or higher. Up to four batches of at most 18 hypotheses. No runtime object writes, per-press poses or time edits. |
| Static features obscured by the arms | Use separated, high-confidence patches and the original temporal coverage and displacement criteria. Preserve the old sparse and dense receipts. | No position evidence from invisible regions. The diagnostic FK exclusion bound is never a visual pass. |
| Unsuccessful neighboring-object contacts | Group failures per object, retain protected phases, prioritize registration and collision evidence, and try joint candidates where eligible. | All registered tasks. An unsuccessful repair stays in the audit trail. |

## Artifacts and limits

- construction.usdc is the interactive physics construction. The recorded robot stream is supplied by the Python adapter. replay.usdc is the solved visual timeline, which is unsuitable for action-response testing.
- The USD scene stores authored materials and shapes. The recorded-state driver, imported kinematic mass normalization, sensor ledger, cooking audit and numerical checks execute through the project code. Preserve the source checkout for reruns.
- Pressure meshes and contact times test the registered model. They do not establish true mass, friction, actuation force or real-world transfer. Engineering priors are hypotheses. Never substitute a fitted value for a missing measurement.
- If a registered file changes, preserve the interrupted run. Rerun in a new directory under a pinned program revision. Use study audit --deep to reconstruct measurements from stored traces. The independent physics controls are generated during the original experiment.
- Cross-demo regression examples are development cases. They must be separated from held-out claims for a paper. Keep any episode used for debugging out of a new independent test split.
