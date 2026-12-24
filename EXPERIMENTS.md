# An experiment runner for the Codex Real2Sim workflow

The Codex Harness remains the authoring interface. An agent can still build a new task adapter using the replay skill. Once an adapter exists, the Python runner can change a controlled set of inputs, freeze the candidates, run trusted physics and measure outcomes without a language model. This release supports live controlled experiments on Task 17 episode 170 and Task 20 episode 238. It does not automate discovery of a new task's object semantics.

## Start with the evidence

From this directory, use a new output name for each run. The archive demo only needs Python 3.11 or newer.

    python pipeline.py experiment demo --out outputs/crf-demo
    python tools/check_weights.py outputs/crf-demo/report/results.json --out outputs/crf-demo/report/pairs.csv

Open **outputs/crf-demo/report/index.html** in a browser. The file works offline. The report has a case filter, a failure filter and expandable stages. Check the two middle-button presses in the stiffer run. In the raw run, inspect the base drift. In the adapter case, inspect drag, turn, seating and withdrawal. The HTML summarizes the tests. Use **results.json** for full reference provenance, tolerances, missing checks, signed time offsets and substep insertion diagnostics. **runs.csv** gives one row per attempt. **summary.csv** gives equal-weight case means after averaging repeats.

The demo recomputes all scores from compact observations in examples/experiment. It does not launch a simulator. The compact observations were extracted from solver logs and USD on the development server. They are useful for regression tests. An observation file supplied by the generator is not admissible evidence for a benchmark.

## Run a controlled experiment

1. Start from the environment described in the README. Use the original robot model and pinned SDK wheel. For a fresh portable checkout, run the setup below. Existing full project workspaces with the original inputs can skip preparation.

       python tools/prepare17.py --i2rt /path/to/i2rt --sdk-wheel /path/to/se3labs-0.0.4-py3-none-any.whl --with-wire

   The flag also stages a numerical Task 20 input for the experiment worker. No video or reference object trajectory is needed to run this worker. The source checkout can use the full local observations including velocity and effort. Portable observations select follower state, command and timestamp with identical values. Keep all compared conditions on the same input version.

2. Activate the configured Isaac Sim 5.0 environment and set ISAAC_PYTHON to that environment's Python. The controller needs NumPy. The worker needs the Isaac runtime and the dependencies of the original adapters.

       export ISAAC_PYTHON="$(command -v python)"
       python pipeline.py experiment generate examples/experiment/paired.json --out outputs/pair
       python pipeline.py experiment verify --run outputs/pair --gpu 0
       python tools/check_weights.py outputs/pair/report/results.json --out outputs/pair/report/pairs.csv

   Save the SHA-256 printed by generate in an independent log. Pass it to verify with --expect for a stronger integrity check. Or use a single command on a development machine.

       python experiment.py run examples/experiment/press.json --out outputs/press-only --gpu 0

3. Inspect the manifest before interpreting results. **protocol.json** locks cases, conditions, repetitions, budgets and input hashes. **jobs/** contains public workspaces, call logs and one frozen JSON candidate per successful generation. **freeze.json** binds the candidate hashes to the protocol. **verification/** contains fresh solver traces, construction USD, measured observations and logs. A fresh worker process handles each case. Every candidate starts a new world. Worker outputs never feed generation. No camera rendering or training is required. Existing replay and rendering commands remain available.

4. Run the tests with **python -m unittest discover -s tests -v**. The tests use a local subprocess double for the CLI. To run structural fault injection in a Python environment with NumPy and OpenUSD Python bindings, use the following command. It modifies temporary USD copies only and reuses the stored motion evidence to isolate structural checks.

       python tools/check_scene_gate.py outputs/pair/verification/17-170-adapted-001/construction.usdc

By default an experiment returns 0 when the procedure ran, even when a designed negative control fails acceptance. A generation, measurement or process error returns 1. Use --strict on demo, score, verify or run to also return 2 on criterion failures. A case process timeout invalidates that batch. Missing jobs are never omitted. A fresh output directory is required for a retry.

## Use the Codex Harness

Preview the exact public inputs without model calls, simulator startup or the external asset bundle.

    python experiment.py prepare examples/experiment/harness.json --out outputs/preview

The plan requests six internal conditions. The vanilla, skill-only, tools-only and combined one-pass conditions have one CLI call each. The remaining conditions use three fixed calls or stop at the first valid contract within three calls. Each call starts a new ephemeral CLI session with the last valid proposal and public contract feedback when available. The stop rule concerns schema validity only. It makes no statement about convergence of physics. The skill packet contains general method instructions. The optional tool checks parameter bounds and computes isolated spring or sliding-force diagnostics. Both are deliberately independent of the private scoring rules. All conditions retain normal Codex shell capabilities.

To make metered calls, select a model available to the local Codex CLI. This sends public packet content to the configured model provider. One repetition of the example can invoke the CLI up to ten times. The CLI must support exec, JSONL events, workspace-write, ephemeral sessions, skip-git-repo-check and ignore-user-config. Authentication still comes from the local Codex configuration directory.

    python experiment.py generate examples/experiment/harness.json --out outputs/harness --model MODEL_ID --allow-codex
    python experiment.py verify --run outputs/harness --gpu 0

A plan may record cli-default for exploration. Pin a model and record the provider version externally for a formal experiment. The runner records the CLI version, prompt, calls, wall time, tool events, cached tokens and input plus output tokens. The wall timeout is enforced on each CLI process group using the remaining job budget. Usage is available after a call finishes. An overrun disqualifies the candidate and blocks further calls. This is not an in-flight billing cap. Missing usage also fails a call. Repeats have unique IDs. The runner does not assume the service exposes a deterministic model seed.

The public contract accepts **params** and **offsets_mm** only. It permits bounded estimates for unknown physics and initial XY offsets per body or connected assembly. It forbids action edits, scripts, switch thresholds, collision geometry changes and object pose sequences. Official source assets remain pinned. This tests parameter identification on existing adapters. The nominal layouts, adapter recipes and baseline physics already reflect development on these episodes. This harness plan is unsuitable for measuring blind reconstruction from scratch.

Generation and verification are separate operations. Public packets use a file allowlist. Hash checks detect changes. A workspace-write sandbox limits writes and does not guarantee that a process cannot read neighboring project files, prior skill memory or inherited data. For a blind study use an isolated generation account or host with only the public packets and an external, immutable evaluator. This version is a local development runner. No untrusted candidate code is executed in the worker.

## Contact–Response Fidelity v1

CRF-v1 is a proposed internal diagnostic. We have not validated these weights against hardware, a held-out split or human rankings. It measures agreement on declared evidence, including engineering constraints. It is not a probability of physical correctness.

For an episode, let A be model agreement, P protection of non-targets and physical invariants, and H terminal task agreement. Each is a mean over its declared checks. Let C and R be contact and response scores for each declared stage. G is zero when a required structural gate fails and one otherwise.

    I   = mean over stages of (C_s * R_s)
    CRF = 100 * G * (0.20 A + 0.55 I + 0.15 P + 0.10 H)

An episode passes only with complete required evidence, every mandatory check satisfied and CRF at least 80. These numbers are initial engineering choices. A high CRF can accompany a failed episode. Keep the score and decision together. Rank experiments by reporting both the pass fraction and CRF, plus the number of attempts and execution failures. Do not tune weights per run.

- **Contact.** For a labelled pair, sort event times and match one-to-one within the declared time tolerance. F1 is twice the match count divided by the total number of reference and simulated events. Multiply F1 by mean timing quality on matches. An explicit negative probe earns one for an observed empty set and zero for unexpected contacts. An absent event list is missing evidence. Only declared contact scopes are evaluated.
- **Response.** Use a mean of declared motion, angle, trigger, retention or state checks within a stage. Multiplication means that a matching final pose without the required contact earns zero interaction credit for that stage. Partial pair matches earn partial credit. This measures temporal consistency and does not prove causality.
- **Continuous errors.** For error e and positive half-credit scale t, use 1 / (1 + (e/t)^2). Angle differences wrap at 180 degrees. For an upper or lower bound e is the excess beyond the allowed interval. Crossing a mandatory bound fails acceptance immediately. Exact counts, booleans and ordered sequences use equality.
- **Motion.** Subtract the initial position from the final one in each trajectory over matched anchors. Compare the displacement vectors with Euclidean error. When reference motion exceeds the declared noise floor, give vector quality 70 percent and direction quality 30 percent. Direction error is the angle between the vectors. A stationary prediction for a moving reference earns zero direction credit. If the reference is too short to define a direction reliably, only vector error is scored. The Task 20 displacement tolerances are 25 mm and 20 degrees with an 8 mm direction noise floor. Its yaw tolerance is 7 degrees. Plugs use a 35 mm XY scale.
- **Evidence.** Missing required values receive zero credit and block acceptance. The denominator remains fixed. Coverage is the fraction of expected check values and stage contact lists present. It does not measure how much of the full scene is instrumented. Unknown real quantities are left out of the protocol before running any candidate.
- **Controls.** Peak and RMS TCP translation, peak rotation, opening change and command edit fraction are reported against follower kinematics. These diagnostics have no positive weight. Compare physics only for identical command hashes, robot observations and control mode. Report raw commands, follower targets, corrected actions and interventions separately. The published score never substitutes for this check.

### What is actually measured

| Case | Evidence in the reference | Measurements from the simulator | Limitations |
|---|---|---|---|
| 17/170 | Task counts, wrist contact, calibrated follower effort peaks | USD hull size, colliders, slider limits, pad impulses at 240 Hz, strokes, sequence, drift, tilt, reset | Effort peaks are timing proxies. The 2.7 mm trigger and 0.8 mm release thresholds are engineering assumptions. There is no measured cap displacement target. |
| 20/238 | Sparse overhead XY and yaw anchors, wrist and grip windows, target outlet | Dynamic body and cable topology, slot and blade geometry, contact probes, lift, handover, seated depth, wall overlap, yaw, retention and final motion | Depth inside the outlet is unobserved. Retention and wall checks are geometric guards. Sparse XY anchors do not give 3D ground truth. |

Task 17 merges pad impulses above 1e-6 with gaps up to 50 ms, then compares impulse centroids with effort-peak frames within three video frames. It also checks unexpected events outside the press windows. The score stops at the last recorded frame, excluding the extra home motion. Task 20 compares binary presence of declared contacts in fixed video windows. Its stored midpoints label windows, not exact contact times. The seat probe includes adapter-to-strip contact inferred from insertion. Only bilateral hand contact counts as an adapter grasp. The twist audit begins at two-pin entry and checks the remaining substeps, including simultaneous contact with the four passive leaves. Neither case claims exact real force ground truth.

### Extend or re-extract

For a new task, start with a separately reviewed reference from a successful recording. Label object pairs, positive and negative contact windows, displacement anchors, tolerances, goals and constraints. Define a trusted extractor from solver outputs, then test missing data, swapped directions, false contact, non-contact, duplicate events, disabled shapes and changes to dynamics. Version any change to the measurement plan. Use the existing JSON cases as templates.

    python experiment.py score examples/experiment/20-238/reference.json examples/experiment/20-238/adapted.json --out outputs/one --strict

A full reconstruction adapter needs a worker branch, observation pin, public parameter schema and task registration in addition to these files. In a configured full workspace with OpenUSD, NumPy, SciPy and the original assets, refresh numerical fixtures into a new directory with the following command.

    python -m experiments.archive --press outputs/press17_170 --wire outputs/wire20b_238 --out outputs/reextracted

The public release excludes the original full multirun logs. Use the original full workspace for that command. Never overwrite historical reference files during a study.

## Interpreting the development results

| Condition | 17/170 CRF | 20/238 CRF | Interpretation |
|---|---:|---:|---|
| Raw operator actions | 97.46, fail | 37.70, fail | Distinct action source |
| Follower targets | 40.00, fail | 43.81, fail | Distinct action source |
| Adapted controls | 99.09, pass | 90.24, pass | Same controls as the higher-stiffness row |
| Higher stiffness | 72.14, fail | 66.49, fail | Only panel stiffness or cable bend stiffness changed |
| Skip intervention | 83.10, fail | 55.00, fail | Divergence from the original is expected after changing the action |

The panel stiffness increases from 1050 to 3150 N/m. Five pad contacts remain, yet the first two presses fail. In Task 20 the cable bend stiffness setting increases from 0.36 to 0.72. The strip endpoint error rises from 5.61 to 103.04 mm. The terminal holding check fails. The adapted TCP peak deviations from measured follower FK are 11.00 and 106.27 mm respectively. The latter is a substantial control change.

The paired analysis enumerates 84 strictly positive four-part weights in increments of 0.1 summing to one. It holds all checks, subweights and tolerances fixed. Both pairs keep the same ordering. In these examples the nominal run already weakly dominates every component. The sensitivity check does not identify optimal weights or establish statistical significance. There is only one demonstration per task. These are internal development regressions, not a comparison of Codex variants. A generalization study would freeze task-shared parameters and evaluate independent demonstrations or independently recorded interventions without fitting their future outcomes.
