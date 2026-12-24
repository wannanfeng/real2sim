# Historical v8 · Independent experts and joint calibration

For the current default dispatcher see [EvidenceReplay 9](V9.md).

The Python controller runs one Codex expert for each distinct calibration episode. Each expert sees that recording alone. A one-shot run ends with that expert's own validated model. Two or more demonstrations add one master for that particular calibration set. Each master receives the eligible histories, tests competing explanations on every calibration episode in its split and proposes joint refinements. The exported result is one set of physical parameters per budget.

## Run it

From the repository root, preview the role graph without creating a session, contacting a model or starting Isaac.

    python pipeline.py study --v8 plan --example --shots 1
    python pipeline.py study --v8 plan --example --shots 3
    python pipeline.py study --v8 plan --example --shots 1 2 3

Run the CPU-only numerical audit of the two v8 studies. The separate v7 archive remains available.

    python pipeline.py study archive
    python pipeline.py study archive --legacy

Open the [joint report](examples/fusion17/joint/report/index.html) or [standalone one-shot report](examples/fusion17/single/report/index.html). In the joint report choose a budget, expand the expert evidence and then select an evaluation panel. Each expandable episode shows the actual contact pairs, travel and switch events in its windows.

For physical experiments use the pinned Task 17 assets and simulator setup in the package README. The controller uses Python 3.11 or later and NumPy. A configured Isaac Sim Python runtime, an authenticated Codex CLI with exec, JSON outputs, output schemas and explicit-ID resume, and separate locally supplied SDK and robot assets are required for fresh experiments. The pilot used Codex CLI 0.177.4 and Isaac Sim 5.0. Fresh sessions consume model quota. Only run on data approved for that model provider. A new directory protects earlier receipts.

    python pipeline.py study --v8 run --example --task 17 --shots 1 --gpu 0 --out outputs/one
    python pipeline.py study --v8 run --example --task 17 --shots 3 --gpu 0 --out outputs/three
    python pipeline.py study --v8 run --example --task 17 --shots 1 2 3 --gpu 0 --out outputs/joint

Choose one command for the desired study. A single invocation for all three budgets reuses the independent expert histories. Three separate invocations train new experts and can produce different parameters. Add --no-controls for the primary command stream alone. Add --lanes 2 to launch two Kit workers for faster physical evaluation when GPU memory permits. Each lane creates a new world for every trial. Lanes affect simulation concurrency only. The default is one. The example flag copies only the ten observation packets. A prepared directory can instead be passed via --out without --example.

| Requested budgets | Distinct expert threads | Master threads | Final model owners |
|---|---:|---:|---|
| 1 | 1 | 0 | expert-1 |
| 2 | 2 | 1 | master-2 |
| 3 | 3 | 1 | master-3 |
| 1, 2, 3 together | 3 | 2 | expert-1, master-2, master-3 |

Each thread has two turns. The Python process starts a new read-only CLI thread in an empty working directory. The first call receives only the registered evidence. The second uses the exact thread ID and returns measured simulator feedback to that same role. No parent chat, other expert or test labels are attached to the first expert request. The runner checks response shape, role scope, repeated IDs, logged tool invocations and command identity. This is a process audit. It does not prove isolation against malicious code with access to the machine. CLI transcripts and local thread IDs remain private to the execution host. Record digests and metering appear in the portable archive.

## Evidence flow

1. Register the data selection, source and asset hashes, candidate bounds, ranking rule, command mode, role graph and budget before any fitting. The ten-episode panel and recordings are the same as in the earlier pilot. Episodes 161, 159 and 173 form the ordered calibration prefix. The common test set contains 171, 196, 157, 192, 191, 164 and 167. Shorter prefixes add the remaining recordings to their own test set.
2. Build each nominal scene in PhysX. Record the source attempt, robot arm, cap, contact time, travel, trigger, local base shift, peak tilt and failures at each press. Include all three bases even if a press targets another cap. Effort peaks and tool proximity are proxies for real contact attempts. The source contains no hardware switch channel.
3. Ask each independent expert for two hypotheses. Execute each on its single recording from reset. The same expert sees the measured outcomes and revises its proposal once. Rank the three candidates and nominal. Store both positive and negative evidence in agents/expert-N/experience.json.
4. For K = 1, retain that expert's selection directly. No master prompt, master thread or transfer calibration exists for a standalone one-shot run.
5. For each K greater than one, cross-replay each distinct local winner on the K authorized episodes. Pass the per-component evidence and the full history of each included expert to its own master. An expert's failure on another calibration recording remains visible. The two-shot master cannot see the third expert or results from the third recording. The three-shot master does not receive the two-shot master's work.
6. Each master proposes two complete models. Run both across all K episodes, return per-object feedback and ask the same master for one further refinement. Evaluate that refinement everywhere in the split. Identical physical jobs on the same calibration recording are reused by exact numerical parameter identity. All eligible local winners and nominal remain candidates. No forced averaging or forced acceptance of a master proposal occurs.
7. Select one shared set by mandatory passes, mean CRF, minimum CRF and earlier proposal, in that order. Reject invalid or incomplete calibration candidates. Hash all requested models, histories, numerical evidence and session receipts before opening tests. Test commands and initial inputs are independent of the proposed parameters. Write exactly one row per planned test. A source with insufficient confirmation evidence stays in the denominator.

## Assumptions and interpretation

The current mechanism is the existing Task 17 adapter. The SDK supplies the button meshes. Their simulation uses derived convex hulls, three free bases, three spring-loaded slider caps and compliant robot pads. Numeric marker strokes are approximate. Initial marker centers were annotated at frame zero. The expert and master infer six task-shared coefficients for the base, cap and drive. These include base mass, base friction, cap mass, cap friction, stiffness and damping. The three nominally identical button assemblies share those coefficients. All six physical bodies have separate state. Any extension to different material classes requires a separate parameter contract and scene adapter.

The main v8 runs fix the unedited recorded leader action across experts, masters and tests. The joint study also evaluates adapted and measured command controls with the same largest-budget physics. The one-shot-only smoke run omits those controls. The earlier pilot informed the choice of raw actions. Its primary stream was adapted. Direct comparison with that earlier primary score mixes changes in command source and modeling. No result establishes blind generalization to fresh episodes, a causal benefit from more examples or policy transfer to hardware.

Full acceptance requires all registered guards, sufficient source evidence, the instruction sequence and CRF at least 80. Episode 196 has eight supported attempts for nine requested presses. It cannot receive full acceptance. Score identical command streams on the same seven recordings before comparing budgets. Avoid treating overlapping episodes and individual presses as independent samples. Inspect parameters at search bounds as potential signs of model mismatch. The inferred physical values are hypotheses.

## Outputs and verification

| Location in a run | Purpose |
|---|---|
| protocol.json and registration.json | Prespecified study and local checksum |
| agents/ROLE/r1 and r2 | Exact calibration inputs, structured answers and metering receipts |
| agents/ROLE/experience.json | Candidates, evidence, failure history and selected parameters |
| feedback and stages | Per-press measurements and per-trial receipts |
| freeze.json and freeze-receipt.json | Final owners, candidates, selected model and provenance |
| report/models/kN/world.json | Full shared world settings for the requested budget |
| report/models/kN/selection.json | Winner index, source trial IDs and control mode |
| report/index.html | Interactive budget, episode and contact inspection |
| report/summary.csv, ranking.csv, paired.csv, calls.csv, presses.csv | Tables for quantitative analysis |
| runs/TRIAL/construction.usdc and substeps.npz | Physical construction and 240 Hz solve evidence on the original host |
| runs/test-kN-epID/replay.usdc | Time-sampled visualization of the largest-budget primary test |

A world.json file supplies shared physics settings. The simulator still needs the registered task assets, robot adapter, initial layout, digit profile and control stream. The animation USD is for inspection. The physical environment is reconstructed for interaction.

Run the standard audit against the original project tree. The second command re-extracts contacts from raw traces and construction USD and independently regenerates the robot commands. It requires USD Python bindings, SciPy and local assets. Supply the separately recorded freeze digest with --expect when available.

    python pipeline.py study --v8 audit --out outputs/joint
    python -m tools.study_trace --out outputs/joint

The portable archive recomputes the logical graph and CRF from stored measurements. It excludes mesh assets, private CLI and runtime logs, raw recording shards and full simulator traces. Local traces provide stronger verification. Keep freeze receipts outside the run directory. The CLI refuses to run a sealed test panel again. Use study report for a new report from existing completed stages.

Use the original dataset mirror and FFmpeg for synchronized comparison videos. The default visual target is the largest requested budget. These commands assume an Isaac Python executable in ISAAC_PYTHON and the dataset root in ROBO_HF.

    "$ISAAC_PYTHON" -m tools.study_render --out outputs/joint --episode 171 192 --mode direct --gpu 0
    python -m tools.study_compare --out outputs/joint --dataset "$ROBO_HF" --episode 171 --mode direct

## Code map

- fusion/protocol.py defines the independent experts, eligibility, shared candidate bank within each fold, feedback turns and the single-shot branch.
- fusion/agents.py starts read-only CLI threads and resumes each by exact ID.
- fusion/feedback.py derives object and contact evidence from physical traces.
- fusion/engine.py enforces stage order, provenance, freezing, caching and evaluation.
- tools/fusion_driver.py exposes the workflow through pipeline.py.
- tools/fusion_report.py, fusion_viewer.py and fusion_archive.py implement the report and portable audit.
- multidemo and experiments retain the original sampling, scene, physical execution and CRF interfaces. The v7 commands remain accessible through study --legacy.

## Recorded v8 results

Both completed studies use the original leader actions. Within the combined study each independent result was reused across eligible budgets. The first expert received episode 161, the second 159 and the third 173. Masters received only their eligible prefixes. The single expert and both masters selected different spring settings.

| Budget | Final owner and candidate | Calibration passes | All test passes | Common seven passes | Common CRF | Common correct presses |
|---|---|---:|---:|---:|---:|---:|
| 1 | expert-1, second turn | 1/1 | 6/9 | 5/7 | 96.434 | 88/89 |
| 2 | master-2, second turn | 2/2 | 5/8 | 5/7 | 96.431 | 88/89 |
| 3 | master-3, first turn candidate 1 | 2/3 | 4/7 | 4/7 | 96.466 | 88/89 |

All three models missed press 4 of episode 157 and failed the source-completeness check for 196. The maximum tilt in episode 164 increased from 3.11 degrees at K = 1 and 3.53 at K = 2 to 4.19 at K = 3. The declared limit was 4.00 degrees. The master retained a model even though two triggers on calibration episode 173 remained unresolved. Raw, adapted and measured controls on the highest-budget settings passed 4, 0 and 0 of the seven respectively. This result does not show a benefit from additional shots.

The inferred base mass of 0.400 kg and base friction coefficient of 2.0 reached their search limits in all three models. Treat them as boundary estimates. They may compensate for registration or contact-model error. The observed motion is insufficient to identify both uniquely. The world exports preserve the chosen parameters and the ranking table includes alternatives.

The independent one-shot-only execution used one fresh CLI thread and resumed the identical ID on its second turn. It ran four calibration solves and nine tests. It also passed 6/9 tests, including 5/7 on the common recordings. Its best calibration candidate produced the intended 13 triggers but failed on drift and tilt. This shows proposal variability. Use the combined study for comparisons across K. A winner denotes the best measured candidate within budget even when no candidate passed every guard.

The combined study used 33 calibration and 38 evaluation solves. Independent trace extraction verified all 71, plus all 13 from the standalone check. An earlier temporary controller stopped before recording any accepted model proposals or opening tests. Its three nominal solves were repeated under the final protocol and excluded from the completed-study totals. The local failed attempt log is retained separately.

The combined freeze SHA-256 is 56022194fd5511a3aeabb2afe5ed9c6163c86a85895bbcfd70ada4045654d463. The standalone freeze SHA-256 is e73fbb6507754c5e714c92aca87bf538b199f6a0d82cc156ddaf29a2788d4e4d.
