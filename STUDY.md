# v7 · Independent split study

The current independent-expert and joint-master workflow is in [FUSION.md](FUSION.md). This page describes the earlier split-level pilot.

This study measures how a shared physical model replays motion from other recordings of **RoboDojo Task 17, Press By Number**. Its main result is a failure to transfer the existing action correction. On the same seven episodes, the original leader commands reproduce all 89 observed press attempts in the simulation. The adapted commands reproduce 75. Base movement, tilt and one incomplete recording still limit full acceptance.

## Start here

Use Python 3.11 or newer with NumPy. The following command re-scores all 65 archived measurements, verifies the model choices and reproduces the summary without network access, a GPU, a model call or Isaac Sim.

    python pipeline.py study --legacy archive

Open [the offline inspector](examples/study17-pilot/report/index.html) in a browser. Choose a split, then select an episode. The inspector shows every attempt, expected and simulated contact pair, peak travel, trigger and failure. [Summary](examples/study17-pilot/report/summary.csv), [paired comparison](examples/study17-pilot/report/paired.csv), [trial ledger](examples/study17-pilot/report/trials.csv) and [press windows](examples/study17-pilot/report/stages.csv) are available separately. Use the episode as the statistical unit. Presses within an episode are correlated.

To inspect the input set without opening a study, use a fresh output directory.

    python pipeline.py study --legacy prepare --example --task 17 --out outputs/inspect17

For a full physical run, configure Isaac Sim 5.0 and the pinned local SDK and YAM assets as described in the package README. The controller and the simulator may use separate Python installations. Set ISAAC_PYTHON to the Isaac Python executable if the controller is running outside the simulator. Install the Codex CLI and sign in before asking for fresh proposals. Check that your installation supports non-interactive ephemeral sessions. This operation sends the allowed calibration summaries to three new Codex sessions and can consume model quota.

    python pipeline.py study --legacy run --task 17 --example --out outputs/study17-new --gpu 0

The example option stages verified data only. It never copies the pilot decisions unless explicitly requested. Add --same-bank to evaluate the supplemental shared candidate analysis as well. This starts a second Kit process on the selected GPU for additional calibrations. The primary run uses one warm Kit process. Use a new study directory for each experiment. The archived choices permit a no-model physical replication.

    python pipeline.py study --legacy run --task 17 --example --reuse-proposals --same-bank --out outputs/study17-repeat --gpu 0
    python pipeline.py study --legacy audit --out outputs/study17-repeat
    python -m tools.study_trace --out outputs/study17-repeat

The last command uses SciPy and USD Python bindings and reads the original 240 Hz contacts, object poses, construction USD and commands. Exact re-extraction is sensitive to library versions. The portable archive contains compact observations and configuration hashes. The full simulation traces stay in the original study directory. Audit a study from the same source tree that generated it. The portable English tree and local development tree have different inventory hashes. Treat the recorded protocol and freeze digests as independent receipts, and keep copies outside the run directory.

### Separate stages and recovery

The main entry point orchestrates calibration and test automatically. For independent review, stage the inputs, run the nominal model and inspect the three calibration requests before allowing proposals.

    python pipeline.py study --legacy issue --example --task 17 --out outputs/study17-manual --gpu 0
    python pipeline.py study --legacy fit --out outputs/study17-manual --backend codex --gpu 0
    python -c 'import json; print(json.load(open("outputs/study17-manual/freeze-receipt.json"))["sha256"])'

After saving the receipt, run the following with its value in the FREEZE environment variable.

    python pipeline.py study --legacy test --out outputs/study17-manual --expect "$FREEZE" --gpu 0
    python pipeline.py study --legacy audit --out outputs/study17-manual --expect "$FREEZE"

If a CLI fails before sealing proposals, inspect the attempt records under author/k*/ and resume with fit. The controller can reuse already validated responses. With --backend exchange it expects a reviewed model.json for each issued request. Keep supplied JSON runs separate from fresh-agent results. After test start, a second test invocation is rejected. If reporting fails after all stage receipts are written, use study report on the original directory to regenerate the report in a fresh folder. Never silently retry a failed test on a changed model.

### Trace the Python control flow

| Stage | Python responsibility | Modeler access |
|---|---|---|
| Select | multidemo/sampling.py allocates 10 given recorded lengths and a seed. It records the dataset revision and exclusions. | None |
| Prepare | multidemo/press_data.py verifies robot signals, registers the initial scene and derives independent reference windows. | None |
| Register and observe | multidemo/controller.py pins code, inputs and assets, then launches a nominal PhysX run on the three calibration episodes. | Each session receives just its own nominal measurements and allowed bounds. |
| Propose | multidemo/author.py issues three calibration requests. The driver uses separate ephemeral read-only CLI sessions, unique working directories and no resume or fork. | The modeler explains a physical hypothesis and returns three task-shared parameter dictionaries. |
| Validate and select | multidemo/contract.py rejects unknown keys or values outside the search range. Each candidate runs on every in-split calibration episode. | No per-episode action changes, geometry edits, switch labels or scoring changes. |
| Freeze and evaluate | multidemo/physx.py builds a separate world for each replay. The verifier reads reference events after solving. Python seals all three winners before starting the primary tests. | No test-driven editing. |
| Audit | tools/study_report.py verifies artifacts, scores and command identity. tools/study_trace.py re-extracts raw measurements. | No language model judge. |

This is a bounded model identification experiment for an existing task adapter. The earlier Task 17 implementation supplies the mechanism, robot calibration, collision construction and command adapter. Codex chooses physical hypotheses and candidate values in one round after observing baseline failures. The Python driver handles budget, integrity, execution and verification. The sessions do not write arbitrary simulator code. Extending the system to a new mechanism still involves agent or human implementation, documented evidence and reviews.

The input boundary is enforced through compact per-split requests, fresh sessions, a no-tools instruction and checking each recorded response. This provides a process audit. It does not provide a security boundary against adversarial processes with filesystem access or prove that episodes were unseen in model pretraining. Successful attempts have distinct session digests. The pilot retried all three launches after an initial host configuration directory error, before any model thread started. The CLI default model was used. Token and elapsed-time receipts are in the results JSON.

## Sampling and protocol

The revision is 648c6ea4ef64a3434be402fd9b149199053c3270 of [real-robodojo-teleop-500](https://huggingface.co/datasets/se3labs/real-robodojo-teleop-500). The seed is 20261223. Previously used Task 17 demonstrations 170, 180 and 197 are excluded. The selector sorts by frame count, divides into thirds and ranks each third using a digest of seed, task and episode. The fixed cycle starts with middle, short and long. The [allocation](examples/study17/allocation.json) includes proposed panels for all ten families. Only Task 17 has completed the nested protocol. The remaining panels need an exclusion audit and appropriate adapters before use.

| Calibration budget | Calibration IDs | Held out | Additional tests beyond the common seven |
|---|---|---|---|
| 3, primary | 161, 159, 173 | 7 | None |
| 2 | 161, 159 | 8 | 173 |
| 1 | 161 | 9 | 159, 173 |

The seven shared IDs in evaluation order are 171, 196, 157, 192, 191, 164 and 167. Some episodes change role between splits. A session never receives its own held-out rows. Use the common seven for paired comparisons. Avoid pooling the overlapping evaluations as independent demonstrations.

The unchanged nominal model and the three proposed alternatives are ranked by mandatory passes, then mean CRF, then minimum CRF, then earlier candidate index. Calibration failures cannot be hidden. New proposals can change with context and session randomness. To separate these effects from ranking on more data, the supplementary study uses the three K = 1 proposals and nominal model at every budget. The supplemental plan was sealed before opening primary tests. Its additional calibration jobs ran in parallel with the primary study. No supplemental choices used test scores. All three budgets selected the same candidate. Its seven existing results were reused once, so the shared-bank results are identical by construction.

There were 3 shared nominal replays, 18 calibration replays, 24 nested tests, 14 command controls and 6 extra shared-bank calibrations. The 65 jobs used Isaac Sim and CPU PhysX with 240 Hz integration, 30 Hz recordings and fresh scene construction. A failed solve stays in the denominator with zero score. The pilot recorded zero execution errors. The study was registered locally. This is a single-task pilot with one sample of session outputs per budget.

## How a press is verified

Cap and base hulls are derived from the pinned SE3 Labs SDK. Each base is free. Each cap has a spring-loaded prismatic joint and 5.5 mm travel. Only stiffness, damping, cap mass, base mass, cap friction and base friction are tunable. Their bounds are engineering ranges. No inferred value should be treated as a manufacturer measurement. Geometry, initial registration, timing, drive rules and the trigger and release thresholds stay fixed. Numeric markers have approximate passive stroke colliders because the SDK lacks the printed shapes. Their centers are annotated on the first overhead frame. Button centers are estimated from color masks projected onto the calibrated plane. The robot uses YAM forward kinematics, moving shell targets and compliant finger pads. Free body trajectories are computed by PhysX.

The raw preparation path needs a local dataset mirror, PyArrow, FFmpeg, SciPy, NumPy and the source manifests .local/repo.json and .local/tree.json used by experiments/new_press.py. To re-extract the registered inputs, use study prepare --dataset "$ROBO_HF" --out outputs/from-mirror. A new seed can require additional first-frame marker annotations and event review. The bundled example avoids any dependence on the mirror during simulation.

Reference attempts use peaks of follower effort J2 minus J3 at 30 Hz, a prominence of 1, separation of 13 frames, tool height below 55 mm and proximity within 45 mm of a cap. This is a timing proxy. There is no real hardware switch signal. Episode 196 has 8 observed attempts for 9 requested presses, with no evidence of the final confirmation. It remains in every test denominator. There are 124 observed attempts for 125 requested presses across the ten recordings.

The independent observer uses positive pad impulses to pair arms and caps. A simulated press crosses 2.7 mm and must return to 0.8 mm or below to re-arm. Scoring matches the target button inside each reference window. CRF-v1 weights asset checks 20%, interactions 55%, protection 15% and goal 10%. A full pass requires the threshold of 80, complete coverage, mandatory physical checks, a supported instruction and the exact requested sequence. See [the metric guide](EXPERIMENTS.md) and [one detailed reference](examples/study17/packets/171/reference.json). Engineering drift and tilt bounds need independent validation before being interpreted as real physical tolerances.

## Results

| Input and calibration | All tests, CRF | Common seven, CRF | Correct windows of 89 | Full passes on common seven |
|---|---:|---:|---:|---:|
| Adapted, 3 | 82.401 | 82.401 | 75 | 0 |
| Adapted, 2 | 83.287 | 84.395 | 77 | 0 |
| Adapted, 1 | 84.980 | 84.376 | 77 | 0 |
| Raw leader action, 3 | 97.180 | 97.180 | 89 | 2 |
| Measured follower targets, 3 | 39.777 | 39.777 | 1 | 0 |

The K = 3 model uses base mass 0.2 kg, cap mass 0.02 kg, base friction 1.85, cap friction 0.5, spring stiffness 600 N/m and damping 4.5 N·s/m. The same physics is used in all three K = 3 control streams. The raw stream uses action[t] and the measured stream uses follower state[t+1] as the next driver target. The pre-existing correction starts from that follower target and adds 60% of the excess downward leader displacement near the table, tapering between 60 and 115 mm and capped at 11 mm. Calibration candidates and nested tests share command checksums within each episode and stream.

The corrected replay had mean contact F1 of 0.971 but missed 14 trigger windows. At frame 144 in episode 171, the right pad contacted the correct middle cap near the measured peak, yet the simulated peak travel was only 1.85 mm. In the raw-action control the observed sequence matched on all seven. Episodes 157 and 191 passed. Episodes 171, 192, 164 and 167 exceeded the base drift limit, and three of them also exceeded the tilt limit. Episode 196 passed the physical checks against observed events but lacked the final instruction evidence. The raw control also has a larger mean per-episode TCP RMS deviation from the follower, 19.47 mm versus 3.36 mm for adapted replay.

These results do not establish a benefit from adding calibration episodes, identify true hardware parameters or demonstrate policy transfer. The raw action control is a prespecified diagnostic. The primary outcome remains the frozen adapted replay. A follow-up should choose any command mapping using calibration data alone, recheck physical tolerances and reserve fresh episodes for confirmation.

## Visual evidence

The original run retains the physical construction USD, substep arrays and per-episode logs. The seven adapted test cases also include replay.usdc for viewing. Animated inspection USD files are derived from the solved motion. Use the physical construction and solver for interactions. With the corresponding original videos and a configured Isaac environment, run these commands from the project root.

    "$ISAAC_PYTHON" -m tools.study_render --out outputs/study17-new --episode 171 --gpu 0
    python -m tools.study_compare --out outputs/study17-new --dataset "$ROBO_HF" --episode 171
    "$ISAAC_PYTHON" -m tools.study_render --out outputs/study17-new --episode 157 171 --mode direct --gpu 0
    python -m tools.study_compare --out outputs/study17-new --dataset "$ROBO_HF" --episode 157 --mode direct

Rendering uses the saved states and preserves the arm shells. The active wrist camera switches between attempts. Composition needs Pillow, FFmpeg and DejaVu Sans. Set R2S_FONTS to the directory containing the regular and bold font files if needed. The visuals directory contains the comparison MP4 and contact-frame JPEGs. The lower graph shows simulated travel. A window label summarizes its entire interval.
