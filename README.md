# Real2Sim

## AutoReal2Sim · Public command replay

Start in [**public_replay/**](public_replay/README.md) to reconstruct tabletop scenes in Isaac Sim 5 from public YAM teleoperation recordings. The runner preserves all 14 action channels at 30 Hz. PhysX computes arm and object motion at 600 Hz. An optional Codex session can propose changes to the initial scene between full runs.

[Setup and replay](public_replay/README.md) · [Results and failure cases](public_replay/RESULTS.md) · [Evaluation and CRF](public_replay/EVALUATION.md) · [Modeling skill](public_replay/skill/SKILL.md) · [Source notices](NOTICES.md)

The selected mug, button and sorting demonstrations passed the local checks. With shared switch parameters, three calibration recordings and four of seven additional recordings passed. These are development results.

Run the CPU checks from the repository root after installing the [Python dependencies](public_replay/README.md#run-the-selected-scenes).

~~~bash
cd public_replay
python -m unittest discover -s tests -v
~~~

## Archived workflow · EvidenceReplay 16.2

**EvidenceReplay 16.2** reconstructs tabletop interactions from bimanual teleoperation. It keeps every measured arm joint and gripper sample on the original 30 Hz clock. Kinematic robot links contact free PhysX bodies. The search can change a bounded initial scene and declared physical parameters. No prop is moved by a scripted replay path.

[Download ZIP](https://github.com/wannanfeng/real2sim/archive/refs/heads/main.zip) · [Interactive viewer file](examples/v16/arm-contact.html) · [Pipeline guide](V16.md) · [Data and attribution](NOTICES.md)

## Start with the 16.2 examples

**Browser only.** Download and extract the ZIP. Open **examples/v16/arm-contact.html** locally in a browser. GitHub's file viewer displays the HTML source. The page works offline and the robot arms are visible as measured tool paths.

- Choose **Task 17 · #159**, select a press and switch between **Robot only** and **Robot + object**. The wrist image is a fixed reference at the measured event.
- Choose **Task 39 · #487**, **black right**, **V16.1 · r02**. Enable **Compare rates**. Use **Real anchor** and **Window end** to see how the two physics integrations separate after release. The scene was rolled back.
- Select **r01** on that same event to see why an unintended second pickup blocks the grasp. The viewer includes the 16.2 carry check on archived 16.1 traces.

**CPU example.** Run the following from a shell with Python 3.12. If you downloaded the ZIP, enter its extracted directory and start at the virtual environment command. No Isaac installation, GPU, dataset download or model account is required for this example.

~~~bash
git clone https://github.com/wannanfeng/real2sim.git
cd real2sim
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-cpu.txt
python demo.py
python pipeline.py study plan --task 17 --episode 159
~~~

The demo verifies the 488 × 14 measured follower samples, the saved commands and the 240 Hz simulation log. It reconstructs cap travel, triggers and releases from the saved PhysX trace and checks all ten press windows. Use `python demo.py --json` for machine-readable measurements.

Expected output includes **Verified 10 press windows**, **CRF 0.900**, **Accepted False** and **24 unresolved tracking windows**. The CRF and scene decision are archived values. Ten verified presses do not establish complete scene fidelity. Real switch readings were unavailable. Effort and proximity provide timing evidence.

## Run a 16.2 Isaac Sim experiment

The reference setup uses Linux, FFmpeg and a separate Isaac Sim 5.0 Python environment with PyTorch, NumPy, SciPy and a compatible NVIDIA GPU and driver. Use an absolute path to the Isaac Python executable. Follow the applicable runtime terms when installing and launching Isaac. The CPU controller uses its own USD bindings. Keep the two Python environments separate. Run commands from the repository root. The simulator is headless and works over SSH.

### 1. Prepare the controller and inputs

~~~bash
source .venv/bin/activate
python -m pip install -r requirements.txt
ffmpeg -version
python tools/prepare.py --task 17 --episode 159 --plan
python tools/prepare.py --task 17 --episode 159
~~~

The first command with **--plan** prints the exact recording shards without downloading anything. The live example needs about 905 MB of recording files plus the robot model and SDK. Several episodes share the same shards. The helper verifies SHA-256 hashes, imports the original I2RT license and reads the pinned SDK wheel as an archive. The upstream models, wheels and full camera streams stay outside Git. See [input sources](NOTICES.md) before downloading.

The default data cache is **.deps/real-robodojo-teleop-500**. Set **HF_ENDPOINT** to an accessible HTTPS Hugging Face mirror if needed. Set **ROBO_HF** to use a different cache location and keep that setting for all subsequent commands. To import existing files without network access, use a dataset directory containing data, meta, raw and videos, and an assets directory containing i2rt and se3labs/0.0.4.

~~~bash
python tools/prepare.py --task 17 --episode 159 --offline \
  --from-assets /path/to/assets --from-dataset /path/to/recordings
~~~

### 2. Inspect the initial pose and run one continuous replay

~~~bash
python pipeline.py study preflight --task 17 --episode 159 --out outputs/press-preflight.json
export ISAAC_PYTHON=/absolute/path/to/isaac/python
python pipeline.py study replay --task 17 --episode 159 \
  --configuration examples/v16/press-159/configuration.json \
  --gpu 0 --usd --out outputs/press-replay
~~~

Preflight tests the nominal registration and reports candidate corrections. A pose failure here is a useful diagnostic. Replay constructs a new world using the supplied constant scene settings and runs the entire measured sequence. It does not read the example's saved simulation states. Choose an available GPU index and a new output directory for each run.

### 3. Run the automatic search and audit

~~~bash
python pipeline.py study repair --task 17 --episode 159 \
  --backend python --budget 2 --gpu 0 --usd --out outputs/press-fit
python pipeline.py study audit --deep --out outputs/press-fit
python -m tools.v16_inspect outputs/press-fit --out outputs/press-contact.html
~~~

The nominal solve, short screening runs and integration-rate checks are additional to the two-intervention budget. The Python backend makes no model requests. A deep audit verifies recorded evidence and decisions. It does not start a second physical solve. Use **--require-pass** with a study command when a provisional scene should cause a nonzero exit status.

| Open after repair | What it shows |
|---|---|
| outputs/press-fit/report/index.html | Trial scores, unresolved checks and selection |
| outputs/press-contact.html | Measured tools, load anchors, physical contacts and both solver rates |
| outputs/press-fit/models/expert-1/robot-only.json | Forward kinematics before initial-pose search |
| outputs/press-fit/decisions/ | Reasons for promotion or rollback |
| outputs/press-fit/runs/ | The selected trial contains construction.usdc and replay.usdc when exported with --usd |

For SSH, copy the HTML files to your workstation and open them locally. Open **replay.usdc** in Isaac and play the timeline to view the recorded solution. For new interactions use the construction code and physical controller. The exported animation is a viewing artifact.

## How the 16.2 pipeline works

1. Verify the source revision, robot state, timestamps, camera data, task windows and asset inventory.
2. Compute both tool paths, aperture, approach, rotation and load-compatible timing from recorded follower motion.
3. Test candidate initial poses against first-frame RGB, wrist depth, fingertip reach, support and collision geometry.
4. Solve continuously from reset. Track each object's motion, direct and indirect contacts, lift, release and later disturbance.
5. Trace early displacement to possible upstream collisions. Test bounded interventions under identical controls. Preserve a failed attempt and every already verified observation.
6. Compare solver rates, check unintended pickups and reject regressions. Report CRF on [0, 1] alongside the independent acceptance decision.

[Python entry point](pipeline.py) · [Current controller](v16/handling/entry.py) · [Physical screening](v16/admission/manager.py) · [Replay skill](real2sim-replay/SKILL.md) · [Tests](tests)

The default single-recording study has one owner. The optional Codex harness and older multi-demonstration protocols remain available. A new task needs an adapter, source observations, object identities, contact semantics and evaluation windows. The pipeline does not automatically solve arbitrary videos.

## Registered recordings and evidence

| Task | Registered episodes | Development recording to inspect |
|---|---|---|
| 17 · Press buttons | 157, 159, 161, 164, 167, 171, 173, 191, 192, 196 | 159 |
| 05 · Hang mugs | 99 | 99 |
| 39 · Sort objects and watches | 486, 487 | 487 |

For another recording, substitute the same task and episode in both the preparation and study commands, with new output paths. The fixed scene in this README belongs only to Task 17 episode 159.

The four retained development scenes in the [trial table](examples/v16/trials.csv) passed 31 of 52 interaction checks. **None passed all scene-level requirements.** See the [carry recheck](examples/v16/carry-check.json), [solver sensitivity](examples/v16/divergence.csv) and [repeatability measurements](examples/v16/independent-repeat.json). The four cases are calibration diagnostics. They do not establish held-out transfer or real-robot safety.

Run **python -m unittest discover -s tests -v** with the full controller requirements. Integration tests skip if their external assets or archived traces are absent. The **examples/v9**, **v10** and **v11** studies preserve historical scoring and decisions. Follow [V16.md](V16.md) for the current workflow. No project-wide software license has been selected. Third-party materials retain their own terms.
