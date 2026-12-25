# AutoReal2Sim · Public command replay

A Python experiment runner, an optional persistent Codex modeling session and an Isaac Sim 5 PhysX backend. Start with [the measured results and known failures](RESULTS.md) and [the CPU evaluation method](EVALUATION.md). The three task constructors use public inputs and original analytic geometry. Each simulation consumes the unedited operator commands. Any change to a scene requires a new run from reset.

[Modeling skill](skill/SKILL.md) · [Experiment runner](pipeline.py) · [Tests](tests)

## Run the selected scenes

Run the commands from the repository root. For a Git checkout, install the controller dependencies with `python -m pip install -r requirements.txt` in a separate Python 3.11 or 3.12 environment. For CPU tests alone, use `python -m pip install -r requirements-cpu.txt`.

The controller uses NumPy, SciPy, Pillow, PyArrow and FFmpeg. Run the physics backend in an external Python environment with Isaac Sim 5, Torch and SciPy. Set `ISAAC_PYTHON` to that interpreter. For a host with separate incompatible Arrow and USD packages, `ARROW_PATH` selects an alternate dependency directory for the isolated Parquet reader. The optional Codex analysis mode requires a logged-in CLI with local MCP support and a Linux Landlock/seccomp-capable host.

Set `HF` to the local dataset root. Required releases and shard hashes are recorded in `ar2s/dataset.json`. The controller verifies telemetry, episode goals, intrinsics and available left-view streams against that manifest. No unverified substitutes are downloaded. Source preparation requires the metadata and episode parquet shards. Use an empty output path for every run.

The review renderer also requires the Python `pxr` USD bindings, a C++17 compiler, ffprobe, libx264 and DejaVu Sans. The headless simulation uses a renderer-capable device selected by `--gpu`. PhysX dynamics use CPU TGS. Install the simulator separately. Use a fresh solver process after changing code. Leave `--worker` unset for normal use.

```bash
export HF=/path/to/real-robodojo-teleop-500
export ISAAC_PYTHON=/path/to/isaac/python
python -m unittest discover -s tests -v
python pipeline.py --dataset "$HF" --out demo99 --task 5 --episode 99 --profile loaded --recipe --movie --strict
python pipeline.py --dataset "$HF" --out demo173 --task 17 --episode 173 --profile loaded --recipe --movie --strict
python pipeline.py --dataset "$HF" --out demo487 --task 39 --episode 487 --profile loaded --recipe --movie --strict
```

Use `--preflight` for input verification and initial geometry only. Recipes in `recipes/` are calibration results. Omitting `--recipe` starts with geometric priors. `--edits` supplies a custom static parameter map. A separate station must be declared for a control comparison. `identified` is the earlier gravity-only profile. `loaded` is the recommended common J2 response experiment. The reference jaw servo is available with `--servo reference`. All three profile-specific studies have a fixed configuration for their entire duration.

## See the results

Open `trials/000/compare.mp4` for the first simulation. A study with multiple trials identifies the selected ID in `summary.json`. The comparison uses the original 30 Hz overhead and wrist views, both solved arms and plots of measured and simulated finger opening and tool height. A software depth buffer projects analytic shapes and clustered public CAD from the simulated states. The simplified room, colors, printed digits, lighting and shadows are visualization choices. Video pixels never control the solver.

```bash
python pipeline.py --audit --out demo99
python pipeline.py --audit --out demo99 --dataset "$HF" --movie --movie-path mugs.mp4
python -m ar2s.review --dest index.html --pair demo99 mugs.mp4
python -m ar2s.playback demo99/trials/000 preview.usdc
```

Keep the index and its movies in the same directory. In the offline viewer, select a trial and an event, then step through it. `preview.usdc` is a display-only timeline written after simulation. `construction.usdc` is the distinct, unanimated physical input. Opening a USD alone does not install the motor driver. Run the pipeline for live physics.

## Calibrate and validate

```bash
python pipeline.py --dataset "$HF" --task 17 --episode 173 --profile loaded --budget 2 --out search
python pipeline.py --dataset "$HF" --task 17 --episode 173 --profile loaded --recipe --out batch   --test-episodes 159 161 164 167 171 157 191 192 196
python pipeline.py --audit --out batch --dataset "$HF"
python -m ar2s.press_review batch/transfer/164 --out reference-164.json
```

The optional modeler reads the public skill, sensor samples, reference views and all completed trials. During calibration it can run local analysis and inspect synchronized video and event images. It chooses the evidence, hypothesis and parameter changes. Python checks passive static fields, immutable inputs and drive arithmetic, executes a full simulation, recomputes the event tests and keeps a trial ledger. `--budget 0` skips the model entirely. `--no-review` skips the additional movie in calibration. `--refine` allows another proposal after acceptance. A failed modeling turn raises an error and preserves completed trials. Selection preserves previously passed goals and stages. It compares acceptance, task outcome, successful events, terminal goals and CRF in that order. A missing proof or tampered journal aborts verification.

Transfer locks the selected mechanics and shared station in `freeze.json`. Only the three-button family has automatic new-episode registration here. It detects colored caps in the first overhead image and uses calibrated card slots. Every test episode runs once with no model calls. Audit mode recomputes completed ledgers, including the transfer series. Add `--dataset` to reread recorded channels, identity, goals and available RGB references. The public-runner hashes in `previous.json` allow offline scoring of the preceding identified-profile evidence. Hashes detect changes relative to the saved records and are not an external signature.

Other layouts require independent frame-zero annotations via `--clicks`. Supply a JSON array containing four tabletop corners in far-left, far-right, near-right, near-left order and an object map. Each map value is [pixel X, pixel Y, feature height in mm, yaw in degrees]. New grasp recordings also require independent intent annotations in `eval_data.py` for full acceptance. New object types require an original constructor, a provenance record and geometry tests.

## Station identification

The robot starts at the first follower measurement. During the 0.25 s settle the drives hold the initial targets and the arm can sag before active compensation. The first-frame transient is included in tracking. Each source row is presented for 20 ticks. The joint transport interpolator has a fixed 16.67 ms hinge delay. Jaw motion is slew limited. The bounded jaw servo limits the internal spring compression by available motor force divided by stiffness, relative to solved finger separation. Nothing prescribes the later link or prop poses.

Use `--profile unity` and `--profile vendor` to independently solve two gravity probes of episode 159 on identical physical scenes. Run `python -m ar2s.calibrate --data unit/evidence --unity unit/trials/000 --vendor vendor-probe/trials/000 --frames 90 --out frozen.json` after naming those outputs `unit` and `vendor-probe`. The fixed J2–J4 factors in `ar2s/identified.json` came from an earlier pair on the first 90 pre-contact frames. The difference between probe responses approximates the gravity sensitivity for joint-wise least squares. A fresh fit on changed geometry or servo settings can differ. Treat it as another study.

The loaded profile adds the same estimated J2 loss on both arms. It uses current simulated speed and gravity before motor saturation. Its torque is −6 min((|G₂| / 10)², 1) ω₂, with torque in N m and speed in rad/s. It never reads future motion. The model represents an estimated speed-dependent effect. The motor coefficients, free-space error and logged contact distances are not measurements of real actuator damping or material properties.

To reproduce the offline fit with the evidence archive, point `E` at its extracted root.

```bash
python -m ar2s.identify_loss "$E/identified/39-487" "$E/identified/05-099"   "$E/identified/17-173/transfer/159" "$E/identified/17-173/transfer/161"   "$E/identified/17-173" --out loss-fit.json
```

The fit excludes the first eight rows and simulated hand or arm contact plus three adjacent frames on either side for estimation only. It pairs opposing velocities by episode, arm and gravity range. All frames count in evaluation. The pressure detector and CRF are unchanged across the two profiles.

## Trial data

* `inputs.json`, `evidence/` and `summary.json` hold fingerprints, measurements, annotations and selection history.
* `construction.json` describes the stage, actuator settings and collider manifest. `states.npz` contains full-rate policy rows and the 30 Hz solved poses.
* `steps.npz` holds the 600 Hz command, interpolator, feedback, pose, gravity and drive logs. The loaded profile also logs J2 speed.
* `contacts.npz` contains all observed positive-impulse collider pairs above the logging floor, aggregated impulse magnitude, closest reported contact point and separation. `verdict.json` contains event and object histories. `integrity.json` contains independent input and drive checks.
* `python package.py source.zip` generates an allowlisted source-only archive. External simulator software, experiment logs and raw recordings stay separate.

## Sources


* [Real robot demonstrations by SE3 Labs](https://huggingface.co/datasets/se3labs/real-robodojo-teleop-500/tree/648c6ea4ef64a3434be402fd9b149199053c3270) are external experiment inputs under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The checked-in annotations are our estimates of table corners, object features, height and heading on selected first frames. Measurements, extracted telemetry and derived statistics are adaptations. Do not imply endorsement. The source archive does not include recordings or rendered trial results.
* [I2RT YAM station](https://github.com/i2rt-robotics/i2rt/tree/efd1e43186abfc5a9659d8d50823dbc900198447) provides the MJCF, meshes, inertia, slide coupling and [published control gains](https://github.com/i2rt-robotics/i2rt/blob/efd1e43186abfc5a9659d8d50823dbc900198447/i2rt/robots/config/yam_v1.yml). A verified subset is included under vendor/i2rt with its original [MIT notice](vendor/i2rt/LICENSE). The driver uses an independently estimated table-relative mount for each arm. Mechanical force limits, slide gains, contact materials and delay are estimates.
* Props use the original constructors in `ar2s/scene.py`, `ar2s/sorting.py` and `ar2s/mugs.py`. The independent camera fit uses public intrinsics and corners observed in the public videos. Table width sets scale. Effective depth has a soft prior of 60 mm standard deviation about the sampled table dimension. The displayed corner residual is an in-sample error. The sampled footprint is a layout hint. It cannot establish a true wall thickness, collision geometry or mass.
* The public analogues in `ar2s/analogues.json` include their individual sources. Properties are hypotheses. The project represents cups with open segmented walls, a half-ellipse handle, a free rack, passive button caps, hollow trays, approximate toy bodies and ten rigid strap segments per watch with passive hinges. It omits continuous tissue or fabric mechanics. Cards are rectangular proxies. Peg identities are local to the inferred structure. Surface dimensions and initial band curvature remain estimates.
* No private starter kit, proprietary wheel, exported template, precomputed collider or prior trial geometry is consumed. Proprietary simulator software is external. The project owner must choose terms for their own code before public distribution. This archive grants no new license for third-party content.
