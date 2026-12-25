# Sources and attribution

This repository does not grant a project-wide software license. Third-party materials remain under their respective upstream terms. The source code, measurements and attribution are provided for research review.

## AutoReal2Sim public replay

The [standalone runner](public_replay/README.md) includes a pinned subset of the public I2RT YAM model, meshes and configuration under [the upstream MIT license](public_replay/vendor/i2rt/LICENSE). The [source manifest](public_replay/ar2s/robot-source.json) identifies the revision and file checksums. The prop constructors use original analytic geometry. The [physical analogues](public_replay/ar2s/analogues.json) list their individual sources.

The dataset attribution below covers the first-frame annotations, calibration estimates and derived measurements in this directory. The [recording manifest](public_replay/ar2s/dataset.json) identifies the external public source files. This workflow runs independently of the archived SDK-based adapters. Raw recordings, solver traces and simulator binaries are excluded from the new source package.

## EvidenceReplay 16.2

The dataset attribution below applies to the selected telemetry and the wrist images in the local HTML viewer. This project extracted selected demonstration samples, aligned the cameras and robot clock, derived annotations and compared recorded observations with simulated motion. The Task 05 directory contains derived tracking data, a cropped reference and a calibrated scene. The public camera descriptions omit serial numbers. The modified English annotations and camera files have their own manifest. The press example includes simulated pose, impulse and switch logs and a constant initial scene. The small development records are independent of the external asset download.

The preparation tool obtains the requested recording shards, a pinned subset of the YAM model and the original model license, and the archived SDK wheel. The Task 05 adapter additionally verifies the se3labs-interface 0.0.4 wheel. These downloads remain local. The archived 16.2 workflow does not bundle SDK geometry, vendor meshes, simulator installations or complete recorded videos. Historical results can refer to unpublished working files.

## Data and attribution

SE3 Labs, [real-robodojo-teleop-500](https://huggingface.co/datasets/se3labs/real-robodojo-teleop-500/tree/648c6ea4ef64a3434be402fd9b149199053c3270), revision `648c6ea4ef64a3434be402fd9b149199053c3270`. The [dataset card](https://huggingface.co/datasets/se3labs/real-robodojo-teleop-500) identifies the data license as [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/). Retain attribution, link the source and license, and state modifications when sharing these materials. No endorsement is implied.

- In examples/press17, obs.npz selects measured joint and gripper states, operator actions and timestamps from Episode 170. episode.json selects task metadata. alignment.json contains derived press windows. states.npz and substeps.npz contain simulated numerical references used for equality checks. validation.json is a local simulation result.
- In examples/experiment, wire20.npz selects measured joint and gripper states, actions and timestamps from Episode 238. The 17-170 and 20-238 files contain derived reference anchors, engineering criteria and compact simulation observations, including SHA-256 provenance. Asset checks contain dimensions and counts. No USD scene, mesh files or SDK wheel are included in these examples.
- The Task 05 example under real2sim-replay/assets/dynamics contains selected measurements derived from Episode 99, merged with simulated projections and aligned by frame. The rebound example is synthetic.
- Camera parameters, derived projection maps, registration, task layouts and episode-specific configurations accompany the relevant adapters. Calibration files omit camera serial numbers. Lists of file hashes and shard names describe external inputs.
- Full video streams, depth frames, original Parquet shards and complete recording archives are excluded. Do not silently apply a future project code license to the upstream dataset.

## External dependencies for archived workflows

- [I2RT Robotics](https://github.com/i2rt-robotics/i2rt) YAM model source at revision `efd1e43186abfc5a9659d8d50823dbc900198447`. The upstream repository identifies an MIT license. Task 17 setup verifies and copies the original license along with the locally supplied model. The archived setup obtains its model files separately.
- [SE3 Labs evaluation SDK 0.0.4](https://pypi.org/project/se3labs/0.0.4/) is supplied separately by the operator. The Task 17 reader opens the pinned wheel as an archive for task geometry. No permission to redistribute the SDK or its task geometry is assumed here. The data license above covers the dataset and does not establish the SDK license.
- NVIDIA Isaac Sim and PhysX runtime software, graphics drivers and installed Python distributions are external. Follow their applicable licenses and setup requirements. Local installation paths and activation scripts have been left out.

## v6 numerical examples

The RoboDojo source and attribution above also apply to selected signal arrays and derived annotations for episodes 130, 180, 197, 486 and 487. The compact regression bundle contains derived shape statistics, robot diagnostics, measurements and verdicts. The saved inertia arrays are original simulation outputs. Observation arrays may contain the recorded position, command, velocity, effort and time channels. The public reference measurements in experiments/physics_priors.json are individually attributed and are included as scalar calibration analogues. No endorsement or measured identity with the demonstration objects is implied.


## v7 Task 17 study

The same RoboDojo attribution and dataset license apply to the selected episodes 161, 159, 173, 171, 196, 157, 192, 191, 164 and 167 in examples/study17. They contain selected state, action, effort, velocity and time arrays, one decoded overhead frame per recording, metadata, derived reset estimates and press attempt windows. The separate pilot archive includes modeler requests, proposed numerical settings, metering data and derived simulation measurements. Session IDs are represented by digests. Full CLI logs, credentials, external meshes, SDK wheels, USD scenes and simulator binaries are excluded. This version adds an independent study command while retaining the earlier task-specific adapters.


## v8 independent experts and fusion

The v8 pilot reuses the same ten Task 17 source recordings as v7. The attribution and CC BY 4.0 notice above also apply to the reference evidence in examples/fusion17. That directory includes filtered agent inputs, numerical proposals and explanations, trial observations, checksums, registration, frozen settings and reports. Private session keys, raw transport logs, model weights, SDK geometry and runtime binaries are excluded. Review the third-party terms before distribution.

## EvidenceReplay 9

The compact records include derived telemetry features and camera measurements from the same RoboDojo dataset and new analysis of physics traces. They exclude raw camera recordings and the original simulation geometry. CLI messages in the review copy consist of task inputs and structured proposals. Authentication data, transport records and thread identifiers are excluded. No permission to redistribute simulator software or vendor geometry is assumed. Study review reproduces the logical scoring and selection checks offline.

## EvidenceReplay 10

The same upstream attribution applies to the v10 derived signals, measurements, experiment records and diagnostic tables. This source review contains neither the private motion archive nor simulator binaries. Registered recordings are from se3labs/real-robodojo-teleop-500 at revision 648c6ea4ef64a3434be402fd9b149199053c3270. Compact results retain checksums and anonymized role digests. Credentials, raw session IDs and command transport logs are excluded.

## EvidenceReplay 11

The same attribution applies to the fixed scene manifests, measured-state analysis, comparison videos and calibration windows. The private motion archive contains vendor geometry and is separate from this source review. The source review contains no Kit runtime, raw media, solver mesh binaries, model tokens or CLI credentials. Original upstream terms still apply.
