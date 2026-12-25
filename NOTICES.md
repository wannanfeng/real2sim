# Sources and attribution

This repository does not grant a project-wide software license. Third-party materials remain under their respective upstream terms.

## Recordings

SE3 Labs, [real-robodojo-teleop-500](https://huggingface.co/datasets/se3labs/real-robodojo-teleop-500/tree/648c6ea4ef64a3434be402fd9b149199053c3270), revision `648c6ea4ef64a3434be402fd9b149199053c3270`. The [dataset card](https://huggingface.co/datasets/se3labs/real-robodojo-teleop-500) identifies the data license as [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/). Retain attribution, link the source and license, and state modifications when sharing these materials. No endorsement is implied.

The [recording manifest](ar2s/dataset.json) identifies the external public files used for reconstruction. Adaptations include first-frame annotations, calibration estimates, task windows and derived measurements. Full recordings and solver traces are excluded from the source package.

## Robot and scene geometry

The [I2RT YAM model](https://github.com/i2rt-robotics/i2rt/tree/efd1e43186abfc5a9659d8d50823dbc900198447) includes configuration, meshes and the model description. The repository retains the [upstream MIT license](vendor/i2rt/LICENSE) and a [manifest of the included files](ar2s/robot-source.json). The prop constructors use original analytic geometry. The [physical analogues](ar2s/analogues.json) list their individual sources.

NVIDIA Isaac Sim, PhysX runtime software and graphics drivers are external dependencies.
