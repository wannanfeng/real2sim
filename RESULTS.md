# EvidenceReplay 9 · Pilot results

Seven independent modeling sessions completed 14 accepted turns. Python ran 67 fresh PhysX trials and verified every recorded score from scene and solver traces. One watch transfer has missing contact witnesses. Its invalid decision remains in the denominator. This is a repeated benchmark of existing scene adapters with frozen robot inputs. The results do not establish real-world policy transfer.

## Task 17 · Press by number

| Shots | Calibration | All tests | Common seven | Common CRF-v1 | Common CRF-v2 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0/1 | 1/9 | 1/7 | 95.80 | 81.54 |
| 2 | 2/2 | 5/8 | 5/7 | 96.48 | 89.27 |
| 3 | 2/3 | 5/7 | 5/7 | 96.48 | 89.27 |

Use the common seven to compare shot counts. The selected 2-shot and 3-shot models used the same candidate from the second expert. The two masters evaluated alternatives. Neither found a higher-ranked candidate. All state and substep arrays matched byte for byte between independent solves on all seven common recordings.

The only difference from the selected 1-shot model is the base mass, which changed from 0.132 to 0.400 kg at the upper search limit. The latter may compensate for errors in the support or controller. Independent measurements are needed to identify the actual mass. The effective pad friction is dominated by the fixed pad material. The 3-shot winner still missed two attempts on calibration episode 173.

- Episode 164 illustrates the score difference. Changing the fitted base mass reduced peak drift from 9.40 to 2.04 mm and peak tilt from 13.15 to 3.10 degrees. CRF-v1 increased from 97.47 to 98.58. CRF-v2 increased from 82.50 to 90.14.
- Episode 157 failed the fourth left-button attempt. The contact occurred near frame 210 at a 13.27 mm estimated offset. Simulated travel reached 2.531 mm, below the 2.70 mm model threshold. There are no measured electrical switch labels.
- Episode 196 received 95.80 with three shots. The real recording lacks evidence for the final confirmation in the instruction. The instruction gate prevented acceptance. Removing this case after inspection would bias the denominator.

[Press trials and individual checks](examples/v9/task17/report/index.html)

## Sensitivity on matched press traces

For each of seven episodes compute the range of the three scores, then average the seven ranges. This holds the episode fixed. The two generations of candidate worlds are analyzed separately.

| Trace set | v1 mean range | v2 mean range | v1 overall SD | v2 overall SD |
| --- | ---: | ---: | ---: | ---: |
| Earlier v8, 21 trials | 0.048 | 0.600 | 2.64 | 6.53 |
| Fresh v9, 21 trials | 0.679 | 7.729 | 2.54 | 7.18 |

CRF-v2 is more sensitive to these differences. These 21 trials per set are clustered by recording. The new study has two distinct selected models. Score spread is insufficient to validate the metric. Use independent trajectory annotations, known failures, controlled perturbations and repeated model seeds for further validation.

[Earlier matched trials](examples/v9/sensitivity/v8/paired.csv) · [New matched trials](examples/v9/sensitivity/v9/paired.csv)

## Task 39 · Flexible watch bands

On episode 487, CRF-v2 improved from 84.00 to 88.05. The intended watch cases had bilateral support in the three successful carry windows. The final red span improved from 96.79 to 29.19 mm. Yellow reached 35.71 mm after release and reopened to 78.65 mm, above the approximate 50 mm visual class limit. The red and yellow pepper placements also failed the clearance check. The selected analog lug spring reached the lower search boundary. The winner remains provisional.

Episode 486 used the measured follower stream. All four intended carry windows lacked bilateral support. Some normal and surface checks were unavailable. Its 35.33 is diagnostic only. It counts as a failed transfer, with both motion source and recording changed. [Watch trials](examples/v9/task39/report/index.html)

## Task 05 · Mug tree

All six trials scored 100 under the event-only v1 comparison on these traces. CRF-v2 ranged from 85.37 to 90.37. The nominal world remained the highest ranked. Its independent repeat produced identical state and substep arrays. The white cup remained supported, but wrist-view base excursion reached 8.92 px against 1.60 px observed. Lowering rack friction from 0.60 to 0.20 brought simulated rotation from −14.09 to −17.42 degrees, closer to the observed −18.58. Excursion increased to 10.79 px and extra swing and settling checks failed. No held-out demonstration was available. [Mug trials](examples/v9/task5/report/index.html)

## Reproduction checks

All 1,232 sensor entries across 154 stage windows were decoded again from original sources. The 78 parameter references were checked against the authorized episode, modality, stage and prior. These checks establish a traceable record. Region measurements have no guarantee of object visibility. Generated explanations have no role in the numerical score.

The full host suite passed 71 tests. Two regressions needing external mug traces are skipped in the portable package. The host rechecked the prior archive and the three new study archives. See [workflow and limitations](V9.md) and [cross-study receipts](examples/v9/crosscheck.json).

    python pipeline.py study review
    python -m tools.v9_crosscheck examples/v9
    python -m tools.v9_discrimination examples/v9/task17 outputs/paired

On the original workstation, pass --traces to tools.v9_crosscheck with outputs/validation-v9 as the root for the array comparisons.
