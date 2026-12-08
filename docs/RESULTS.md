# Results

Ground truth is exact because defects are *injected* into a complete photo using the CAD part masks
(`part_checker/benchmark.py`): **remove** a bolt stack (donor plate texture or inpainting), **displace** it
(shift 28-55 px + rotate), or **occlude** it (scribble/blob). Thresholds are tuned on seed 0 only; every number
below is measured on a different, untouched seed (seed 1).

## Presence (absent vs present) - held-out
| assembly | samples | parts judged | truly absent | precision | recall | F1 | false alarms on untouched parts |
|---|---|---|---|---|---|---|---|
| AI_sample_CAD | 70 | 1120 | 54 | 0.92 | 0.87 | 0.90 | 0 / 936 |
| TestCase2 | 50 | 600 | 125 | 0.97 | 0.81 | 0.88 | 0 |

Ablation (F1, held-out) - the cues are complementary, no single one is reliable on both assemblies:
| | contrast | edge | texture | combined |
|---|---|---|---|---|
| AI_sample_CAD | 0.17 | 0.51 | 0.55 | **0.90** |
| TestCase2 | 0.43 | 0.89 | 0.09 | 0.88 |

Confusion matrices: `outputs/benchmark/confusion_presence.png`, `outputs/benchmark_case2/confusion_presence.png`.
Occluded parts are (correctly or not) never called absent (0 / 66); displaced parts are called absent 4 / 64 times.

## Placement (displaced detection) - experimental
On AI_sample_CAD, circle-centre displacement (threshold 26 px): recall **0.28**, precision 0.57, F1 0.37
(`outputs/benchmark/placement_roc.png`). Not reliable enough to claim; reported as `misplaced` (amber) and flagged
experimental. TestCase2 has too few comparable bolt stacks for the consensus method (needs >= 3).

## The real photos
| photo | result |
|---|---|
| `BG_00` (complete) | 0 absent |
| `BG_00_TestImage` | `large_washer_1` and nut `.021` absent (the two painted out) |
| `BG_00_TestImage2` | none (bolts are displaced, not removed) |
| `BG_00_TestImage3` | none (nut scribbled over, still there) |
| `TestCase2/BG_00` | `Bolts_M8_2`, `Bolts_M8_1` absent - visually verified: the top two bolt heads really are missing in that photo |

## Honest limits
- Thresholds are calibrated **per assembly** (`calibration/<case>.json`, produced by the benchmark). A new assembly
  needs one benchmark run (about 10-25 min) before the numbers can be trusted.
- The benchmark is synthetic; real removals may behave differently. Recall of 0.81-0.87 means ~1 in 6 removed stacks is missed.
- TestCase2's base photo already lacked two bolts; those two parts are labelled absent in the benchmark by hand (`--base-absent 30,31`).
- 15 (assembly 1) / 19 (TestCase2) of the 32 parts have < 400 mask pixels in this view: reported `not_visible`, not judged.
- Assumes a viewpoint close to the CAD render; larger pose changes need the pose-estimation stage in `ARCHITECTURE.md`.
