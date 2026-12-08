# CAD vs Real: Part Presence Check

Given a photo of a physical assembly, its CAD render, a per-part ID mask and a name->ID JSON, decide which CAD parts are **present or absent** in the photo and highlight them (Problem 1). `docs/ARCHITECTURE.md` proposes how to extend this to **location and dimension checks** (Problem 2).

## At a glance
| | |
|---|---|
| Approach | Classical CV (OpenCV/NumPy): ECC alignment of CAD to photo, then per-part contrast / rim-edge / texture evidence; no trained model |
| Presence accuracy (held-out synthetic benchmark) | F1 **0.90** (assembly 1) and **0.88** (assembly 2); precision 0.92-0.97, recall 0.81-0.87, 0 false alarms on untouched parts |
| Real photos | Removal test: exactly the 2 removed parts found; complete photo: 0 absent; TestCase2: its 2 missing top bolts found |
| Placement (Problem 2 demo) | Experimental: recall 0.28 / precision 0.57 - see `docs/RESULTS.md` |
| Extras | Synthetic defect generator + evaluation harness, Streamlit demo, unit tests, per-assembly calibration |

![example](outputs/AI_sample_CAD_BG_00_TestImage.jpg)

## Quick start
```powershell
pip install -r requirements.txt
python run.py --case data/AI_sample_CAD --real data/AI_sample_CAD/BG_00_TestImage.png   # one photo
streamlit run app.py                                                                    # interactive demo
python -m pytest tests -q                                                               # unit tests (no data needed)
python -m part_checker.evaluate --case data/AI_sample_CAD --n 70 --seed 0               # benchmark (seed 0 = tune, 1 = test)
python -m part_checker.evaluate --case data/AI_sample_CAD --n 70 --seed 1
python -m part_checker.analyze --name AI_sample_CAD                                      # tune on seed 0, report on seed 1
```
Outputs: `outputs/<case>_<photo>.jpg` (CAD | Real, green = present, red = absent, amber = misplaced) and `.json`.

## Project layout
| Path | Role |
|---|---|
| `part_checker/io.py` | load photo, CAD render, mask, name map |
| `part_checker/align.py` | global CAD->photo homography (ECC on gradient maps) |
| `part_checker/score.py` | per-part evidence (contrast, edge, texture) -> present / absent / not_visible |
| `part_checker/placement.py` | washer-circle centre vs CAD -> displacement (experimental) |
| `part_checker/viz.py` | highlighting |
| `part_checker/benchmark.py` | synthetic defects (remove / displace / occlude) with exact labels |
| `part_checker/evaluate.py`, `analyze.py` | run the benchmark, tune on one seed, report on another |
| `calibration/` | per-assembly thresholds produced by the benchmark |
| `app.py`, `tests/`, `docs/` | demo, tests, results + Problem 2 architecture |

## Data (as found, differs from the brief's file names)
| brief | file |
|---|---|
| `_Real.jpeg` | `BG_00.png` (complete part) and `BG_00_TestImage{,2,3}.png` (edited copies) |
| `_CAD.png` | `FG_00.png` (CAD render, black background) |
| `_Mask.png` | `Mask_00_00.bmp` (part ID in the red channel) |
| `_PartNamesToPixelMap.json` | `0000.json` (`StencilValue` = mask pixel value) |

The test photos were made by editing `BG_00`: TestImage = washer_1 + nut .021 painted out (absent); TestImage2 = the same two bolts pasted back shifted/rotated (present, **misplaced**); TestImage3 = nut .017 scribbled over (present, **occluded**).

## Method (`part_checker/`)
1. `io.py` - load photo, CAD, mask, name map.
2. `align.py` - global CAD->photo homography (ECC on gradient maps) and warp of the part mask into the photo.
3. `score.py` - per visible part, three appearance-invariant cues vs the surface ring around it: Lab colour contrast, rim-edge strength along the CAD outline (small shift search), texture ratio. Combined into one `evidence` score, present if >= 1. Parts with < 400 mask pixels are `not_visible` (hidden in this view: cannot be judged, not reported as absent).
4. `viz.py` - highlighting.

## Results and limits
See [docs/RESULTS.md](docs/RESULTS.md) (metrics, ablation, confusion matrices, honest limits) and
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) (Problem 2: location and dimension checks at production scale).
