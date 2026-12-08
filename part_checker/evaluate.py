"""Run the checker on synthetic benchmark samples and store raw cues per part.
    python -m part_checker.evaluate --case data/AI_sample_CAD --n 60 --seed 0
"""
import argparse, dataclasses
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
from .io import load_case
from .align import estimate_alignment, warp_mask
from .score import check_parts
from .benchmark import Editor, stacks


def run(case_dir, n, seed, out_csv, save_examples=0, examples_dir=None, min_area=15000):
    case = load_case(case_dir)
    H, _ = estimate_alignment(case)
    aligned = warp_mask(case.mask, H, case.real.shape)
    area = {int(i): int((case.mask == i).sum()) for i in np.unique(case.mask) if i}
    housing = max(area, key=area.get)
    ed = Editor(case.real, aligned, housing, stacks(aligned, area, min_area=min_area), seed=seed)
    rows = []
    for s in range(n):
        img, labels, edits = ed.sample()
        if s < save_examples and examples_dir:
            Path(examples_dir).mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(Path(examples_dir) / f"sample_{seed}_{s:03d}.jpg"), img,
                        [cv2.IMWRITE_JPEG_QUALITY, 85])
        res, _ = check_parts(dataclasses.replace(case, real=img), H=H)
        for r in res:
            if r.status == "not_visible" or r.part_id == housing:
                continue
            rows.append(dict(sample=s, seed=seed, part_id=r.part_id, name=r.name,
                             label=labels.get(r.part_id, "ok"), status=r.status,
                             dE=r.contrast_dE, edge=r.edge_ratio, tex=r.texture_ratio, place=r.placement_px))
        if s % 10 == 0:
            print(f"seed {seed}: {s}/{n}", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", default="data/AI_sample_CAD")
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="outputs/benchmark")
    ap.add_argument("--min-area", type=int, default=15000)
    a = ap.parse_args()
    Path(a.out).mkdir(parents=True, exist_ok=True)
    run(a.case, a.n, a.seed, Path(a.out) / f"raw_seed{a.seed}.csv",
        save_examples=6, examples_dir=Path(a.out) / "examples", min_area=a.min_area)
