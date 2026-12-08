"""Unit tests on a fully synthetic scene (no company data needed)."""
import json
import dataclasses
import cv2
import numpy as np
from part_checker.io import Case, load_parts
from part_checker.score import check_parts
from part_checker.benchmark import Editor, stacks

H, W = 700, 900
PARTS = {1: "box", 2: "washer_a", 3: "washer_b", 4: "washer_c"}
CENTRES = {2: (250, 350), 3: (450, 350), 4: (650, 350)}


def _scene(missing=()):
    rng = np.random.default_rng(0)
    real = np.full((H, W, 3), (120, 110, 100), np.uint8)
    real = np.clip(real + rng.normal(0, 2, real.shape), 0, 255).astype(np.uint8)
    mask = np.full((H, W), 0, np.uint8)
    mask[100:600, 100:800] = 1
    for pid, c in CENTRES.items():
        cv2.circle(mask, c, 60, pid, -1)
        if pid in missing:
            continue
        cv2.circle(real, c, 60, (200, 200, 210), -1)             # bright metal disc
        cv2.circle(real, c, 60, (60, 60, 60), 3)                  # rim
        cv2.circle(real, c, 30, (150, 150, 160), -1)
    cad = real.copy()
    return Case(real, cad, mask, dict(PARTS))


def _status(res):
    return {r.part_id: r.status for r in res}


def test_all_present():
    res, _ = check_parts(_scene(), align=False)
    st = _status(res)
    assert all(st[i] == "present" for i in (2, 3, 4)), st


def test_missing_part_is_flagged():
    case = _scene(missing=(3,))
    clean = _scene()
    case = dataclasses.replace(case, cad=clean.cad)   # CAD still shows the part
    res, _ = check_parts(case, align=False)
    st = _status(res)
    assert st[3] == "absent" and st[2] == "present" and st[4] == "present", st


def test_tiny_part_not_judged():
    case = _scene()
    case.mask[10:12, 10:12] = 9
    case.parts[9] = "speck"
    res, _ = check_parts(case, align=False)
    assert _status(res)[9] == "not_visible"


def test_load_parts_json(tmp_path):
    p = tmp_path / "p.json"
    p.write_text(json.dumps({"m.bmp": [{"NodeId": 0, "Name": "a", "StencilValue": 5}]}))
    assert load_parts(p) == {5: "a"}


def test_benchmark_labels_match_edits():
    case = _scene()
    area = {int(i): int((case.mask == i).sum()) for i in np.unique(case.mask) if i}
    groups = stacks(case.mask, area, min_area=5000)
    assert groups, "expected editable stacks"
    ed = Editor(case.real, case.mask, 1, groups, seed=1)
    img, labels, edits = ed.sample(n_edits=2)
    assert img.shape == case.real.shape
    assert sum(v != "ok" for v in labels.values()) == sum(len(g) for g, _ in edits)
