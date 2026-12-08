"""Loading a case: real photo, CAD render, part-ID mask and the name->ID map."""
from dataclasses import dataclass
from pathlib import Path
import json
import cv2
import numpy as np


@dataclass
class Case:
    real: np.ndarray            # HxWx3 BGR  (photo of the physical part)
    cad: np.ndarray             # HxWx3 BGR  (CAD render, black background)
    mask: np.ndarray            # HxW uint8  (pixel value = part ID, 0 = background)
    parts: dict                 # ID -> part name


def read_bgr(path):
    im = cv2.imread(str(path), cv2.IMREAD_COLOR)   # drops alpha
    if im is None:
        raise FileNotFoundError(path)
    return im


def load_parts(json_path):
    """The JSON maps '<mask file>' -> [{Name, StencilValue, ...}]."""
    data = json.loads(Path(json_path).read_text(encoding="utf-8"))
    entries = next(iter(data.values())) if isinstance(data, dict) else data
    return {int(e["StencilValue"]): e["Name"] for e in entries}


def load_case(case_dir, real=None, cad="FG_00.png", mask="Mask_00_00.bmp",
              parts="0000.json"):
    d = Path(case_dir)
    real_path = Path(real) if real else d / "BG_00.png"
    m = read_bgr(d / mask)
    if m.shape[:2] != read_bgr(real_path).shape[:2]:
        raise ValueError("real image and mask must have the same resolution")
    return Case(read_bgr(real_path), read_bgr(d / cad), m[..., 2].copy(),
                load_parts(d / parts))
