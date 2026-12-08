"""Per-part presence scoring (CAD mask  vs  real photo).

The mask says exactly where each CAD part should appear. After a global
CAD->photo alignment (align.py) we ask, for every part region, whether the
photo shows a *foreign object* there or just the surface behind it. Three
appearance-invariant cues are combined (render and photo look different, so we
never compare raw colours between the two):

  contrast  dE   colour distance (Lab) between the region and the plain surface
                 ring around it.            -> metallic nuts / bolts
  edge      ratio mean gradient along the part's CAD outline (small shift search)
                 over the ring's median gradient. -> rims of washers
  texture   ratio colour std inside the region / std of the ring. -> flat = nothing there

  evidence = max( dE/DE_T ,  min(edge/EDGE_T, texture/TEX_T) )   present if >= 1

Thresholds were tuned on a synthetic benchmark (seed 0) and measured on a held-out
seed - see docs/RESULTS.md.
"""
from dataclasses import dataclass, asdict
import cv2
import numpy as np

DE_T, EDGE_T, TEX_T = 20.0, 2.0, 0.5   # tuned on benchmark seed 0 (analyze.py)
PLACE_T = 26.0     # px: displacement beyond which a present stack is 'misplaced'


@dataclass
class PartResult:
    part_id: int
    name: str
    area_px: int
    status: str            # present | absent | not_visible
    evidence: float        # >=1 => present; ~confidence (nan if not judged)
    contrast_dE: float
    edge_ratio: float
    texture_ratio: float
    placement_px: float = float('nan')   # residual displacement vs CAD, px (nan = not assessed)

    @property
    def misplaced(self):
        return self.status == "present" and np.isfinite(self.placement_px) and self.placement_px >= PLACE_T

    def dict(self):
        d = {k: (None if isinstance(v, float) and not np.isfinite(v) else v)
             for k, v in asdict(self).items()}
        d["misplaced"] = bool(self.misplaced)
        return d


def grad_map(bgr, scale, sigma):
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    g = cv2.resize(g, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    g = cv2.GaussianBlur(g.astype(np.float32), (0, 0), sigma)
    return cv2.magnitude(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))


def _k(n):
    return np.ones((n, n), np.uint8)


def _edge_ratio(G, reg, ring, shift=10, band=3):
    r = reg.astype(np.uint8)
    outline = cv2.dilate(r, _k(2 * band + 1)) - cv2.erode(r, _k(2 * band + 1))
    oy, ox = np.nonzero(outline)
    H, W = G.shape
    best = 0.0
    for dy in range(-shift, shift + 1, 2):
        for dx in range(-shift, shift + 1, 2):
            y, x = oy + dy, ox + dx
            if y.min() < 0 or x.min() < 0 or y.max() >= H or x.max() >= W:
                continue
            best = max(best, float(G[y, x].mean()))
    return best / (np.median(G[ring]) + 1e-3)


def check_parts(case, scale=0.5, min_area=400, align=True, H=None, thresholds=None):
    """Returns (list[PartResult], aligned_mask_at_full_res).
    thresholds = (DE_T, EDGE_T, TEX_T), e.g. from calibration/<case>.json."""
    de_t, edge_t, tex_t = thresholds or (DE_T, EDGE_T, TEX_T)
    from .align import estimate_alignment, warp_mask
    mask = case.mask
    if align:
        if H is None:
            H, _ = estimate_alignment(case)
        mask = warp_mask(case.mask, H, case.real.shape)
    sm = cv2.resize(mask, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
    im = cv2.resize(case.real, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(cv2.GaussianBlur(im, (0, 0), 1.0), cv2.COLOR_BGR2LAB).astype(np.float32)
    G = grad_map(case.real, scale, 1.5)
    area = {int(i): int((case.mask == i).sum()) for i in np.unique(case.mask) if i}
    housing = max(area, key=area.get)               # biggest part = host surface
    others = cv2.dilate((sm > 0).astype(np.uint8) * (sm != housing), _k(5)) > 0
    res = []
    for pid, name in sorted(case.parts.items()):
        a = area.get(pid, 0)
        nan = float("nan")
        if a < min_area:
            res.append(PartResult(pid, name, a, "not_visible", nan, nan, nan, nan)); continue
        if pid == housing:      # host surface itself: reference for the other parts
            res.append(PartResult(pid, name, a, "present", nan, nan, nan, nan)); continue
        reg = cv2.erode((sm == pid).astype(np.uint8), _k(3)) > 0
        if reg.sum() < 20:
            reg = sm == pid
        r8 = reg.astype(np.uint8)
        ring = ((cv2.dilate(r8, _k(41)) - cv2.dilate(r8, _k(25))) > 0) & ~others
        if ring.sum() < 50:
            ring = (cv2.dilate(r8, _k(61)) - cv2.dilate(r8, _k(25))) > 0
        dE = float(np.linalg.norm(np.median(lab[reg], 0) - np.median(lab[ring], 0)))
        tex = float(lab[reg].std(0).sum() / (lab[ring].std(0).sum() + 1e-3))
        edge = float(_edge_ratio(G, sm == pid, ring))
        ev = max(dE / de_t, min(edge / edge_t, tex / tex_t))
        res.append(PartResult(pid, name, a, "present" if ev >= 1 else "absent", ev, dE, edge, tex))
    from .placement import displacement
    present_ids = [r.part_id for r in res if r.status == "present" and r.part_id != housing]
    disp = displacement(case.real, mask, {k: v for k, v in area.items() if k != housing}, present_ids)
    for r in res:
        if r.part_id in disp:
            r.placement_px = disp[r.part_id]
    return res, mask
