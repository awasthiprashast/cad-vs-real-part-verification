"""Placement check (Problem 2, location): is a present part where the CAD says?

Parts that sit together (washer + nut = bolt stack) are grouped. For each stack
we find where the real photo actually shows "part-like" structure: a heavily
smoothed gradient map minus the plate's own level, centroid-weighted inside a
window around the expected (CAD-aligned) position. Alignment residuals are shared
by all stacks, so the *median offset over stacks* is subtracted; what is left is
the stack's individual displacement in pixels.
"""
import cv2
import numpy as np
from .score import grad_map


def group_parts(mask, area_px, ids=None, link=100):
    """Group parts by centroid proximity (px, full-res). Returns [[ids], ...]."""
    ids = [i for i in (ids if ids is not None else area_px) if area_px.get(i, 0) >= 400]
    cen = {i: np.array(np.nonzero(mask == i)).mean(1)[::-1] for i in ids}
    out, used = [], set()
    for i in sorted(ids):
        if i in used:
            continue
        g = [i]; used.add(i)
        for j in ids:
            if j not in used and np.linalg.norm(cen[i] - cen[j]) < link:
                g.append(j); used.add(j)
        out.append(g)
    return out


def _largest_regions(mask, ids):
    reg = np.isin(mask, ids).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(reg)
    keep = [k for k in range(1, n) if st[k, cv2.CC_STAT_AREA] >= 0.1 * reg.sum()]
    return np.isin(lab, keep)          # drop stray mask islands


def stack_offsets(real, mask, groups, scale=0.25, win_k=1.8):
    """Washers are circles (rotation-invariant), so the real centre of each stack's
    outer circle is found with a Hough transform in a window around the CAD-expected
    centre. Returns {group_index: (dx, dy)} offset in full-res px."""
    gray = cv2.cvtColor(cv2.resize(real, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA),
                        cv2.COLOR_BGR2GRAY)
    out = {}
    for gi, g in enumerate(groups):
        reg = _largest_regions(mask, g)
        if reg.sum() < 500:
            continue
        ys, xs = np.nonzero(reg)
        ex, ey = xs.mean() * scale, ys.mean() * scale
        r = np.sqrt(reg.sum() / np.pi) * scale          # outer radius from CAD area
        x0, y0 = max(int(ex - r * win_k), 0), max(int(ey - r * win_k), 0)
        x1, y1 = int(ex + r * win_k), int(ey + r * win_k)
        crop = cv2.GaussianBlur(gray[y0:y1, x0:x1], (0, 0), 1.5)
        if crop.size == 0:
            continue
        cs = cv2.HoughCircles(crop, cv2.HOUGH_GRADIENT, 1, minDist=6, param1=60, param2=14,
                              minRadius=max(int(r * 0.75), 3), maxRadius=int(r * 1.25))
        if cs is None:
            out[gi] = None                     # no circle found at all
            continue
        cand = [(x + x0, y + y0) for x, y, _ in cs[0][:8]]
        bx, by = min(cand, key=lambda t: (t[0] - ex) ** 2 + (t[1] - ey) ** 2)
        out[gi] = ((bx - ex) / scale, (by - ey) / scale)
    return out


def displacement(real, mask, area_px, present_ids, min_group_area=15000):
    """Per part: residual displacement (px) of its stack's centre = |offset - median
    offset over all stacks| (the median absorbs the shared CAD->photo alignment error).
    Returns {part_id: residual_px}; needs >= 3 stacks."""
    groups = [g for g in group_parts(mask, area_px, present_ids)
              if sum(area_px[i] for i in g) >= min_group_area]
    if len(groups) < 3:
        return {}
    off = stack_offsets(real, mask, groups)
    valid = [v for v in off.values() if v is not None]
    if len(valid) < 3:
        return {}
    med = np.median(np.array(valid), axis=0)
    out = {}
    for gi, v in off.items():
        if v is None:
            continue
        r = float(np.hypot(v[0] - med[0], v[1] - med[1]))
        for i in groups[gi]:
            out[i] = r
    return out
