"""Highlighting: green = present, red = absent, grey = not visible in this view."""
import cv2
import numpy as np

GREEN, RED, AMBER = (60, 200, 60), (40, 40, 230), (0, 165, 255)


def _col(r):
    return RED if r.status == "absent" else (AMBER if r.misplaced else GREEN)


def _paint(img, mask, results, alpha=0.45, thick=6):
    out = img.copy()
    layer = img.copy()
    for r in results:
        if r.status == "not_visible":
            continue
        col = _col(r)
        reg = (mask == r.part_id)
        if r.status == "present" and r.area_px > 500_000:
            continue                       # don't tint the whole housing
        layer[reg] = col
    out = cv2.addWeighted(layer, alpha, out, 1 - alpha, 0)
    for r in results:
        if r.status == "not_visible" or r.area_px > 500_000:
            continue
        col = _col(r)
        cs, _ = cv2.findContours((mask == r.part_id).astype(np.uint8),
                                 cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, cs, -1, col, thick)
    return out


def _label(img, text, y):
    cv2.putText(img, text, (60, y), cv2.FONT_HERSHEY_SIMPLEX, 3.2, (0, 0, 0), 14)
    cv2.putText(img, text, (60, y), cv2.FONT_HERSHEY_SIMPLEX, 3.2, (255, 255, 255), 6)


def render_array(case, mask_aligned, results, width=1800):
    """Side-by-side: CAD (highlighted) | Real (highlighted); absent red, misplaced amber."""
    cad_mask = case.mask                    # CAD frame
    cad = _paint(case.cad, cad_mask, results)
    real = _paint(case.real, mask_aligned, results)
    n_abs = sum(r.status == "absent" for r in results)
    n_pre = sum(r.status == "present" for r in results)
    n_mis = sum(r.misplaced for r in results)
    _label(cad, "CAD", 150)
    _label(real, f"REAL  present {n_pre}  absent {n_abs}  misplaced {n_mis}", 150)
    both = np.hstack([cad, real])
    s = width / both.shape[1]
    both = cv2.resize(both, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    # legend strip
    strip = np.full((90, both.shape[1], 3), 255, np.uint8)
    for i, (txt, col) in enumerate([("present", GREEN), ("ABSENT", RED), ("misplaced", AMBER)]):
        x = 30 + i * 230
        cv2.rectangle(strip, (x, 25), (x + 40, 65), col, -1)
        cv2.putText(strip, txt, (x + 55, 58), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 2)
    absent = ", ".join(r.name[-22:] for r in results if r.status == "absent") or "none"
    cv2.putText(strip, "absent: " + absent, (760, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 200), 2)
    return np.vstack([both, strip])


def render(case, mask_aligned, results, out_path, width=1800):
    cv2.imwrite(str(out_path), render_array(case, mask_aligned, results, width),
                [cv2.IMWRITE_JPEG_QUALITY, 90])
