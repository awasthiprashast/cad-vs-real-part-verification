"""Synthetic defect benchmark built from one complete photo + its part mask.

Operations on a *bolt stack* (parts that sit at the same spot, e.g. washer + nut):
  remove    stack replaced by plate texture (donor patch from the clean plate,
            colour-matched, feathered) or Telea inpainting  -> label 'absent'
  displace  stack removed from its place and pasted shifted + rotated -> 'displaced'
  occlude   random scribble / blob drawn over the stack               -> 'occluded'
Everything else stays 'ok'. Ground truth is exact because we know the masks.
"""
from dataclasses import dataclass
import cv2
import numpy as np

OPS = ("remove", "displace", "occlude")


def _k(n):
    return np.ones((n, n), np.uint8)


def stacks(mask, area_px, min_area=15000, link=100):
    """Editable bolt stacks (see placement.group_parts), excluding the housing."""
    from .placement import group_parts
    housing = max(area_px, key=area_px.get)
    ids = [i for i in area_px if i != housing and area_px[i] <= 100_000]   # skip plates/housing
    gs = group_parts(mask, area_px, ids, link)
    return [g for g in gs if sum(area_px[i] for i in g) >= min_area]


class Editor:
    def __init__(self, real, mask, housing_id, groups, seed=0):
        self.real, self.mask, self.groups = real, mask, groups
        self.rng = np.random.default_rng(seed)
        plate = cv2.erode((mask == housing_id).astype(np.uint8), _k(25))
        other = cv2.dilate(((mask != housing_id) & (mask > 0)).astype(np.uint8), _k(61))
        self.plate_ok = (plate > 0) & (other == 0)

    def _region(self, g):
        r = np.isin(self.mask, g).astype(np.uint8)
        n, lab, st, _ = cv2.connectedComponentsWithStats(r)
        keep = [i for i in range(1, n) if st[i, cv2.CC_STAT_AREA] >= 0.1 * r.sum()]
        if not keep and n > 1:                       # fragmented: keep the largest piece
            keep = [1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))]
        r = np.isin(lab, keep).astype(np.uint8)      # drop stray mask islands
        return cv2.dilate(r, _k(17))

    def _fill_plate(self, img, region):
        ys, xs = np.nonzero(region)
        y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
        h, w = y1 - y0, x1 - x0
        if self.rng.random() < 0.3:      # smooth inpainting variant
            return cv2.inpaint(img, region * 255, 9, cv2.INPAINT_TELEA)
        valid = cv2.erode(self.plate_ok.astype(np.uint8), np.ones((h, w), np.uint8))
        vy, vx = np.nonzero(valid)
        if len(vy) == 0:
            return cv2.inpaint(img, region * 255, 9, cv2.INPAINT_TELEA)
        cy0, cx0 = (y0 + y1) // 2, (x0 + x1) // 2
        near = np.hypot(vy - cy0, vx - cx0) < 350       # similar lighting as the hole
        if near.any():
            vy, vx = vy[near], vx[near]
        k = self.rng.integers(len(vy))
        cy, cx = vy[k], vx[k]                       # centre of donor box
        dy0, dx0 = cy - h // 2, cx - w // 2
        donor = self.real[dy0:dy0 + h, dx0:dx0 + w].astype(np.float32)
        ring = (cv2.dilate(region, _k(31)) - region) > 0
        ring &= self.plate_ok | (self.mask == self.mask[ring].max())
        tgt = img[ring].mean(0) if ring.any() else donor.mean((0, 1))
        donor += tgt - donor.mean((0, 1))           # colour match
        a = cv2.GaussianBlur(region[y0:y1, x0:x1].astype(np.float32), (0, 0), 4)[..., None]
        out = img.astype(np.float32).copy()
        out[y0:y1, x0:x1] = a * donor + (1 - a) * out[y0:y1, x0:x1]
        return np.clip(out, 0, 255).astype(np.uint8)

    def remove(self, img, g):
        return self._fill_plate(img, self._region(g))

    def displace(self, img, g):
        region = self._region(g)
        src = img.copy()
        out = self._fill_plate(img, region)
        ys, xs = np.nonzero(region)
        c = (float(xs.mean()), float(ys.mean()))
        ang = self.rng.uniform(-20, 20)
        d = self.rng.uniform(28, 55); th = self.rng.uniform(0, 2 * np.pi)
        M = cv2.getRotationMatrix2D(c, ang, 1.0)
        M[:, 2] += (d * np.cos(th), d * np.sin(th))
        h, w = img.shape[:2]
        patch = cv2.warpAffine(src, M, (w, h), flags=cv2.INTER_LINEAR)
        a = cv2.warpAffine(cv2.GaussianBlur(region.astype(np.float32), (0, 0), 3), M, (w, h))[..., None]
        return np.clip(a * patch + (1 - a) * out, 0, 255).astype(np.uint8), d

    def occlude(self, img, g):
        region = self._region(g)
        ys, xs = np.nonzero(region)
        cx, cy, r = int(xs.mean()), int(ys.mean()), int(max(np.ptp(xs), np.ptp(ys)) / 2.6)
        col = [tuple(int(v) for v in self.rng.integers(0, 255, 3)), (30, 60, 110), (40, 40, 40)][self.rng.integers(3)]
        out = img.copy()
        if self.rng.random() < 0.5:     # scribble
            pts = self.rng.normal([cx, cy], r * 0.45, (40, 2)).astype(np.int32)
            cv2.polylines(out, [pts], False, col, max(6, r // 8), cv2.LINE_AA)
        else:                           # blob
            cv2.ellipse(out, (cx, cy), (int(r * self.rng.uniform(.5, 1)), int(r * self.rng.uniform(.5, 1))),
                        self.rng.uniform(0, 180), 0, 360, col, -1, cv2.LINE_AA)
        return out

    def sample(self, n_edits=None):
        """Returns image, labels{part_id: ok|absent|displaced|occluded}, edits list."""
        labels = {i: "ok" for g in self.groups for i in g}
        img = self.real.copy(); edits = []
        k = n_edits if n_edits is not None else int(self.rng.integers(0, 4))
        for gi in self.rng.permutation(len(self.groups))[:k]:
            g = self.groups[gi]; op = OPS[self.rng.integers(3)]
            if op == "remove":
                img = self.remove(img, g); lab = "absent"
            elif op == "displace":
                img, _ = self.displace(img, g); lab = "displaced"
            else:
                img = self.occlude(img, g); lab = "occluded"
            for i in g:
                labels[i] = lab
            edits.append((tuple(g), op))
        return img, labels, edits
