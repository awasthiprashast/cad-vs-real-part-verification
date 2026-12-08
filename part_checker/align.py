"""Global CAD<->real registration (ECC on gradient maps, masked to the part)."""
import cv2
import numpy as np
from .score import grad_map


def estimate_alignment(case, scale=0.25, sigma=2.0, iters=200, mode=cv2.MOTION_HOMOGRAPHY):
    """Homography H (full-res px) mapping CAD/mask coordinates -> real-image coordinates.
    Returns (H, cc) where cc is the ECC correlation (alignment quality)."""
    Gr = grad_map(case.real, scale, sigma)
    Gc = grad_map(case.cad, scale, sigma)
    sil = cv2.resize((case.mask > 0).astype(np.uint8), (Gc.shape[1], Gc.shape[0]),
                     interpolation=cv2.INTER_NEAREST)
    # slim 'template' mask: the CAD silhouette, slightly dilated
    m = cv2.dilate(sil, np.ones((15, 15), np.uint8))
    norm = lambda g: (g / (np.percentile(g[m > 0], 99) + 1e-6)).clip(0, 1).astype(np.float32)
    W = np.eye(3, dtype=np.float32)
    crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, iters, 1e-6)
    try:
        cc, W = cv2.findTransformECC(norm(Gc), norm(Gr), W, mode, crit, m, 5)
    except cv2.error:
        return np.eye(3), 0.0
    # W maps template(CAD) coords -> input(real) coords at working scale
    S = np.diag([scale, scale, 1.0])
    H = np.linalg.inv(S) @ W @ S
    return H, float(cc)


def warp_mask(mask, H, shape):
    return cv2.warpPerspective(mask, H, (shape[1], shape[0]), flags=cv2.INTER_NEAREST)
