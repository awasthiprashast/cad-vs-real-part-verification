# Problem 2 - architecture for correct location and dimensions

Goal: beyond "is it there", verify each present part is at the **right place** and has the **right size** compared with the CAD.

```mermaid
flowchart LR
  P[Real photo/s] --> C[1. Calibration + 6-DoF pose vs 3D CAD]
  M[3D CAD model] --> C
  C --> R[2. Render CAD with part IDs]
  P --> S[3. Segment real parts - SAM / features]
  R --> A[4. Match CAD part to real part]
  S --> A
  A --> X[5. Measure location + dimensions in mm]
  X --> T[6. Tolerance check]
  T --> O[Report + overlay: OK / missing / misplaced / wrong size / occluded]
```

1. **Camera calibration + pose.** Intrinsics once (checkerboard). Per photo, estimate the 6-DoF pose of the assembly against the **3D CAD**: coarse via 2D-3D keypoints / a learned pose net (e.g. render-and-compare, FoundationPose-style) then refine by minimising silhouette + edge error (ICP / ECC). Replaces today's 2D homography and removes the same-viewpoint assumption. A fiducial/jig or depth camera makes this far more robust and gives metric scale.
2. **Render with part IDs.** Render the CAD from the estimated pose to get the part-ID mask, visibility and the expected contour/centroid/size of every part (what the supplied mask is a sample of).
3. **Segment the real photo.** Class-agnostic instance masks (SAM / SAM 2, optionally fine-tuned on this part family) prompted by the rendered part regions. Optionally refine with a feature matcher (DINOv2/LoFTR) to separate near-identical bolts/nuts.
4. **Associate.** Hungarian matching of real instances to CAD parts using IoU + feature similarity + part class. Unmatched CAD part = absent; unmatched real instance = extra/unknown part. (This is the principled replacement of the Problem 1 heuristics.)
5. **Measure.**
   - *Location:* 2D centroid / contour offset (chamfer distance, IoU) between the rendered and the real part, in pixels then **mm** via pose/scale; with depth or multi-view, a true 3D position/orientation error per part (pose of the part relative to the housing, so global pose error cancels).
   - *Dimensions:* real-part size (bolt head across-flats, washer outer diameter, nut width, length) from the mask/edges via sub-pixel fitting (ellipse/polygon), converted to mm and compared with the CAD value. Needs known scale and, for accuracy, a fronto-parallel view, telecentric lens or a depth sensor.
6. **Tolerance & verdict.** Per-part tolerance table (from CAD/drawing: e.g. +-1 mm position, +-0.5 mm diameter) -> OK / misplaced / wrong size / wrong part / missing / occluded (low confidence -> re-capture). Output overlays (deviation vectors, colour-coded), JSON/CSV report, and the pass/fail for the assembly.

Practical notes
- **Multi-view / turntable** to cover hidden parts (15 of 32 here are not visible from one camera) and to reduce depth ambiguity.
- **Confidence everywhere:** a part is "unknown" when it is occluded, too small in pixels, or the pose fit is poor - never silently pass.
- **Metrology limit:** monocular 2D gives millimetre accuracy at best; for sub-mm use calibrated stereo/structured light or a depth camera, and compare point clouds to the CAD (cloud-to-mesh distance).
- **Data/validation:** synthetic training and test data comes cheaply from the CAD (render with randomised pose/background/lighting and injected defects: removed, shifted, wrong-size parts, as in the TestImage set).
- **Today's code as stage 0:** `align.py` ~ stage 1 (2D only), the supplied mask ~ stage 2, `score.py` ~ stages 3-4 (heuristic). The per-part best-match shift is already a rough location signal that could seed stage 5 (TestImage2's displaced bolts), but is too noisy to report yet.
