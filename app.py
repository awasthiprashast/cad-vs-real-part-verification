"""Interactive demo:   streamlit run app.py"""
import dataclasses, json
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import streamlit as st
from part_checker.io import load_case
from part_checker.align import estimate_alignment
from part_checker.score import check_parts
from part_checker.benchmark import Editor, stacks
from part_checker.viz import render_array

st.set_page_config(page_title="CAD vs Real part checker", layout="wide")
st.title("CAD vs Real: part presence and placement check")

case_dir = st.sidebar.text_input("Case folder", "data/AI_sample_CAD")
case_path = Path(case_dir)
if not (case_path / "FG_00.png").exists():
    st.error(f"No case found in {case_dir}"); st.stop()


@st.cache_resource(show_spinner="Loading case and aligning CAD to photo...")
def load(case_dir):
    case = load_case(case_dir)
    H, cc = estimate_alignment(case)
    return case, H, cc


case, H, cc = load(case_dir)
photos = sorted(p.name for p in case_path.glob("*.png") if p.name.startswith("BG_"))
src = st.sidebar.radio("Real photo source", ["Pick from folder", "Upload", "Inject synthetic defect"])
real = None
if src == "Pick from folder":
    name = st.sidebar.selectbox("Photo", photos)
    real = cv2.imread(str(case_path / name), cv2.IMREAD_COLOR)
elif src == "Upload":
    up = st.sidebar.file_uploader("Real photo", type=["png", "jpg", "jpeg"])
    if up:
        real = cv2.imdecode(np.frombuffer(up.read(), np.uint8), cv2.IMREAD_COLOR)
        if real.shape[:2] != case.mask.shape:
            st.sidebar.warning("Resized to the mask resolution")
            real = cv2.resize(real, (case.mask.shape[1], case.mask.shape[0]))
else:
    seed = st.sidebar.number_input("Seed", 0, 9999, 1)
    n = st.sidebar.slider("Number of edited bolt stacks", 1, 4, 2)
    from part_checker.align import warp_mask
    area = {int(i): int((case.mask == i).sum()) for i in np.unique(case.mask) if i}
    housing = max(area, key=area.get)
    aligned = warp_mask(case.mask, H, case.real.shape)
    ed = Editor(case.real, aligned, housing, stacks(aligned, area), seed=int(seed))
    real, labels, edits = ed.sample(n_edits=n)
    st.sidebar.write("Injected:", [f"{op} {g}" for g, op in edits])
if real is None:
    st.info("Upload a photo to begin."); st.stop()

cal = Path("calibration") / (case_path.name + ".json")
th = tuple(json.loads(cal.read_text())["thresholds"]) if cal.exists() else None
results, aligned_mask = check_parts(dataclasses.replace(case, real=real), H=H, thresholds=th)
img = render_array(case, aligned_mask, results)
st.image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), width="stretch")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Present", sum(r.status == "present" for r in results))
c2.metric("Absent", sum(r.status == "absent" for r in results))
c3.metric("Misplaced", sum(getattr(r, "misplaced", False) for r in results))
c4.metric("Not visible from this view", sum(r.status == "not_visible" for r in results))
df = pd.DataFrame([r.dict() for r in results])
st.dataframe(df, width="stretch", hide_index=True)
st.download_button("Download report (JSON)", json.dumps([r.dict() for r in results], indent=2),
                   "report.json", "application/json")
st.caption(f"CAD-to-photo alignment quality (ECC correlation): {cc:.2f} | thresholds: {th or 'defaults'}")
