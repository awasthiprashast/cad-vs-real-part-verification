"""CLI:  python run.py --case data/AI_sample_CAD --real BG_00_TestImage.png --out outputs"""
import argparse, json
from pathlib import Path
from part_checker.io import load_case
from part_checker.score import check_parts
from part_checker.viz import render


def main():
    ap = argparse.ArgumentParser(description="Which CAD parts are present in the real photo?")
    ap.add_argument("--case", required=True, help="folder with CAD render, mask, JSON")
    ap.add_argument("--real", default=None, help="real photo (default: <case>/BG_00.png)")
    ap.add_argument("--cad", default="FG_00.png")
    ap.add_argument("--mask", default="Mask_00_00.bmp")
    ap.add_argument("--parts", default="0000.json")
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--no-align", action="store_true")
    ap.add_argument("--calib", default=None, help="calibration json (default: calibration/<case folder>.json if it exists)")
    a = ap.parse_args()
    real = Path(a.real) if a.real and Path(a.real).exists() else (Path(a.case) / a.real if a.real else None)
    case = load_case(a.case, real=real, cad=a.cad, mask=a.mask, parts=a.parts)
    cal = Path(a.calib) if a.calib else Path("calibration") / (Path(a.case).name + ".json")
    th = tuple(json.loads(cal.read_text())["thresholds"]) if cal.exists() else None
    print("thresholds:", th or "defaults", f"({cal})" if th else "")
    results, aligned = check_parts(case, align=not a.no_align, thresholds=th)
    tag = f"{Path(a.case).name}_{(real or Path('BG_00')).stem}"
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    render(case, aligned, results, out / f"{tag}.jpg")
    (out / f"{tag}.json").write_text(json.dumps(
        {"real": str(real), "parts": [r.dict() for r in results]}, indent=2))
    ab = [r.name for r in results if r.status == "absent"]
    print(f"{tag}: {sum(r.status=='present' for r in results)} present, {len(ab)} absent, "
          f"{sum(r.status=='not_visible' for r in results)} not visible")
    for n in ab: print("   ABSENT:", n)


if __name__ == "__main__":
    main()
