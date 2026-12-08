"""Tune thresholds on the calibration seed, report on the held-out seed.
    python -m part_checker.analyze
Writes outputs/benchmark/{metrics.json, confusion_*.png, placement_roc.png} and docs/RESULTS.md
"""
import itertools, json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import argparse
OUT = Path("outputs/benchmark")


def predict_absent(df, a, b, c):
    ev = np.maximum(df.dE / a, np.minimum(df.edge / b, df.tex / c))
    return ev < 1


def prf(y, p):
    tp, fp, fn = int((y & p).sum()), int((~y & p).sum()), int((y & ~p).sum())
    pr = tp / (tp + fp) if tp + fp else 0.0
    rc = tp / (tp + fn) if tp + fn else 0.0
    return dict(tp=tp, fp=fp, fn=fn, precision=pr, recall=rc,
                f1=2 * pr * rc / (pr + rc) if pr + rc else 0.0)


def tune(df):
    y = (df.label == "absent").values
    grid = itertools.product([6, 8, 10, 12, 15, 20], [2, 3, 3.4, 4, 5, 6], [0.2, 0.35, 0.5, 0.75, 1.0])
    best = max(((prf(y, predict_absent(df, *g).values)["f1"], g) for g in grid), key=lambda t: t[0])
    return best[1], best[0]


def ablation(df, a, b, c):
    y = (df.label == "absent").values
    rows = {
        "contrast only (dE)": df.dE < a,
        "edge only": df.edge < b,
        "texture only": df.tex < c,
        "combined (final)": predict_absent(df, a, b, c),
    }
    return {k: prf(y, v.values) for k, v in rows.items()}


def confusion(df, pred_absent, title, path):
    labs = ["ok", "displaced", "occluded", "absent"]
    m = np.array([[int(((df.label == l) & (pred_absent == (pa))).sum()) for pa in (False, True)] for l in labs])
    fig, ax = plt.subplots(figsize=(4.2, 3.4))
    ax.imshow(m, cmap="Blues")
    ax.set_xticks([0, 1], ["called present", "called absent"]); ax.set_yticks(range(4), labs)
    for i in range(4):
        for j in range(2):
            ax.text(j, i, m[i, j], ha="center", va="center", color="black")
    ax.set_title(title, fontsize=9); fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)
    return m


def placement(cal, test):
    def sub(d):
        d = d[(d.place.notna()) & (d.label.isin(["ok", "displaced"]))]
        return d, (d.label == "displaced").values
    dc, yc = sub(cal); dt, yt = sub(test)
    ths = np.arange(5, 80, 1.0)
    f1s = [prf(yc, (dc.place >= t).values)["f1"] for t in ths]
    t = float(ths[int(np.argmax(f1s))])
    # ROC on test
    pts = [((dt.place >= x)[~yt].mean(), (dt.place >= x)[yt].mean()) for x in ths]
    fig, ax = plt.subplots(figsize=(3.6, 3.4))
    ax.plot(*zip(*pts)); ax.plot([0, 1], [0, 1], "--", c="grey")
    ax.set_xlabel("false positive rate"); ax.set_ylabel("recall (displaced)")
    ax.set_title("Displacement detection ROC (held-out)", fontsize=9); fig.tight_layout()
    fig.savefig(OUT / "placement_roc.png", dpi=130); plt.close(fig)
    return t, prf(yt, (dt.place >= t).values), len(dt), int(yt.sum())


def main(calib_name=None, base_absent=()):
    cal = pd.read_csv(OUT / "raw_seed0.csv"); test = pd.read_csv(OUT / "raw_seed1.csv")
    # parts already missing in the base photo are absent in every sample, whatever was edited
    for d in (cal, test):
        d.loc[d.part_id.isin(base_absent), "label"] = "absent"
    (a, b, c), f1c = tune(cal)
    yt = (test.label == "absent").values
    pa = predict_absent(test, a, b, c)
    metrics = {"thresholds": dict(dE=a, edge=b, tex=c), "calibration_f1": f1c,
               "absent_detection_heldout": prf(yt, pa.values),
               "ablation_heldout": ablation(test, a, b, c),
               "false_alarm_rate_on_ok": float(pa[test.label == "ok"].mean()),
               "absent_called_on_displaced": float(pa[test.label == "displaced"].mean()),
               "absent_called_on_occluded": float(pa[test.label == "occluded"].mean()),
               "n_parts_heldout": int(len(test)), "n_absent_heldout": int(yt.sum())}
    confusion(test, pa, "Held-out: presence verdict vs truth", OUT / "confusion_presence.png")
    t, pm, n, npos = placement(cal, test)
    metrics["placement"] = dict(threshold_px=t, heldout=pm, n=n, n_displaced=npos)
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2))
    if calib_name:
        Path("calibration").mkdir(exist_ok=True)
        Path("calibration", calib_name + ".json").write_text(json.dumps(
            {"thresholds": [a, b, c], "placement_px": metrics["placement"]["threshold_px"]}, indent=2))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="outputs/benchmark")
    ap.add_argument("--name", default=None, help="write calibration/<name>.json")
    ap.add_argument("--base-absent", default="", help="comma list of part ids already missing in the base photo")
    a = ap.parse_args()
    OUT = Path(a.dir)
    main(a.name, [int(x) for x in a.base_absent.split(",") if x])
