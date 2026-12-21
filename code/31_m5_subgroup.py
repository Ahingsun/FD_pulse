"""Reviewer 2 comment 3b: does the validation accuracy of the Model 5 predictors depend on psychological scores, and are
its predicted probabilities calibrated? (analysis_plan.md stage 11, fixed 2026-12-15 before running)

The analysis team's patient-level Model 5 predictions were not retained, so the nine Model 5 predictors are refitted
with a Random Forest (500 trees, median imputation from the development cohort) on the 73 development patients with
the three major patterns and applied once to the 31 validation patients. Seeds 2025 (primary) and 2026-2035.

Outputs, per seed: validation accuracy and balanced accuracy in subgroups below vs at-or-above the development median
of STAI-State and of BDI-II (73 development patients); multiclass Brier score; calibration-in-the-large (mean
predicted probability vs observed proportion per class); the same for the development out-of-bag predictions.
Writes results_stage11/m5_subgroup.json and summary/m5_subgroup.md.

Usage: python 31_m5_subgroup.py <reanalysis folder>
"""
import hashlib
import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

BASE = sys.argv[1]
HERE = os.path.abspath(__file__)
HASH = hashlib.sha256(b"".join(open(f, "rb").read() for f in [HERE] + [os.path.join(BASE, "data", x) for x in
                      ("dev_features.csv", "val_features.csv")])).hexdigest()[:12]
M5 = ["BDI_score", "state_anx_score", "hyq_heat_score", "ED5Q_anx_dep", "Depth_Rt", "Energy_Right", "H2_f_R_Right",
      "Gradient_I1_Left", "Left_DLPFC_Right_FPC_HbR"]
NAMES = ["SDQS", "SSDC", "LSDH"]
SEEDS = list(range(2025, 2036))


def acc_ba(y, p):
    y, p = np.asarray(y), np.asarray(p)
    if len(y) == 0:
        return None, None
    rec = [np.mean(p[y == c] == c) for c in range(3) if np.any(y == c)]
    return float(np.mean(y == p)), float(np.mean(rec))


def calib(y, prob):
    y = np.asarray(y)
    onehot = np.eye(3)[y]
    return {"brier": float(np.mean(np.sum((prob - onehot) ** 2, 1))),
            "mean_predicted": prob.mean(0).round(4).tolist(), "observed": onehot.mean(0).round(4).tolist()}


def main():
    dev = pd.read_csv(os.path.join(BASE, "data", "dev_features.csv"), index_col=0)
    val = pd.read_csv(os.path.join(BASE, "data", "val_features.csv"), index_col=0)
    dev, val = dev[dev["y6"] <= 3].copy(), val[val["y6"] <= 3].copy()
    assert len(dev) == 73 and len(val) == 31
    yd, yv = dev["y6"].to_numpy(int) - 1, val["y6"].to_numpy(int) - 1
    med = dev[M5].median()
    Xd, Xv = dev[M5].fillna(med).to_numpy(float), val[M5].fillna(med).to_numpy(float)
    cut = {s: float(dev[s].median()) for s in ("state_anx_score", "BDI_score")}
    runs = []
    for seed in SEEDS:
        rf = RandomForestClassifier(n_estimators=500, random_state=seed, n_jobs=1, oob_score=True).fit(Xd, yd)
        prob = rf.predict_proba(Xv)
        pred = prob.argmax(1)
        r = {"seed": seed, "overall": dict(zip(("accuracy", "balanced_accuracy"), acc_ba(yv, pred))),
             "validation_calibration": calib(yv, prob), "development_oob_calibration": calib(yd, rf.oob_decision_function_),
             "oob_accuracy": float(rf.oob_score_), "subgroups": {}}
        for s, c in cut.items():
            lo = val[s].to_numpy() < c
            for name, m in (("below", lo), ("at_or_above", ~lo)):
                a, b = acc_ba(yv[m], pred[m])
                r["subgroups"][f"{s}_{name}"] = {"n": int(m.sum()), "correct": int((yv[m] == pred[m]).sum()),
                                                 "accuracy": a, "balanced_accuracy": b,
                                                 "class_counts": np.bincount(yv[m], minlength=3).tolist()}
        if seed == SEEDS[0]:
            r["validation_true"], r["validation_pred"] = yv.tolist(), pred.tolist()
        runs.append(r)
    out = {"code": HASH, "development_median": cut, "runs": runs,
           "validation_scores_below_median": {s: int((val[s] < c).sum()) for s, c in cut.items()}}
    os.makedirs(os.path.join(BASE, "results_stage11"), exist_ok=True)
    json.dump(out, open(os.path.join(BASE, "results_stage11", "m5_subgroup.json"), "w", encoding="utf-8"), indent=1)

    r0 = runs[0]
    L = ["# Stage 11: Model 5 predictors refitted, validation subgroups and calibration (reviewer 2, comment 3b)", "",
         "Claude-computed. The analysis team's patient-level Model 5 predictions were not retained; the nine Model 5 "
         "predictors were refitted (Random Forest, 500 trees) on the 73 development patients and applied once to the 31 "
         "validation patients. Primary seed 2025; 'seeds' = median (range) over 2025-2035.", "",
         f"Development medians: STAI-State {cut['state_anx_score']:.1f}, BDI-II {cut['BDI_score']:.1f}. "
         f"Validation patients below the median: STAI-State {out['validation_scores_below_median']['state_anx_score']}/31, "
         f"BDI-II {out['validation_scores_below_median']['BDI_score']}/31.", "",
         f"Overall (seed 2025): accuracy {r0['overall']['accuracy']:.3f}, balanced accuracy "
         f"{r0['overall']['balanced_accuracy']:.3f}; OOB accuracy {r0['oob_accuracy']:.3f}.", "",
         "| Subgroup | n (SDQS/SSDC/LSDH) | Correct | Accuracy | Balanced accuracy | Seeds accuracy |", "|---|---|---|---|---|---|"]
    for key in r0["subgroups"]:
        g = r0["subgroups"][key]
        accs = [x["subgroups"][key]["accuracy"] for x in runs]
        ba = "–" if g["balanced_accuracy"] is None else f"{g['balanced_accuracy']:.3f}"
        L.append(f"| {key} | {g['n']} ({'/'.join(map(str, g['class_counts']))}) | {g['correct']} | {g['accuracy']:.3f} | "
                 f"{ba} | {np.median(accs):.3f} ({min(accs):.3f}–{max(accs):.3f}) |")
    vc, dc = r0["validation_calibration"], r0["development_oob_calibration"]
    bri = [x["validation_calibration"]["brier"] for x in runs]
    L += ["", f"Calibration (seed 2025). Validation multiclass Brier score {vc['brier']:.3f} (seeds {np.median(bri):.3f}, "
          f"{min(bri):.3f}–{max(bri):.3f}); development OOB {dc['brier']:.3f}; uninformative reference "
          f"(predicting the development class proportions) {calib(yv, np.tile(np.bincount(yd, minlength=3) / len(yd), (31, 1)))['brier']:.3f}.",
          "Mean predicted probability vs observed proportion, validation: " + ", ".join(
              f"{n} {p:.3f} vs {o:.3f}" for n, p, o in zip(NAMES, vc["mean_predicted"], vc["observed"])) + ".",
          "Development OOB: " + ", ".join(f"{n} {p:.3f} vs {o:.3f}" for n, p, o in
                                          zip(NAMES, dc["mean_predicted"], dc["observed"])) + "."]
    open(os.path.join(BASE, "summary", "m5_subgroup.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print(f"wrote summary/m5_subgroup.md, code {HASH}")


if __name__ == "__main__":
    main()
