"""Stage 10 summary (analysis_plan.md stage 10): analysis a (29_parsimonious.py) and analysis b (28_xgb_stage10.py)
on the three major patterns (3m) and the six patterns (6).

Validation metrics of the primary seed (2025) with patient bootstrap 95% CIs (2,000 resamples, rng 2025), accuracy
against the development majority-class baseline (exact one-sided binomial test), class-wise sensitivity and
specificity, and the median (range) over seeds 2025-2035. Writes summary/stage10.md and summary/stage10_table.csv.

Usage: python 30_stage10_summary.py <reanalysis folder>
"""
import glob
import json
import os
import re
import sys

import numpy as np
import pandas as pd
from scipy.stats import binomtest

BASE = sys.argv[1]
R = os.path.join(BASE, "results_stage10")
NAMES = {"3m": ["SDQS", "SSDC", "LSDH"], "6": ["SDQS", "SSDC", "LSDH", "FRDO", "DHSS", "TACH"]}
TITLE = {"3m": "Three major patterns (SDQS, SSDC, LSDH)", "6": "Six patterns"}
PATTERN_Q = ["biheogiche", "biwiheoyak", "ganwibulhwa", "eumsikjeongche", "biwiseupyeol", "hanyeolchakjap", "qstn_ptn",
             "hyq_cold_score", "hyq_heat_score", "hsq_def_score", "hsq_exc_score", "phlegm_score", "sikjeok_score",
             "sikjeok", "bigiheoq_score", "bigiheo", "wigiheoq_score", "wigiheo"]
OTHER_Q = [f"Rome_Q{i}" for i in range(1, 8)] + ["Rome_type", "VAS_v1", "BDI_score", "ED5Q_mobility", "ED5Q_self_care",
                                                 "ED5Q_daily_life", "ED5Q_pain", "ED5Q_anx_dep", "NDI_freq", "NDI_intensity",
                                                 "NDI_Interference", "NDI_score", "state_anx_score", "trait_anx_score"]
CLINICAL = ["sex", "age", "height", "weight", "BMI", "muscle", "fat", "fat_rate", "PR_v1", "mense", "sBP_v2", "dBP_v2",
            "PR_v2", "BT_v2", "sBP_v2.1", "dBP_v2.1"]


def modality(c):
    if c in PATTERN_Q:
        return "pattern questionnaire"
    if c in OTHER_Q:
        return "other questionnaire"
    if c in CLINICAL:
        return "demographic/clinical"
    if re.search("PFC|FPC|OFC|Hb[ORT]|nirs", c):
        return "fNIRS"
    if c.startswith("HRV") or "ECG" in c:
        return "ECG/HRV"
    return "pulse"


def cm_metrics(y, p, k):
    cm = np.zeros((k, k), int)
    for a, b in zip(y, p):
        cm[a, b] += 1
    tp = np.diag(cm).astype(float); sup = cm.sum(1); prd = cm.sum(0); n = cm.sum()
    rec = np.divide(tp, sup, out=np.full(k, np.nan), where=sup > 0)
    prec = np.divide(tp, prd, out=np.zeros(k), where=prd > 0)
    f1 = np.where((prec + np.nan_to_num(rec)) > 0, 2 * prec * np.nan_to_num(rec) / (prec + np.nan_to_num(rec) + 1e-300), 0.0)
    present, seen = sup > 0, (sup > 0) | (prd > 0)
    return tp.sum() / n, np.nanmean(rec[present]), f1[seen].mean()


def boot(y, p, k):
    y, p = np.asarray(y), np.asarray(p)
    rng = np.random.default_rng(2025)
    b = np.array([cm_metrics(y[i], p[i], k) for i in (rng.integers(0, len(y), len(y)) for _ in range(2000))])
    lo, hi = np.nanpercentile(b, 2.5, axis=0), np.nanpercentile(b, 97.5, axis=0)
    return {k: (float(lo[i]), float(hi[i])) for i, k in enumerate(("acc", "ba", "f1"))}   # plain floats for the csv


def describe(v, y, p, k, maj):
    """One validation result -> dict of the reported numbers."""
    ci = boot(y, p, k)
    base = float(np.mean(np.asarray(y) == maj))
    pval = binomtest(int(round(v["accuracy"] * v["n"])), v["n"], base, alternative="greater").pvalue
    return {"n": v["n"], "acc": v["accuracy"], "acc_ci": ci["acc"], "baseline_acc": base, "p_vs_baseline": pval,
            "ba": v["balanced_accuracy"], "ba_ci": ci["ba"], "f1": v["macro_f1"], "f1_ci": ci["f1"],
            "sens": v["recall"], "spec": v["specificity"], "cm": v["confusion_matrix"]}


def f3(x):
    return "–" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.3f}"


def ci(t):
    return f"{t[0]:.3f}–{t[1]:.3f}"


def med(xs):
    xs = [x for x in xs if x is not None]
    return f"{np.median(xs):.3f} ({min(xs):.3f}–{max(xs):.3f})" if xs else "–"


def main():
    lines = ["# Stage 10: two analysis methods × two targets (analysis_plan.md, fixed 2026-12-14)", "",
             "Analysis a = parsimonious models (Python reconstruction, feature selection inside each LOOCV fold); "
             "analysis b = high-dimensional XGBoost with iterative pruning. Candidates exclude the doctor's ratings and "
             "EDA/SCR (380 columns); pool PX also excludes the 18 pattern-questionnaire columns. Validation numbers are "
             "the primary seed 2025 with patient bootstrap 95% CIs; 'seeds' = median (range) over seeds 2025–2035. "
             "Baseline = development majority class (SDQS). Claude-computed; the researcher decided on 2026-12-14 "
             "that these results go into the manuscript.", ""]
    rows = []
    for t in ("3m", "6"):
        k = len(NAMES[t])
        lines += [f"## {TITLE[t]}", ""]
        # ---------------- analysis a
        lines += ["### Analysis a: parsimonious models", "",
                  "| Pool | Chosen | Nested LOOCV macro F1 / BA / acc | Validation acc (95% CI) | Baseline acc (p) | "
                  "Validation BA (95% CI) | Validation macro F1 (95% CI) | Seeds BA | Seeds macro F1 |",
                  "|---|---|---|---|---|---|---|---|---|"]
        detail = []
        for pool in ("P", "PX"):
            path = os.path.join(R, "pars", f"t{t}_{pool}.json")
            if not os.path.exists(path):
                lines.append(f"| {pool} | not run | | | | | | | |")
                continue
            a = json.load(open(path, encoding="utf-8"))
            ch, nl = a["choice"], a["nested_loocv"][a["choice"]]
            f0 = a["final"][0]
            if f0["validation"] is None:
                lines.append(f"| {pool} | {ch} | set empty on full development data | | | | | | |")
                continue
            d = describe(f0["validation"], f0["validation_true"], f0["validation_pred"], k, 0)
            sb = [f["validation"]["balanced_accuracy"] if f["validation"] else None for f in a["final"]]
            sf = [f["validation"]["macro_f1"] if f["validation"] else None for f in a["final"]]
            lines.append(f"| {pool} | {ch} | {f3(nl['macro_f1'])} / {f3(nl['balanced_accuracy'])} / {f3(nl['accuracy'])} | "
                         f"{f3(d['acc'])} ({ci(d['acc_ci'])}) | {f3(d['baseline_acc'])} (p = {d['p_vs_baseline']:.3f}) | "
                         f"{f3(d['ba'])} ({ci(d['ba_ci'])}) | {f3(d['f1'])} ({ci(d['f1_ci'])}) | {med(sb)} | {med(sf)} |")
            rows.append({"target": t, "analysis": "a", "set": pool, "choice": ch, "nested_macro_f1": nl["macro_f1"],
                         "nested_ba": nl["balanced_accuracy"], "nested_acc": nl["accuracy"], **{
                             kk: vv for kk, vv in d.items() if kk not in ("cm", "sens", "spec")}})
            detail += [f"**Pool {pool}.** Nested LOOCV macro F1 of all combinations: " + ", ".join(
                f"{key} {f3(v.get('macro_f1'))}" for key, v in a["nested_loocv"].items()) + ".",
                f"Final predictors (seed 2025, {len(f0['features'])}): " + ", ".join(
                    f"{c} [{modality(c)}]" for c in f0["features"]) + ".",
                "Class-wise validation sensitivity / specificity: " + ", ".join(
                    f"{n} {f3(s)}/{f3(sp)}" for n, s, sp in zip(NAMES[t], d["sens"], d["spec"])) + ".",
                f"Confusion matrix (rows true, columns predicted; {', '.join(NAMES[t])}): {d['cm']}."]
            if "importance" in f0:
                detail.append("Importance (Gini / permutation on development data): " + ", ".join(
                    f"{c} {v['gini']:.3f}/{v['permutation']:.3f}" for c, v in
                    sorted(f0["importance"].items(), key=lambda kv: -kv[1]["permutation"])) + ".")
            if "fit_info" in f0 and f0["fit_info"]:
                detail.append(f"Fit info: {f0['fit_info']}.")
            sizes = {s: f"{np.median(v):.0f} ({min(v)}–{max(v)})" for s, v in a["fold_set_sizes"].items()}
            detail.append(f"Set sizes across LOOCV folds, median (range): {sizes}.")
            detail.append("")
        lines += [""] + detail
        # ---------------- analysis b
        lines += ["### Analysis b: XGBoost with iterative pruning", "",
                  "| Set | n candidates → final | Internal test acc / BA / macro F1 | Validation acc (95% CI) | "
                  "Baseline acc (p) | Validation BA (95% CI) | Validation macro F1 (95% CI) | Seeds BA | Seeds macro F1 |",
                  "|---|---|---|---|---|---|---|---|---|"]
        detail = []
        for s in ("P", "PX", "B", "O"):
            files = sorted(glob.glob(os.path.join(R, "xgb", f"t{t}_{s}_seed*.json")))
            res = {json.load(open(f, encoding="utf-8"))["seed"]: json.load(open(f, encoding="utf-8")) for f in files}
            if 2025 not in res:
                lines.append(f"| {s} | not run | | | | | | | |")
                continue
            r = res[2025]
            d = describe(r["validation"], r["validation_true"], r["validation_pred"], k, 0)
            it = r["internal_test"]
            lines.append(f"| {s} | {r['n_candidates']} → {r['n_final']} | {f3(it['accuracy'])} / {f3(it['balanced_accuracy'])} / "
                         f"{f3(it['macro_f1'])} | {f3(d['acc'])} ({ci(d['acc_ci'])}) | {f3(d['baseline_acc'])} "
                         f"(p = {d['p_vs_baseline']:.3f}) | {f3(d['ba'])} ({ci(d['ba_ci'])}) | {f3(d['f1'])} ({ci(d['f1_ci'])}) | "
                         f"{med([x['validation']['balanced_accuracy'] for x in res.values()])} | "
                         f"{med([x['validation']['macro_f1'] for x in res.values()])} |")
            rows.append({"target": t, "analysis": "b", "set": s, "n_final": r["n_final"], "n_seeds": len(res),
                         "internal_acc": it["accuracy"], "internal_ba": it["balanced_accuracy"],
                         "internal_f1": it["macro_f1"], "cv_acc_last_round": r["rounds"][-1]["cv_accuracy"],
                         **{kk: vv for kk, vv in d.items() if kk not in ("cm", "sens", "spec")}})
            mod = pd.Series([modality(c) for c in r["final_features"]]).value_counts().to_dict()
            detail += [f"**Set {s}.** Final features by modality: {mod}. Rounds {len(r['rounds'])}, last-round CV accuracy "
                       f"{r['rounds'][-1]['cv_accuracy']:.3f} ± {r['rounds'][-1]['cv_sd']:.3f}; training accuracy "
                       f"{r['train']['accuracy']:.3f}.",
                       "Class-wise validation sensitivity / specificity: " + ", ".join(
                           f"{n} {f3(se)}/{f3(sp)}" for n, se, sp in zip(NAMES[t], d["sens"], d["spec"])) + ".",
                       f"Confusion matrix: {d['cm']}.", ""]
        lines += [""] + detail
    lines += ["## Original submitted Random Forest Model 5 (analysis team, for reference)", "",
              "Three major patterns, validation n = 31: accuracy 0.355 (95% CI 0.194–0.516), balanced accuracy 0.395, "
              "macro F1 0.339; baseline 0.452 (manuscript Results)."]
    os.makedirs(os.path.join(BASE, "summary"), exist_ok=True)
    open(os.path.join(BASE, "summary", "stage10.md"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    pd.DataFrame(rows).to_csv(os.path.join(BASE, "summary", "stage10_table.csv"), index=False)
    print(f"wrote summary/stage10.md ({len(lines)} lines) and summary/stage10_table.csv ({len(rows)} rows)")   # console is cp949


if __name__ == "__main__":
    main()
