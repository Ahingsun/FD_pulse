"""Stage 13 summary (analysis_plan.md stage 13): XGBoost (analysis b) on set PS, the 380 candidates minus the six
STPI-FD sub-scores and qstn_ptn (373 columns), for the three major patterns (3m) and the six patterns (6).
Set P and PX rows from stage 10 are shown beside it for comparison. Helper functions are reused from
30_stage10_summary.py so the metrics are computed identically. Writes summary/stage13.md and summary/stage13_table.csv.

Usage: python 37_stage13_summary.py <reanalysis folder>
"""
import glob
import importlib.util
import json
import os
import sys

import pandas as pd

BASE = sys.argv[1]
spec = importlib.util.spec_from_file_location("s10", os.path.join(BASE, "code", "30_stage10_summary.py"))
s10 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(s10)
STPI = ["biheogiche", "biwiheoyak", "ganwibulhwa", "eumsikjeongche", "biwiseupyeol", "hanyeolchakjap", "qstn_ptn"]
SRC = {"P": "results_stage10", "PX": "results_stage10", "PS": "results_stage13"}


def main():
    lines = ["# Stage 13: XGBoost without the STPI-FD sub-scores only (analysis_plan.md, fixed 2026-12-21)", "",
             "Set PS = set P (380 candidates) minus the six STPI-FD sub-scores and qstn_ptn (373). Sets P and PX are the "
             "stage 10 results, shown for comparison. Validation numbers are the primary seed 2025 with patient bootstrap "
             "95% CIs; 'seeds' = median (range) over seeds 2025–2035. Claude-computed at the researcher's request "
             "(2026-12-17, reply to reviewer 2 comment 2); intended for the response letter.", ""]
    rows = []
    for t in ("3m", "6"):
        k = len(s10.NAMES[t])
        lines += [f"## {s10.TITLE[t]}", "",
                  "| Set | n candidates → final | STPI-FD in final | Internal test acc / BA / macro F1 | Validation acc (95% CI) | "
                  "Baseline acc (p) | Validation BA (95% CI) | Validation macro F1 (95% CI) | Seeds acc | Seeds BA | Seeds macro F1 |",
                  "|---|---|---|---|---|---|---|---|---|---|---|"]
        detail = []
        for s in ("P", "PX", "PS"):
            files = sorted(glob.glob(os.path.join(BASE, SRC[s], "xgb", f"t{t}_{s}_seed*.json")))
            res = {}
            for f in files:
                j = json.load(open(f, encoding="utf-8"))
                res[j["seed"]] = j
            r = res[2025]
            d = s10.describe(r["validation"], r["validation_true"], r["validation_pred"], k, 0)
            it = r["internal_test"]
            stpi = [c for c in r["final_features"] if c in STPI]
            lines.append(f"| {s} | {r['n_candidates']} → {r['n_final']} | {', '.join(stpi) if stpi else 'none'} | "
                         f"{s10.f3(it['accuracy'])} / {s10.f3(it['balanced_accuracy'])} / {s10.f3(it['macro_f1'])} | "
                         f"{s10.f3(d['acc'])} ({s10.ci(d['acc_ci'])}) | {s10.f3(d['baseline_acc'])} (p = {d['p_vs_baseline']:.3f}) | "
                         f"{s10.f3(d['ba'])} ({s10.ci(d['ba_ci'])}) | {s10.f3(d['f1'])} ({s10.ci(d['f1_ci'])}) | "
                         f"{s10.med([x['validation']['accuracy'] for x in res.values()])} | "
                         f"{s10.med([x['validation']['balanced_accuracy'] for x in res.values()])} | "
                         f"{s10.med([x['validation']['macro_f1'] for x in res.values()])} |")
            rows.append({"target": t, "set": s, "n_final": r["n_final"], "n_seeds": len(res), "stpi_in_final": ";".join(stpi),
                         **{kk: vv for kk, vv in d.items() if kk not in ("cm", "sens", "spec")}})
            n_stpi_seeds = sum(any(c in STPI for c in x["final_features"]) for x in res.values())
            mod = pd.Series([s10.modality(c) for c in r["final_features"]]).value_counts().to_dict()
            detail += [f"**Set {s}** ({len(res)} seeds; STPI-FD sub-score kept in the final model in {n_stpi_seeds} seeds). "
                       f"Final features by modality (seed 2025): {mod}.",
                       "Class-wise validation sensitivity / specificity: " + ", ".join(
                           f"{n} {s10.f3(se)}/{s10.f3(sp)}" for n, se, sp in zip(s10.NAMES[t], d["sens"], d["spec"])) + ".",
                       f"Confusion matrix: {d['cm']}.", ""]
        lines += [""] + detail
    os.makedirs(os.path.join(BASE, "summary"), exist_ok=True)
    open(os.path.join(BASE, "summary", "stage13.md"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    pd.DataFrame(rows).to_csv(os.path.join(BASE, "summary", "stage13_table.csv"), index=False)
    print(f"wrote summary/stage13.md ({len(lines)} lines) and summary/stage13_table.csv ({len(rows)} rows)")


if __name__ == "__main__":
    main()
