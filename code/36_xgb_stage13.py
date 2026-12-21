"""Stage 13: XGBoost without the STPI-FD only (analysis_plan.md stage 13, fixed 2026-12-21, Reviewer 2 comment 2).

Copy of 28_xgb_stage10.py with one more set, 'PS' = the 380 candidates without the six STPI-FD sub-scores and the
pattern assigned by the STPI-FD (373 columns); results go to results_stage13. Kept as a copy so that the code hash
of the stage 10 results does not change.

Stage 10 description:

Same procedure as 02_xgb_reanalysis.py (copied, family 'xgb' only): 8:2 random split of the development cohort,
standardization fitted on the training set, randomized search (30 settings, stratified 5-fold accuracy) inside the
training set, pruning of zero-gain features with reshuffling for up to eight rounds, XGBoost native missing handling,
final model applied once to the internal test set and the temporal-validation cohort.

Changes from 02 (plan stage 10):
  - candidates exclude the doctor's ratings (han/yeol/heo/sil_score_v2) and the EDA/SCR features: 380 columns;
  - targets: '3m' = three major patterns (SDQS, SSDC, LSDH; development 73, validation 31), '6' = six patterns;
  - sets: P = all 380, PX = without the 18 pattern-questionnaire columns, B = bio-signals only, O = non-pattern
    questionnaires only;
  - output carries a code hash; a finished result with the same hash is skipped.

Usage: python 36_xgb_stage13.py <reanalysis folder> <target 3m|6> <set P|PX|B|O|PS> <seed>
"""
import hashlib
import json
import math
import os
import sys
import time

import numpy as np
import pandas as pd
import xgboost as xgb

BASE, TARGET, FSET, SEED = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
OUT = os.path.join(BASE, "results_stage13", "xgb")
N_ITER, N_FOLDS, MAX_ROUNDS, NTHREAD = 30, 5, 8, 1
assert TARGET in ("3m", "6") and FSET in ("P", "PX", "B", "O", "PS"), (TARGET, FSET)
HASH = hashlib.sha256(b"".join(open(f, "rb").read() for f in [__file__] + [os.path.join(BASE, "data", x) for x in
                       ("dev_features.csv", "val_features.csv")])).hexdigest()[:12]      # code + data

EXPERT = ["han_score_v2", "yeol_score_v2", "heo_score_v2", "sil_score_v2"]     # doctor's ratings, never features
EDA = ["EDA_phasic", "EDA_phasic_std", "EDA_tonic", "EDA_tonic_std", "SCR_amp", "SCR_amp_std", "SCR_height",
       "SCR_height_std"]                                                       # researcher 2026-11-30: ignore EDA
PATTERN_Q = ["biheogiche", "biwiheoyak", "ganwibulhwa", "eumsikjeongche", "biwiseupyeol", "hanyeolchakjap", "qstn_ptn",
             "hyq_cold_score", "hyq_heat_score", "hsq_def_score", "hsq_exc_score", "phlegm_score", "sikjeok_score",
             "sikjeok", "bigiheoq_score", "bigiheo", "wigiheoq_score", "wigiheo"]
OTHER_Q = [f"Rome_Q{i}" for i in range(1, 8)] + ["Rome_type", "VAS_v1", "BDI_score", "ED5Q_mobility", "ED5Q_self_care",
                                                 "ED5Q_daily_life", "ED5Q_pain", "ED5Q_anx_dep", "NDI_freq", "NDI_intensity",
                                                 "NDI_Interference", "NDI_score", "state_anx_score", "trait_anx_score"]
CLINICAL = ["sex", "age", "height", "weight", "BMI", "muscle", "fat", "fat_rate", "PR_v1", "mense", "sBP_v2", "dBP_v2",
            "PR_v2", "BT_v2", "sBP_v2.1", "dBP_v2.1"]
STPI = ["biheogiche", "biwiheoyak", "ganwibulhwa", "eumsikjeongche", "biwiseupyeol", "hanyeolchakjap", "qstn_ptn"]
SPACE = {"n_estimators": (50, 500, "int"), "max_depth": (2, 8, "int"), "learning_rate": (0.01, 0.3, "log"),
         "subsample": (0.6, 1.0, "float"), "colsample_bytree": (0.5, 1.0, "float"), "gamma": (0.0, 5.0, "float"),
         "min_child_weight": (1, 5, "int")}


def feature_sets(cols):
    bio = [c for c in cols if c not in PATTERN_Q + OTHER_Q + CLINICAL]
    assert set(PATTERN_Q + OTHER_Q + CLINICAL) <= set(cols)
    assert not (set(EXPERT) | set(EDA)) & set(cols) and len(cols) == 380
    ps = [c for c in cols if c not in STPI]
    assert len(ps) == 373
    return {"P": list(cols), "PX": [c for c in cols if c not in PATTERN_Q], "B": bio, "O": list(OTHER_Q), "PS": ps}


def scaler(train):
    mu = np.nanmean(train, axis=0)
    sd = np.nanstd(train, axis=0)                     # population SD, as StandardScaler
    sd[~np.isfinite(sd) | (sd == 0)] = 1.0
    mu[~np.isfinite(mu)] = 0.0
    return lambda a: (a - mu) / sd


def strat_folds(y, k, rng):
    fold = np.empty(len(y), int)
    for c in np.unique(y):
        idx = np.flatnonzero(y == c)
        rng.shuffle(idx)
        fold[idx] = (np.arange(len(idx)) + rng.integers(k)) % k
    return fold


def sample_params(rng):
    p = {}
    for k, (lo, hi, kind) in SPACE.items():
        if kind == "int":
            p[k] = int(rng.integers(lo, hi + 1))
        elif kind == "log":
            p[k] = float(math.exp(rng.uniform(math.log(lo), math.log(hi))))
        else:
            p[k] = float(rng.uniform(lo, hi))
    return p


def fit(X, y, p, k, seed):
    params = {"objective": "multi:softprob", "num_class": k, "eval_metric": "mlogloss", "tree_method": "hist",
              "seed": seed, "nthread": NTHREAD, "verbosity": 0, "max_depth": p["max_depth"],
              "subsample": p["subsample"], "min_child_weight": p["min_child_weight"], "eta": p["learning_rate"],
              "colsample_bytree": p["colsample_bytree"], "gamma": p["gamma"]}
    return xgb.train(params, xgb.DMatrix(X, label=y, missing=np.nan), num_boost_round=p["n_estimators"])


def raw_predict(b, X):
    return b.predict(xgb.DMatrix(X, missing=np.nan))


def predict(b, X):
    return raw_predict(b, X).argmax(1)


def search(X, y, k, rng, seed):
    folds = strat_folds(y, N_FOLDS, rng)
    best = None
    for _ in range(N_ITER):
        p = sample_params(rng)
        scores = []
        for f in range(N_FOLDS):
            tr, te = folds != f, folds == f
            s = scaler(X[tr])
            scores.append(float((predict(fit(s(X[tr]), y[tr], p, k, seed), s(X[te])) == y[te]).mean()))
        if best is None or np.mean(scores) > best[1]:
            best = (p, float(np.mean(scores)), float(np.std(scores)))
    return best


def metrics(y, pred, k):
    cm = np.zeros((k, k), int)
    for a, b in zip(y, pred):
        cm[a, b] += 1
    tp = np.diag(cm).astype(float); sup = cm.sum(1); prd = cm.sum(0); n = cm.sum()
    rec = np.divide(tp, sup, out=np.full(k, np.nan), where=sup > 0)
    prec = np.divide(tp, prd, out=np.zeros(k), where=prd > 0)
    f1 = np.where((prec + np.nan_to_num(rec)) > 0, 2 * prec * np.nan_to_num(rec) / (prec + np.nan_to_num(rec) + 1e-300), 0.0)
    spec = (n - sup - prd + tp) / np.maximum(n - sup, 1)
    present, seen = sup > 0, (sup > 0) | (prd > 0)
    w = sup / n
    return {"n": int(n), "accuracy": float(tp.sum() / n), "balanced_accuracy": float(np.nanmean(rec[present])),
            "macro_f1": float(f1[seen].mean()), "weighted_f1": float((w * f1).sum()),
            "recall": [None if np.isnan(r) else float(r) for r in rec], "specificity": spec.tolist(),
            "precision": prec.tolist(), "f1": f1.tolist(), "confusion_matrix": cm.tolist()}


def load():
    dev = pd.read_csv(os.path.join(BASE, "data", "dev_features.csv"), index_col=0)
    val = pd.read_csv(os.path.join(BASE, "data", "val_features.csv"), index_col=0)
    assert set(EXPERT + EDA) <= set(dev.columns) and set(EXPERT + EDA) <= set(val.columns)
    for d in (dev, val):
        d["_y"] = d["y6"] - 1                                             # 0 SDQS, 1 SSDC, 2 LSDH, 3 FRDO, 4 DHSS, 5 TACH
    if TARGET == "3m":
        dev, val = dev[dev["_y"] <= 2].copy(), val[val["_y"] <= 2].copy()
    return dev, val


def main():
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, f"t{TARGET}_{FSET}_seed{SEED}.json")
    if os.path.exists(path) and json.load(open(path, encoding="utf-8")).get("code") == HASH:
        print(f"skip t{TARGET} {FSET} seed{SEED}")
        return
    t0 = time.time()
    dev, val = load()
    k = 3 if TARGET == "3m" else 6
    cols = [c for c in dev.columns if c not in ("y6", "y3", "_y") + tuple(EXPERT) + tuple(EDA)]
    feats = feature_sets(cols)[FSET]
    y_dev = dev["_y"].to_numpy(int)
    y_val = val["_y"].to_numpy(int)
    perm = np.random.RandomState(SEED).permutation(len(dev))        # same draw as sklearn train_test_split(random_state)
    n_test = math.ceil(0.2 * len(dev))
    te_idx, tr_idx = perm[:n_test], perm[n_test:]
    rng = np.random.default_rng(SEED)
    current = list(feats)
    history = []
    for rnd in range(1, MAX_ROUNDS + 2):
        Xtr = dev.iloc[tr_idx][current].to_numpy(float)
        p, cv_mean, cv_sd = search(Xtr, y_dev[tr_idx], k, rng, SEED)
        s = scaler(Xtr)
        booster = fit(s(Xtr), y_dev[tr_idx], p, k, SEED)
        gain = booster.get_score(importance_type="gain")
        imp = np.array([gain.get(f"f{i}", 0.0) for i in range(len(current))])
        zero = [c for c, g in zip(current, imp) if g == 0.0]
        history.append({"round": rnd, "n_features": len(current), "cv_accuracy": cv_mean, "cv_sd": cv_sd, "params": p,
                        "n_zero_importance": len(zero)})
        if not zero or rnd == MAX_ROUNDS + 1:
            break
        keep = [c for c in current if c not in set(zero)]
        rng.shuffle(keep)
        current = keep
    test_pred = predict(booster, s(dev.iloc[te_idx][current].to_numpy(float)))
    val_prob = raw_predict(booster, s(val[current].to_numpy(float)))
    val_pred = val_prob.argmax(1)
    maj = int(np.bincount(y_dev[tr_idx], minlength=k).argmax())
    out = {"analysis": "b_xgboost", "target": TARGET, "set": FSET, "seed": SEED, "code": HASH,
           "n_candidates": len(feats), "n_final": len(current), "final_features": current,
           "final_gain": {c: float(g) for c, g in zip(current, imp)}, "rounds": history,
           "n_train": int(len(tr_idx)), "test_ids": dev.index[te_idx].tolist(), "validation_ids": val.index.tolist(),
           "train": metrics(y_dev[tr_idx], predict(booster, s(Xtr)), k),
           "internal_test": metrics(y_dev[te_idx], test_pred, k), "validation": metrics(y_val, val_pred, k),
           "majority_class": maj, "validation_majority_baseline": metrics(y_val, np.full(len(y_val), maj), k),
           "validation_true": [int(x) for x in y_val], "validation_pred": [int(x) for x in val_pred],
           "validation_prob": np.round(val_prob, 6).tolist(), "seconds": round(time.time() - t0, 1),
           "versions": {"xgboost": xgb.__version__, "numpy": np.__version__, "pandas": pd.__version__}}
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    os.replace(tmp, path)
    print(f"xgb t{TARGET} {FSET} seed{SEED}: {len(feats)}->{len(current)} features, rounds {len(history)}, "
          f"done in {out['seconds']} s")


if __name__ == "__main__":
    main()
