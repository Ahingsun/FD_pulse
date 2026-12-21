"""Stage 10, analysis a: parsimonious low-dimensional models (analysis_plan.md stage 10, fixed 2026-12-14).

Python reconstruction of the original Random Forest team procedure (the original R code is not available), with the
feature selection repeated inside every leave-one-out fold (nested), as Reviewer 1 asked:
  1. median imputation fitted on the training data (no categorical column has missing values);
  2. questionnaire/clinical block: standardized, MFA with groups (pattern questionnaires, other questionnaires,
     demographic/clinical; each group divided by the square root of its first eigenvalue; qstn_ptn one-hot coded),
     dimensions kept to 80% cumulative inertia, the 10 variables with the largest contribution kept;
  3. bio-signal block: standardized PCA, components kept to 70% cumulative variance, 15 variables with the largest
     contribution kept (contribution = sum over kept dimensions of eigenvalue x squared loading);
  4. RFE with a 500-tree Random Forest on the pooled 25, number chosen by stratified 5-fold macro F1; among the kept
     bio-signals, pairs with |r| > 0.90 lose the member with lower Random Forest importance;
  5. kept bio-signals ranked by the mean of three ranks (Random Forest Gini importance, full RFE elimination order,
     summed absolute multinomial LASSO coefficients); kept questionnaire/clinical variables form Q;
  6. sets M1 (all kept), M2 (kept bio-signals), M3 (Q), M4 (Q + top 3), M5 (Q + top 5);
  7. classifiers CART (cost-complexity alpha by the 1-SE rule, stratified 5-fold), Random Forest (500 trees) and
     multinomial logistic regression (no penalty); no class weighting;
  8. nested LOOCV over the development cohort, best of the 15 set x classifier combinations by macro F1;
  9. final: steps 1-5 on the whole development cohort, chosen combination refitted, applied once to validation.
Targets: '3m' (SDQS, SSDC, LSDH) and '6'. Pools: 'P' (380 candidates) and 'PX' (without pattern questionnaires).

Usage: python 29_parsimonious.py <reanalysis folder> <target 3m|6> <pool P|PX> <workers>
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import ctypes
import hashlib
import json
import sys
import time
import warnings
from multiprocessing import Pool

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning

HERE = os.path.abspath(__file__)
DATA_FILES = [os.path.join(os.path.dirname(os.path.dirname(HERE)), "data", f) for f in ("dev_features.csv", "val_features.csv")]
HASH = hashlib.sha256(b"".join(open(f, "rb").read() for f in [HERE] + DATA_FILES)).hexdigest()[:12]
SEED0, SEEDS = 2025, list(range(2025, 2036))
N_TREES, N_QC, N_BIO = 500, 10, 15
EXPERT = ["han_score_v2", "yeol_score_v2", "heo_score_v2", "sil_score_v2"]
EDA = ["EDA_phasic", "EDA_phasic_std", "EDA_tonic", "EDA_tonic_std", "SCR_amp", "SCR_amp_std", "SCR_height",
       "SCR_height_std"]
PATTERN_Q = ["biheogiche", "biwiheoyak", "ganwibulhwa", "eumsikjeongche", "biwiseupyeol", "hanyeolchakjap", "qstn_ptn",
             "hyq_cold_score", "hyq_heat_score", "hsq_def_score", "hsq_exc_score", "phlegm_score", "sikjeok_score",
             "sikjeok", "bigiheoq_score", "bigiheo", "wigiheoq_score", "wigiheo"]
OTHER_Q = [f"Rome_Q{i}" for i in range(1, 8)] + ["Rome_type", "VAS_v1", "BDI_score", "ED5Q_mobility", "ED5Q_self_care",
                                                 "ED5Q_daily_life", "ED5Q_pain", "ED5Q_anx_dep", "NDI_freq", "NDI_intensity",
                                                 "NDI_Interference", "NDI_score", "state_anx_score", "trait_anx_score"]
CLINICAL = ["sex", "age", "height", "weight", "BMI", "muscle", "fat", "fat_rate", "PR_v1", "mense", "sBP_v2", "dBP_v2",
            "PR_v2", "BT_v2", "sBP_v2.1", "dBP_v2.1"]
NOMINAL = ["qstn_ptn"]
NOMINAL_LEVELS = {"qstn_ptn": [1, 2, 3, 4, 5, 6]}
BINARY = ["sikjeok", "bigiheo", "wigiheo", "Rome_Q2", "Rome_Q4", "Rome_Q7", "Rome_type", "ED5Q_self_care", "sex", "mense"]
SETS = ["M1", "M2", "M3", "M4", "M5"]
CLFS = ["RF", "CART", "MLR"]                                            # also the tie-break order


def below_normal():
    try:
        k = ctypes.windll.kernel32
        k.GetCurrentProcess.restype = ctypes.c_void_p
        k.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        k.SetPriorityClass(k.GetCurrentProcess(), 0x4000)
    except Exception:                                                  # noqa: BLE001
        pass
    warnings.filterwarnings("ignore")
    warnings.simplefilter("always", ConvergenceWarning)


# ------------------------------------------------------------------ data
def load(base, target, pool):
    assert target in ("3m", "6") and pool in ("P", "PX"), (target, pool)
    dev = pd.read_csv(os.path.join(base, "data", "dev_features.csv"), index_col=0)
    val = pd.read_csv(os.path.join(base, "data", "val_features.csv"), index_col=0)
    for d in (dev, val):
        d["_y"] = d["y6"] - 1                                         # 0 SDQS, 1 SSDC, 2 LSDH, 3 FRDO, 4 DHSS, 5 TACH
    if target == "3m":
        dev, val = dev[dev["_y"] <= 2].copy(), val[val["_y"] <= 2].copy()
    assert set(EXPERT + EDA) <= set(dev.columns) and set(EXPERT + EDA) <= set(val.columns)
    cols = [c for c in dev.columns if c not in ("y6", "y3", "_y") + tuple(EXPERT) + tuple(EDA)]
    assert set(PATTERN_Q + OTHER_Q + CLINICAL) <= set(cols) and len(cols) == 380
    assert not pd.concat([dev, val])[NOMINAL + BINARY].isna().any().any()   # median imputation never hits them
    if pool == "PX":
        cols = [c for c in cols if c not in PATTERN_Q]
        assert len(cols) == 362
    groups = {"pattern": [c for c in PATTERN_Q if c in cols], "other_q": OTHER_Q, "clinical": CLINICAL}
    groups = {g: v for g, v in groups.items() if v}
    qc = [c for g in groups.values() for c in g]
    bio = [c for c in cols if c not in qc]
    return dev, val, cols, groups, qc, bio


# ------------------------------------------------------------------ selection
def contributions(Z, share):
    """Z: n x p standardized (and group-weighted) matrix -> per-column contribution over dims reaching `share`."""
    n = Z.shape[0]
    _, s, vt = np.linalg.svd(Z / np.sqrt(n), full_matrices=False)
    lam = s ** 2
    d = int(np.searchsorted(np.cumsum(lam) / lam.sum(), share) + 1)
    return (lam[:d, None] * vt[:d] ** 2).sum(0), d


def standardize(df):
    x = df.to_numpy(float)
    sd = x.std(0)
    keep = sd > 0
    return (x[:, keep] - x[:, keep].mean(0)) / sd[keep], [c for c, k in zip(df.columns, keep) if k]


def mfa_select(Xq, groups):
    blocks, owners = [], []
    for g, cols in groups.items():
        part = Xq[cols].copy()
        owner = {c: c for c in cols}
        for c in [c for c in NOMINAL if c in cols]:
            codes = part.pop(c).astype(int)
            for lv in NOMINAL_LEVELS[c]:
                part[f"{c}=={lv}"] = (codes == lv).astype(float)
                owner[f"{c}=={lv}"] = c
        z, names = standardize(part)
        if not names:
            continue
        nlev = pd.Series([owner[n] for n in names]).value_counts()
        z = z / np.sqrt(np.array([nlev[owner[n]] if owner[n] in NOMINAL else 1 for n in names]))   # variable variance 1
        lam1 = np.linalg.svd(z / np.sqrt(len(z)), compute_uv=False)[0] ** 2
        blocks.append(z / np.sqrt(lam1))
        owners += [owner[n] for n in names]
    ctr, d = contributions(np.hstack(blocks), 0.80)
    by_var = pd.Series(ctr, index=owners).groupby(level=0).sum()
    order = sorted(by_var.index, key=lambda c: (-by_var[c], c))
    return order[:N_QC], d


def pca_select(Xb):
    z, names = standardize(Xb)
    ctr, d = contributions(z, 0.70)
    s = pd.Series(ctr, index=names)
    return sorted(names, key=lambda c: (-s[c], c))[:N_BIO], d


def design(X, feats):
    """Model input: nominal variables one-hot coded on fixed levels (first level dropped). Returns (array, owner list)."""
    parts, owners = [], []
    for c in feats:
        if c in NOMINAL:
            for lv in NOMINAL_LEVELS[c][1:]:
                parts.append((X[c].astype(int) == lv).astype(float).to_numpy())
                owners.append(c)
        else:
            parts.append(X[c].to_numpy(float))
            owners.append(c)
    return np.column_stack(parts), owners


def rf(seed, oob=False):
    from sklearn.ensemble import RandomForestClassifier
    return RandomForestClassifier(n_estimators=N_TREES, random_state=seed, n_jobs=1, oob_score=oob)


def skf(seed):
    from sklearn.model_selection import StratifiedKFold
    return StratifiedKFold(5, shuffle=True, random_state=seed)


def ranks(values, higher_better=True):
    s = pd.Series(values)
    return s.rank(ascending=not higher_better, method="average")


def select(X, y, seed, groups, qc, bio):
    """X: imputed training DataFrame. Returns the five predictor sets and a record of each step."""
    from sklearn.feature_selection import RFE, RFECV
    from sklearn.linear_model import LogisticRegressionCV
    q10, d_mfa = mfa_select(X[qc], groups)
    b15, d_pca = pca_select(X[bio])
    pooled = q10 + b15
    rfecv = RFECV(rf(seed), step=1, cv=skf(seed), scoring="f1_macro", min_features_to_select=1).fit(X[pooled], y)
    kept = [c for c, k in zip(pooled, rfecv.support_) if k]
    q_kept = [c for c in kept if c in qc]
    b_kept = [c for c in kept if c in bio]
    dropped_corr = []
    if len(b_kept) > 1:
        imp = pd.Series(rf(seed).fit(X[kept], y).feature_importances_, index=kept)
        r = X[b_kept].corr().abs()
        pairs = sorted(((r.iloc[i, j], b_kept[i], b_kept[j]) for i in range(len(b_kept))
                        for j in range(i + 1, len(b_kept))), key=lambda t: (-t[0], t[1], t[2]))
        for v, a, b in pairs:
            if v > 0.90 and a in b_kept and b in b_kept:
                loser = a if (imp[a], a) < (imp[b], b) else b
                b_kept.remove(loser)
                dropped_corr.append(loser)
    cand = q_kept + b_kept
    top = []
    if b_kept:
        gini = pd.Series(rf(seed).fit(X[cand], y).feature_importances_, index=cand)
        elim = (pd.Series(RFE(rf(seed), n_features_to_select=1, step=1).fit(X[cand], y).ranking_, index=cand)
                if len(cand) > 1 else pd.Series(1, index=cand))                 # RFE needs two or more columns
        zd, own = design(X, cand)
        sd = zd.std(0)
        zd = (zd - zd.mean(0)) / np.where(sd > 0, sd, 1)
        with warnings.catch_warnings(record=True) as w:
            las = LogisticRegressionCV(Cs=10, cv=skf(seed), l1_ratios=[1.0], solver="saga", scoring="f1_macro",
                                       max_iter=5000, random_state=seed).fit(zd, y)
        lasso_nonconv = sum(issubclass(x.category, ConvergenceWarning) for x in w)
        lasso = pd.Series(np.abs(las.coef_).sum(0), index=own).groupby(level=0).sum()
        mean_rank = (ranks(gini[b_kept]) + ranks(elim[b_kept], higher_better=False) + ranks(lasso[b_kept])) / 3
        top = sorted(b_kept, key=lambda c: (mean_rank[c], ranks(gini[b_kept])[c], c))
    sets = {"M1": cand, "M2": list(b_kept), "M3": list(q_kept), "M4": q_kept + top[:3], "M5": q_kept + top[:5]}
    record = {"lasso_convergence_warnings": lasso_nonconv if b_kept else 0, "mfa_dims": d_mfa, "pca_dims": d_pca, "qc_screen": q10, "bio_screen": b15, "rfe_kept": kept,
              "rfe_n": int(rfecv.n_features_), "corr_dropped": dropped_corr, "bio_ranked": top}
    return {k: v for k, v in sets.items() if v}, record


# ------------------------------------------------------------------ classifiers
def cart(X, y, seed):
    from sklearn.tree import DecisionTreeClassifier
    alphas = np.unique(DecisionTreeClassifier(random_state=seed).cost_complexity_pruning_path(X, y).ccp_alphas)
    alphas = alphas[alphas >= 0]
    folds = list(skf(seed).split(X, y))
    err = np.array([[1 - DecisionTreeClassifier(random_state=seed, ccp_alpha=a).fit(X[tr], y[tr]).score(X[te], y[te])
                     for tr, te in folds] for a in alphas])
    m, se = err.mean(1), err.std(1, ddof=1) / np.sqrt(err.shape[1])
    i = int(np.argmin(m))
    alpha = float(alphas[m <= m[i] + se[i]].max())
    return DecisionTreeClassifier(random_state=seed, ccp_alpha=alpha).fit(X, y), {"ccp_alpha": alpha}


def mlr(X, y, seed):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(StandardScaler(), LogisticRegression(C=np.inf, max_iter=10000, random_state=seed)).fit(X, y), {}


def fit_clf(name, X, y, seed, oob=False):
    if name == "RF":
        m = rf(seed, oob).fit(X, y)
        return m, ({"oob_accuracy": float(m.oob_score_)} if oob else {})
    return cart(X, y, seed) if name == "CART" else mlr(X, y, seed)


def impute(train, test):
    med = train.median()
    return train.fillna(med), test.fillna(med)


# ------------------------------------------------------------------ metrics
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
    return {"n": int(n), "accuracy": float(tp.sum() / n), "balanced_accuracy": float(np.nanmean(rec[present])),
            "macro_f1": float(f1[seen].mean()), "recall": [None if np.isnan(r) else float(r) for r in rec],
            "specificity": spec.tolist(), "precision": prec.tolist(), "f1": f1.tolist(), "confusion_matrix": cm.tolist()}


# ------------------------------------------------------------------ jobs
def fold_job(args):
    base, target, pool, i = args
    below_normal()
    path = os.path.join(base, "results_stage10", "pars", f"t{target}_{pool}", f"fold_{i:03d}.json")
    if os.path.exists(path) and json.load(open(path, encoding="utf-8")).get("code") == HASH:
        return path
    t0 = time.time()
    dev, _, cols, groups, qc, bio = load(base, target, pool)
    tr = np.arange(len(dev)) != i
    Xtr, Xte = impute(dev.iloc[tr][cols], dev.iloc[[i]][cols])
    ytr = dev["_y"].to_numpy(int)[tr]
    sets, rec = select(Xtr, ytr, SEED0, groups, qc, bio)
    pred, nonconv = {}, {}
    for s, feats in sets.items():
        for c in CLFS:
            with warnings.catch_warnings(record=True) as w:
                m, _ = fit_clf(c, design(Xtr, feats)[0], ytr, SEED0)
            nonconv[f"{s}_{c}"] = sum(issubclass(x.category, ConvergenceWarning) for x in w)
            pred[f"{s}_{c}"] = int(m.predict(design(Xte, feats)[0])[0])
    out = {"code": HASH, "i": i, "id": dev.index[i], "true": int(dev["_y"].iloc[i]), "pred": pred, "convergence_warnings": nonconv, "sets": sets,
           "selection": rec, "seconds": round(time.time() - t0, 1)}
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False)
    os.replace(tmp, path)
    return path


def final_job(args):
    base, target, pool, seed, choice = args
    below_normal()
    dev, val, cols, groups, qc, bio = load(base, target, pool)
    k = 3 if target == "3m" else 6
    Xd, Xv = impute(dev[cols], val[cols])
    yd, yv = dev["_y"].to_numpy(int), val["_y"].to_numpy(int)
    sets, rec = select(Xd, yd, seed, groups, qc, bio)
    s_name, c_name = choice.split("_")
    res = {"seed": seed, "selection": rec, "sets": sets, "choice": choice}
    if s_name not in sets:
        res["validation"] = None
        return res
    feats = sets[s_name]
    with warnings.catch_warnings(record=True) as w:
        m, info = fit_clf(c_name, design(Xd, feats)[0], yd, seed, oob=(seed == SEED0 and c_name == "RF"))
    info["convergence_warnings"] = sum(issubclass(x.category, ConvergenceWarning) for x in w)
    pv = m.predict(design(Xv, feats)[0])
    res.update({"features": feats, "fit_info": info, "validation": metrics(yv, pv, k),
                "validation_true": yv.tolist(), "validation_pred": [int(x) for x in pv],
                "validation_ids": val.index.tolist()})
    if seed == SEED0:
        res["development_fit"] = metrics(yd, m.predict(design(Xd, feats)[0]), k)
        if c_name == "RF":
            from sklearn.inspection import permutation_importance
            Xdes, own = design(Xd, feats)
            pim = permutation_importance(m, Xdes, yd, n_repeats=50, random_state=seed)
            gi = pd.Series(m.feature_importances_, index=own).groupby(level=0).sum()
            pi = pd.Series(pim.importances_mean, index=own).groupby(level=0).sum()   # dummy columns permuted separately
            res["importance"] = {f: {"gini": float(gi[f]), "permutation": float(pi[f])} for f in feats}
        res["all_combinations_validation"] = {}
        for s, fs in sets.items():
            for c in CLFS:
                mm, _ = fit_clf(c, design(Xd, fs)[0], yd, seed)
                res["all_combinations_validation"][f"{s}_{c}"] = metrics(yv, mm.predict(design(Xv, fs)[0]), k)
    return res


def main():
    base, target, pool, workers = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
    below_normal()
    out_path = os.path.join(base, "results_stage10", "pars", f"t{target}_{pool}.json")
    if os.path.exists(out_path) and json.load(open(out_path, encoding="utf-8")).get("code") == HASH:
        print(f"skip t{target} {pool}")
        return
    os.makedirs(os.path.join(base, "results_stage10", "pars", f"t{target}_{pool}"), exist_ok=True)
    t0 = time.time()
    dev, val, *_ = load(base, target, pool)
    k = 3 if target == "3m" else 6
    with Pool(workers, initializer=below_normal) as p:
        paths = p.map(fold_job, [(base, target, pool, i) for i in range(len(dev))], chunksize=1)
    folds = [json.load(open(x, encoding="utf-8")) for x in paths]
    y = np.array([f["true"] for f in folds])
    nested = {}
    for s in SETS:
        for c in CLFS:
            key = f"{s}_{c}"
            have = [f for f in folds if key in f["pred"]]
            if len(have) < len(folds):                  # set empty in some fold: count those patients as wrong is unfair;
                nested[key] = {"n_missing_folds": len(folds) - len(have)}   # report and exclude from the choice
                continue
            nested[key] = metrics(y, np.array([f["pred"][key] for f in folds]), k)
    eligible = [key for key, v in nested.items() if "macro_f1" in v]
    choice = sorted(eligible, key=lambda key: (-nested[key]["macro_f1"], -nested[key]["balanced_accuracy"],
                                               CLFS.index(key.split("_")[1]), key.split("_")[0]))[0]
    with Pool(min(workers, len(SEEDS)), initializer=below_normal) as p:
        finals = p.map(final_job, [(base, target, pool, s, choice) for s in SEEDS], chunksize=1)
    out = {"analysis": "a_parsimonious", "target": target, "pool": pool, "code": HASH, "n_development": len(dev),
           "n_validation": len(val), "nested_loocv": nested, "choice": choice, "final": finals,
           "fold_set_sizes": {s: [len(f["sets"].get(s, [])) for f in folds] for s in SETS},
           "n_seeds_chosen_set_empty": sum(f["validation"] is None for f in finals),
           "nested_note": "the chosen combination's nested score is the maximum of 15 (after selection); "
                          "combinations whose set was empty in any fold were not eligible",
           "seconds": round(time.time() - t0, 1)}
    tmp = out_path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    os.replace(tmp, out_path)
    v = finals[0]["validation"]
    print(f"pars t{target} {pool}: choice {choice}, nested macro F1 {nested[choice]['macro_f1']:.3f}, "
          f"validation macro F1 {v['macro_f1'] if v else float('nan'):.3f}, {out['seconds']} s")


if __name__ == "__main__":
    main()
