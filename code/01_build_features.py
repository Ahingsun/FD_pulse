"""Build the development (n=100) and validation (n=40) feature matrices from the raw CRF spreadsheets, using the
column names of the analysis team's preprocessed validation file (Step02 Preprocessing_val.xlsx).

Checks that the rebuilt validation matrix equals the team's file in every candidate column (values and missing
positions) before writing anything. Identifier columns (initials, birth dates) are dropped on read and never saved.

Usage: python 01_build_features.py <raw folder> <team validation file> <output folder>
"""
import os
import sys
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
RAW_DIR, NAM_VAL, OUT = sys.argv[1:4]
# Both cohorts come from the final file. For S-001-S-100 it matches the 2024 file except the spleen-qi deficiency
# questionnaire: the 2024 file stores the weighted total divided by 4 (and flags against 43.18 on that scale), the final
# file stores the weighted total, which is the scale of the team's validation file. One heat-score cell was corrected.
DEV_FILE = os.path.join(RAW_DIR, "강동경희대병원 연구 공유 스프레드시트_2026_v3.xlsx")
VAL_FILE = DEV_FILE
SHEET = "딥러닝연구 CRF 코딩"

# team column -> raw column (header row 3); every other candidate column has the same name in the raw sheet
RENAME = {
    "age": "Unnamed: 12", "height": "신장", "weight": "체중", "muscle": "골격근량", "fat": "체지방량", "fat_rate": "체지방률",
    "PR_v1": "Unnamed: 25", "VAS_v1": "스코어", "mense": "시행여부.2", "PR_v2": "맥박", "BT_v2": "체온",
    **{f"Rome_Q{i}": str(i) for i in range(1, 8)},
    "han_score_v2": "한", "yeol_score_v2": "열", "heo_score_v2": "허", "sil_score_v2": "실", "qstn_ptn": "변증설문 결과",
    "BDI_score": "총점", "ED5Q_mobility": "이동성", "ED5Q_self_care": "자기관리", "ED5Q_daily_life": "일상생활",
    "ED5Q_pain": "통증/불편감", "ED5Q_anx_dep": "불안/우울", "NDI_freq": "Frequency 총점 (often)",
    "NDI_intensity": "Intensity 총점 (intense)", "NDI_Interference": "Interference 총점 (bothersome)",
    "NDI_score": "Nepean Dyspepsia Index", "state_anx_score": "총점수 ", "trait_anx_score": "총점.1",
    "biwiheoyak": "脾胃虛弱(寒)", "biheogiche": "脾虛氣滯", "ganwibulhwa": "肝胃不和", "hanyeolchakjap": "寒熱錯雜",
    "biwiseupyeol": "脾胃濕熱", "eumsikjeongche": "飮食停滯", "hyq_cold_score": "한증_총점", "hyq_heat_score": "열증_총점",
    "hsq_def_score": "허증_총점", "hsq_exc_score": "실증 총점", "phlegm_score": "총점.2", "sikjeok_score": "총점.3",
    "sikjeok": "식적여부 (총점 51 초과 여부; 1 = 식적, 2 = 식적아님)", "bigiheoq_score": "총점 (가중치)",
    "bigiheo": "비기허여부 (총점 43.18점 초과 여부; 1 = 비기허, 2 = 비기허아님)", "wigiheoq_score": "총점.4",
    "wigiheo": "위기허여부 (총점 14점 초과 여부; 1 = 위기허, 2 = 위기허아님)",
    "EDA_phasic": "EDA_Phasic_mean", "EDA_phasic_std": "EDA_Phasic_std", "EDA_tonic": "EDA_Tonic_mean",
    "EDA_tonic_std": "EDA_Tonic_std", "SCR_amp": "SCR_Amplitude_mean", "SCR_amp_std": "SCR_Amplitude_std",
    "SCR_height": "SCR_Height_mean", "SCR_height_std": "SCR_Height_std", "ECG_HR": "Heart rate_mean", "ECG_HR_std": "Heart rate_std",
    "PR_Lt": "Pulse Rate_left", "SBP_Lt": "Systolic Blood Pressure_left", "DBP_Lt": "Diastolic Blood Pressure_left",
    "MBP_Lt": "Mean Blood Pressure_left", "PP_Lt": "Pulse Pressure_left", "SV_Lt": "Stroke Volume_left", "CO_Lt": "Cardiac Output_left",
    "SVRI_Lt": "Systemic Vascular Resistance Index_left", "Strength_Lt": "Strength_left", "Depth_Lt": "Depth_left",
    "PR_Rt": "Pulse Rate_Right", "SBP_Rt": "Systolic Blood Pressure_Right", "DBP_Rt": "Diastolic Blood Pressure_Right",
    "MBP_Rt": "Mean Blood Pressure_Right", "PP_Rt": "Pulse Pressure_Right", "SV_Rt": "Stroke Volume_Right", "CO_Rt": "Cardiac Output_Right",
    "SVRI_Rt": "Systemic Vascular Resistance Index_Right", "Strength_Rt": "Strength_Right", "Depth_Rt": "Depth_Right",
    "ECO_Left": "ECO(%)_Left", "ECO_Right": "ECO(%)_Right", "Pressure_left": "Pressure(g)_left", "Pressure_Right": "Pressure(g)_Right",
    "Pressure_left.1": "Pressure(mmHg)_left", "Pressure_Right.1": "Pressure(mmHg)_Right", "E_min_left": "E/min_left",
    "E_min_Right": "E/min_Right", "normRAI_Left": "RAI@75_R_Left", "normRAI_R_Right": "RAI@75_R_Right",
    **{f"{a}_T_R_{s}": f"{a}/T_R_{s}" for a in ("T1", "T2", "T3", "T4", "T5", "W") for s in ("Left", "Right")},
    "H4_H1_R_Left": "H4/H1_R_Left", "H4_H1_R_Right": "H4/H1_R_Right",
}
DERIVED = {"sex", "Rome_type", "sBP_v2", "dBP_v2", "sBP_v2.1", "dBP_v2.1"}
DROP = {"No", "screen_ID", "xprt_ptn6", "xprt_ptn3", "xprt_hanyeol", "xprt_heosil"}
GROUP3 = {1: 0, 2: 0, 4: 1, 5: 1, 3: 2, 6: 2}          # deficiency, food accumulation, qi stagnation


def load(path):
    df = pd.read_excel(path, sheet_name=SHEET, header=2)
    df.columns = [str(c) for c in df.columns]           # Rome items are headed by the numbers 1-7
    df = df.drop(columns=["INTIAL", "생년월일"], errors="ignore")      # identifiers are not kept
    df["screen_ID"] = df["Unnamed: 1"].astype(str).str.upper().str.strip()
    return df.drop_duplicates("screen_ID").set_index("screen_ID")


def build(raw, ids, cols):
    r = raw.loc[ids]
    out = pd.DataFrame(index=r.index)
    for c in cols:
        if c in DERIVED:
            continue
        src = RENAME.get(c, c)
        out[c] = pd.to_numeric(r[src], errors="coerce")
    out["sex"] = r["Unnamed: 3"].map({"남": 1, "여": 2})
    out["Rome_type"] = r["유형"].map(lambda s: 0 if str(s).strip() == "PDS형" else (1 if str(s).strip() in ("PDS+EPS형", "EPS형") else np.nan))
    bp = r["혈압"].astype(str).str.extract(r"(\d+)\s*/\s*(\d+)").astype(float)
    out["sBP_v2"], out["dBP_v2"] = bp[0], bp[1]
    out["sBP_v2.1"], out["dBP_v2.1"] = bp[0], bp[1]
    y6 = pd.to_numeric(r["최종변증"], errors="coerce").astype(int)
    out = out[cols]
    out.insert(0, "y6", y6)
    out.insert(1, "y3", y6.map(GROUP3))
    return out


nam = pd.read_excel(NAM_VAL)
cands = [c for c in nam.columns if c not in DROP]
dev_raw, val_raw = load(DEV_FILE), load(VAL_FILE)
val_ids = nam["screen_ID"].astype(str).str.strip().tolist()
dev_ids = [f"S-{i:03d}" for i in range(1, 101)]
val = build(val_raw, val_ids, cands)
dev = build(dev_raw, dev_ids, cands)

# check: rebuilt validation features equal the team's file (values and missing positions) in every candidate column
bad = []
for c in cands:
    x = val[c].to_numpy(float)
    v = pd.to_numeric(nam[c], errors="coerce").to_numpy(float)
    same_na = (np.isnan(x) == np.isnan(v)).all()
    m = ~np.isnan(x)
    if not (same_na and np.allclose(x[m], v[m], atol=1e-6)):
        bad.append(c)
# team labels use swapped codes (1<->2, 4<->6); check the rebuilt standard labels against them after mapping back
swap = {1: 2, 2: 1, 3: 3, 4: 6, 5: 5, 6: 4}
lab_ok = (val["y6"].map(swap).to_numpy() == nam["xprt_ptn6"].to_numpy()).all()
print(f"candidate columns {len(cands)} | rebuilt validation columns differing from the team file: {len(bad)} {bad}")
print("validation labels agree with the team file after undoing the code swap:", lab_ok)
print("label counts dev (SDQS..TACH):", dev["y6"].value_counts().sort_index().tolist(), "| val:", val["y6"].value_counts().sort_index().tolist())
assert not bad and lab_ok, "stop: rebuilt data do not match the team file"
os.makedirs(OUT, exist_ok=True)
dev.to_csv(os.path.join(OUT, "dev_features.csv"), encoding="utf-8")
val.to_csv(os.path.join(OUT, "val_features.csv"), encoding="utf-8")
print("dev patients with any missing candidate value:", int(dev[cands].isna().any(axis=1).sum()),
      "| wrote", os.path.join(OUT, "dev_features.csv"), "and val_features.csv")
