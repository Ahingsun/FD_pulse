# Machine-learning prediction of Korean medicine pattern identification in functional dyspepsia

Analysis code for the revised manuscript "Machine Learning Prediction of Korean Medicine Pattern Identification in
Functional Dyspepsia: An Exploratory Development and Temporal Validation Study" (Frontiers in Physiology, revision 1).

The code reproduces the nested parsimonious models, the high-dimensional XGBoost models, the refit of the Model 5
predictors, and the sensitivity analysis without the STPI-FD sub-scores. Patient data are not included. They are
available from the corresponding author on reasonable request, subject to approval by the Institutional Review Board
of Kyung Hee University Hospital at Gangdong.

## Scripts

| Script | Purpose | Reported in |
|---|---|---|
| `code/01_build_features.py` | Builds the development (n = 100) and validation (n = 40) feature matrices from the case report form spreadsheet. Identifier columns are dropped on reading and never written. | Methods, Prediction models |
| `code/29_parsimonious.py` | Parsimonious strategy with all feature selection repeated inside each fold of a nested leave-one-out cross-validation, 5 predictor sets × 3 classifiers, then a final fit and one application to the validation cohort. | Results, Table 3, Table 4, Supplementary Table S10 |
| `code/28_xgb_stage10.py` | XGBoost with random search and iterative zero-gain pruning, for feature sets P (380), PX (362), B (325) and O (21). | Results, Table 3, Table 4, Supplementary Table S11 |
| `code/30_stage10_summary.py` | Validation metrics, patient bootstrap 95% CIs, exact binomial test against the majority-class baseline, class-wise sensitivity and specificity, seed summaries. | Tables 3 and 4 |
| `code/32_stage10_figure.py` | Figure 2. | Figure 2 |
| `code/31_m5_subgroup.py` | Refit of the nine Model 5 predictors, accuracy by psychological subgroup, calibration. | Results, Supplementary Table S12 |
| `code/36_xgb_stage13.py` | XGBoost after removing only the six STPI-FD sub-scores and the STPI-FD pattern (set PS, 373 features). | Response to Reviewer 2, Comment 2 |
| `code/37_stage13_summary.py` | Summary of the PS models next to sets P and PX. | Response to Reviewer 2, Comment 2 |

"Stage" numbers in the docstrings refer to the pre-specified internal analysis log, in which each analysis was fixed
before it was run. The log is not distributed. Stage 10 is the main analysis, stage 11 the Model 5 refit, and stage 13
the STPI-FD sensitivity analysis.

## Running

```bash
python code/01_build_features.py <folder with the CRF spreadsheet> <analysis team validation file> <work>/data
bash run_all.sh <work>
```

`<work>` is a working folder that holds `data/dev_features.csv` and `data/val_features.csv`. Results are written to
`results_stage10/`, `results_stage11/`, `results_stage13/` and `summary/` inside it. Seed 2025 is the primary analysis
and seeds 2026–2035 assess stability.

## Software

Python 3.14.7, numpy 2.5.3, pandas 3.0.6, scipy 1.18.1, scikit-learn 1.9.1, xgboost 3.0.4, matplotlib 3.11.2
(`requirements.txt`). The initial parsimonious analysis (Model 5) was run by the analysis team in R 4.3.1 and is not
part of this repository.
