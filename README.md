# Phase 4 — Regression and Predictive Analytics

Teaching materials and a complete worked practical assignment for **Meetings 11–13** of a data literacy course:

| Meeting | Topic | Covered in |
|---|---|---|
| 11 | Simple and multiple linear regression | Notebook §1.1–1.5 (dependent/independent variables, coefficients, OLS, R², nested models, prediction intervals) |
| 12 | Regression diagnostics | Notebook §2.1–2.5 (residual analysis, homoscedasticity, VIF, multicollinearity, influence, remedies) |
| 13 | Introduction to machine learning | Notebook §3.1–3.7 (supervised vs unsupervised, classification, train–test split, cross-validation, model evaluation, leakage) |

The practical assignment — *develop a regression model to investigate factors associated with student academic performance* — is worked end-to-end on the cleaned dataset from **Phase 2**, so every cleaning decision, statistic and chart traces back to the same 320 students.

## Deliverables

| File | What it is |
|---|---|
| `notebooks/phase4_regression.ipynb` | Executed teaching notebook: 66 cells covering Meetings 11–13, with narrative and outputs |
| `notebooks/phase4_regression.html` | The same notebook as a standalone HTML page |
| `reports/regression_report.md` | Written regression report (Markdown) |
| `reports/regression_report.html` | Self-contained report with embedded figures (print to PDF from a browser) |
| `reports/assignment_brief.md` | Standalone student brief, submission checklist and marking rubric |
| `data/student_performance_clean.csv` | Cleaned Phase 2 dataset (320 students), copied with provenance |
| `data/analysis_dataset.csv` | Modelling-ready file: 273 completers + derived `passed` target |
| `data/feature_dictionary.csv` | Role of every column: outcome, feature, or excluded — with the reason |
| `outputs/*.csv` | 22 model, diagnostic, evaluation and audit tables |
| `figures/*.png` | 15 labelled figures at 160 dpi |

## Quick start

Read, in this order:

1. `reports/regression_report.html` — the finished report.
2. `notebooks/phase4_regression.html` — how every number was produced.
3. `reports/assignment_brief.md` — the student-facing task, rubric and submission checklist.

## Reproduce everything

Requires Python 3.10+ (tested with Python 3.14 / pandas 3.1 / statsmodels 0.15 / scikit-learn 1.10).

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
bash scripts/run_all.sh
```

`run_all.sh` prepares the dataset, rebuilds and executes the notebook, exports the notebook HTML and rebuilds the report. All random seeds are fixed at **42**, so splits and simulations reproduce exactly.

To run only the analysis after the dataset exists:

```bash
.venv/bin/python scripts/build_notebook.py
.venv/bin/jupyter nbconvert --to notebook --execute --inplace notebooks/phase4_regression.ipynb
.venv/bin/python scripts/build_report.py
```

## Project structure

```
.
├── data/
│   ├── student_performance_clean.csv   copied from Phase 2 (provenance printed on build)
│   ├── analysis_dataset.csv            completers + derived classification target
│   └── feature_dictionary.csv          variable roles and exclusion reasons
├── notebooks/          executed .ipynb and exported .html
├── figures/            fig01 ... fig15
├── outputs/            coefficients, model comparison, assumption tests, VIF,
│                       influence, sensitivity, CV, classification, leakage, clusters
├── reports/            report (.md/.html) and assignment brief
└── scripts/
    ├── prepare_data.py     copies the Phase 2 clean file; derives the analysis dataset
    ├── build_notebook.py   builds the notebook from source cells
    ├── build_report.py     builds the report from the computed outputs
    └── run_all.sh          end-to-end pipeline
```

## The modelling story

The outcome is `final_score` (weighted module mark) for the **273 students who completed** the module; 5 more rows are dropped for `Unknown` circumstances, leaving a modelling sample of **268**. The feature set was fixed before fitting; the component marks (`assignment_score`, `midterm_score`, `final_exam_score`, `coursework_score`) are excluded because `final_score` is a fixed weighted sum of them — **target leakage**, demonstrated live in Meeting 13 (R² = 1.000, test AUC 0.998, and worthless in practice).

## Headline findings

* **Simple regression:** +0.62 marks per percentage point of attendance (R² = 0.35). In the multiple model the slope **halves to ≈ 0.34** — the classic signature of confounding by prior achievement and study behaviour.
* **Multiple regression (M3):** attendance, study hours, library visits and prior GPA jointly explain **54%** of variance; adding programme, gender, age, year, internet and part-time work buys nothing (block F = 0.69, p = 0.73; adjusted R² falls). Standardised betas: attendance ≈ GPA (0.32/0.30) > study hours (0.23) > library (0.13).
* **Diagnostics (M3):** heteroscedasticity (White p < 0.001) and curvature in study hours; VIFs all < 2; 17 influential points (max Cook's D 0.62, the 52-hour outlier from Phase 2) with a sensitivity refit showing stable conclusions. A **log transform of study hours** fixes the funnel (White p = 0.38), removes the influence cluster (max D = 0.08) and improves fit (AIC 1849 → 1841). Final model R² = 0.556.
* **Honest evaluation:** train R² 0.59 vs test R² 0.44; CV RMSE ≈ 7.9 marks. **Linear models match or beat** ridge, random forest (train R² 0.94 = overfitting fingerprint) and gradient boosting. An unrestricted tree: train R² 1.000, test R² 0.08.
* **Classification (pass/fail, 90/10 imbalance):** the always-pass baseline scores 90.3%; the classifier at the default threshold scores 88.9% and catches 2 of 8 at-risk students. At a high-sensitivity threshold (flag if P(pass) < 0.9) it catches **7 of 8** at precision 0.41. CV AUC 0.84 — good ranking, not individual verdicts.
* **Unsupervised:** k-means finds three engagement profiles (pass rates 0.72 / 0.97 / 0.99); PCA's first component (53% of variance) is a single latent "academic engagement" axis — the structure the regression kept hinting at.

Every claim is an **association among completers**, never a causal effect; withdrawals (47 students) are outside all models and the report says so.

## Design notes for instructors

* The notebook is the **worked example**; `reports/assignment_brief.md` is the **student-facing task** (100 marks + 5 bonus, with a rubric). The brief can be paired with a different dataset.
* The **feature dictionary is treated as part of the model**: exclusions (especially leakage columns) are declared before any fitting, mirroring pre-registration.
* Diagnostics are taught as a loop — plot → test → diagnose → remedy → re-check — with two remedies (model transform vs robust SEs) that fix *different* problems.
* Model evaluation deliberately includes the failures: the accuracy paradox, an overfitting tree, a negative test R², and a leaky model that scores 0.998. Metrics measure the pipeline, not the world.
* The ethics section is deliberate: prediction on students is framed as support-with-a-human-in-the-loop, with the self-fulfilling-label risk stated.
* The dataset is synthetic and contains no real personal data.
