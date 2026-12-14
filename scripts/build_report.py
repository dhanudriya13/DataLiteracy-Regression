"""
Build the Phase 4 regression report from the outputs produced by the notebook.

Outputs
-------
reports/regression_report.md
reports/regression_report.html   (self-contained, images embedded)

Run after executing notebooks/phase4_regression.ipynb:
    python scripts/build_report.py
"""

from __future__ import annotations

import base64
import re
from pathlib import Path

import markdown
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "outputs"
FIG_DIR = ROOT / "figures"
REPORT_DIR = ROOT / "reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

MD_PATH = REPORT_DIR / "regression_report.md"
HTML_PATH = REPORT_DIR / "regression_report.html"

# --------------------------------------------------------------------------
# Load computed outputs
# --------------------------------------------------------------------------
kf_raw = (OUT_DIR / "key_findings.txt").read_text(encoding="utf-8").strip().splitlines()
KF = dict(line.split(": ", 1) for line in kf_raw)


def kf(key: str) -> float:
    return float(KF[key])


def kfs(key: str, nd: int = 2) -> str:
    return f"{kf(key):.{nd}f}"


simple_model = pd.read_csv(OUT_DIR / "simple_model.csv")
model_comparison = pd.read_csv(OUT_DIR / "model_comparison.csv")
block_f_tests = pd.read_csv(OUT_DIR / "block_f_tests.csv")
coef_full = pd.read_csv(OUT_DIR / "coefficients_full_model.csv")
betas = pd.read_csv(OUT_DIR / "standardized_betas.csv", index_col=0)
assumption_tests = pd.read_csv(OUT_DIR / "assumption_tests.csv")
vif_table = pd.read_csv(OUT_DIR / "vif_table.csv")
influential = pd.read_csv(OUT_DIR / "influential_points.csv")
sensitivity = pd.read_csv(OUT_DIR / "sensitivity_refit.csv")
SENS_ALL_COL = next(c for c in sensitivity.columns if c.startswith("coef_all"))
SENS_TRIM_COL = next(c for c in sensitivity.columns if c.startswith("coef_trimmed"))
robust_se = pd.read_csv(OUT_DIR / "robust_se_comparison.csv")
final_coef = pd.read_csv(OUT_DIR / "final_model_coefficients.csv")
scenarios = pd.read_csv(OUT_DIR / "scenario_predictions.csv", index_col=0)
train_test = pd.read_csv(OUT_DIR / "train_test_metrics.csv")
cv_results = pd.read_csv(OUT_DIR / "cv_model_comparison.csv")
class_metrics = pd.read_csv(OUT_DIR / "classification_metrics.csv")
confusion = pd.read_csv(OUT_DIR / "confusion_matrix.csv")
class_auc = pd.read_csv(OUT_DIR / "classification_auc.csv")
leakage = pd.read_csv(OUT_DIR / "leakage_comparison.csv")
clusters = pd.read_csv(OUT_DIR / "cluster_profiles.csv", index_col=0)
clusters.index.name = "cluster"
pca_loadings = pd.read_csv(OUT_DIR / "pca_loadings.csv", index_col=0)
feature_dict = pd.read_csv(ROOT / "data" / "feature_dictionary.csv")
corr_outcome = pd.read_csv(OUT_DIR / "correlation_with_outcome.csv", index_col=0)
analysis_summary = pd.read_csv(OUT_DIR / "analysis_summary.csv", index_col=0)

n_model = int(kf("n modelling sample"))

# --------------------------------------------------------------------------
# Formatting helpers
# --------------------------------------------------------------------------
def fmt_p(p: float) -> str:
    if pd.isna(p):
        return "—"
    return "< 0.001" if p < 0.001 else f"{p:.3f}"


def md_table(df: pd.DataFrame, float_format: str = "{:.2f}", index: bool = False) -> str:
    d = df.copy()
    if index:
        d = d.reset_index()
    d = d.rename(columns={c: str(c).replace("_", " ") for c in d.columns})
    for col in d.columns:
        if pd.api.types.is_float_dtype(d[col]):
            d[col] = d[col].map(lambda v: float_format.format(v) if pd.notna(v) else "—")
    header = "| " + " | ".join(str(c) for c in d.columns) + " |"
    rule = "|" + "|".join("---" for _ in d.columns) + "|"
    rows = ["| " + " | ".join(str(v) for v in row) + " |" for row in d.itertuples(index=False)]
    return "\n".join([header, rule, *rows])


def coeff_table(df: pd.DataFrame, model_filter: str) -> str:
    d = df[df["model"].eq(model_filter)].copy()
    d["p"] = d["p_value"].map(fmt_p)
    d = d[["term", "coefficient", "std_error", "ci_low", "ci_high", "p"]]
    d.columns = ["Term", "Coefficient", "Std. error", "CI low (95%)", "CI high (95%)", "p"]
    return md_table(d, "{:.3f}")


# --------------------------------------------------------------------------
# The report
# --------------------------------------------------------------------------
report = f"""# What Predicts Student Performance?

## A regression and predictive modelling report — Phase 4 (Meetings 11–13)

**Dataset:** cleaned student-performance file from Phase 2 (synthetic; 320 students, {n_model} in the modelling sample)
**Outcome:** `final_score`, the weighted module mark (%)
**Prepared with:** `notebooks/phase4_regression.ipynb` (all numbers reproducible; seed 42)

## Contents

1. Executive summary
2. Introduction and research question
3. Data and method
4. Simple linear regression (Meeting 11)
5. Multiple regression and model building (Meeting 11)
6. Regression diagnostics (Meeting 12)
7. Predictive modelling and machine learning (Meeting 13)
8. Answers to the research question
9. Discussion: what the evidence supports
10. Limitations
11. Recommendations
12. Appendix A — feature dictionary · Appendix B — reproduction

---

## 1. Executive summary

This report builds, diagnoses and honestly evaluates a regression model of student performance on a first-year module, using the cleaned Phase 2 dataset. Among the **{n_model} students who completed the module**:

* A four-predictor model — **attendance, (log) study hours, prior GPA and library use** — explains **≈ {kf('M5 R2') * 100:.0f}% of the variance** in final marks (R² = {kfs('M5 R2', 3)}, adjusted R² = {kfs('M5 adj R2', 3)}). Roughly half the variation in marks remains unexplained.
* **Prior GPA is the strongest correlate**: each additional GPA point is associated with **+{kfs('M5 gpa coef', 1)} marks**, holding engagement constant. Attendance contributes **≈ +{kfs('M5 attendance coef', 2)} marks per percentage point**; doubling weekly study hours adds ≈ +2.5 marks.
* **Demographics and circumstances add nothing** once engagement and prior achievement are in the model (block F = {kfs('circumstances block F')}, p = {kfs('circumstances block p')}): programme, gender, age, year of study, internet access and part-time work carry no independent signal. Raw group differences reflect *which students enrol*, not programme effects.
* Diagnostics found **heteroscedasticity and curvature** in the working model (White p < 0.001). A log transform of study hours fixed both (White p = {kfs('M5 White p')}), removed the influential-point cluster (max Cook's D {kfs('max cooks M3')} → {kfs('max cooks M5')}) and improved fit (AIC {kfs('M3 AIC', 1)} → {kfs('M5 AIC', 1)}). VIFs are all below 2.
* On held-out data the model predicts within **±{kfs('test RMSE ols', 1)} marks** (test RMSE; CV RMSE ≈ {kfs('cv RMSE ols', 1)}). **Linear models beat random forest and gradient boosting** in cross-validation — the simple, interpretable model is also the best predictor.
* As an early-warning **classifier** (pass/fail), the model ranks students well (CV AUC ≈ {kfs('cv AUC')}) but faces severe class imbalance (≈90% pass). At a high-sensitivity threshold it catches **7 of 8** at-risk students; roughly 6 in 10 flags are false alarms. Accuracy alone is the wrong metric — the always-pass baseline scores {kf('baseline accuracy') * 100:.0f}%.
* Including the component marks would give R² = 1.000 — **target leakage**, worthless in practice because those marks do not exist at prediction time.

All findings are **associations among completers**, not causal effects, and not statements about the 47 students who withdrew. Recommendations frame prediction as a trigger for human support, never as a verdict on a student.

---

## 2. Introduction and research question

Phase 2 cleaned this dataset; Phase 3 tested group differences and correlations. Phase 4 asks the modelling question:

> **Which factors are associated with student academic performance, how much do they jointly explain, and how well can we predict performance for students the model has never seen?**

Three sub-questions structure the report, matching the three meetings:

1. **Meeting 11** — fit simple and multiple OLS models; interpret coefficients with units and uncertainty; compare nested models.
2. **Meeting 12** — test the OLS assumptions (linearity, independence, homoscedasticity, normality, multicollinearity); find influential points; remedy what fails.
3. **Meeting 13** — evaluate honestly with train/test splits and cross-validation; convert to a pass/fail classifier; demonstrate target leakage; look for unsupervised structure.

## 3. Data and method

### 3.1 Data and modelling sample

One row is one student on a first-year data-literacy module. Of 320 students, **273 completed** and have a `final_score`; the 47 withdrawals have no final mark and are excluded — imputing an outcome that never existed would fabricate evidence. Every conclusion therefore describes **completers only** (§9.2 discusses the resulting bias).

Five completers have `Unknown` internet-access or part-time-job status and cannot be placed in a circumstance category; they are dropped (1.9%). The small `Other` (n=8) and `Unknown` (n=7) gender cells are merged into one `Other/Unknown` category. **Modelling sample: {n_model} students.**

| Statistic | Value |
|---|---|
| Mean final score | {analysis_summary.loc['final_score', 'mean']:.1f}% |
| SD | {analysis_summary.loc['final_score', 'std']:.1f} |
| Median | {analysis_summary.loc['final_score', '50%']:.1f}% |
| Range | {analysis_summary.loc['final_score', 'min']:.1f} – {analysis_summary.loc['final_score', 'max']:.1f}% |
| Pass rate (≥ 50) | {kf('pass rate') * 100:.1f}% |

### 3.2 Feature set — fixed before any model was fitted

`final_score` is mechanically `0.3·assignment + 0.2·midterm + 0.5·final_exam`. The component marks are therefore **excluded as leakage** (§7.5 demonstrates what happens if this rule is broken). The pre-registered predictors:

| Block | Variables | Rationale |
|---|---|---|
| Engagement | attendance rate, study hours/week, library visits/month | observable, supportable behaviours |
| Prior achievement | previous GPA | preparation students arrive with |
| Circumstances | part-time job, internet access | context shaping engagement |
| Demographics | age, year of study, gender, programme | tested, not assumed |

Marginal correlations with the outcome (Figure 1): previous GPA r = {corr_outcome.loc['previous_gpa', 'pearson_r']:.2f}, attendance r = {corr_outcome.loc['attendance_rate', 'pearson_r']:.2f}, study hours r = {corr_outcome.loc['study_hours_per_week', 'pearson_r']:.2f}, library visits r = {corr_outcome.loc['library_visits_per_month', 'pearson_r']:.2f}; age and year ≈ 0.

![Figure 1 — The outcome and how strongly each candidate predictor tracks it](../figures/fig01_outcome_and_predictors.png)

### 3.3 Tools and reproducibility

Python (pandas, statsmodels, scikit-learn, matplotlib/seaborn); OLS via `statsmodels` formulas; all splits and simulations seeded at 42; every table in this report is exported by the notebook to `outputs/`. Models are built in pre-declared **blocks** (M1 → M4), compared with adjusted R², AIC/BIC and F-tests, diagnosed (M3), remedied (M5), and finally re-evaluated out-of-sample with scikit-learn pipelines.

---

## 4. Simple linear regression (Meeting 11)

The one-predictor model of final score on attendance, fitted by OLS (Figure 2):

{coeff_table(simple_model, "M1 simple")}

**The fitted equation:** `final_score = {simple_model.set_index('term').loc['Intercept', 'coefficient']:.1f} + {simple_model.set_index('term').loc['attendance_rate', 'coefficient']:.2f} × attendance_rate`.

Read in context, and answering the four questions every coefficient report should answer:

1. **Size.** Each additional percentage point of attendance is associated with **+{simple_model.set_index('term').loc['attendance_rate', 'coefficient']:.2f} marks** (units: marks per % attendance).
2. **Precision.** The 95% CI [{simple_model.set_index('term').loc['attendance_rate', 'ci_low']:.2f}, {simple_model.set_index('term').loc['attendance_rate', 'ci_high']:.2f}] is narrow and far from zero.
3. **Chance.** p {fmt_p(simple_model.set_index('term').loc['attendance_rate', 'p_value'])} — a slope this steep is very unlikely under no association.
4. **Explained variance.** R² = {kfs('M1 simple R2', 3)}: attendance alone accounts for about **a third** of the spread in final marks. Two-thirds remains unexplained.

![Figure 2 — Simple regression of final score on attendance](../figures/fig02_simple_regression.png)

**Caution.** This slope is *not* the effect of forcing a student to attend. Prepared, motivated students both attend and score higher; the simple slope mixes attendance's own signal with everything correlated with it. Section 5 shows the slope **halving** once prior achievement and study behaviour are held fixed — the signature of confounding.

**Two kinds of uncertainty.** For a hypothetical 80%-attendance *average* student the model is fairly precise (CI for the mean response ≈ ±1.5 marks); for *one particular* 80%-attendance student the prediction interval spans roughly ±16 marks. Predictions about individuals must always carry the wider interval.

---

## 5. Multiple regression and model building (Meeting 11)

### 5.1 Blocks, confounding, and the coefficient that shrinks

| Model | Predictors | R² | Adj. R² | AIC | BIC |
|---|---|---|---|---|---|
{chr(10).join(f"| {r['model']} | {int(r['predictors'])} | {r['R2']:.3f} | {r['adj_R2']:.3f} | {r['AIC']:.1f} | {r['BIC']:.1f} |" for _, r in model_comparison.iterrows())}

Block F-tests (does each block earn its place?):

| Block added | F | p | Verdict |
|---|---|---|---|
{chr(10).join(f"| {r['block added']} | {r['F']:.1f} | {fmt_p(r['p_value'])} | {'kept' if r['p_value'] < 0.05 else 'no signal — dropped'} |" for _, r in block_f_tests.iterrows())}

The headline movement is the **attendance coefficient**: ≈ {kfs('M1 simple attendance slope', 2)} in the simple model → ≈ {kfs('M3 attendance coefficient', 2)} in M3. Half of the raw attendance–marks association is attributable to what attendance *travels with*: prior GPA, study hours and library use. Multiple regression does not "correct" this by magic — it answers a more careful question: *among students with the same GPA, hours and library use, how does attendance co-vary with marks?*

### 5.2 The full model (M4)

{coeff_table(coef_full.assign(model="M4"), "M4")}

*(Reference categories: gender = Female; programme = BA Communication; internet = No; part-time job = No.)*

Notable rows:

* **Engagement + GPA dominate.** Attendance (+{coef_full.set_index('term').loc['attendance_rate', 'coefficient']:.2f}/%), study hours (+{coef_full.set_index('term').loc['study_hours_per_week', 'coefficient']:.2f}/h), prior GPA (+{coef_full.set_index('term').loc['previous_gpa', 'coefficient']:.1f}/point) and library visits (+{coef_full.set_index('term').loc['library_visits_per_month', 'coefficient']:.2f}/visit) are all significant; library use is best read as a **proxy** for study intensity that self-reported hours under-measure, not as a lever.
* **Programme: null.** All four dummies have CIs straddling zero. The programme gaps Phase 2 reported (61.7%–66.8%) are differences in *which students enrol*, not in what programmes do.
* **Gender, age, year: null** after adjustment. The `Other/Unknown` coefficient is imprecise — a 15-student cell; we report it but do not interpret it.
* **Part-time job: no direct association** (≈ +{coef_full.set_index('term').loc['C(part_time_job)[T.Yes]', 'coefficient']:.1f}, p = {coef_full.set_index('term').loc['C(part_time_job)[T.Yes]', 'p_value']:.2f}) *conditional on study hours*. The story is mediation: working students here report ~1.5 fewer study hours/week, and hours — not the job itself — carry the association with marks. Adjusting for a mediator can hide a real indirect pathway; we flag rather than settle this.

![Figure 3 — Full model M4: every coefficient with its 95% confidence interval](../figures/fig03_coefficients_full_model.png)

### 5.3 Standardised importance

Coefficients live in different units; standardised betas put them on one scale (SD of outcome per SD of predictor):

| Predictor | β |
|---|---|
{chr(10).join(f"| {name} | {row['standardised_beta']:.2f} |" for name, row in betas.iterrows())}

**Attendance ≈ prior GPA > study hours > library visits ≫ age, year (≈ 0).**

### 5.4 Parsimony: M3 over M4

Adding ten demographic/circumstance parameters raises R² by {kf('M4 full R2') - kf('M3 R2'):.3f} — less than noise — while **adjusted R² falls** ({kfs('M3 adj R2', 3)} → {kfs('M4 full adj R2', 3)}) and AIC/BIC both worsen ({kfs('M3 AIC', 1)} → 1861.4 / 1915.3). The block F-test (F = {kfs('circumstances block F')}, p = {kfs('circumstances block p')}) agrees. **The working model is M3**: engagement + prior GPA, four predictors.

![Figure 4 — Nested model comparison: the circumstances/demographics block adds noise, not signal](../figures/fig04_model_comparison.png)

### 5.5 Predictions and their honest intervals

From M3, two illustrative profiles:

| Scenario | Predicted | 95% CI (mean) | 95% PI (individual) |
|---|---|---|---|
{chr(10).join(f"| {name} | {r['predicted']:.1f} | [{r['mean_CI_low']:.1f}, {r['mean_CI_high']:.1f}] | [{r['student_PI_low']:.1f}, {r['student_PI_high']:.1f}] |" for name, r in scenarios.iterrows())}

The struggling profile's individual interval spans both "clear pass" and "fail". Used for triage, such a model should trigger a conversation, never a verdict.

---

## 6. Regression diagnostics (Meeting 12)

### 6.1 Assumption checks on the working model

| Assumption | Tool | M3 result | Verdict |
|---|---|---|---|
| Linearity | residuals-vs-fitted (Fig. 5a); quadratic probe | mild arc; study-hours² p < 0.001 | ⚠️ suspect |
| Independence | Durbin–Watson | {assumption_tests.loc[0, 'durbin_watson']:.2f} | ✅ pass (rows are students, not time — DW is a formality here) |
| Homoscedasticity | Breusch–Pagan; White; scale–location | BP p = {assumption_tests.loc[0, 'breusch_pagan_p']:.3f}; White p {fmt_p(assumption_tests.loc[0, 'white_p'])} | ❌ violated |
| Normality of residuals | Q–Q (Fig. 5b); Shapiro–Wilk | p = {assumption_tests.loc[0, 'shapiro_p']:.2f} | ✅ pass |
| Multicollinearity | VIF | all ≤ {vif_table[vif_table['model'].eq('M3')]['VIF'].max():.1f} | ✅ pass |

![Figure 5 — Diagnostics of the working model M3: the residual funnel at low fitted values](../figures/fig05_diagnostics_m3.png)

The residual cloud widens at the low-fitted end (Figure 5a, 5d): the model misses poorly-performing students by more than strong ones. Heteroscedasticity does **not** bias coefficients, but it makes classic standard errors — hence p-values and CIs — untrustworthy (usually over-confident).

### 6.2 Multicollinearity

Pairwise predictor correlations run 0.3–0.5 (engagement variables share a common signal), yet every VIF is below 2 — far from the caution line of 5. The lesson: moderate pairwise correlation is not harmful collinearity. VIF asks whether a predictor can be reconstructed from *all the others together*; here each retains plenty of independent signal, so individual coefficients are stable.

![Figure 6 — VIF for M3 predictors: all far below the caution line](../figures/fig06_vif.png)

### 6.3 Influential points and sensitivity

{int(kf('n influential M3'))} students exceed Cook's D > 4/n; the maximum is {kfs('max cooks M3')} (one point above the absolute 0.5 line, none near 1). The most influential case is **{influential.loc[0, 'student_id']}** — a student reporting **{influential.loc[0, 'study_hours_per_week']:.0f} study hours/week** (the genuine outlier Phase 2 flagged), low GPA and a final mark of {influential.loc[0, 'final_score']:.1f}. Real, unusual, and exactly where the residual funnel lives: not a recording error, so not deleted.

Refitting without the {int(kf('n influential M3'))} influential points (n = {n_model - int(kf('n influential M3'))}): study hours moves most ({sensitivity.set_index('term').loc['study_hours_per_week', SENS_ALL_COL]:.2f} → {sensitivity.set_index('term').loc['study_hours_per_week', SENS_TRIM_COL]:.2f}); every predictor keeps its sign and significance; R² rises to {sensitivity['R2_trimmed'].iloc[0]:.2f} because the excluded points are the ones the model fits worst. **Conclusion: no small clique of students drives the results** — and the honest report shows both fits.

![Figure 7 — Cook's distance for M3: one point above 0.5, a cluster above 4/n](../figures/fig07_cooks_distance.png)

### 6.4 Remedy: transform the model, then armour the standard errors

The curvature probe localises non-linearity in **study hours** (quadratic p ≈ 0.0004; attendance quadratic p ≈ 0.63). Study hours is right-skewed with a saturating effect — the first extra hours help more than the tenth. The textbook remedy is a **log transform**. Two complementary fixes:

| Remedy | Fixes | Effect here |
|---|---|---|
| `log(study hours)` — change the mean structure | non-linearity and the variance funnel | all diagnostics pass; fit improves |
| HC3 robust standard errors — keep the model | inference under heteroscedasticity | study-hours SE nearly doubles ({robust_se.set_index('term').loc['study_hours_per_week', 'classic_se']:.2f} → {robust_se.set_index('term').loc['study_hours_per_week', 'HC3_se']:.2f}); all predictors remain significant |

The robust-SE comparison shows classic inference *was* over-confident, exactly as theory predicts; the transform removes the need. Good practice is to apply the model fix, re-check everything, and keep robust SEs as a safety net.

### 6.5 The final model (M5)

{coeff_table(final_coef, "M5 final")}

| Diagnostic | M3 before | M5 after |
|---|---|---|
| Breusch–Pagan p | {assumption_tests.loc[0, 'breusch_pagan_p']:.3f} | {assumption_tests.loc[1, 'breusch_pagan_p']:.3f} ✅ |
| White p | {fmt_p(assumption_tests.loc[0, 'white_p'])} ❌ | {assumption_tests.loc[1, 'white_p']:.3f} ✅ |
| Shapiro–Wilk p | {assumption_tests.loc[0, 'shapiro_p']:.2f} ✅ | {assumption_tests.loc[1, 'shapiro_p']:.2f} ✅ |
| Max Cook's D | {kfs('max cooks M3')} | {kfs('max cooks M5')} ✅ |
| R² / adj. R² | {kfs('M3 R2', 3)} / {kfs('M3 adj R2', 3)} | **{kfs('M5 R2', 3)} / {kfs('M5 adj R2', 3)}** |
| AIC | {kfs('M3 AIC', 1)} | {kfs('M5 AIC', 1)} (better) |

![Figure 8 — Diagnostics of the final model M5: the funnel is gone](../figures/fig08_diagnostics_final.png)

**The final model in words** (each statement holding the other three predictors fixed):

`final_score = {final_coef.set_index('term').loc['Intercept', 'coefficient']:.1f} + {final_coef.set_index('term').loc['attendance_rate', 'coefficient']:.2f} × attendance + {final_coef.set_index('term').loc['log_study', 'coefficient']:.2f} × log(study hours) + {final_coef.set_index('term').loc['previous_gpa', 'coefficient']:.2f} × GPA + {final_coef.set_index('term').loc['library_visits_per_month', 'coefficient']:.2f} × library visits`

* +10 percentage points of attendance ≈ **{final_coef.set_index('term').loc['attendance_rate', 'coefficient'] * 10:+.1f} marks**;
* doubling weekly study hours ≈ **{final_coef.set_index('term').loc['log_study', 'coefficient'] * 0.693:+.1f} marks** (4 → 8 h helps as much as 15 → 30 h; 20 → 24 h helps much less than 5 → 9 h);
* +1.0 prior GPA ≈ **{final_coef.set_index('term').loc['previous_gpa', 'coefficient']:+.1f} marks**;
* +1 library visit/month ≈ **{final_coef.set_index('term').loc['library_visits_per_month', 'coefficient']:+.1f} marks** — a proxy for study intensity, not a policy lever.

---

## 7. Predictive modelling and machine learning (Meeting 13)

### 7.1 Train/test evaluation

Supervised learning's central question is **generalisation**. We split the {n_model} students 70/30 (seed 42), fit on the training 187, and evaluate once on the held-out 81, using the full pre-registered feature set in a scikit-learn pipeline (scaling + one-hot encoding + model):

{md_table(train_test, "{:.3f}")}

Train R² ≈ {train_test.loc[train_test['set'].eq('train'), 'R2'].iloc[0]:.2f} vs test R² ≈ {train_test.loc[train_test['set'].eq('test'), 'R2'].iloc[0]:.2f}: some shrinkage is inevitable (the fitted model partly encodes its 187 students' idiosyncrasies), and with only 81 test students the test metric is itself noisy — the motivation for cross-validation. Practically: for a new student, the honest expected error is **≈ ±{train_test.loc[train_test['set'].eq('test'), 'RMSE'].iloc[0]:.0f} marks** (RMSE), enough to triage, not enough to promise grades.

![Figure 9 — Predicted vs actual on the held-out test set](../figures/fig09_predicted_vs_actual.png)

### 7.2 Model comparison by cross-validation

Five-fold CV over the whole sample (every student evaluated exactly once):

{md_table(cv_results, "{:.3f}")}

**The simplest models win.** Ridge and OLS are indistinguishable (CV RMSE ≈ {cv_results.loc[cv_results['model'].eq('Linear regression'), 'cv_RMSE_mean'].iloc[0]:.1f}–{cv_results.loc[cv_results['model'].str.startswith('Ridge'), 'cv_RMSE_mean'].iloc[0]:.1f} marks); random forest shows the overfitting fingerprint (train R² ≈ {cv_results.loc[cv_results['model'].str.startswith('Random'), 'train_R2'].iloc[0]:.2f} vs test ≈ {cv_results.loc[cv_results['model'].str.startswith('Random'), 'test_R2'].iloc[0]:.2f}) and is *no better* out-of-sample; gradient boosting is slightly worse. The underlying signal is close to linear, and flexible models spend capacity fitting noise a 268-student sample cannot distinguish from pattern. **Complexity must pay for itself on held-out data — or be rejected.** The interpretable regression of Meetings 11–12 is also the best predictor.

![Figure 10 — Cross-validated error: the simplest models win](../figures/fig10_cv_model_comparison.png)

### 7.3 Overfitting, made visible

An unrestricted decision tree grows until each training student sits alone in a leaf: **train R² = {kfs('deep tree train R2', 2)}, test R² = {kfs('deep tree test R2', 2)}** — a perfect model of the past, nearly useless for the future. Fitting polynomials of increasing degree to attendance → score shows the same collapse in slow motion: train R² keeps climbing while test R² peaks around degree 2–3 and goes **negative** by degree 12 — worse than predicting the mean.

![Figure 11 — Overfitting: train keeps improving while test collapses](../figures/fig11_overfitting.png)

### 7.4 Classification: who is at risk of failing?

Institutions usually need a flag, not a mark: predict **pass/fail** (threshold 50) with logistic regression. The target is imbalanced — {kf('pass rate'):.0f}% pass — so the always-say-pass baseline is right {kf('baseline accuracy') * 100:.0f}% of the time, and **accuracy is the wrong headline metric**.

{md_table(class_metrics, "{:.3f}")}

At the default threshold the classifier's accuracy ({class_metrics.loc[0, 'accuracy'] * 100:.1f}%) is *below the do-nothing baseline*, and it catches only {class_metrics.loc[0, 'fail_recall (at-risk caught)'] * class_metrics.loc[0, 'at_risk_in_test']:.0f} of the {int(class_metrics.loc[0, 'at_risk_in_test'])} at-risk students in the test set. Raising the flagging bar to "P(pass) < 0.9" catches **{class_metrics.loc[1, 'fail_recall (at-risk caught)'] * class_metrics.loc[1, 'at_risk_in_test']:.0f} of {int(class_metrics.loc[1, 'at_risk_in_test'])}** (recall {class_metrics.loc[1, 'fail_recall (at-risk caught)']:.2f}) at precision {class_metrics.loc[1, 'fail_precision']:.2f}: {int(class_metrics.loc[1, 'students_flagged'])} of 81 students get flagged, so ~6 in 10 flags are false alarms. The threshold choice is a **cost** choice — a missed student fails unsupported; a false alarm costs one tutor conversation — and for student support, sensitivity should win, with a human in the loop.

![Figure 12 — Confusion matrices: default vs early-warning threshold](../figures/fig12_confusion_thresholds.png)

Threshold-free, the model **ranks** students well: test AUC {kf('test AUC'):.2f}, cross-validated AUC **{kf('cv AUC'):.2f}** (the honest number, given only 8 at-risk test students). Pick a passing and a failing student at random: the model gives the passer a higher pass-probability ~84% of the time.

![Figure 13 — ROC curve on the held-out test set](../figures/fig13_roc_curve.png)

### 7.5 Target leakage: the model that scores ≈1.0 and is worth nothing

Adding the component marks (`assignment_score`, `midterm_score`, `final_exam_score`) as features produces **R² = {kf('leak OLS R2'):.4f}** in-sample and a classifier at accuracy {leakage.loc[1, 'test_accuracy'] * 100:.1f}% / AUC {leakage.loc[1, 'test_AUC']:.3f} *on the held-out test set*. Every metric says "excellent"; every metric is fooled. The final score **is** a weighted sum of those components — the leaky model recomputes a formula instead of predicting anything, and at the moment a prediction would be useful (before or during the module) the exam mark does not exist yet. **Features must be available at prediction time.** No train/test split protects against a feature that encodes the answer; only domain knowledge does — which is why the feature dictionary is part of the model, not paperwork.

![Figure 14 — Target leakage: near-perfect scores that cannot help anyone](../figures/fig14_leakage.png)

### 7.6 Unsupervised structure

Without any target, k-means on standardised engagement/achievement features finds three interpretable profiles (k = 3 chosen for interpretability; the inertia elbow is gentle):

{md_table(clusters, "{:.2f}", index=True)}

PCA agrees: **PC1 carries {pca_loadings.loc['explained_variance_ratio', 'PC1_loading'] * 100:.0f}% of the variance with all four features loading equally positive** — a single latent "academic engagement" axis. This is the structure the regression kept hinting at (the engagement variables correlate because they manifest one underlying factor, which also drives prior GPA and — unobserved — motivation). Two lenses, one story: unsupervised learning finds the factor; regression shows it matters.

![Figure 15 — Unsupervised structure: clusters and the first principal component](../figures/fig15_unsupervised.png)

---

## 8. Answers to the research question

1. **Which factors are associated with performance?** Engagement (attendance, study hours, library use) and prior achievement (GPA) — jointly explaining ≈ {kf('M5 R2') * 100:.0f}% of variance in final marks among completers. Prior GPA is the strongest single correlate (+{kf('M5 gpa coef'):.1f} marks/point), then attendance (+{kf('M5 attendance coef'):.2f}/percentage point, half its raw association explained by confounding).
2. **Do demographics or circumstances matter?** Not independently. Programme, gender, age, year of study, internet access and part-time work add no signal once engagement and GPA are in the model (block F p = {kf('circumstances block p'):.2f}). Part-time work operates *through* study hours (working students report ~1.5 h/week less), not around them.
3. **Is the model trustworthy?** After remedy, yes for description: diagnostics pass (residuals normal, variance stable, VIFs < 2, no influential clique). Out-of-sample it predicts within ≈ ±{kf('test RMSE ols'):.0f} marks — useful for cohort-level statements and triage, not individual verdicts.
4. **Does complexity help?** No. Linear models match or beat forests and boosting in cross-validation; the interpretable regression is also the best predictor on this data.
5. **Can it flag at-risk students?** It ranks them well (CV AUC {kf('cv AUC'):.2f}). At a high-sensitivity threshold it would catch ~7 in 8 failing students at the cost of ~6 false alarms per 10 flags — viable only as a **trigger for human contact**, never an automated verdict.

---

## 9. Discussion

### 9.1 What the evidence supports

* Descriptive, cohort-level statements: among completers, higher attendance, more study hours, more library use and higher prior GPA are jointly associated with higher final marks, and the association sizes are given above with uncertainty.
* Negative results worth stating: **programme and demographics carry no independent signal** here — a useful corrective to raw group comparisons (Phase 2 saw 5-point programme gaps; they vanish under adjustment).

### 9.2 Association is not causation — and this dataset cannot make it so

Every coefficient is an association. Three specific threats: **confounding** (motivation, health and preparation drive both the "predictors" and the marks — the halving of the attendance coefficient shows adjustment working on *measured* variables only); **reverse causation** (early marks may change attendance, not only vice versa); and **mediator adjustment** (conditioning on study hours hides any indirect effect of part-time work). The unsupervised section makes the deeper point visible: one latent engagement factor loads on all four predictors — regression coefficients divide up a shared signal, they do not isolate four independent levers.

**Withdrawal bias.** The 47 students who withdrew are absent from every model. Withdrawal correlated with engagement in this cohort (Phase 2), so the model describes a *selected* group: among those who finished. Predictions for struggling students — precisely the population an early-warning system targets — extrapolate beyond the fitted data.

### 9.3 Ethics of predicting on people

A flag is not neutral. It can route support, or it can follow a student into later decisions (placements, funding, referrals) and become a **self-fulfilling label**. Three rules adopted here: (1) **support, not sorting** — flags trigger conversations, never penalties; (2) **watch the feedback loop** — if flagged students get help and improve, the model will look wrong; evaluation must include what the flag *does*; (3) **predictors are not levers** — attendance partly *marks* struggle; forcing attendance up does not transplant the motivation it marks. Interventions must target causes (workload, finances, health), which is harder than intervening on correlates — and the only thing that actually helps. The dataset is synthetic; with real students, lawful basis and ethics review would precede any of this.

---

## 10. Limitations

1. **Observational, single-module, synthetic snapshot** — no causal identification; generalisation to other cohorts untested.
2. **Completers only** — withdrawal (arguably the most important outcome) is structurally unmodellable here.
3. **Self-reported predictors** — study hours and library visits carry recall/social-desirability error, which typically *attenuates* coefficients.
4. **Sample size** — {n_model} students, 26 of them at-risk; the test set contains 8 failures, so classification metrics are noisy (CV numbers are the honest ones).
5. **Linear family** — even after the log transform, interactions (e.g. does attendance matter more when GPA is low?) and non-linearities were probed only briefly.
6. **R² ≈ 0.55** — half the variance is unexplained; the model describes a cohort, it does not determine individuals.

## 11. Recommendations

1. **Use the model for triage, with a human in the loop.** Flag by predicted P(pass) < 0.9 early in term; the flag opens a support conversation, nothing more.
2. **Monitor the feedback loop.** Track whether flagged students who receive support outperform flagged students who do not; re-validate every intake.
3. **Focus support on the malleable correlates *and* their causes.** Attendance and study hours are observable early; but programmes that only police attendance risk treating the marker, not the mechanism.
4. **Do not target by programme or demographics** — the data show no independent association; targeting on them would be both ineffective and inequitable.
5. **Model withdrawal separately** as its own outcome (Phase 2's 47 incompletes), with completion-aware methods.
6. **Re-run diagnostics and CV on any new cohort** before trusting a coefficient or a flag; treat this report's numbers as this dataset's, not the institution's.

---

## Appendix A — Feature dictionary

{md_table(feature_dict, "{}")}

## Appendix B — Reproduction

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
bash scripts/run_all.sh
```

`run_all.sh` prepares the data (copying the Phase 2 clean file), builds and executes `notebooks/phase4_regression.ipynb`, exports the notebook HTML, and rebuilds this report. All seeds are 42; tables land in `outputs/`, figures in `figures/`.

### Figures

| # | File | Content |
|---|---|---|
| 1 | fig01_outcome_and_predictors.png | outcome distribution; correlation with outcome |
| 2 | fig02_simple_regression.png | attendance → final score, OLS fit with residuals |
| 3 | fig03_coefficients_full_model.png | M4 coefficient forest plot |
| 4 | fig04_model_comparison.png | nested models: R²/adj. R², AIC/BIC |
| 5 | fig05_diagnostics_m3.png | M3 diagnostic panel |
| 6 | fig06_vif.png | variance inflation factors |
| 7 | fig07_cooks_distance.png | influential observations |
| 8 | fig08_diagnostics_final.png | M5 diagnostic panel |
| 9 | fig09_predicted_vs_actual.png | held-out predictions |
| 10 | fig10_cv_model_comparison.png | CV RMSE by model |
| 11 | fig11_overfitting.png | polynomial degree vs train/test R² |
| 12 | fig12_confusion_thresholds.png | confusion matrices at two thresholds |
| 13 | fig13_roc_curve.png | ROC / AUC |
| 14 | fig14_leakage.png | honest vs leaky features |
| 15 | fig15_unsupervised.png | k-means clusters and PCA |

### Further reading

* James, Witten, Hastie & Tibshirani (2021). *An Introduction to Statistical Learning* (2nd ed.). Springer — chapters 3 (linear regression), 5 (resampling), 6 (regularisation/tree methods).
* Fox, J. & Weisberg, S. (2019). *An R Companion to Applied Regression* (3rd ed.). SAGE — regression diagnostics in depth.
* Barocas, Hardt & Narayanan (2019). *Fairness and Machine Learning*. MIT Press — the ethics sections, applied to prediction on people.
* Gelman, Hill & Vehtari (2021). *Regression and Other Stories*. Cambridge — assumption checking as a loop, not a checklist.
"""

MD_PATH.write_text(report, encoding="utf-8")

# --------------------------------------------------------------------------
# Self-contained HTML
# --------------------------------------------------------------------------
def embed_images(text: str) -> str:
    pattern = re.compile(r"!\[([^\]]*)\]\(([^)]+)\)")

    def replace(match: re.Match) -> str:
        alt, source = match.group(1), match.group(2)
        if source.startswith("data:"):
            return match.group(0)
        path = (REPORT_DIR / source).resolve()
        if not path.exists():
            return match.group(0)
        encoded = base64.b64encode(path.read_bytes()).decode("ascii")
        return f"![{alt}](data:image/png;base64,{encoded})"

    return pattern.sub(replace, text)


html_body = markdown.markdown(
    embed_images(report),
    extensions=["tables", "fenced_code", "toc", "sane_lists"],
)

HTML = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>What Predicts Student Performance? — Regression Report</title>
<style>
  :root {{
    --ink: #1f2933;
    --muted: #5b6770;
    --accent: #1f5c8b;
    --rule: #d9e2ec;
    --wash: #f5f8fb;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0 auto;
    max-width: 980px;
    padding: 48px 40px 80px;
    font-family: Georgia, "Times New Roman", serif;
    font-size: 17px;
    line-height: 1.65;
    color: var(--ink);
    background: #ffffff;
  }}
  h1, h2, h3, h4 {{ font-family: "Helvetica Neue", Arial, sans-serif; color: var(--accent); line-height: 1.25; }}
  h1 {{ font-size: 2.05rem; margin: 0 0 .4rem; letter-spacing: -.02em; }}
  h2 {{ font-size: 1.45rem; margin: 2.6rem 0 .9rem; padding-bottom: .3rem; border-bottom: 2px solid var(--rule); }}
  h3 {{ font-size: 1.12rem; margin: 1.8rem 0 .6rem; color: #24425c; }}
  p {{ margin: .75rem 0; }}
  a {{ color: var(--accent); }}
  hr {{ border: 0; border-top: 1px solid var(--rule); margin: 2.2rem 0; }}
  table {{ border-collapse: collapse; width: 100%; margin: 1rem 0 1.4rem; font-family: "Helvetica Neue", Arial, sans-serif; font-size: .82rem; }}
  thead th {{ background: var(--accent); color: #fff; text-align: left; padding: 7px 9px; font-weight: 600; }}
  tbody td {{ border-bottom: 1px solid var(--rule); padding: 6px 9px; vertical-align: top; }}
  tbody tr:nth-child(even) {{ background: var(--wash); }}
  img {{ max-width: 100%; height: auto; display: block; margin: 1.2rem auto .5rem; border: 1px solid var(--rule); }}
  blockquote {{ margin: 1.2rem 0; padding: .7rem 1.1rem; border-left: 4px solid var(--accent); background: var(--wash); color: #33424f; }}
  code {{ background: #eef3f8; padding: 1px 5px; border-radius: 3px; font-size: .86em; }}
  pre {{ background: #eef3f8; padding: .8rem 1rem; border-radius: 6px; overflow-x: auto; }}
  @media print {{
    body {{ padding: 0; font-size: 11.5pt; max-width: none; }}
    h2 {{ page-break-after: avoid; }}
    img, table, blockquote {{ page-break-inside: avoid; }}
    a {{ color: inherit; text-decoration: none; }}
  }}
</style>
</head>
<body>
{html_body}
</body>
</html>
"""

HTML_PATH.write_text(HTML, encoding="utf-8")

words = len(re.sub(r"[|#*`>!\-]", " ", report).split())
print(f"Wrote {MD_PATH.relative_to(ROOT)} (~{words} words incl. tables)")
print(f"Wrote {HTML_PATH.relative_to(ROOT)} ({HTML_PATH.stat().st_size / 1e6:.1f} MB, images embedded)")
