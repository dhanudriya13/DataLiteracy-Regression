"""
Build notebooks/phase4_regression.ipynb programmatically.

Keeping the notebook source in a Python builder makes it easy to regenerate
the teaching materials without hand-editing JSON — the same pattern used in
the Phase 2 project.

Run:
    python scripts/build_notebook.py
"""

from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "phase4_regression.ipynb"
OUT.parent.mkdir(parents=True, exist_ok=True)

CELLS = []


def md(source: str) -> None:
    CELLS.append(("md", source.strip("\n")))


def code(source: str) -> None:
    CELLS.append(("code", source.strip("\n")))


# --------------------------------------------------------------------------
# Title and setup
# --------------------------------------------------------------------------
md(r"""
# Phase 4 — Regression and Predictive Analytics

### Meetings 11–13 · Practical assignment notebook

**Research question:** *Which factors are associated with student academic performance, and how well can we predict it?*

**Dataset:** `data/analysis_dataset.csv` — the cleaned student-performance file produced in **Phase 2** (320 students, of whom 273 completed the module and have a final score).

**Learning outcomes covered**

| Meeting | Topic | You will be able to… |
|---|---|---|
| 11 | Simple and multiple linear regression | distinguish dependent from independent variables; fit OLS models; interpret coefficients, confidence intervals and R²; compare nested models |
| 12 | Regression diagnostics | check linearity, independence, homoscedasticity, normality and multicollinearity with plots and tests; compute VIF; find influential points; apply remedies |
| 13 | Introduction to machine learning | separate supervised from unsupervised learning and regression from classification; split train/test; compare models by cross-validation; evaluate a classifier on an imbalanced target; recognise target leakage |

**How to use this notebook.** Work top to bottom. Each section combines a short explanation, the Python code and the output. The narrative cells explain *why* a step is taken, not only *what* the code does. Every table and figure needed for the written report is saved automatically to `outputs/` and `figures/`.

> **Reproducibility:** run the notebook from the project root (or from `notebooks/`); the path logic below handles both. All random seeds are fixed at **42**, so train/test splits and simulations reproduce exactly.
""")

code(r"""
from pathlib import Path
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from IPython.display import display

import statsmodels.formula.api as smf
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.stats.diagnostic import het_breuschpagan, het_white
from statsmodels.stats.stattools import durbin_watson
from statsmodels.nonparametric.smoothers_lowess import lowess

from sklearn.model_selection import (train_test_split, cross_val_score,
                                     KFold, StratifiedKFold)
from sklearn.pipeline import make_pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, PolynomialFeatures
from sklearn.linear_model import LinearRegression, Ridge, LogisticRegression
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (r2_score, mean_absolute_error, mean_squared_error,
                             roc_auc_score, roc_curve, confusion_matrix,
                             accuracy_score, precision_score, recall_score, f1_score)

pd.set_option("display.width", 140)
pd.set_option("display.max_columns", 30)
pd.set_option("display.float_format", lambda value: f"{value:,.3f}")

ROOT = Path.cwd()
if ROOT.name == "notebooks":
    ROOT = ROOT.parent

DATA_DIR = ROOT / "data"
FIG_DIR = ROOT / "figures"
OUT_DIR = ROOT / "outputs"
for folder in (FIG_DIR, OUT_DIR):
    folder.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid", palette="deep", context="notebook")
plt.rcParams.update(
    {
        "figure.dpi": 110,
        "savefig.dpi": 160,
        "savefig.bbox": "tight",
        "axes.titleweight": "bold",
        "axes.titlesize": 11,
        "figure.autolayout": True,
    }
)

SEED = 42
print(f"Project root: {ROOT}")
""")

# --------------------------------------------------------------------------
# Section 0 — data, question and modelling decisions
# --------------------------------------------------------------------------
md(r"""
---
## 0. The data, the question and the modelling decisions

Phase 2 cleaned the raw institutional export; Phase 3 tested group differences and correlations. Phase 4 goes one step further: **model the outcome as a function of several predictors at once**, check whether the model is trustworthy, and evaluate how well it predicts students it has never seen.

The outcome is `final_score`, the weighted module mark (%). Candidate predictors were **fixed before any model was fitted** — pre-registration prevents the common mistake of trying dozens of models and reporting only the best-looking one.

The feature dictionary records the role of every column. Read the exclusions carefully: they are the most important modelling decision in this notebook.
""")

code(r"""
students_raw = pd.read_csv(DATA_DIR / "analysis_dataset.csv")
dictionary = pd.read_csv(DATA_DIR / "feature_dictionary.csv")

print(f"{len(students_raw)} students who completed the module, {students_raw.shape[1]} columns\n")
display(dictionary)
""")

md(r"""
### Why the component marks are excluded

`final_score` is **mechanically** defined as `0.3·assignment + 0.2·midterm + 0.5·final_exam`. Fitting a model that uses those components to "predict" the final score returns R² ≈ 1.0 — and tells us nothing, because in the real world the components do not exist until *after* the module runs. This is **target leakage**, and Meeting 13 demonstrates it live.

The pre-registered predictor set therefore contains only information that is plausibly available *before or during* the module:

| Block | Variables | Rationale |
|---|---|---|
| Engagement | `attendance_rate`, `study_hours_per_week`, `library_visits_per_month` | behaviours the institution can observe and support |
| Prior achievement | `previous_gpa` | preparation students bring with them |
| Circumstances | `part_time_job`, `internet_access` | context that shapes engagement |
| Demographics | `age`, `year_of_study`, `gender`, `programme` | included to test whether they matter *after* the blocks above |

### Modelling-sample decisions (made before fitting)

1. **Withdrawals.** 47 students did not complete the module and have no `final_score`. They are excluded — imputing an outcome that never existed would fabricate evidence. Consequence: every conclusion below describes **completers only** (withdrawal bias is discussed in the report).
2. **Tiny "Unknown" cells.** 5 students have `Unknown` internet access or part-time-job status. There is no defensible way to model "we don't know", so these rows are dropped (1.9% of completers) and the loss is reported.
3. **Small gender cells.** `Other` (8) and `Unknown` (7) genders are combined into one `Other/Unknown` category so that no dummy rests on fewer than ~15 students. Coefficients for this group are still interpreted with caution.
""")

code(r"""
students = students_raw.copy()

# Decision 3: combine small gender cells.
students["gender"] = students["gender"].replace(
    {"Other": "Other/Unknown", "Unknown": "Other/Unknown"}
)

# Decision 2: drop rows with Unknown circumstances.
unknown_mask = students["internet_access"].eq("Unknown") | students["part_time_job"].eq("Unknown")
n_dropped = int(unknown_mask.sum())
students = students[~unknown_mask].reset_index(drop=True).copy()

OUTCOME = "final_score"
NUMERIC_FEATURES = [
    "attendance_rate", "study_hours_per_week", "previous_gpa",
    "library_visits_per_month", "age", "year_of_study",
]
CATEGORICAL_FEATURES = ["gender", "programme", "internet_access", "part_time_job"]
LEAKAGE_COLUMNS = ["assignment_score", "midterm_score", "final_exam_score", "coursework_score"]

print(f"Modelling sample: {len(students)} students "
      f"({n_dropped} rows dropped for Unknown circumstances)")
print(f"Outcome mean {students[OUTCOME].mean():.1f}%, SD {students[OUTCOME].std(ddof=1):.1f}")
print(f"Pass rate (>=50): {students['passed'].mean() * 100:.1f}%")
""")

code(r"""
# Descriptives of everything that enters the model, and correlation with the outcome.
describe_cols = [OUTCOME] + NUMERIC_FEATURES
summary = students[describe_cols].describe().T[["count", "mean", "std", "min", "50%", "max"]]
summary["skew"] = students[describe_cols].skew()
display(summary.round(2))
summary.round(3).to_csv(OUT_DIR / "analysis_summary.csv")

corr_with_outcome = (
    students[NUMERIC_FEATURES + LEAKAGE_COLUMNS]
    .apply(lambda s: s.corr(students[OUTCOME]))
    .sort_values()
    .rename("pearson_r")
)
corr_with_outcome.to_csv(OUT_DIR / "correlation_with_outcome.csv")

fig, axes = plt.subplots(1, 2, figsize=(14, 5.2), gridspec_kw={"width_ratios": [1, 1.25]})

sns.histplot(students[OUTCOME], bins=20, kde=True, color="#2c7fb8", ax=axes[0], edgecolor="white")
axes[0].axvline(50, color="#c0392b", linestyle="--", linewidth=1.4)
axes[0].text(50.8, axes[0].get_ylim()[1] * 0.85, "pass mark = 50", color="#c0392b", fontsize=9)
axes[0].set_title("Outcome: final module score (%)")
axes[0].set_xlabel("final_score (%)")
axes[0].set_ylabel("Students")

colors = ["#c0392b" if c in LEAKAGE_COLUMNS else "#2c7fb8" for c in corr_with_outcome.index]
axes[1].barh(corr_with_outcome.index, corr_with_outcome.values, color=colors, alpha=0.85)
for i, v in enumerate(corr_with_outcome.values):
    axes[1].text(v + 0.015, i, f"{v:.2f}", va="center", fontsize=8)
axes[1].set_xlim(0, 1.08)
axes[1].set_xlabel(f"Pearson r with {OUTCOME}")
axes[1].set_title("Correlation with the outcome (red = leakage columns, excluded)")

fig.suptitle("Figure 1 — The outcome and how strongly each candidate predictor tracks it",
             fontsize=13, fontweight="bold")
fig.savefig(FIG_DIR / "fig01_outcome_and_predictors.png")
plt.show()
""")

md(r"""
### What Figure 1 shows

* The outcome is roughly symmetric around ~64%, with a pass mark at 50 and a small tail of at-risk students.
* The three component marks correlate almost perfectly with the outcome (red bars) — **mechanically**, not informatively. They stay out of the model.
* Among legitimate predictors, `previous_gpa` (r ≈ 0.61) and `attendance_rate` (r ≈ 0.59) lead, followed by study hours and library use — the same ranking Phase 2 reported. Age and year of study are essentially flat.
* These are **marginal** correlations. They do not tell us what each variable contributes *once the others are held fixed* — which is exactly what multiple regression is for.

> **A note on causation.** These data are observational. Students choose their attendance, their jobs and their study habits, and all of them are shaped by unobserved factors (motivation, health, prior preparation). Everything below describes **associations**, not causal effects.
""")

# --------------------------------------------------------------------------
# Meeting 11
# --------------------------------------------------------------------------
md(r"""
---
# Meeting 11 — Simple and multiple linear regression

## 1.1 The vocabulary

| Term | Meaning | In this analysis |
|---|---|---|
| **Dependent variable** (outcome, response, target) | what we want to explain or predict | `final_score` |
| **Independent variables** (predictors, features, exposures) | what we use to explain it | attendance, study hours, GPA, … |
| **Coefficient** (slope, b₁) | change in the outcome per one-unit change in a predictor | e.g. points per 1% attendance |
| **Intercept** (b₀) | predicted outcome when all predictors are 0 | often outside the data range — a anchor, not a claim |
| **Residual** (eᵢ) | observed − predicted for one student | the error the model cannot explain |
| **OLS** — ordinary least squares | chooses b₀, b₁ … to **minimise the sum of squared residuals** | the fitting method |
| **R²** | share of outcome variance explained: 1 − SSE/SST | 0 = no better than the mean; 1 = perfect |
| **Adjusted R²** | R² penalised for the number of predictors | the honest measure when comparing models of different size |

The simple (one-predictor) model is

$$\hat{y}_i = b_0 + b_1 x_i, \qquad \text{OLS picks } b_0, b_1 \text{ to minimise } \sum_i (y_i - \hat{y}_i)^2 .$$

## 1.2 Simple linear regression: does attendance track performance?

Before letting a library do the work, we fit the model **by hand** with the closed-form solution $b_1 = \mathrm{cov}(x,y)/\mathrm{var}(x)$. Seeing the residuals as vertical segments makes the "least squares" idea concrete.
""")

code(r"""
x = students["attendance_rate"].to_numpy()
y = students[OUTCOME].to_numpy()

slope = np.cov(x, y, ddof=1)[0, 1] / x.var(ddof=1)
intercept = y.mean() - slope * x.mean()
y_hat = intercept + slope * x
residuals = y - y_hat

sse = float((residuals ** 2).sum())
sst = float(((y - y.mean()) ** 2).sum())
r2_manual = 1 - sse / sst

print(f"Manual OLS fit:  final_score = {intercept:.2f} + {slope:.3f} * attendance_rate")
print(f"SSE = {sse:,.0f}   SST = {sst:,.0f}   R2 = {r2_manual:.4f}")

fig, ax = plt.subplots(figsize=(9, 5.6))
ax.scatter(x, y, s=30, alpha=0.55, color="#2c7fb8", label="Students")
grid = np.linspace(x.min(), x.max(), 100)
ax.plot(grid, intercept + slope * grid, color="#c0392b", linewidth=2, label="OLS fit")

# show the residuals of six students, chosen for spread across the range
demo_idx = np.linspace(0, len(x) - 1, 6).astype(int)
for i in demo_idx:
    ax.plot([x[i], x[i]], [y[i], y_hat[i]], color="#555555", linewidth=1.4, linestyle=":")
    ax.scatter([x[i]], [y_hat[i]], marker="x", color="#c0392b", s=45, zorder=5)

ax.set_xlabel("Attendance rate (%)")
ax.set_ylabel("Final score (%)")
ax.set_title("Figure 2 — Simple regression of final score on attendance\n"
             f"final_score = {intercept:.1f} + {slope:.2f} × attendance;  R² = {r2_manual:.2f}",
             fontsize=11)
ax.legend(loc="upper left")
fig.savefig(FIG_DIR / "fig02_simple_regression.png")
plt.show()
""")

md(r"""
Each dotted segment is one student's **residual** — the distance between what the model predicts and what actually happened. OLS slides the line until the *sum of squared* segment lengths (SSE) is as small as possible. Squaring (rather than summing absolute values) penalises big misses more heavily and gives the estimator its convenient mathematics.

Now the same fit with `statsmodels`, which adds what the manual calculation lacks: **standard errors, confidence intervals and p-values** for the coefficients.
""")

code(r"""
FORMULA_M1 = "final_score ~ attendance_rate"
m1 = smf.ols(FORMULA_M1, data=students).fit()
print(m1.summary())
""")

code(r"""
ci = m1.conf_int()
simple_model = pd.DataFrame(
    {
        "term": m1.params.index,
        "coefficient": m1.params.values,
        "std_error": m1.bse.values,
        "t": m1.tvalues.values,
        "p_value": m1.pvalues.values,
        "ci_low": ci[0].values,
        "ci_high": ci[1].values,
    }
)
simple_model["model"] = "M1 simple"
display(simple_model.round(3))
simple_model.to_csv(OUT_DIR / "simple_model.csv", index=False)

print(f"R-squared:          {m1.rsquared:.3f}")
print(f"Adjusted R-squared: {m1.rsquared_adj:.3f}")
print(f"Residual SD (RSE):  {np.sqrt(m1.mse_resid):.2f} marks")
""")

md(r"""
### Reading the output — the four questions

1. **How big is the association?** Each additional percentage point of attendance is associated with **+0.62 marks** on the final score (the slope, in *marks per % attendance* — units matter).
2. **How precise is it?** The 95% confidence interval is roughly **[0.52, 0.72]**. The interval is narrow and far from zero.
3. **Could it be chance?** The p-value is far below 0.001: a slope this large is very unlikely if attendance and marks were truly unrelated in the population this sample came from.
4. **How much does it explain?** R² ≈ 0.35 — attendance alone accounts for about **a third of the variance** in final marks. Two-thirds is still unexplained.

> **Correlation is not causation — even here.** A slope of 0.62 does *not* mean dragging a student to class raises their mark by 0.62 points. Prepared, motivated students both attend *and* score higher; attendance is partly a **marker** of those traits. We return to this in the multiple regression, where the slope shrinks.

### Prediction: confidence interval vs prediction interval

A model exists to answer "what would we expect for a student like this?". Two different questions have two different intervals:

* **Confidence interval for the mean response** — where the *average* student with 80% attendance scores. Narrow: averaging kills individual noise.
* **Prediction interval for one student** — where *one particular* 80%-attendance student scores. Wide: individual residuals (~±8 marks) do not average away.
""")

code(r"""
new_students = pd.DataFrame({"attendance_rate": [50, 65, 80, 95]})
pred = m1.get_prediction(new_students).summary_frame(alpha=0.05)
pred = pred.rename(columns={
    "mean": "predicted", "mean_ci_lower": "mean_CI_low", "mean_ci_upper": "mean_CI_high",
    "obs_ci_lower": "pred_CI_low", "obs_ci_upper": "pred_CI_high",
})[["predicted", "mean_CI_low", "mean_CI_high", "pred_CI_low", "pred_CI_high"]]
pred.index = [f"attendance = {a}%" for a in new_students["attendance_rate"]]
display(pred.round(1))
""")

md(r"""
Notice how much wider the prediction interval is: we are fairly confident about the *average* 80%-attendance student, but any *individual* one of them could land ~16 marks either side. **Never quote a point prediction without its uncertainty.**

## 1.3 Multiple linear regression

One predictor leaves two-thirds of the variance unexplained, and its coefficient is contaminated: attendance is correlated with prior GPA, study hours and library use, so the simple slope mixes attendance's own signal with everything that travels with it.

Multiple regression estimates

$$\hat{y}_i = b_0 + b_1 x_{1i} + b_2 x_{2i} + \dots + b_k x_{ki}$$

where each $b_j$ is the association of $x_j$ with the outcome **holding all other predictors fixed**. That phrase is doing enormous work — it is the difference between "students who attend score higher" and "*among students with the same GPA, study hours and library use*, those who attend more score higher".

We build the model in **blocks**, in the order the pre-registration declared, and test whether each block earns its place:

| Model | Predictors | Question it answers |
|---|---|---|
| M1 | attendance | how far does one engagement marker get us? |
| M2 | + study hours + library visits | does wider engagement add signal? |
| M3 | + previous GPA | does prior achievement add signal? |
| M4 | + age, year, gender, programme, internet, part-time job | do circumstances and demographics add anything *on top*? |
""")

code(r"""
FORMULA_M2 = "final_score ~ attendance_rate + study_hours_per_week + library_visits_per_month"
FORMULA_M3 = FORMULA_M2 + " + previous_gpa"
FORMULA_M4 = (FORMULA_M3 + " + age + year_of_study + C(gender) + C(programme)"
              " + C(internet_access) + C(part_time_job)")

m2 = smf.ols(FORMULA_M2, data=students).fit()
m3 = smf.ols(FORMULA_M3, data=students).fit()
m4 = smf.ols(FORMULA_M4, data=students).fit()

print(m3.summary())
""")

md(r"""
### The coefficient that shrinks

| Model | Attendance coefficient | Interpretation |
|---|---|---|
| M1 (simple) | ≈ 0.62 | students who attend more score higher — everything mixed together |
| M3 (multiple) | ≈ 0.34 | **among students with the same GPA, study hours and library use**, attendance's association halves |

The simple slope was roughly **half** signal from attendance itself and half from what attendance *carries*: better-prepared students (higher prior GPA) also attend more. This is **confounding**, and multiple regression is the standard tool for separating it — though it can only adjust for what we measured. Unobserved motivation still lurks in every coefficient.

Two more things to notice in M3:

* `previous_gpa` (+6.7 marks per GPA point) is now the largest single contributor — prior achievement matters more than any behaviour we can observe during the module.
* `library_visits_per_month` stays significant even after GPA is in the model. Library use has no plausible *direct* effect on marks; it most likely proxies study intensity that self-reported hours under-measure. Treat it as a **proxy**, not a lever.
""")

code(r"""
# M4: the full model with categorical predictors (dummy-coded by patsy).
# Reference categories are the alphabetically first level:
#   gender: Female | programme: BA Communication | internet: No | job: No
print(m4.summary())
""")

code(r"""
ci4 = m4.conf_int()
coef_table = pd.DataFrame(
    {
        "term": m4.params.index,
        "coefficient": m4.params.values,
        "std_error": m4.bse.values,
        "t": m4.tvalues.values,
        "p_value": m4.pvalues.values,
        "ci_low": ci4[0].values,
        "ci_high": ci4[1].values,
    }
)
coef_table["significant_5pct"] = coef_table["p_value"] < 0.05
display(coef_table.drop(index=0).round(3))  # drop intercept row for the plot below
coef_table.to_csv(OUT_DIR / "coefficients_full_model.csv", index=False)

plot_rows = coef_table[coef_table["term"] != "Intercept"].copy()
plot_rows = plot_rows.sort_values("coefficient")

fig, ax = plt.subplots(figsize=(9.5, 8.5))
ypos = np.arange(len(plot_rows))
colors = ["#c0392b" if p < 0.05 else "#8a99a8" for p in plot_rows["p_value"]]
ax.errorbar(plot_rows["coefficient"], ypos,
            xerr=[plot_rows["coefficient"] - plot_rows["ci_low"],
                  plot_rows["ci_high"] - plot_rows["coefficient"]],
            fmt="none", ecolor="#b0bcc6", linewidth=1.4, capsize=3)
ax.scatter(plot_rows["coefficient"], ypos, color=colors, s=48, zorder=3)
ax.axvline(0, color="#333333", linewidth=1)
ax.set_yticks(ypos)
ax.set_yticklabels(plot_rows["term"], fontsize=8.5)
ax.set_xlabel("Coefficient (marks), with 95% CI — red = p < 0.05")
ax.set_title("Figure 3 — Full model M4: every coefficient with its confidence interval",
             fontsize=11)
fig.savefig(FIG_DIR / "fig03_coefficients_full_model.png")
plt.show()
""")

md(r"""
### Reading the full model

* **Significant (red):** the four engagement/achievement variables — attendance, study hours, prior GPA, library visits. Everything else is grey.
* **Programme:** all four dummies have CIs straddling zero. After adjusting for engagement and prior achievement, *which programme a student is on adds nothing*. The raw programme differences Phase 2 saw were differences in the students, not the programmes.
* **Gender, age, year of study:** no reliable association with the outcome once the other blocks are in the model.
* **Internet access:** the Yes coefficient is small and non-significant here — its raw association is absorbed by the engagement variables it travels with.
* **Part-time job:** conditional on study hours, working students are not scored lower (≈ +1.3, p ≈ 0.19). The story about work is a **mediation** story: working students in this dataset report ~1.5 fewer study hours per week, and study hours — not the job itself — is what carries the association with marks. Adjusting for a mediator can hide a real indirect pathway; interpret with care.
* The `Other/Unknown` gender coefficient is small and imprecise (p ≈ 0.65, CI spanning several marks in both directions) — exactly what a 15-student cell produces. Small cells yield unstable estimates; another reason we merged them and flag them.

> **Coefficients are in different units.** 0.34 (marks per % attendance) and 6.7 (marks per GPA point) cannot be compared directly — a GPA point is a huge step, a 1% attendance step is tiny. To rank predictors fairly we standardise.
""")

code(r"""
# Standardised coefficients (beta weights): refit on z-scored numeric variables.
z_cols = NUMERIC_FEATURES + [OUTCOME]
z_data = students[z_cols].apply(lambda s: (s - s.mean()) / s.std(ddof=1))
beta_model = smf.ols("final_score ~ " + " + ".join(NUMERIC_FEATURES), data=z_data).fit()

betas = (
    beta_model.params.drop("Intercept")
    .rename("standardised_beta")
    .sort_values(key=abs, ascending=False)
    .to_frame()
)
betas["interpretation"] = "marks (in SD units) per 1 SD of the predictor"
display(betas.round(3))
betas.round(4).to_csv(OUT_DIR / "standardized_betas.csv")
""")

md(r"""
On a common scale the ranking is: **attendance ≈ prior GPA > study hours > library visits > (age, year ≈ 0)**. Attendance and GPA each move the outcome by about a third of a standard deviation per standard deviation of predictor — strong associations by social-science standards, but far from deterministic.

## 1.4 Comparing the nested models

Does each block earn its keep? Three tools:

1. **R² vs adjusted R²** — R² can only rise when predictors are added; adjusted R² only rises if the new predictors add more signal than noise.
2. **AIC / BIC** — information criteria that penalise model size; smaller is better. BIC penalises harder.
3. **F-test for the added block** — tests H₀: "all coefficients added by this block are zero". This is the formal version of "did this block earn its place?".
""")

code(r"""
block_tests = []
for bigger, smaller, block in [(m2, m1, "engagement → + study hours & library"),
                               (m3, m2, "+ previous GPA"),
                               (m4, m3, "+ demographics & circumstances")]:
    f_stat, p_val, df_diff = bigger.compare_f_test(smaller)
    block_tests.append({"block added": block, "F": f_stat, "df": df_diff, "p_value": p_val})
block_tests = pd.DataFrame(block_tests)
display(block_tests.round(4))
block_tests.to_csv(OUT_DIR / "block_f_tests.csv", index=False)

comparison = pd.DataFrame(
    {
        "model": ["M1 attendance", "M2 + study & library", "M3 + GPA", "M4 full"],
        "predictors": [int(m.df_model) for m in (m1, m2, m3, m4)],
        "R2": [m.rsquared for m in (m1, m2, m3, m4)],
        "adj_R2": [m.rsquared_adj for m in (m1, m2, m3, m4)],
        "AIC": [m.aic for m in (m1, m2, m3, m4)],
        "BIC": [m.bic for m in (m1, m2, m3, m4)],
        "residual_SD": [np.sqrt(m.mse_resid) for m in (m1, m2, m3, m4)],
    }
)
display(comparison.round(3))

fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
xpos = np.arange(len(comparison))
axes[0].bar(xpos - 0.19, comparison["R2"], width=0.38, label="R²", color="#2c7fb8")
axes[0].bar(xpos + 0.19, comparison["adj_R2"], width=0.38, label="Adjusted R²", color="#74c476")
for i, (r2, adj) in enumerate(zip(comparison["R2"], comparison["adj_R2"])):
    axes[0].text(i - 0.19, r2 + 0.008, f"{r2:.3f}", ha="center", fontsize=8)
    axes[0].text(i + 0.19, adj + 0.008, f"{adj:.3f}", ha="center", fontsize=8)
axes[0].set_xticks(xpos)
axes[0].set_xticklabels(comparison["model"], fontsize=8.5, rotation=8)
axes[0].set_ylabel("Variance explained")
axes[0].set_ylim(0, 0.68)
axes[0].set_title("R² keeps rising, adjusted R² peaks at M3")
axes[0].legend(fontsize=8)

axes[1].plot(xpos, comparison["AIC"], marker="o", label="AIC", color="#2c7fb8")
axes[1].plot(xpos, comparison["BIC"], marker="s", label="BIC", color="#e6550d")
axes[1].set_xticks(xpos)
axes[1].set_xticklabels(comparison["model"], fontsize=8.5, rotation=8)
axes[1].set_ylabel("Information criterion (lower = better)")
axes[1].set_title("Both criteria prefer M3 over M4")
axes[1].legend(fontsize=8)

fig.suptitle("Figure 4 — Nested model comparison: the circumstances/demographics block adds noise, not signal",
             fontsize=12, fontweight="bold")
fig.savefig(FIG_DIR / "fig04_model_comparison.png")
plt.show()
""")

md(r"""
### The verdict on blocks

* Engagement → + study/library: F ≈ 36, p < 0.001 — **earned its place**.
* + previous GPA: F ≈ 33, p < 0.001 — **earned its place**; the single biggest jump in adjusted R².
* + demographics & circumstances: F ≈ 0.7, p ≈ 0.73 — **ten extra parameters buy nothing**. R² ticks up (it always does), but adjusted R² *falls*, and AIC and BIC both get worse.

**Parsimony wins: M3 is our working model.** A smaller model is easier to interpret, more stable, and predicts new data at least as well — Meeting 13 puts that last claim to an honest test.

> R² ≈ 0.54 means the model explains **about half the variance** in final marks. The other half is individual noise, unmeasured circumstances, and everything a single snapshot dataset cannot see. A model explaining half the variance can describe a cohort; it cannot tell you which side of the pass mark one particular student lands on.
""")

code(r"""
# Scenario predictions from M3: mean-response CI vs individual PI.
scenarios = pd.DataFrame(
    [
        {"attendance_rate": 85, "study_hours_per_week": 16, "previous_gpa": 3.2, "library_visits_per_month": 8},
        {"attendance_rate": 55, "study_hours_per_week": 6,  "previous_gpa": 2.2, "library_visits_per_month": 2},
    ]
)
scen_pred = m3.get_prediction(scenarios).summary_frame(alpha=0.05)
scen_pred = scen_pred.rename(columns={
    "mean": "predicted", "mean_ci_lower": "mean_CI_low", "mean_ci_upper": "mean_CI_high",
    "obs_ci_lower": "student_PI_low", "obs_ci_upper": "student_PI_high",
})[["predicted", "mean_CI_low", "mean_CI_high", "student_PI_low", "student_PI_high"]]
scen_pred.index = ["Engaged student (85% att., 16 h, GPA 3.2)", "Struggling student (55% att., 6 h, GPA 2.2)"]
display(scen_pred.round(1))
scen_pred.round(2).to_csv(OUT_DIR / "scenario_predictions.csv")
""")

md(r"""
The engaged profile is predicted near the distinction boundary; the struggling profile near the pass mark. But look at the individual prediction intervals: **±15 marks or more** for a single student. The second student's interval comfortably spans both "clear pass" and "fail". Used for triage, such a model should trigger a *conversation*, never a verdict.
""")

# --------------------------------------------------------------------------
# Meeting 12
# --------------------------------------------------------------------------
md(r"""
---
# Meeting 12 — Regression diagnostics

A regression output is a **claim that rests on assumptions**. If the assumptions fail, the coefficients may still describe the data, but the standard errors, p-values and intervals — everything we used above to say "reliable" — cannot be trusted.

## 2.1 The assumptions and how we check them

| # | Assumption | In words | Check with | If violated |
|---|---|---|---|---|
| 1 | **Linearity** | the outcome changes at a constant rate per unit of each predictor | residuals-vs-fitted plot; added-variable curvature | transform a predictor, add a term, change model |
| 2 | **Independence** | one student's residual says nothing about another's | Durbin–Watson; study design | model the dependence (mixed models, time-series methods) |
| 3 | **Homoscedasticity** | residual spread is the same at every fitted value | residuals-vs-fitted funnel; scale–location plot; **Breusch–Pagan / White tests** | **robust (HC3) standard errors**; transform the outcome |
| 4 | **Normality of residuals** | residuals cluster symmetrically around 0 | Q–Q plot; histogram; **Shapiro–Wilk** | matters mostly for small samples; CIs/p-values degrade |
| 5 | **No severe multicollinearity** | predictors are not near-copies of each other | predictor correlations; **VIF** | drop/combine predictors; interpret with caution; ridge |

None of these is pass/fail in a moral sense — diagnostics tell you **where the model is fragile**, and the remedy must be chosen with the data-generating story in mind.

## 2.2 Residual analysis of the working model M3

The golden rule: **plot the residuals, do not just read a test**. Tests answer one narrow question; plots show you the shape of the problem.
""")

code(r"""
def diagnostic_panel(res, filename, suptitle):
    # Standard 2x2 diagnostic panel for a fitted statsmodels OLS result.
    infl = res.get_influence()
    std_res = infl.resid_studentized_internal
    fitted = res.fittedvalues

    fig, axes = plt.subplots(2, 2, figsize=(12, 9))

    lo = lowess(std_res, fitted, frac=0.6, return_sorted=True)
    axes[0, 0].scatter(fitted, std_res, s=26, alpha=0.55, color="#2c7fb8")
    axes[0, 0].plot(lo[:, 0], lo[:, 1], color="#c0392b", linewidth=2, label="LOWESS")
    axes[0, 0].axhline(0, color="grey", linestyle="--", linewidth=1)
    axes[0, 0].set_xlabel("Fitted value (marks)")
    axes[0, 0].set_ylabel("Standardised residual")
    axes[0, 0].set_title("(a) Residuals vs fitted — linearity & equal variance")
    axes[0, 0].legend(fontsize=8)

    sm.qqplot(std_res, line="45", ax=axes[0, 1], markerfacecolor="#2c7fb8",
              markeredgecolor="white", alpha=0.6, markersize=5)
    axes[0, 1].set_title("(b) Q–Q plot — normality of residuals")
    axes[0, 1].set_xlabel("Theoretical quantiles")
    axes[0, 1].set_ylabel("Sample quantiles")

    sns.histplot(std_res, bins=22, kde=True, color="#74c476", ax=axes[1, 0], edgecolor="white")
    counts, edges = np.histogram(std_res, bins=22)
    xs = np.linspace(std_res.min(), std_res.max(), 200)
    axes[1, 0].plot(xs, stats.norm.pdf(xs, 0, 1) * len(std_res) * (edges[1] - edges[0]),
                    color="#333333", linewidth=1.6, label="Normal(0,1)")
    axes[1, 0].set_title("(c) Residual distribution")
    axes[1, 0].set_xlabel("Standardised residual")
    axes[1, 0].legend(fontsize=8)

    scale_loc = np.sqrt(np.abs(std_res))
    lo2 = lowess(scale_loc, fitted, frac=0.6, return_sorted=True)
    axes[1, 1].scatter(fitted, scale_loc, s=26, alpha=0.55, color="#fd8d3c")
    axes[1, 1].plot(lo2[:, 0], lo2[:, 1], color="#c0392b", linewidth=2)
    axes[1, 1].set_xlabel("Fitted value (marks)")
    axes[1, 1].set_ylabel(r"$\sqrt{|standardised\ residual|}$")
    axes[1, 1].set_title("(d) Scale–location — homoscedasticity")

    fig.suptitle(suptitle, fontsize=13, fontweight="bold")
    fig.savefig(FIG_DIR / filename)
    plt.show()


diagnostic_panel(m3, "fig05_diagnostics_m3.png",
                 "Figure 5 — Diagnostics of the working model M3 (final_score ~ engagement + GPA)")
""")

md(r"""
### What the panels say

* **(a) Residuals vs fitted** — the cloud is centred on zero, but look at the *spread*: it is visibly wider at the low-fitted end than at the high end. Students predicted to score poorly miss by more than students predicted to score well. That asymmetry is **heteroscedasticity**, and the gentle curve in the LOWESS line hints at mild **non-linearity** too.
* **(b) Q–Q** — points hug the 45° line; residual normality looks fine.
* **(c) Histogram** — symmetric, bell-shaped.
* **(d) Scale–location** — confirms (a): the smoothed spread *declines* as fitted values rise. A funnel, not a band.

Now the formal tests, which put numbers on the pictures.
""")

code(r"""
def assumption_tests(res, model_name):
    X = res.model.exog
    bp_lm, bp_p, _, _ = het_breuschpagan(res.resid, X)
    wh_lm, wh_p, _, _ = het_white(res.resid, X)
    sh_w, sh_p = stats.shapiro(res.resid)
    dw = durbin_watson(res.resid)
    return {
        "model": model_name,
        "breusch_pagan_LM": bp_lm, "breusch_pagan_p": bp_p,
        "white_LM": wh_lm, "white_p": wh_p,
        "shapiro_W": sh_w, "shapiro_p": sh_p,
        "durbin_watson": dw,
        "heteroscedasticity_at_5pct": bool(bp_p < 0.05 or wh_p < 0.05),
        "normality_ok_at_5pct": bool(sh_p > 0.05),
    }


tests = pd.DataFrame([assumption_tests(m3, "M3 (working model)")])
display(tests.round(4).T)
""")

md(r"""
### Verdicts on M3

| Assumption | Evidence | Verdict |
|---|---|---|
| Linearity | LOWESS in panel (a) shows a mild arc; formal curvature test below | ⚠️ suspect |
| Independence | Durbin–Watson ≈ 2.2 (2 = no autocorrelation). Note: rows are students in ID order, not time, so serial correlation is not really at issue here — DW is reported because it is expected, but design matters more than the statistic | ✅ pass |
| Homoscedasticity | **White p < 0.001**, Breusch–Pagan p ≈ 0.04 | ❌ **violated** |
| Normality | Shapiro–Wilk p ≈ 0.96 | ✅ pass |

Heteroscedasticity does **not** bias the coefficients — the slopes are still the best linear description of the data. What it breaks is the **standard errors**: the classic OLS formulas assume one common residual variance, and when the variance actually changes with the fitted value, p-values and confidence intervals are wrong (usually too confident).

Before fixing it, let's find *where* the problem comes from. Two suspects: a predictor with a curved relationship, or a few extreme students.

## 2.3 Multicollinearity: are the predictors telling us the same thing twice?

Phase 2 found attendance, GPA, study hours and library visits all correlate with each other (r ≈ 0.3–0.5) — they share a common "engaged student" signal. The **variance inflation factor** quantifies how much each coefficient's uncertainty is inflated by the others:

$$\mathrm{VIF}_j = \frac{1}{1 - R^2_j}, \quad R^2_j = \text{R}^2 \text{ of } x_j \text{ regressed on all other predictors.}$$

Rules of thumb: VIF < 5 comfortable; 5–10 investigate; > 10 the coefficient is unstable and hard to interpret.
""")

code(r"""
def vif_table(res, model_name):
    names = [n for n in res.model.exog_names if n != "Intercept"]
    X = res.model.exog
    idx = [i for i, n in enumerate(res.model.exog_names) if n != "Intercept"]
    return pd.DataFrame(
        {
            "model": model_name,
            "term": names,
            "VIF": [variance_inflation_factor(X, i) for i in idx],
        }
    )


vif_m3 = vif_table(m3, "M3")
vif_m4 = vif_table(m4, "M4")
vif_all = pd.concat([vif_m3, vif_m4[vif_m4["term"].isin(NUMERIC_FEATURES)]], ignore_index=True)
display(vif_m3.round(2))

fig, ax = plt.subplots(figsize=(8.5, 3.6))
order = vif_m3.sort_values("VIF")
bars = ax.barh(order["term"], order["VIF"], color="#41ab5d", alpha=0.85)
ax.axvline(5, color="#e6550d", linestyle="--", linewidth=1.3, label="caution (5)")
ax.axvline(10, color="#c0392b", linestyle="--", linewidth=1.3, label="problem (10)")
for bar, v in zip(bars, order["VIF"]):
    ax.text(v + 0.06, bar.get_y() + bar.get_height() / 2, f"{v:.2f}", va="center", fontsize=9)
ax.set_xlim(0, 11.5)
ax.set_xlabel("Variance inflation factor")
ax.set_title("Figure 6 — VIF for M3 predictors: all far below the caution line")
ax.legend(fontsize=8, loc="lower right")
fig.savefig(FIG_DIR / "fig06_vif.png")
plt.show()
""")

md(r"""
### Pairwise correlation ≠ harmful collinearity

Every VIF is below 2 — comfortably in the safe zone. This is worth pausing on: predictors can correlate 0.4–0.5 with each other (attendance vs GPA) and *still* leave plenty of independent signal. VIF measures something subtler than pairwise r: whether a predictor can be reconstructed from **all the others together**. Harmful multicollinearity (VIF > 10) shows up as coefficients that swing wildly when a variable is added or removed — the model cannot decide which correlated predictor "owns" the shared signal.

**What multicollinearity does and does not break:** it inflates standard errors (wide CIs, non-significant p-values for variables that do matter); it does *not* bias predictions or R². If prediction is the goal, collinearity is tolerable; if interpreting individual coefficients is the goal, it is poison.

## 2.4 Influential observations

Some students sit far from the rest of the data and pull the fitted plane toward them. **Cook's distance** combines leverage (how unusual a student's *predictors* are) with residual size (how far the model *misses* them). Common thresholds: 4/n, or an absolute 0.5.
""")

code(r"""
infl = m3.get_influence()
cooks_d = infl.cooks_distance[0]
hat = infl.hat_matrix_diag
std_res_m3 = infl.resid_studentized_internal
threshold = 4 / len(students)

influence = (
    students[["student_id", "attendance_rate", "study_hours_per_week",
              "previous_gpa", OUTCOME]]
    .assign(cooks_d=cooks_d, leverage=hat, std_residual=std_res_m3)
    .sort_values("cooks_d", ascending=False)
)
n_influential = int((cooks_d > threshold).sum())
print(f"Threshold 4/n = {threshold:.3f}   |   influential points: {n_influential}")
display(influence.head(12).round(3))
influence.head(20).round(4).to_csv(OUT_DIR / "influential_points.csv", index=False)

fig, ax = plt.subplots(figsize=(10, 4.2))
colors = ["#c0392b" if c > threshold else "#2c7fb8" for c in cooks_d]
ax.scatter(np.arange(len(cooks_d)), cooks_d, s=18, color=colors, alpha=0.7)
ax.axhline(threshold, color="#e6550d", linestyle="--", linewidth=1.3, label=f"4/n = {threshold:.2f}")
ax.axhline(0.5, color="#c0392b", linestyle=":", linewidth=1.3, label="absolute 0.5")
worst = influence.index[influence["cooks_d"] == influence["cooks_d"].max()]
ax.annotate(f"{influence['student_id'].iloc[0]} (D = {influence['cooks_d'].iloc[0]:.2f})",
            xy=(worst[0], influence["cooks_d"].iloc[0]),
            xytext=(worst[0] - 55, influence["cooks_d"].iloc[0] - 0.04),
            arrowprops=dict(arrowstyle="->", color="#333333"), fontsize=9)
ax.set_xlabel("Student (sorted by ID)")
ax.set_ylabel("Cook's distance")
ax.set_title("Figure 7 — Cook's distance for M3: no single point dominates, but a cluster exceeds 4/n")
ax.legend(fontsize=8)
fig.savefig(FIG_DIR / "fig07_cooks_distance.png")
plt.show()
""")

md(r"""
No student reaches the extreme zone (D > 1), though one crosses the absolute 0.5 line (D ≈ 0.6) and a handful exceed the relative 4/n threshold. The right response is **not** to delete them: an influential point is only an error if it is a recording error. These are real students — mostly low scorers whose combination of poor attendance, few study hours and low GPA sits at the edge of the data cloud, exactly where the funnel in panel (d) lives.

The right response is a **sensitivity analysis**: refit without them and report whether conclusions move.
""")

code(r"""
m3_trimmed = smf.ols(FORMULA_M3, data=students[cooks_d <= threshold]).fit()

sensitivity = pd.DataFrame(
    {
        "term": m3.params.index,
        "coef_all (n=%d)" % len(students): m3.params.values,
        "coef_trimmed (n=%d)" % int((cooks_d <= threshold).sum()): m3_trimmed.params.values,
        "p_all": m3.pvalues.values,
        "p_trimmed": m3_trimmed.pvalues.values,
        "R2_all": [m3.rsquared] + [np.nan] * (len(m3.params) - 1),
        "R2_trimmed": [m3_trimmed.rsquared] + [np.nan] * (len(m3.params) - 1),
    }
)
display(sensitivity.round(3))
sensitivity.round(4).to_csv(OUT_DIR / "sensitivity_refit.csv", index=False)
""")

md(r"""
The trimmed fit is *better behaved* (R² rises from ≈0.54 to ≈0.61 — the excluded points were the ones the model fits worst), and the coefficient that moves most is `study_hours_per_week` (≈0.36 → ≈0.50). Direction, significance and the overall story are unchanged. **Conclusion: M3 is not being driven by a few extreme students** — but the honest report quotes both fits.

## 2.5 Remedy: fix the model, then fix the standard errors

The funnel plus the LOWESS arc suggest a curved relationship with one predictor. `study_hours_per_week` is right-skewed (a long tail of 30–50 h reporters) and its effect plausibly **saturates**: the first extra hours help a lot, the tenth extra hour helps less. Test that hunch directly by adding quadratic terms.
""")

code(r"""
m_quad = smf.ols(FORMULA_M3 + " + I(attendance_rate**2) + I(study_hours_per_week**2)",
                 data=students).fit()
quad_p = m_quad.pvalues[["I(attendance_rate ** 2)", "I(study_hours_per_week ** 2)"]]
print("p-values of quadratic terms:")
print(quad_p.round(4))
print(f"\nR2 with quadratic terms: {m_quad.rsquared:.4f}  (vs {m3.rsquared:.4f} without)")
""")

md(r"""
The curvature is in **study hours** (p ≈ 0.0004), not attendance (p ≈ 0.63). The textbook remedy for a saturating, right-skewed predictor is a **log transform**: `log(study_hours)` bends the axis so that equal *multiplicative* changes (5 → 10 h) matter, not equal additive ones (5 → 10 vs 25 → 30 h).

Two remedies are now on the table, and they fix **different problems**:

| Remedy | Fixes | Does not fix |
|---|---|---|
| `log(study_hours)` — change the model | non-linearity *and* (as we'll see) the variance funnel | — |
| **HC3 robust standard errors** — keep the model | p-values/CIs under heteroscedasticity | a misspecified mean structure |

Good practice: do the model fix, then re-check everything, and keep robust SEs as a safety net.
""")

code(r"""
# Remedy 2 (safety net): HC3 heteroscedasticity-robust standard errors on M3.
m3_hc3 = smf.ols(FORMULA_M3, data=students).fit(cov_type="HC3")

robust = pd.DataFrame(
    {
        "term": m3.params.index,
        "coefficient": m3.params.values,
        "classic_se": m3.bse.values,
        "HC3_se": m3_hc3.bse.values,
        "classic_p": m3.pvalues.values,
        "HC3_p": m3_hc3.pvalues.values,
    }
)
display(robust.round(4))
robust.round(4).to_csv(OUT_DIR / "robust_se_comparison.csv", index=False)
""")

md(r"""
The coefficients are identical — robust SEs never move the slopes, only the uncertainty around them. The study-hours standard error **nearly doubles** (≈0.07 → ≈0.14): the classic formula was indeed over-confident, exactly as heteroscedasticity theory predicts. Even so, every predictor stays significant at 5%. The conclusions survive; now they are honestly measured.

Remedy 1: refit with the log transform.
""")

code(r"""
students["log_study"] = np.log(students["study_hours_per_week"])
FORMULA_M5 = "final_score ~ attendance_rate + log_study + previous_gpa + library_visits_per_month"
m5 = smf.ols(FORMULA_M5, data=students).fit()

tests_m5 = pd.DataFrame([
    assumption_tests(m3, "M3 (before remedy)"),
    assumption_tests(m5, "M5 final (log study hours)"),
])
display(tests_m5.round(4).T)
tests_m5.to_csv(OUT_DIR / "assumption_tests.csv", index=False)

vif_m5 = vif_table(m5, "M5 final")
pd.concat([vif_m3, vif_m5], ignore_index=True).to_csv(OUT_DIR / "vif_table.csv", index=False)
display(vif_m5.round(2))

cooks_m5 = m5.get_influence().cooks_distance[0]
print(f"\nCook's D: max before = {cooks_d.max():.3f}  ->  after = {cooks_m5.max():.3f}")
print(f"Points above 4/n:  before = {n_influential}  ->  after = {int((cooks_m5 > threshold).sum())}")
""")

code(r"""
diagnostic_panel(m5, "fig08_diagnostics_final.png",
                 "Figure 8 — Diagnostics of the final model M5 (log study hours): the funnel is gone")
""")

md(r"""
### Before / after

| Diagnostic | M3 (before) | M5 (after transform) |
|---|---|---|
| Breusch–Pagan p | ≈ 0.04 | ≈ 0.17 ✅ |
| White p | < 0.001 ❌ | ≈ 0.38 ✅ |
| Shapiro–Wilk p | ≈ 0.96 ✅ | ≈ 0.88 ✅ |
| Durbin–Watson | ≈ 2.23 ✅ | ≈ 2.2 ✅ |
| Max Cook's D | ≈ 0.62 | ≈ 0.08 ✅ |
| R² / adj. R² | 0.544 / 0.537 | **0.556 / 0.549** |
| AIC | ≈ 1849 | ≈ 1841 (better) |

One well-chosen transform fixed the variance funnel, removed the influential-point cluster *and* improved the fit. This is the diagnostic loop working as intended: **plot → test → diagnose → remedy → re-check**.
""")

code(r"""
# Final model table with confidence intervals, saved for the report.
ci5 = m5.conf_int()
final_model = pd.DataFrame(
    {
        "term": m5.params.index,
        "coefficient": m5.params.values,
        "std_error": m5.bse.values,
        "t": m5.tvalues.values,
        "p_value": m5.pvalues.values,
        "ci_low": ci5[0].values,
        "ci_high": ci5[1].values,
    }
)
final_model["model"] = "M5 final"
display(final_model.round(3))
final_model.to_csv(OUT_DIR / "final_model_coefficients.csv", index=False)

# Extend the model-comparison table with M5.
comparison_m5 = comparison.copy()
comparison_m5.loc[len(comparison_m5)] = {
    "model": "M5 final (log study)",
    "predictors": int(m5.df_model),
    "R2": m5.rsquared,
    "adj_R2": m5.rsquared_adj,
    "AIC": m5.aic,
    "BIC": m5.bic,
    "residual_SD": float(np.sqrt(m5.mse_resid)),
}
comparison_m5.round(3).to_csv(OUT_DIR / "model_comparison.csv", index=False)
display(comparison_m5.round(3))

print(f"\nDoubling study hours is associated with "
      f"{m5.params['log_study'] * np.log(2):+.2f} marks (holding the rest fixed).")
print(f"+10 percentage points of attendance: {m5.params['attendance_rate'] * 10:+.2f} marks.")
print(f"+1.0 prior GPA: {m5.params['previous_gpa']:+.2f} marks.")
print(f"+1 library visit/month: {m5.params['library_visits_per_month']:+.2f} marks.")
""")

md(r"""
### The final regression model

$$\widehat{\text{final\_score}} = 10.0 + 0.34 \times \text{attendance} + 3.65 \times \log(\text{study hours}) + 6.58 \times \text{GPA} + 0.43 \times \text{library visits}$$

**In words** (each holding the other three fixed):

* **+10 percentage points of attendance** ≈ **+3.4 marks**;
* **doubling weekly study hours** ≈ **+2.5 marks** — and because of the log, doubling *again* adds another +2.5, so going 4 → 8 h helps as much as 15 → 30 h, while 20 → 24 h helps much less than 5 → 9 h;
* **+1.0 prior GPA** ≈ **+6.6 marks** — the strongest single factor;
* **+1 library visit/month** ≈ **+0.4 marks** — best read as a proxy for study intensity, not a lever.

Diagnostics pass, VIFs are tame, and no point dominates the fit. This model is ready for its hardest test: **predicting students it has never seen**.
""")

# --------------------------------------------------------------------------
# Meeting 13
# --------------------------------------------------------------------------
md(r"""
---
# Meeting 13 — Introduction to machine learning

## 3.1 The map of machine learning

| | **Supervised** — we know the answer key | **Unsupervised** — no answer key |
|---|---|---|
| **What it does** | learns a mapping from features to a known target | finds structure in the features alone |
| **Outcome is a number** | **regression** — predict `final_score` | dimensionality reduction (PCA) |
| **Outcome is a category** | **classification** — predict pass/fail | clustering (k-means) |
| **Example here** | the OLS model of Meetings 11–12 | §3.7: student engagement profiles |

Everything we have built so far is supervised regression. The statistics vocabulary changes, but the object is the same:

| Regression world | ML world |
|---|---|
| dependent variable | **target** (label) |
| independent variables | **features** |
| fitted model | **trained model** |
| R², residual SD on new data | **evaluation metrics** on a **test set** |
| — | **overfitting**: memorising the training data instead of learning the pattern |

The central new idea is **generalisation**. A model's worth is not how well it describes the data it was fitted on — any flexible model can do that perfectly — but how well it performs on **data it has never seen**. That is why we hold data out.

## 3.2 Train–test split: the honest mirror

We split the 268 students into a **training set (70%)**, used to fit the model, and a **test set (30%)**, locked away until evaluation. Fitting and evaluating on the same data is like marking your own exam: the score measures memorisation, not understanding.
""")

code(r"""
FEATS = NUMERIC_FEATURES          # age and year_of_study included: ML tolerates weak features
CATS = CATEGORICAL_FEATURES
X = students[FEATS + CATS]
y = students[OUTCOME]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=SEED
)
print(f"Train: {len(X_train)} students   Test: {len(X_test)} students")


def make_preprocessor(feats=FEATS):
    return ColumnTransformer(
        [
            ("num", StandardScaler(), feats),
            ("cat", OneHotEncoder(drop="first", sparse_output=False,
                                  handle_unknown="ignore"), CATS),
        ]
    )


def regression_model(estimator, feats=FEATS):
    return make_pipeline(make_preprocessor(feats), estimator)


ols_pipe = regression_model(LinearRegression())
ols_pipe.fit(X_train, y_train)

train_pred = ols_pipe.predict(X_train)
test_pred = ols_pipe.predict(X_test)
print(f"Train R2: {r2_score(y_train, train_pred):.3f}")
print(f"Test  R2: {r2_score(y_test, test_pred):.3f}")
print(f"Test MAE: {mean_absolute_error(y_test, test_pred):.2f} marks")
print(f"Test RMSE: {mean_squared_error(y_test, test_pred) ** 0.5:.2f} marks")
""")

code(r"""
fig, ax = plt.subplots(figsize=(6.8, 6.2))
ax.scatter(test_pred, y_test, s=34, alpha=0.7, color="#2c7fb8", label="Test students")
ax.scatter(train_pred, y_train, s=18, alpha=0.3, color="#9aa7b1", label="Train students")
lims = [20, 100]
ax.plot(lims, lims, color="#c0392b", linestyle="--", linewidth=1.5, label="perfect prediction")
ax.set_xlim(lims)
ax.set_ylim(lims)
ax.set_xlabel("Predicted final score (marks)")
ax.set_ylabel("Actual final score (marks)")
ax.set_title("Figure 9 — Predicted vs actual, linear model on the held-out test set")
ax.legend(fontsize=8)
fig.savefig(FIG_DIR / "fig09_predicted_vs_actual.png")
plt.show()

tt_metrics = pd.DataFrame(
    [
        {
            "model": "Linear regression (all pre-registered features)",
            "set": "train",
            "R2": r2_score(y_train, train_pred),
            "MAE": mean_absolute_error(y_train, train_pred),
            "RMSE": mean_squared_error(y_train, train_pred) ** 0.5,
        },
        {
            "model": "Linear regression (all pre-registered features)",
            "set": "test",
            "R2": r2_score(y_test, test_pred),
            "MAE": mean_absolute_error(y_test, test_pred),
            "RMSE": mean_squared_error(y_test, test_pred) ** 0.5,
        },
    ]
)
tt_metrics.round(3).to_csv(OUT_DIR / "train_test_metrics.csv", index=False)
display(tt_metrics.round(3))
""")

md(r"""
### The train–test gap

Training R² ≈ 0.59 but test R² ≈ 0.44, and test RMSE is ≈ 9 marks. Three things are going on:

1. **Some shrinkage is normal.** A model fitted to 187 students partly fits their idiosyncrasies; those do not transfer.
2. **The 70/30 split is small.** With 81 test students, the test R² itself is noisy — one unusual cohort swings it several points. Cross-validation (§3.3) is the cure.
3. **This pipeline kept age, year and the demographics** that M3/M5 rejected. For the linear model that is harmless noise, but it is a reminder that the ML section deliberately re-runs the problem with the *full* pre-registered feature set — feature selection informed by test performance would itself be a subtle form of cheating.

An RMSE of ~9 marks means: for a new student, our best honest guess is typically within about ±9 marks of the truth — often enough to say "this student is likely fine" or "this student may be at risk", never enough to promise a grade.

## 3.3 Model comparison with cross-validation

Is a fancier model better? Never guess — **measure**, and measure with cross-validation so the answer does not depend on one lucky split. In 5-fold CV the data are split five times into train/evaluate pairs; every student is evaluated exactly once, and the five scores are averaged.

We compare the linear model against three alternatives of increasing flexibility: **ridge** (linear + shrinkage penalty), **random forest** (hundreds of decision trees voting) and **gradient boosting** (trees fitted sequentially to each other's errors).
""")

code(r"""
candidates = {
    "Linear regression": regression_model(LinearRegression()),
    "Ridge (α=1)": regression_model(Ridge(alpha=1.0)),
    "Random forest": regression_model(
        RandomForestRegressor(n_estimators=300, random_state=SEED, n_jobs=-1)
    ),
    "Gradient boosting": regression_model(HistGradientBoostingRegressor(random_state=SEED)),
}

cv = KFold(n_splits=5, shuffle=True, random_state=SEED)
cv_rows = []
for name, pipe in candidates.items():
    scores = cross_val_score(pipe, X, y, cv=cv, scoring="neg_root_mean_squared_error")
    pipe.fit(X_train, y_train)
    tr_r2 = pipe.score(X_train, y_train)
    te_r2 = pipe.score(X_test, y_test)
    cv_rows.append(
        {
            "model": name,
            "train_R2": tr_r2,
            "test_R2": te_r2,
            "cv_RMSE_mean": -scores.mean(),
            "cv_RMSE_sd": scores.std(),
        }
    )
cv_results = pd.DataFrame(cv_rows)
display(cv_results.round(3))
cv_results.round(3).to_csv(OUT_DIR / "cv_model_comparison.csv", index=False)

fig, ax = plt.subplots(figsize=(9, 4.4))
order = cv_results.sort_values("cv_RMSE_mean")
bars = ax.bar(order["model"], order["cv_RMSE_mean"],
              yerr=order["cv_RMSE_sd"], capsize=4,
              color=["#2c7fb8", "#74c476", "#fd8d3c", "#756bb1"][: len(order)], alpha=0.85)
for bar, row in zip(bars, order.itertuples()):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.12,
            f"{row.cv_RMSE_mean:.2f}", ha="center", fontsize=9)
ax.set_ylabel("5-fold CV RMSE (marks) — lower is better")
ax.set_ylim(0, order["cv_RMSE_mean"].max() * 1.2)
ax.set_title("Figure 10 — Cross-validated error: the simplest models win")
ax.tick_params(axis="x", rotation=8)
fig.savefig(FIG_DIR / "fig10_cv_model_comparison.png")
plt.show()
""")

md(r"""
### The simplest model wins — and that is a *result*, not a disappointment

* Ridge and OLS are statistically indistinguishable (CV RMSE ≈ 7.8–7.9 marks).
* Random forest **memorises**: training R² ≈ 0.94 versus test ≈ 0.46 — the classic overfitting fingerprint — and its cross-validated error is *no better* than the line's.
* Gradient boosting is slightly worse still.

Why does flexibility lose here? Because the underlying signal really is close to linear (that is how the data behave), and flexible models spend their capacity fitting noise that a small sample cannot distinguish from pattern. **Complexity must pay for itself on held-out data — or be rejected.** In this course's terms: the interpretable regression of Meetings 11–12 is also the best predictor. We get the coefficients *and* the accuracy.

One test split was too noisy to trust (§3.2); cross-validation with ±SD gives the same ranking five times over. That agreement is the point of CV.
""")

code(r"""
# Overfitting made visible: how far can it go?
tree_shallow = regression_model(DecisionTreeRegressor(max_depth=2, random_state=SEED))
tree_deep = regression_model(DecisionTreeRegressor(random_state=SEED))
tree_shallow.fit(X_train, y_train)
tree_deep.fit(X_train, y_train)
print(f"Depth-2 tree:        train R2 {tree_shallow.score(X_train, y_train):.3f}"
      f"   test R2 {tree_shallow.score(X_test, y_test):.3f}")
print(f"Unrestricted tree:   train R2 {tree_deep.score(X_train, y_train):.3f}"
      f"   test R2 {tree_deep.score(X_test, y_test):.3f}")

# The textbook picture: polynomial degree on one feature (standardised for numerical stability).
xs = StandardScaler().fit_transform(students[["attendance_rate"]])
ys = students[OUTCOME].to_numpy()
xs_tr, xs_te, ys_tr, ys_te = train_test_split(xs, ys, test_size=0.3, random_state=SEED)

degrees = [1, 2, 3, 5, 8, 12]
poly_rows = []
for deg in degrees:
    pipe = make_pipeline(PolynomialFeatures(deg), LinearRegression())
    pipe.fit(xs_tr, ys_tr)
    poly_rows.append(
        {"degree": deg, "train_R2": pipe.score(xs_tr, ys_tr), "test_R2": pipe.score(xs_te, ys_te)}
    )
poly = pd.DataFrame(poly_rows)
display(poly.round(3))

fig, ax = plt.subplots(figsize=(8.5, 4.8))
ax.plot(poly["degree"], poly["train_R2"], marker="o", color="#2c7fb8", label="Train R²")
ax.plot(poly["degree"], poly["test_R2"], marker="s", color="#c0392b", label="Test R²")
ax.axhline(0, color="grey", linewidth=1, linestyle=":")
ax.set_xticks(degrees)
ax.set_xlabel("Polynomial degree (attendance → final score)")
ax.set_ylabel("R²")
ax.set_title("Figure 11 — Overfitting: train keeps improving while test collapses")
ax.legend()
fig.savefig(FIG_DIR / "fig11_overfitting.png")
plt.show()
""")

md(r"""
An unrestricted decision tree grows until every training student sits alone in a leaf: **train R² = 1.000, test R² ≈ 0.08** — a perfect model of the past and nearly useless for the future. The polynomial curve shows the same story in slow motion: up to degree 2–3, train and test move together; by degree 12 the curve wriggles through every training point and **test R² goes negative** — worse than predicting the mean. A negative test R² is the machine-learning equivalent of an own goal.

## 3.4 The same problem as classification: who is at risk of failing?

Institutions rarely need a predicted mark to one decimal; they need a **flag**: is this student likely to fall below the pass mark? That converts our regression target into a binary one — `passed` (final_score ≥ 50) — and the task from *regression* to *classification*. The standard supervised model is **logistic regression**: same linear machinery, but the output is squeezed through a logistic function into a **probability between 0 and 1**.

The class balance matters before we fit anything: **≈90% of completers pass**. A lazy "model" that flags nobody as at-risk is right 90% of the time. Any classifier must beat *that*, and accuracy alone cannot tell us whether it does.
""")

code(r"""
yp = students["passed"]
print("Class balance:", yp.value_counts().to_dict(),
      f" -> {yp.mean() * 100:.1f}% pass")

Xp_train, Xp_test, yp_train, yp_test = train_test_split(
    X, yp, test_size=0.3, random_state=SEED, stratify=yp
)
print(f"Train {len(Xp_train)} ({yp_train.sum()} pass / {(1 - yp_train).sum():.0f} fail)  "
      f"Test {len(Xp_test)} ({yp_test.sum()} pass / {(1 - yp_test).sum():.0f} fail)")


def classifier_pipeline(feats=FEATS):
    return make_pipeline(
        make_preprocessor(feats), LogisticRegression(max_iter=5000, random_state=SEED)
    )


logit = classifier_pipeline()
logit.fit(Xp_train, yp_train)
proba_pass = logit.predict_proba(Xp_test)[:, 1]
print(f"\nTest ROC-AUC: {roc_auc_score(yp_test, proba_pass):.3f}")
""")

code(r"""
baseline_acc = max(yp.mean(), 1 - yp.mean())

threshold_rows = []
confusions = {}
for t in [0.5, 0.9]:
    pred_pass = (proba_pass >= t).astype(int)
    cm = confusion_matrix(yp_test, pred_pass)
    confusions[t] = cm
    threshold_rows.append(
        {
            "threshold_on_P(pass)": t,
            "accuracy": accuracy_score(yp_test, pred_pass),
            "fail_recall (at-risk caught)": recall_score(yp_test, pred_pass, pos_label=0, zero_division=0),
            "fail_precision": precision_score(yp_test, pred_pass, pos_label=0, zero_division=0),
            "fail_F1": f1_score(yp_test, pred_pass, pos_label=0, zero_division=0),
            "students_flagged": int((pred_pass == 0).sum()),
            "at_risk_in_test": int((yp_test == 0).sum()),
        }
    )
threshold_rows.append(
    {
        "threshold_on_P(pass)": "baseline: always 'pass'",
        "accuracy": baseline_acc,
        "fail_recall (at-risk caught)": 0.0,
        "fail_precision": np.nan,
        "fail_F1": 0.0,
        "students_flagged": 0,
        "at_risk_in_test": int((yp_test == 0).sum()),
    }
)
threshold_table = pd.DataFrame(threshold_rows)
display(threshold_table.round(3))
threshold_table.round(3).to_csv(OUT_DIR / "classification_metrics.csv", index=False)

cm_rows = []
for t, cm in confusions.items():
    cm_df = pd.DataFrame(cm, index=["actual_fail", "actual_pass"],
                         columns=["predicted_fail", "predicted_pass"])
    cm_df.insert(0, "threshold", t)
    cm_rows.append(cm_df)
cm_all = pd.concat(cm_rows)
display(cm_all)
cm_all.to_csv(OUT_DIR / "confusion_matrix.csv", index=False)

fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
for ax, (t, cm) in zip(axes, confusions.items()):
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False,
                xticklabels=["Predicted fail", "Predicted pass"],
                yticklabels=["Actual fail", "Actual pass"], ax=ax)
    ax.set_title(f"Decision threshold: flag if P(pass) < {t}")
    ax.set_xlabel("")
    ax.set_ylabel("")
fig.suptitle("Figure 12 — Confusion matrices on the test set: default threshold vs early-warning threshold",
             fontsize=11.5, fontweight="bold")
fig.savefig(FIG_DIR / "fig12_confusion_thresholds.png")
plt.show()
""")

md(r"""
### The accuracy paradox, in numbers

At the default threshold (flag when P(pass) < 0.5) the classifier's accuracy is **≈89%** — which sounds good until you notice the **always-say-pass baseline scores ≈90%**. On accuracy, the "model" is *worse than doing nothing*.

Look at the minority class instead: of the 8 at-risk students in the test set, the default threshold catches **2** (fail-recall = 0.25, fail-precision = 0.40). An early-warning system that misses three-quarters of the students who go on to fail is not an early-warning system.

Now raise the threshold to 0.9 — flag *anyone* whose predicted pass probability is below 90%: fail-recall jumps to **0.88** (7 of 8 caught) at a fail-precision of **≈0.41**. The price: 17 of 81 test students get flagged, so roughly 6 in 10 flags are students who would have passed anyway. Neither threshold is "correct"; the choice encodes **what errors cost**:

* a **false negative** (missed student) = someone fails without support;
* a **false positive** (unnecessary flag) = a tutor spends 20 minutes with a student who was fine.

For student support, false negatives are the expensive error — which argues for the high-sensitivity threshold, a human in the loop, and a support offer light enough that a "false alarm" is still a useful check-in. Accuracy was never the right metric to argue about.

### ROC and AUC: ranking quality, threshold-free
""")

code(r"""
# Frame the ROC around the operationally interesting class: detecting at-risk students.
# Positive class = FAIL, score = P(fail) = 1 - P(pass). AUC is unchanged by the flip.
fpr, tpr, _ = roc_curve(1 - yp_test, 1 - proba_pass)
auc_test = roc_auc_score(yp_test, proba_pass)

cv_strat = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
cv_auc = cross_val_score(classifier_pipeline(), X, yp, cv=cv_strat, scoring="roc_auc")

fig, ax = plt.subplots(figsize=(6.6, 5.6))
ax.plot(fpr, tpr, color="#2c7fb8", linewidth=2, label=f"Logistic regression (test AUC = {auc_test:.2f})")
ax.plot([0, 1], [0, 1], color="grey", linestyle="--", linewidth=1.2, label="Coin flip (AUC = 0.50)")
ax.set_xlabel("False-alarm rate (share of passing students flagged as at risk)")
ax.set_ylabel("Detection rate (share of at-risk students flagged)")
ax.set_title("Figure 13 — ROC curve on the held-out test set (positive class = fail)")
ax.legend(fontsize=9, loc="lower right")
fig.savefig(FIG_DIR / "fig13_roc_curve.png")
plt.show()

print(f"Test AUC: {auc_test:.3f}")
print(f"5-fold CV AUC: {cv_auc.mean():.3f} ± {cv_auc.std():.3f}")
pd.DataFrame([{"metric": "CV AUC mean", "value": cv_auc.mean()},
              {"metric": "CV AUC sd", "value": cv_auc.std()},
              {"metric": "test AUC", "value": auc_test}]).round(3).to_csv(
    OUT_DIR / "classification_auc.csv", index=False)
""")

md(r"""
The ROC curve plots the classifier's **ranking quality**: at every possible threshold, how many at-risk students it catches versus how many passing students it falsely flags. An AUC of ≈0.87 (test) / ≈0.84 (cross-validated) means: pick one passing and one failing student at random — the model assigns the passer a higher pass-probability about 85% of the time. That is a genuinely useful *ranking*, even though any single threshold will misclassify some students. The honest headline number is the **CV AUC ≈ 0.84**, because the test set has only 8 at-risk students and its AUC is noisy.

## 3.5 Target leakage: the model that scores 98% and is worth nothing

We excluded the component marks in §0. Now let's prove that decision was right — by breaking it deliberately.
""")

code(r"""
# Regression with the components of the outcome as predictors.
m_leak = smf.ols("final_score ~ assignment_score + midterm_score + final_exam_score",
                 data=students).fit()
print(f"Leaky OLS  — R2 (in-sample!): {m_leak.rsquared:.6f}")

# Classification with the same forbidden features.
LEAK_FEATS = FEATS + ["assignment_score", "midterm_score", "final_exam_score"]
Xl = students[LEAK_FEATS + CATS]
Xl_train, Xl_test, yl_train, yl_test = train_test_split(
    Xl, yp, test_size=0.3, random_state=SEED, stratify=yp
)
logit_leak = classifier_pipeline(LEAK_FEATS)
logit_leak.fit(Xl_train, yl_train)
leak_proba = logit_leak.predict_proba(Xl_test)[:, 1]

leak_table = pd.DataFrame(
    [
        {"model": "Honest logistic (pre-registered features)",
         "test_accuracy": accuracy_score(yp_test, (proba_pass >= 0.5).astype(int)),
         "test_AUC": roc_auc_score(yp_test, proba_pass)},
        {"model": "Leaky logistic (+ component marks)",
         "test_accuracy": accuracy_score(yl_test, (leak_proba >= 0.5).astype(int)),
         "test_AUC": roc_auc_score(yl_test, leak_proba)},
    ]
)
display(leak_table.round(3))
leak_table.round(4).to_csv(OUT_DIR / "leakage_comparison.csv", index=False)

fig, ax = plt.subplots(figsize=(8, 4.4))
xpos = np.arange(2)
ax.bar(xpos - 0.18, leak_table["test_accuracy"], width=0.36, color="#2c7fb8", label="Test accuracy")
ax.bar(xpos + 0.18, leak_table["test_AUC"], width=0.36, color="#c0392b", label="Test ROC-AUC")
for i, row in leak_table.iterrows():
    ax.text(i - 0.18, row["test_accuracy"] + 0.01, f"{row['test_accuracy']:.2f}", ha="center", fontsize=9)
    ax.text(i + 0.18, row["test_AUC"] + 0.01, f"{row['test_AUC']:.2f}", ha="center", fontsize=9)
ax.set_xticks(xpos)
ax.set_xticklabels(["Honest features", "+ component marks (leakage)"], fontsize=9.5)
ax.set_ylim(0, 1.12)
ax.set_ylabel("Score")
ax.set_title("Figure 14 — Target leakage: near-perfect scores that cannot help anyone")
ax.legend(fontsize=9)
fig.savefig(FIG_DIR / "fig14_leakage.png")
plt.show()
""")

md(r"""
With the component marks included: **R² = 1.000** for the regression and **AUC ≈ 0.998, accuracy ≈ 0.98** for the classifier — on the *held-out test set*. Every metric we just spent a meeting on says "excellent model". Every metric is being fooled.

`final_score = 0.3·assignment + 0.2·midterm + 0.5·final_exam`. The leaky model is not predicting performance; it is **recomputing a formula**. And it is useless in practice for one simple reason: when you would want the prediction — *before or during* the module, to offer support — the final exam mark does not exist yet. Features must be available **at prediction time**.

This is the deepest lesson of model evaluation: **metrics measure the data pipeline, not the world.** Train/test splits protect against memorising rows; nothing protects against a feature that encodes the answer. That protection is domain knowledge — which is why the feature dictionary (§0) is part of the model, not paperwork.

## 3.6 Unsupervised learning: do engagement profiles exist?

No target this time. **k-means** asks: do students form natural groups in engagement space? We standardise the four engagement/achievement features (k-means is distance-based; without scaling, study hours in double digits would swamp GPA in single digits) and cluster.
""")

code(r"""
KM_FEATS = ["attendance_rate", "study_hours_per_week", "previous_gpa", "library_visits_per_month"]
Z = StandardScaler().fit_transform(students[KM_FEATS])

inertia_rows = []
for k in range(2, 7):
    km_k = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(Z)
    inertia_rows.append({"k": k, "inertia": km_k.inertia_})
inertia = pd.DataFrame(inertia_rows)
display(inertia.round(0))

km = KMeans(n_clusters=3, n_init=10, random_state=SEED).fit(Z)
students["cluster_id"] = km.labels_

profiles = (
    students.groupby("cluster_id")
    .agg(
        n=("student_id", "size"),
        attendance=("attendance_rate", "mean"),
        study_hours=("study_hours_per_week", "mean"),
        gpa=("previous_gpa", "mean"),
        library=("library_visits_per_month", "mean"),
        final_score=(OUTCOME, "mean"),
        pass_rate=("passed", "mean"),
    )
    .round(2)
    .sort_values("final_score")
)
profiles.index = ["Low engagement", "Medium engagement", "High engagement"]
display(profiles)
profiles.to_csv(OUT_DIR / "cluster_profiles.csv")

pca = PCA(n_components=2).fit(Z)
scores = pca.transform(Z)
pca_loadings = pd.DataFrame(
    pca.components_.T, index=KM_FEATS,
    columns=["PC1_loading", "PC2_loading"],
)
pca_loadings.loc["explained_variance_ratio"] = pca.explained_variance_ratio_
display(pca_loadings.round(3))
pca_loadings.round(4).to_csv(OUT_DIR / "pca_loadings.csv")

fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))

# Name clusters by their rank on mean final score so labels are self-explanatory.
rank_map = students.groupby("cluster_id")[OUTCOME].mean().rank(method="first").astype(int)
name_map = {1: "Low engagement", 2: "Medium engagement", 3: "High engagement"}
students["cluster"] = students["cluster_id"].map(rank_map).map(name_map)
colors = {"Low engagement": "#c0392b", "Medium engagement": "#fd8d3c", "High engagement": "#2c7fb8"}

for name, grp in students.groupby("cluster", observed=True):
    axes[0].scatter(grp["attendance_rate"], grp["study_hours_per_week"],
                    s=30, alpha=0.75, color=colors[name], label=f"{name} (n={len(grp)})")
axes[0].set_xlabel("Attendance rate (%)")
axes[0].set_ylabel("Study hours per week")
axes[0].set_title("(a) k-means clusters (k=3) in engagement space")
axes[0].legend(fontsize=8)

sc = axes[1].scatter(scores[:, 0], scores[:, 1], s=26, alpha=0.75,
                     c=students[OUTCOME], cmap="RdYlBu_r")
plt.colorbar(sc, ax=axes[1], label="final_score (%)")
axes[1].set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0] * 100:.0f}% of variance)")
axes[1].set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1] * 100:.0f}% of variance)")
axes[1].set_title("(b) PCA: one dominant 'engagement' axis")

fig.suptitle("Figure 15 — Unsupervised structure: clusters and the first principal component",
             fontsize=12.5, fontweight="bold")
fig.savefig(FIG_DIR / "fig15_unsupervised.png")
plt.show()
""")

md(r"""
### What the unsupervised view adds

* **Three interpretable clusters** emerge: high-engagement (attendance ≈84%, ≈20 h/week, mean ≈75 marks, ≈99% pass), medium (≈74%, ≈13 h, ≈64 marks) and low-engagement (≈64%, ≈8 h, ≈55 marks, only ≈72% pass). The elbow in inertia is gentle — k=3 is chosen for interpretability, not because the data insist on it.
* **PC1 carries ≈54% of the variance with all four features loading equally positive** — a single "academic engagement" axis. PC2 (≈18%) contrasts attendance against library use.
* This is the same latent structure the regression kept hinting at: the four predictors correlate with each other because they are all **manifestations of one underlying factor**. Unsupervised learning finds that factor without any outcome; the regression then tells us the factor matters. Two lenses, one story.
* A practical use: cluster membership is computable **early in a term** (attendance, hours, visits) and could route students to support — with every ethical caveat from §3.7.

## 3.7 What this phase can and cannot claim

| We can say | We cannot say |
|---|---|
| Attendance, study hours, prior GPA and library use are **jointly associated** with final marks, explaining ≈55% of variance among **completers** | Any coefficient is a **causal effect** — unobserved motivation/health/preparation confound all of them |
| Prior GPA is the strongest single correlate (≈+6.6 marks per GPA point) | The model tells us **which individual** will fail (PIs span ±15 marks; even at the high-sensitivity threshold ~6 in 10 flags are false alarms) |
| Programme, gender, age and year add **no signal** beyond engagement + GPA | Non-completers' outcomes — the 47 withdrawals are outside every model here |
| A simple linear model **predicts as well as** forests/boosting on held-out data (CV RMSE ≈ 7.9) | Anything about other cohorts/institutions without re-validating |
| Component marks "predict" the outcome perfectly — and that is **leakage**, worthless in practice | That flagging a student changes their outcome (prediction ≠ intervention) |

### Ethics of predicting on people

An at-risk flag is not neutral. It can direct support — or it can follow a student into later decisions (placement, funding, referrals), turning a probabilistic guess into a **self-fulfilling label**. Three rules for educational prediction:

1. **Support, not sorting.** Flags trigger conversations and resources, never penalties.
2. **Watch the feedback loop.** If flagged students get extra help and improve, the model looks wrong; if they get stigmatised, it looks right. Evaluation must include what the flag *does*.
3. **Predictors are not levers.** Attendance is partly a *marker* of struggle. Forcing attendance up does not transplant the motivation it marks — intervening on causes (workload, health, finances) is harder than intervening on correlates, and it is the only thing that actually helps.
""")

code(r'''
# Key findings, written for the report builder.
findings = f"""n modelling sample: {len(students)}
outcome mean: {students[OUTCOME].mean():.2f}
outcome sd: {students[OUTCOME].std(ddof=1):.2f}
pass rate: {students['passed'].mean() * 100:.2f}
M1 simple attendance slope: {m1.params['attendance_rate']:.3f}
M1 simple R2: {m1.rsquared:.3f}
M3 attendance coefficient: {m3.params['attendance_rate']:.3f}
M3 R2: {m3.rsquared:.3f}
M3 adj R2: {m3.rsquared_adj:.3f}
M4 full R2: {m4.rsquared:.3f}
M4 full adj R2: {m4.rsquared_adj:.3f}
circumstances block F: {block_tests['F'].iloc[2]:.2f}
circumstances block p: {block_tests['p_value'].iloc[2]:.3f}
gpa block F: {block_tests['F'].iloc[1]:.2f}
beta attendance: {betas['standardised_beta']['attendance_rate']:.3f}
beta gpa: {betas['standardised_beta']['previous_gpa']:.3f}
M3 BP p: {tests['breusch_pagan_p'].iloc[0]:.4f}
M3 White p: {tests['white_p'].iloc[0]:.4f}
M5 BP p: {tests_m5['breusch_pagan_p'].iloc[1]:.4f}
M5 White p: {tests_m5['white_p'].iloc[1]:.4f}
M5 shapiro p: {tests_m5['shapiro_p'].iloc[1]:.3f}
M5 R2: {m5.rsquared:.3f}
M5 adj R2: {m5.rsquared_adj:.3f}
M5 AIC: {m5.aic:.1f}
M3 AIC: {m3.aic:.1f}
M5 attendance coef: {m5.params['attendance_rate']:.3f}
M5 log_study coef: {m5.params['log_study']:.3f}
M5 gpa coef: {m5.params['previous_gpa']:.3f}
M5 library coef: {m5.params['library_visits_per_month']:.3f}
max cooks M3: {cooks_d.max():.3f}
max cooks M5: {cooks_m5.max():.3f}
n influential M3: {n_influential}
train R2 ols: {r2_score(y_train, train_pred):.3f}
test R2 ols: {r2_score(y_test, test_pred):.3f}
test RMSE ols: {mean_squared_error(y_test, test_pred) ** 0.5:.2f}
cv RMSE ols: {cv_results.loc[cv_results['model'] == 'Linear regression', 'cv_RMSE_mean'].iloc[0]:.2f}
cv RMSE ridge: {cv_results.loc[cv_results['model'].str.startswith('Ridge'), 'cv_RMSE_mean'].iloc[0]:.2f}
cv RMSE rf: {cv_results.loc[cv_results['model'].str.startswith('Random'), 'cv_RMSE_mean'].iloc[0]:.2f}
cv RMSE gb: {cv_results.loc[cv_results['model'].str.startswith('Gradient'), 'cv_RMSE_mean'].iloc[0]:.2f}
rf train R2: {cv_results.loc[cv_results['model'].str.startswith('Random'), 'train_R2'].iloc[0]:.3f}
deep tree train R2: {tree_deep.score(X_train, y_train):.3f}
deep tree test R2: {tree_deep.score(X_test, y_test):.3f}
baseline accuracy: {baseline_acc:.3f}
logit acc t0.5: {threshold_table['accuracy'].iloc[0]:.3f}
logit fail recall t0.5: {threshold_table['fail_recall (at-risk caught)'].iloc[0]:.2f}
logit fail precision t0.5: {threshold_table['fail_precision'].iloc[0]:.2f}
logit acc t0.9: {threshold_table['accuracy'].iloc[1]:.3f}
logit fail recall t0.9: {threshold_table['fail_recall (at-risk caught)'].iloc[1]:.2f}
logit fail precision t0.9: {threshold_table['fail_precision'].iloc[1]:.2f}
logit flagged t0.9: {threshold_table['students_flagged'].iloc[1]:.0f}
test AUC: {auc_test:.3f}
cv AUC: {cv_auc.mean():.3f}
leak OLS R2: {m_leak.rsquared:.6f}
leak logit acc: {leak_table['test_accuracy'].iloc[1]:.3f}
leak logit AUC: {leak_table['test_AUC'].iloc[1]:.3f}
pc1 variance: {pca.explained_variance_ratio_[0]:.3f}
kmeans pass rates: {profiles['pass_rate'].tolist()}
kmeans final means: {profiles['final_score'].tolist()}
kmeans sizes: {profiles['n'].tolist()}
"""
(OUT_DIR / "key_findings.txt").write_text(findings, encoding="utf-8")
print(findings)
print("All outputs written to", OUT_DIR.relative_to(ROOT), "and figures to", FIG_DIR.relative_to(ROOT))
''')

md(r"""
---
## Where to go from here

* **Report:** everything above feeds `reports/regression_report.md` — the written argument, with the association/caution distinction front and centre.
* **Extensions:** interaction terms (does attendance matter *more* for students with low prior GPA?), mixed-effects models for programme-level structure, calibration curves for the classifier, and predicting **withdrawal** itself — the outcome this dataset structurally cannot model.
* **The habit to keep:** pre-register features → fit → diagnose → remedy → hold out → evaluate → interpret with units and uncertainty → state what the model cannot do.
""")

# --------------------------------------------------------------------------
# Assemble and write the notebook
# --------------------------------------------------------------------------
nb = nbf.v4.new_notebook()
nb["cells"] = [
    nbf.v4.new_markdown_cell(source) if kind == "md" else nbf.v4.new_code_cell(source)
    for kind, source in CELLS
]
nb["metadata"] = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "version": "3"},
}

OUT.write_text(nbf.writes(nb), encoding="utf-8")
print(f"Wrote {OUT.relative_to(ROOT)} with {len(CELLS)} cells")

