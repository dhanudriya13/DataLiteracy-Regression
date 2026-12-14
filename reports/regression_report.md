# What Predicts Student Performance?

## A regression and predictive modelling report — Phase 4 (Meetings 11–13)

**Dataset:** cleaned student-performance file from Phase 2 (synthetic; 320 students, 268 in the modelling sample)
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

This report builds, diagnoses and honestly evaluates a regression model of student performance on a first-year module, using the cleaned Phase 2 dataset. Among the **268 students who completed the module**:

* A four-predictor model — **attendance, (log) study hours, prior GPA and library use** — explains **≈ 56% of the variance** in final marks (R² = 0.556, adjusted R² = 0.549). Roughly half the variation in marks remains unexplained.
* **Prior GPA is the strongest correlate**: each additional GPA point is associated with **+6.6 marks**, holding engagement constant. Attendance contributes **≈ +0.34 marks per percentage point**; doubling weekly study hours adds ≈ +2.5 marks.
* **Demographics and circumstances add nothing** once engagement and prior achievement are in the model (block F = 0.69, p = 0.73): programme, gender, age, year of study, internet access and part-time work carry no independent signal. Raw group differences reflect *which students enrol*, not programme effects.
* Diagnostics found **heteroscedasticity and curvature** in the working model (White p < 0.001). A log transform of study hours fixed both (White p = 0.38), removed the influential-point cluster (max Cook's D 0.62 → 0.08) and improved fit (AIC 1848.6 → 1841.4). VIFs are all below 2.
* On held-out data the model predicts within **±9.1 marks** (test RMSE; CV RMSE ≈ 7.9). **Linear models beat random forest and gradient boosting** in cross-validation — the simple, interpretable model is also the best predictor.
* As an early-warning **classifier** (pass/fail), the model ranks students well (CV AUC ≈ 0.84) but faces severe class imbalance (≈90% pass). At a high-sensitivity threshold it catches **7 of 8** at-risk students; roughly 6 in 10 flags are false alarms. Accuracy alone is the wrong metric — the always-pass baseline scores 90%.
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

Five completers have `Unknown` internet-access or part-time-job status and cannot be placed in a circumstance category; they are dropped (1.9%). The small `Other` (n=8) and `Unknown` (n=7) gender cells are merged into one `Other/Unknown` category. **Modelling sample: 268 students.**

| Statistic | Value |
|---|---|
| Mean final score | 64.2% |
| SD | 11.1 |
| Median | 63.4% |
| Range | 30.7 – 92.4% |
| Pass rate (≥ 50) | 9030.0% |

### 3.2 Feature set — fixed before any model was fitted

`final_score` is mechanically `0.3·assignment + 0.2·midterm + 0.5·final_exam`. The component marks are therefore **excluded as leakage** (§7.5 demonstrates what happens if this rule is broken). The pre-registered predictors:

| Block | Variables | Rationale |
|---|---|---|
| Engagement | attendance rate, study hours/week, library visits/month | observable, supportable behaviours |
| Prior achievement | previous GPA | preparation students arrive with |
| Circumstances | part-time job, internet access | context shaping engagement |
| Demographics | age, year of study, gender, programme | tested, not assumed |

Marginal correlations with the outcome (Figure 1): previous GPA r = 0.61, attendance r = 0.59, study hours r = 0.49, library visits r = 0.43; age and year ≈ 0.

![Figure 1 — The outcome and how strongly each candidate predictor tracks it](../figures/fig01_outcome_and_predictors.png)

### 3.3 Tools and reproducibility

Python (pandas, statsmodels, scikit-learn, matplotlib/seaborn); OLS via `statsmodels` formulas; all splits and simulations seeded at 42; every table in this report is exported by the notebook to `outputs/`. Models are built in pre-declared **blocks** (M1 → M4), compared with adjusted R², AIC/BIC and F-tests, diagnosed (M3), remedied (M5), and finally re-evaluated out-of-sample with scikit-learn pipelines.

---

## 4. Simple linear regression (Meeting 11)

The one-predictor model of final score on attendance, fitted by OLS (Figure 2):

| Term | Coefficient | Std. error | CI low (95%) | CI high (95%) | p |
|---|---|---|---|---|---|
| Intercept | 18.812 | 3.855 | 11.222 | 26.402 | < 0.001 |
| attendance_rate | 0.617 | 0.052 | 0.515 | 0.719 | < 0.001 |

**The fitted equation:** `final_score = 18.8 + 0.62 × attendance_rate`.

Read in context, and answering the four questions every coefficient report should answer:

1. **Size.** Each additional percentage point of attendance is associated with **+0.62 marks** (units: marks per % attendance).
2. **Precision.** The 95% CI [0.51, 0.72] is narrow and far from zero.
3. **Chance.** p < 0.001 — a slope this steep is very unlikely under no association.
4. **Explained variance.** R² = 0.347: attendance alone accounts for about **a third** of the spread in final marks. Two-thirds remains unexplained.

![Figure 2 — Simple regression of final score on attendance](../figures/fig02_simple_regression.png)

**Caution.** This slope is *not* the effect of forcing a student to attend. Prepared, motivated students both attend and score higher; the simple slope mixes attendance's own signal with everything correlated with it. Section 5 shows the slope **halving** once prior achievement and study behaviour are held fixed — the signature of confounding.

**Two kinds of uncertainty.** For a hypothetical 80%-attendance *average* student the model is fairly precise (CI for the mean response ≈ ±1.5 marks); for *one particular* 80%-attendance student the prediction interval spans roughly ±16 marks. Predictions about individuals must always carry the wider interval.

---

## 5. Multiple regression and model building (Meeting 11)

### 5.1 Blocks, confounding, and the coefficient that shrinks

| Model | Predictors | R² | Adj. R² | AIC | BIC |
|---|---|---|---|---|---|
| M1 attendance | 1 | 0.347 | 0.345 | 1938.8 | 1945.9 |
| M2 + study & library | 3 | 0.487 | 0.481 | 1878.2 | 1892.5 |
| M3 + GPA | 4 | 0.544 | 0.537 | 1848.6 | 1866.6 |
| M4 full | 14 | 0.556 | 0.532 | 1861.4 | 1915.3 |
| M5 final (log study) | 4 | 0.556 | 0.549 | 1841.4 | 1859.4 |

Block F-tests (does each block earn its place?):

| Block added | F | p | Verdict |
|---|---|---|---|
| engagement → + study hours & library | 36.0 | < 0.001 | kept |
| + previous GPA | 32.9 | < 0.001 | kept |
| + demographics & circumstances | 0.7 | 0.732 | no signal — dropped |

The headline movement is the **attendance coefficient**: ≈ 0.62 in the simple model → ≈ 0.34 in M3. Half of the raw attendance–marks association is attributable to what attendance *travels with*: prior GPA, study hours and library use. Multiple regression does not "correct" this by magic — it answers a more careful question: *among students with the same GPA, hours and library use, how does attendance co-vary with marks?*

### 5.2 The full model (M4)

| Term | Coefficient | Std. error | CI low (95%) | CI high (95%) | p |
|---|---|---|---|---|---|
| Intercept | 14.087 | 6.946 | 0.408 | 27.765 | 0.044 |
| C(gender)[T.Male] | 0.882 | 0.981 | -1.049 | 2.814 | 0.369 |
| C(gender)[T.Other/Unknown] | -1.005 | 2.235 | -5.407 | 3.397 | 0.653 |
| C(programme)[T.BBA] | -0.216 | 1.574 | -3.316 | 2.883 | 0.891 |
| C(programme)[T.BSc Computer Science] | 1.131 | 1.526 | -1.874 | 4.136 | 0.459 |
| C(programme)[T.BSc Information Systems] | -1.190 | 1.735 | -4.608 | 2.227 | 0.493 |
| C(programme)[T.BSc Statistics] | -0.552 | 1.647 | -3.796 | 2.691 | 0.738 |
| C(internet_access)[T.Yes] | 1.153 | 1.397 | -1.598 | 3.903 | 0.410 |
| C(part_time_job)[T.Yes] | 1.263 | 0.982 | -0.670 | 3.197 | 0.199 |
| attendance_rate | 0.324 | 0.052 | 0.222 | 0.427 | < 0.001 |
| study_hours_per_week | 0.388 | 0.076 | 0.238 | 0.538 | < 0.001 |
| library_visits_per_month | 0.448 | 0.161 | 0.132 | 0.764 | 0.006 |
| previous_gpa | 6.643 | 1.182 | 4.316 | 8.970 | < 0.001 |
| age | -0.063 | 0.313 | -0.679 | 0.554 | 0.842 |
| year_of_study | -0.069 | 0.533 | -1.118 | 0.980 | 0.897 |

*(Reference categories: gender = Female; programme = BA Communication; internet = No; part-time job = No.)*

Notable rows:

* **Engagement + GPA dominate.** Attendance (+0.32/%), study hours (+0.39/h), prior GPA (+6.6/point) and library visits (+0.45/visit) are all significant; library use is best read as a **proxy** for study intensity that self-reported hours under-measure, not as a lever.
* **Programme: null.** All four dummies have CIs straddling zero. The programme gaps Phase 2 reported (61.7%–66.8%) are differences in *which students enrol*, not in what programmes do.
* **Gender, age, year: null** after adjustment. The `Other/Unknown` coefficient is imprecise — a 15-student cell; we report it but do not interpret it.
* **Part-time job: no direct association** (≈ +1.3, p = 0.20) *conditional on study hours*. The story is mediation: working students here report ~1.5 fewer study hours/week, and hours — not the job itself — carry the association with marks. Adjusting for a mediator can hide a real indirect pathway; we flag rather than settle this.

![Figure 3 — Full model M4: every coefficient with its 95% confidence interval](../figures/fig03_coefficients_full_model.png)

### 5.3 Standardised importance

Coefficients live in different units; standardised betas put them on one scale (SD of outcome per SD of predictor):

| Predictor | β |
|---|---|
| attendance_rate | 0.32 |
| previous_gpa | 0.30 |
| study_hours_per_week | 0.23 |
| library_visits_per_month | 0.13 |
| age | -0.01 |
| year_of_study | 0.00 |

**Attendance ≈ prior GPA > study hours > library visits ≫ age, year (≈ 0).**

### 5.4 Parsimony: M3 over M4

Adding ten demographic/circumstance parameters raises R² by 0.012 — less than noise — while **adjusted R² falls** (0.537 → 0.532) and AIC/BIC both worsen (1848.6 → 1861.4 / 1915.3). The block F-test (F = 0.69, p = 0.73) agrees. **The working model is M3**: engagement + prior GPA, four predictors.

![Figure 4 — Nested model comparison: the circumstances/demographics block adds noise, not signal](../figures/fig04_model_comparison.png)

### 5.5 Predictions and their honest intervals

From M3, two illustrative profiles:

| Scenario | Predicted | 95% CI (mean) | 95% PI (individual) |
|---|---|---|---|
| Engaged student (85% att., 16 h, GPA 3.2) | 73.2 | [71.8, 74.6] | [58.2, 88.1] |
| Struggling student (55% att., 6 h, GPA 2.2) | 50.0 | [48.1, 52.0] | [35.1, 65.0] |

The struggling profile's individual interval spans both "clear pass" and "fail". Used for triage, such a model should trigger a conversation, never a verdict.

---

## 6. Regression diagnostics (Meeting 12)

### 6.1 Assumption checks on the working model

| Assumption | Tool | M3 result | Verdict |
|---|---|---|---|
| Linearity | residuals-vs-fitted (Fig. 5a); quadratic probe | mild arc; study-hours² p < 0.001 | ⚠️ suspect |
| Independence | Durbin–Watson | 2.23 | ✅ pass (rows are students, not time — DW is a formality here) |
| Homoscedasticity | Breusch–Pagan; White; scale–location | BP p = 0.042; White p < 0.001 | ❌ violated |
| Normality of residuals | Q–Q (Fig. 5b); Shapiro–Wilk | p = 0.96 | ✅ pass |
| Multicollinearity | VIF | all ≤ 1.6 | ✅ pass |

![Figure 5 — Diagnostics of the working model M3: the residual funnel at low fitted values](../figures/fig05_diagnostics_m3.png)

The residual cloud widens at the low-fitted end (Figure 5a, 5d): the model misses poorly-performing students by more than strong ones. Heteroscedasticity does **not** bias coefficients, but it makes classic standard errors — hence p-values and CIs — untrustworthy (usually over-confident).

### 6.2 Multicollinearity

Pairwise predictor correlations run 0.3–0.5 (engagement variables share a common signal), yet every VIF is below 2 — far from the caution line of 5. The lesson: moderate pairwise correlation is not harmful collinearity. VIF asks whether a predictor can be reconstructed from *all the others together*; here each retains plenty of independent signal, so individual coefficients are stable.

![Figure 6 — VIF for M3 predictors: all far below the caution line](../figures/fig06_vif.png)

### 6.3 Influential points and sensitivity

17 students exceed Cook's D > 4/n; the maximum is 0.62 (one point above the absolute 0.5 line, none near 1). The most influential case is **STU-0251** — a student reporting **52 study hours/week** (the genuine outlier Phase 2 flagged), low GPA and a final mark of 45.8. Real, unusual, and exactly where the residual funnel lives: not a recording error, so not deleted.

Refitting without the 17 influential points (n = 251): study hours moves most (0.36 → 0.50); every predictor keeps its sign and significance; R² rises to 0.61 because the excluded points are the ones the model fits worst. **Conclusion: no small clique of students drives the results** — and the honest report shows both fits.

![Figure 7 — Cook's distance for M3: one point above 0.5, a cluster above 4/n](../figures/fig07_cooks_distance.png)

### 6.4 Remedy: transform the model, then armour the standard errors

The curvature probe localises non-linearity in **study hours** (quadratic p ≈ 0.0004; attendance quadratic p ≈ 0.63). Study hours is right-skewed with a saturating effect — the first extra hours help more than the tenth. The textbook remedy is a **log transform**. Two complementary fixes:

| Remedy | Fixes | Effect here |
|---|---|---|
| `log(study hours)` — change the mean structure | non-linearity and the variance funnel | all diagnostics pass; fit improves |
| HC3 robust standard errors — keep the model | inference under heteroscedasticity | study-hours SE nearly doubles (0.07 → 0.14); all predictors remain significant |

The robust-SE comparison shows classic inference *was* over-confident, exactly as theory predicts; the transform removes the need. Good practice is to apply the model fix, re-check everything, and keep robust SEs as a safety net.

### 6.5 The final model (M5)

| Term | Coefficient | Std. error | CI low (95%) | CI high (95%) | p |
|---|---|---|---|---|---|
| Intercept | 10.026 | 3.392 | 3.347 | 16.706 | 0.003 |
| attendance_rate | 0.341 | 0.051 | 0.241 | 0.440 | < 0.001 |
| log_study | 3.649 | 0.653 | 2.364 | 4.935 | < 0.001 |
| previous_gpa | 6.582 | 1.144 | 4.330 | 8.834 | < 0.001 |
| library_visits_per_month | 0.425 | 0.155 | 0.119 | 0.731 | 0.007 |

| Diagnostic | M3 before | M5 after |
|---|---|---|
| Breusch–Pagan p | 0.042 | 0.165 ✅ |
| White p | < 0.001 ❌ | 0.383 ✅ |
| Shapiro–Wilk p | 0.96 ✅ | 0.88 ✅ |
| Max Cook's D | 0.62 | 0.08 ✅ |
| R² / adj. R² | 0.544 / 0.537 | **0.556 / 0.549** |
| AIC | 1848.6 | 1841.4 (better) |

![Figure 8 — Diagnostics of the final model M5: the funnel is gone](../figures/fig08_diagnostics_final.png)

**The final model in words** (each statement holding the other three predictors fixed):

`final_score = 10.0 + 0.34 × attendance + 3.65 × log(study hours) + 6.58 × GPA + 0.43 × library visits`

* +10 percentage points of attendance ≈ **+3.4 marks**;
* doubling weekly study hours ≈ **+2.5 marks** (4 → 8 h helps as much as 15 → 30 h; 20 → 24 h helps much less than 5 → 9 h);
* +1.0 prior GPA ≈ **+6.6 marks**;
* +1 library visit/month ≈ **+0.4 marks** — a proxy for study intensity, not a policy lever.

---

## 7. Predictive modelling and machine learning (Meeting 13)

### 7.1 Train/test evaluation

Supervised learning's central question is **generalisation**. We split the 268 students 70/30 (seed 42), fit on the training 187, and evaluate once on the held-out 81, using the full pre-registered feature set in a scikit-learn pipeline (scaling + one-hot encoding + model):

| model | set | R2 | MAE | RMSE |
|---|---|---|---|---|
| Linear regression (all pre-registered features) | train | 0.585 | 5.396 | 6.782 |
| Linear regression (all pre-registered features) | test | 0.440 | 7.042 | 9.127 |

Train R² ≈ 0.58 vs test R² ≈ 0.44: some shrinkage is inevitable (the fitted model partly encodes its 187 students' idiosyncrasies), and with only 81 test students the test metric is itself noisy — the motivation for cross-validation. Practically: for a new student, the honest expected error is **≈ ±9 marks** (RMSE), enough to triage, not enough to promise grades.

![Figure 9 — Predicted vs actual on the held-out test set](../figures/fig09_predicted_vs_actual.png)

### 7.2 Model comparison by cross-validation

Five-fold CV over the whole sample (every student evaluated exactly once):

| model | train R2 | test R2 | cv RMSE mean | cv RMSE sd |
|---|---|---|---|---|
| Linear regression | 0.585 | 0.440 | 7.867 | 1.111 |
| Ridge (α=1) | 0.584 | 0.443 | 7.844 | 1.108 |
| Random forest | 0.935 | 0.457 | 7.990 | 1.013 |
| Gradient boosting | 0.865 | 0.422 | 8.160 | 1.269 |

**The simplest models win.** Ridge and OLS are indistinguishable (CV RMSE ≈ 7.9–7.8 marks); random forest shows the overfitting fingerprint (train R² ≈ 0.94 vs test ≈ 0.46) and is *no better* out-of-sample; gradient boosting is slightly worse. The underlying signal is close to linear, and flexible models spend capacity fitting noise a 268-student sample cannot distinguish from pattern. **Complexity must pay for itself on held-out data — or be rejected.** The interpretable regression of Meetings 11–12 is also the best predictor.

![Figure 10 — Cross-validated error: the simplest models win](../figures/fig10_cv_model_comparison.png)

### 7.3 Overfitting, made visible

An unrestricted decision tree grows until each training student sits alone in a leaf: **train R² = 1.00, test R² = 0.08** — a perfect model of the past, nearly useless for the future. Fitting polynomials of increasing degree to attendance → score shows the same collapse in slow motion: train R² keeps climbing while test R² peaks around degree 2–3 and goes **negative** by degree 12 — worse than predicting the mean.

![Figure 11 — Overfitting: train keeps improving while test collapses](../figures/fig11_overfitting.png)

### 7.4 Classification: who is at risk of failing?

Institutions usually need a flag, not a mark: predict **pass/fail** (threshold 50) with logistic regression. The target is imbalanced — 90% pass — so the always-say-pass baseline is right 90% of the time, and **accuracy is the wrong headline metric**.

| threshold on P(pass) | accuracy | fail recall (at-risk caught) | fail precision | fail F1 | students flagged | at risk in test |
|---|---|---|---|---|---|---|
| 0.5 | 0.889 | 0.250 | 0.400 | 0.308 | 5 | 8 |
| 0.9 | 0.864 | 0.875 | 0.412 | 0.560 | 17 | 8 |
| baseline: always 'pass' | 0.903 | 0.000 | — | 0.000 | 0 | 8 |

At the default threshold the classifier's accuracy (88.9%) is *below the do-nothing baseline*, and it catches only 2 of the 8 at-risk students in the test set. Raising the flagging bar to "P(pass) < 0.9" catches **7 of 8** (recall 0.88) at precision 0.41: 17 of 81 students get flagged, so ~6 in 10 flags are false alarms. The threshold choice is a **cost** choice — a missed student fails unsupported; a false alarm costs one tutor conversation — and for student support, sensitivity should win, with a human in the loop.

![Figure 12 — Confusion matrices: default vs early-warning threshold](../figures/fig12_confusion_thresholds.png)

Threshold-free, the model **ranks** students well: test AUC 0.87, cross-validated AUC **0.84** (the honest number, given only 8 at-risk test students). Pick a passing and a failing student at random: the model gives the passer a higher pass-probability ~84% of the time.

![Figure 13 — ROC curve on the held-out test set](../figures/fig13_roc_curve.png)

### 7.5 Target leakage: the model that scores ≈1.0 and is worth nothing

Adding the component marks (`assignment_score`, `midterm_score`, `final_exam_score`) as features produces **R² = 1.0000** in-sample and a classifier at accuracy 96.3% / AUC 0.998 *on the held-out test set*. Every metric says "excellent"; every metric is fooled. The final score **is** a weighted sum of those components — the leaky model recomputes a formula instead of predicting anything, and at the moment a prediction would be useful (before or during the module) the exam mark does not exist yet. **Features must be available at prediction time.** No train/test split protects against a feature that encodes the answer; only domain knowledge does — which is why the feature dictionary is part of the model, not paperwork.

![Figure 14 — Target leakage: near-perfect scores that cannot help anyone](../figures/fig14_leakage.png)

### 7.6 Unsupervised structure

Without any target, k-means on standardised engagement/achievement features finds three interpretable profiles (k = 3 chosen for interpretability; the inertia elbow is gentle):

| cluster | n | attendance | study hours | gpa | library | final score | pass rate |
|---|---|---|---|---|---|---|---|
| Low engagement | 80 | 64.11 | 7.98 | 2.26 | 3.38 | 55.48 | 0.72 |
| Medium engagement | 119 | 73.79 | 12.66 | 2.75 | 6.16 | 63.84 | 0.97 |
| High engagement | 69 | 84.17 | 19.67 | 3.23 | 8.81 | 74.96 | 0.99 |

PCA agrees: **PC1 carries 53% of the variance with all four features loading equally positive** — a single latent "academic engagement" axis. This is the structure the regression kept hinting at (the engagement variables correlate because they manifest one underlying factor, which also drives prior GPA and — unobserved — motivation). Two lenses, one story: unsupervised learning finds the factor; regression shows it matters.

![Figure 15 — Unsupervised structure: clusters and the first principal component](../figures/fig15_unsupervised.png)

---

## 8. Answers to the research question

1. **Which factors are associated with performance?** Engagement (attendance, study hours, library use) and prior achievement (GPA) — jointly explaining ≈ 56% of variance in final marks among completers. Prior GPA is the strongest single correlate (+6.6 marks/point), then attendance (+0.34/percentage point, half its raw association explained by confounding).
2. **Do demographics or circumstances matter?** Not independently. Programme, gender, age, year of study, internet access and part-time work add no signal once engagement and GPA are in the model (block F p = 0.73). Part-time work operates *through* study hours (working students report ~1.5 h/week less), not around them.
3. **Is the model trustworthy?** After remedy, yes for description: diagnostics pass (residuals normal, variance stable, VIFs < 2, no influential clique). Out-of-sample it predicts within ≈ ±9 marks — useful for cohort-level statements and triage, not individual verdicts.
4. **Does complexity help?** No. Linear models match or beat forests and boosting in cross-validation; the interpretable regression is also the best predictor on this data.
5. **Can it flag at-risk students?** It ranks them well (CV AUC 0.84). At a high-sensitivity threshold it would catch ~7 in 8 failing students at the cost of ~6 false alarms per 10 flags — viable only as a **trigger for human contact**, never an automated verdict.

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
4. **Sample size** — 268 students, 26 of them at-risk; the test set contains 8 failures, so classification metrics are noisy (CV numbers are the honest ones).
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

| column | type | role | reason |
|---|---|---|---|
| student_id | identifier | excluded | record identifier, carries no information |
| final_score | outcome | target (regression) | weighted module mark = 0.3*assignment + 0.2*midterm + 0.5*final_exam |
| passed | outcome | target (classification) | derived: final_score >= 50 |
| final_grade | outcome | excluded | letter-grade recoding of final_score |
| attendance_rate | numeric feature | included | pre-registered predictor |
| study_hours_per_week | numeric feature | included | pre-registered predictor |
| previous_gpa | numeric feature | included | pre-registered predictor |
| library_visits_per_month | numeric feature | included | pre-registered predictor |
| age | numeric feature | included | pre-registered predictor |
| year_of_study | numeric feature | included | pre-registered predictor |
| gender | categorical feature | included | pre-registered predictor (dummy-coded in the model) |
| programme | categorical feature | included | pre-registered predictor (dummy-coded in the model) |
| internet_access | categorical feature | included | pre-registered predictor (dummy-coded in the model) |
| part_time_job | categorical feature | included | pre-registered predictor (dummy-coded in the model) |
| assignment_score | score component | excluded — leakage | mechanical component of final_score; used only in the leakage demonstration (Meeting 13) |
| midterm_score | score component | excluded — leakage | mechanical component of final_score; used only in the leakage demonstration (Meeting 13) |
| final_exam_score | score component | excluded — leakage | mechanical component of final_score; used only in the leakage demonstration (Meeting 13) |
| coursework_score | score component | excluded — leakage | mechanical component of final_score; used only in the leakage demonstration (Meeting 13) |
| course_completed | status | excluded | used to define the analysis subset |
| enrolment_date | date | excluded | not an exposure of interest; partly missing |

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
