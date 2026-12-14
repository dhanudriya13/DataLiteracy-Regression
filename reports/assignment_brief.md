# Phase 4 Practical Assignment — Regression Model of Student Performance

**Course phase:** Regression and predictive analytics (Meetings 11–13)
**Weighting:** 100 marks
**Submission:** notebook + model outputs + report

---

## 1. Task

Develop a **regression model** that investigates which factors are associated with student academic performance (or health outcomes, if you use an approved alternative dataset). You must show the full chain: research question → model → diagnostics → honest evaluation → interpretation.

The provided dataset is the cleaned student-performance file from Phase 2 (273 students who completed the module). The outcome is `final_score`; candidate predictors cover engagement (attendance, study hours, library use), prior achievement (`previous_gpa`), circumstances (part-time job, internet access) and demographics (age, gender, programme, year of study).

### Part A — Simple and multiple linear regression (Meeting 11)

1. Identify the **dependent variable** and justify your choice of **independent variables** *before* fitting models (pre-registration). State explicitly which columns you exclude and why — note that the component marks mechanically compose `final_score`.
2. Fit a **simple linear regression** (one predictor). Report and interpret:
   * the fitted equation with units;
   * the slope, its standard error, 95% confidence interval and p-value;
   * R² in plain language ("what share of variance is explained").
3. Fit a **multiple linear regression** with numeric and categorical predictors (dummy coding — state the reference category). Interpret at least four coefficients as *"holding the other variables fixed…"*.
4. Compare **nested models** (e.g. engagement only → + prior achievement → + circumstances) using R², adjusted R², AIC/BIC and an F-test for the added block. Report the change each block makes.
5. Produce at least one prediction **with a confidence or prediction interval**, and explain the difference between them.

### Part B — Regression diagnostics (Meeting 12)

1. State the OLS assumptions (linearity, independence, homoscedasticity, normality of residuals, no severe multicollinearity).
2. Residual analysis: **residuals vs fitted**, **Q–Q plot**, residual histogram, scale–location. Interpret each plot — do not just show it.
3. Formal checks: **Breusch–Pagan** (heteroscedasticity), **Shapiro–Wilk** (normality), **Durbin–Watson** (autocorrelation). Report statistic, p-value and decision.
4. **VIF** for every numeric predictor. Identify collinear pairs, explain what multicollinearity does (and does not) break, and act on it — drop, combine or keep with justification.
5. Influence analysis: **Cook's distance** and leverages. Refit without influential points and report how conclusions change.
6. If an assumption fails, apply a defensible remedy (transform, robust standard errors, model change) and show the before/after.

### Part C — Machine learning and evaluation (Meeting 13)

1. Explain, with your own model as the example: supervised vs unsupervised learning; regression vs classification tasks; training vs test data; overfitting.
2. Split the data **train/test** (state the ratio and seed). Fit on train, evaluate on test with **R², MAE and RMSE**. Compare train vs test metrics and interpret the gap.
3. Evaluate at least **three models** (e.g. OLS, ridge, random forest or gradient boosting) with **k-fold cross-validation**. Justify your final choice — the most complex model is not automatically the best.
4. Convert the problem to **classification** (predict pass/fail at the 50-mark threshold). Report a confusion matrix plus **accuracy, precision, recall and F1**, and an **ROC curve with AUC**.
   * The classes are imbalanced (~90% pass). Explain why accuracy alone is misleading here and which metric matters most for an early-warning system.
5. Demonstrate **target leakage**: refit including the component marks, show the near-perfect result, and explain why it is worthless for prediction in the real world.
6. (Optional, 5 bonus marks) One unsupervised analysis — e.g. k-means student clusters or a PCA view — with interpretation of what the clusters/dimensions mean.

### Part D — Report

Write a structured report of **2,000–3,000 words** (excluding tables, figures and appendices) containing:

* title page and executive summary (≤ 200 words);
* research question, data and method (including the pre-registered feature set);
* regression results with interpretation in context;
* diagnostics with a clear verdict on each assumption;
* model evaluation (train/test, CV, classification metrics);
* discussion: association vs causation, withdrawal/selection bias, ethics of predicting on students;
* limitations and recommendations;
* appendix: feature dictionary and reproduction instructions.

Every table and figure must be **numbered, titled and referred to in the text**.

---

## 2. Deliverables checklist

| Item | Required |
|---|---|
| Executed notebook (runs top to bottom) | Yes |
| Pre-registered feature set with exclusions justified | Yes |
| Simple regression: equation, CI, p-value, R² interpreted | Yes |
| Multiple regression with ≥ 1 categorical predictor (dummy coded) | Yes |
| Nested-model comparison (R², adj. R², AIC/BIC, F-test) | Yes |
| Residual plots (≥ 3) with interpretation | Yes |
| Breusch–Pagan, Shapiro–Wilk, Durbin–Watson results | Yes |
| VIF table + multicollinearity decision | Yes |
| Influence analysis (Cook's D) + sensitivity refit | Yes |
| Train/test split with test-set R², MAE, RMSE | Yes |
| ≥ 3 models compared by cross-validation | Yes |
| Classification: confusion matrix, precision/recall/F1, ROC-AUC | Yes |
| Leakage demonstration and explanation | Yes |
| Written report (2,000–3,000 words) | Yes |
| Limitations + ethics section | Yes |

---

## 3. Marking rubric

| Criterion | Marks | Excellent (full marks) | Satisfactory | Needs work |
|---|---|---|---|---|
| **Regression modelling (Meeting 11)** | 25 | Correct simple + multiple models; coefficients interpreted in context with units and CIs; nested comparison with F-test; leakage columns excluded with a reason | Models fitted; some coefficients interpreted; comparison superficial | Coefficients not interpreted; component marks used as predictors without comment; no model comparison |
| **Diagnostics (Meeting 12)** | 25 | All five assumption families checked with plots *and* tests; VIF computed and acted on; influence analysed with sensitivity refit; remedies justified | Plots and VIF present; interpretation thin; no sensitivity check | Diagnostics missing or copy-pasted without interpretation |
| **ML and evaluation (Meeting 13)** | 25 | Honest train/test evaluation; ≥ 3 models compared by CV; classification metrics chosen for the imbalanced problem; leakage demonstrated and explained | Train/test split done; one or two models; accuracy only | Model evaluated on training data; no CV; leakage unnoticed |
| **Interpretation and argument** | 15 | Claims proportionate to evidence; association vs causation; bias and ethics of prediction discussed; predictions framed as support, not labelling | Some interpretation; caveats thin | Coefficients treated as causal effects; deterministic claims |
| **Reproducibility and presentation** | 10 | Notebook runs end-to-end with fixed seeds; relative paths; numbered tables/figures; report within word limit | Minor reproducibility issues | Notebook fails; hard-coded paths; unstructured report |

**Total: 100 marks** (+5 optional bonus)

---

## 4. Submission format

```
student_number/
├── notebook.ipynb            # executed
├── data/analysis_dataset.csv # or your own prepared dataset
├── report.pdf                # or .docx / .html
└── figures/                  # optional if embedded in the report
```

Name files with your student number, not your name, if submissions are anonymised. Set a random seed for every split so results reproduce exactly.

---

## 5. Academic integrity and data ethics

* You may discuss method with classmates, but code, analysis and writing must be your own.
* **Do not use real, identifiable student data.** The provided dataset is synthetic.
* A model that predicts failure is a model that can **label** students. Discuss the risk of self-fulfilling predictions and of intervening on correlates (attendance) instead of causes (preparedness, work pressure, health).
* Report performance on data the model has not seen. A model tuned until it looks perfect on the training set is evidence of nothing.

---

## 6. Common mistakes

1. Using `final_exam_score` (or the other component marks) as a predictor of `final_score` — mechanical leakage, R² ≈ 1.
2. Fitting 15 predictors because "more is better" and reporting none of the coefficients.
3. Reading a multiple-regression coefficient as if it were a simple correlation ("holding everything else fixed" is doing real work).
4. Dummy-coding a categorical variable without stating the reference category.
5. Reporting R² but never looking at the residuals.
6. Deleting high-Cook's-distance points silently instead of reporting both fits.
7. Tuning and evaluating on the same data; no held-out test set.
8. Celebrating 90% accuracy on a 90/10 imbalanced problem.
9. Claiming "attendance *causes* +0.4 marks per percentage point".
10. Confusing a confidence interval for the mean response with a prediction interval for one student.

---

## 7. Self-check before submission

- [ ] The notebook runs from a fresh kernel with fixed seeds.
- [ ] The feature set was fixed before modelling, with exclusions justified.
- [ ] Every reported coefficient has units, a CI and an in-context sentence.
- [ ] All diagnostic plots are interpreted, not just displayed.
- [ ] VIF values are reported and a decision is documented.
- [ ] Test-set metrics are reported for the final model.
- [ ] Classification metrics suit the imbalanced target.
- [ ] The leakage demo is included and explained.
- [ ] Association vs causation is addressed explicitly.
- [ ] The report is within the word limit and has an executive summary.
