# Employee Attrition Prediction

**Which employees are most likely to leave, and why? An end-to-end HR analytics project on the IBM HR Analytics dataset: EDA, a leakage-safe model comparison, a tuned decision threshold, SHAP explanations and a retention-budget view of the results.**

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-pipelines-F7931E?logo=scikitlearn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-gradient%20boosting-1E8C45)
![SHAP](https://img.shields.io/badge/SHAP-explainability-8A2BE2)
![License](https://img.shields.io/badge/license-MIT-blue)

---

## Headline results

| | |
|---|---|
| **0.84 ROC-AUC** (5-fold CV), **0.82** on an untouched hold-out | Logistic Regression in a leakage-safe pipeline, best of four models |
| **60% of leavers** | found in the riskiest 20% of employees (40% in the riskiest 10%), about 3 to 4 times better than random |
| **Overtime** | the strongest single driver of attrition, ahead of stalled promotions, frequent travel, low satisfaction and early-career stage |
| **Simple beats complex** | Random Forest and XGBoost did not outperform Logistic Regression on this small dataset |
| **Fairness check** | dropping gender, age and marital status costs about 0.005 CV ROC-AUC |

![SHAP summary](reports/figures/09_shap_summary.png)

## The problem

Losing an employee costs recruiting, onboarding and lost productivity. HR teams have limited time and budget for retention, so they need to know **who is most at risk and what is driving it**, early enough to act.

The task: predict `Attrition` (Yes/No) from 30 employee attributes (role, pay, tenure, satisfaction scores, overtime, travel and so on).

What makes it tricky:

* **Imbalance:** only 16% of employees left, so a model that predicts "nobody leaves" is already 84% accurate. Accuracy is the wrong metric.
* **Small data:** 1,470 employees and only 237 leavers, so scores move by several points between random splits.
* **Sensitive attributes:** gender, age and marital status are in the data and should be handled with care in any real HR use.

The data is a **fictional dataset created by IBM data scientists** and widely used for teaching. The findings illustrate the method; they do not describe a real company.

## Approach

```
employee_data.csv ─► EDA (leavers vs. stayers, attrition rate by group)
                 └─► stratified 80/20 split
                        ├─ 80% training ─► 5-fold CV ─► model choice + decision threshold
                        └─ 20% hold-out  ─► used once, for the final numbers
```

| Step | What is done |
|---|---|
| **EDA** | target balance, leavers vs. stayers comparison, correlation with attrition, attrition **rate** by role, marital status, involvement, job level, overtime and travel, income by role, KDEs for distance, years with manager and total working years |
| **Cleaning** | drop constant columns (`EmployeeCount`, `StandardHours`, `Over18`) and the ID (`EmployeeNumber`) |
| **Leakage-safe preprocessing** | one-hot encoding and min-max scaling inside a scikit-learn `Pipeline` / `ColumnTransformer`, fit on training folds only |
| **Models** | Logistic Regression, Logistic Regression with balanced class weights, Random Forest (balanced), XGBoost (`scale_pos_weight`) |
| **Evaluation** | ROC-AUC, PR-AUC, recall, precision, F1; threshold chosen on out-of-fold training predictions; ROC and PR curves; confusion matrix; lift table |
| **Explainability** | odds ratios from the logistic coefficients, permutation importance on the original columns, SHAP summary plot and per-employee reason codes |
| **Business framing** | lift (share of leavers in the riskiest 10/20/30%), expected net value of a retention programme by threshold with explicit, editable assumptions |
| **Fairness** | model re-trained without gender, age and marital status to measure the cost of excluding them |

### What changed from the first version

The first version of this notebook trained a Logistic Regression on nine different train/test ratios and reported the best one (50/50, F1 0.49, accuracy 0.89). This version keeps the original EDA and model, and fixes three things:

1. **Leakage:** the scaler and encoder were fit on all 1,470 rows before splitting. They now sit inside a pipeline fit on training data only.
2. **Selection on the test set:** picking the split with the best test F1 makes the score optimistic. Repeating each ratio over 20 random seeds showed the spread between seeds (0.03 to 0.07 F1) is as large as the gap between ratios, so the "best" split was luck. The new version uses one stratified 80/20 split and chooses everything with cross-validation.
3. **Metrics:** accuracy is replaced by ROC-AUC, PR-AUC, recall and precision, and the 0.5 threshold is replaced by one tuned on cross-validated predictions.

## Results

All numbers come from running the notebook top to bottom. CV scores are mean ± std over 5 stratified folds of the 80% training set; test scores are on the 20% hold-out (294 employees, 47 leavers), which was not used for any choice. Thresholds were chosen on out-of-fold training predictions to maximise F1.

| Model | CV ROC-AUC | CV PR-AUC | Test ROC-AUC | Test PR-AUC | Recall | Precision | F1 | Accuracy |
|---|---|---|---|---|---|---|---|---|
| **Logistic Regression** (selected, threshold 0.34) | **0.841 ± 0.026** | **0.653 ± 0.061** | **0.815** | **0.579** | 0.447 | 0.538 | 0.488 | 0.850 |
| Logistic Regression (balanced) | 0.833 ± 0.026 | 0.626 ± 0.071 | 0.807 | 0.560 | 0.383 | 0.600 | 0.468 | 0.861 |
| XGBoost | 0.814 ± 0.023 | 0.610 ± 0.060 | 0.775 | 0.504 | 0.426 | 0.435 | 0.430 | 0.820 |
| Random Forest (balanced) | 0.807 ± 0.029 | 0.562 ± 0.076 | 0.784 | 0.418 | 0.681 | 0.395 | 0.500 | 0.782 |
| *Original setup: Logistic Regression, threshold 0.5* | | | 0.815 | 0.579 | 0.340 | 0.696 | 0.457 | 0.871 |

A random model has PR-AUC equal to the attrition rate (0.16), so 0.58 is about 3.6 times better than chance. The original setup has the **highest accuracy but catches only a third of leavers**, which is why accuracy alone is misleading here. The tuned threshold raises recall from 34% to 45% on the hold-out (it reached 60% in cross-validation, so expect some variation on new data).

**Lift on the hold-out** (employees ranked by predicted risk):

| Riskiest share flagged | Leavers caught | Share of all leavers | Attrition rate in group | Lift |
|---|---|---|---|---|
| 10% (29 people) | 19 | 40% | 66% | 4.1× |
| 20% (59 people) | 28 | 60% | 47% | 3.0× |
| 30% (88 people) | 34 | 72% | 39% | 2.4× |

![ROC, PR and confusion matrix](reports/figures/05_roc_pr_confusion.png)

## Key findings

**What drives attrition** (consistent across EDA, coefficients, permutation importance and SHAP):

| Driver | What HR could do |
|---|---|
| **Overtime**, by far the strongest driver (31% of overtime workers left vs. 10% of others) | Monitor sustained overtime; rebalance workload or staffing |
| **Years since last promotion**, for the same tenure | Regular career reviews; flag stalled progression |
| Young age, few working years, short time with current manager | Early-career onboarding, mentoring, stable manager relationships |
| Frequent business travel, long distance from home | Review travel load; hybrid or remote options |
| Many previous employers | Realistic expectations at hiring; early check-ins |
| Low environment and job satisfaction, low involvement, poor work-life balance | Act on engagement survey results at team level |
| Sales Representatives and Laboratory Technicians | Role-specific review of pay, workload and progression |
| Stock options (protective) | Equity as a retention lever |

![Attrition rate by group](reports/figures/03_attrition_rate_by_group.png)

**Other findings**

* **Simple models win on small data.** Logistic Regression beat Random Forest and XGBoost in both cross-validation and the hold-out. With about 1,200 training rows the tree ensembles have more capacity than the data can support.
* **Reason codes per employee.** SHAP gives the top factors behind each individual score (for the three highest-risk employees in the hold-out: overtime, Sales Representative role, frequent travel, low environment satisfaction), which an HR partner can act on.
* **Retention value.** With illustrative assumptions (replacing a leaver costs 50% of annual salary, an intervention costs 1,500 and works 30% of the time) targeting the flagged group has a positive net value. The assumptions are variables at the top of the cell so they can be changed.
* **Fairness.** Removing gender, age and marital status lowers CV ROC-AUC from 0.841 to 0.836 (hold-out 0.815 to 0.797). For real use I would leave them out.

**Limitations.** Fictional, small, single-snapshot data: the model cannot say *when* someone will leave, and the drivers are associations, not proven causes.

## Skills demonstrated

* **Exploratory data analysis** with pandas, Matplotlib and Seaborn, framed around business questions
* **Leakage-safe ML pipelines** with scikit-learn (`Pipeline`, `ColumnTransformer`, stratified cross-validation)
* **Imbalanced classification**: class weights, PR-AUC, threshold tuning on out-of-fold predictions
* **Model comparison**: Logistic Regression, Random Forest, XGBoost
* **Explainable AI**: odds ratios, permutation importance, SHAP summary and reason codes
* **Business translation**: lift tables, cost-benefit view of a retention programme, HR recommendations
* **Responsible AI**: fairness check on sensitive attributes, honest reporting of a held-out result

## Repository structure

```
employee-attrition-prediction/
├── data/
│   └── README.md                   # where the data comes from (CSV downloaded automatically)
├── notebooks/
│   └── employee_attrition.ipynb    # full analysis, with outputs
├── reports/
│   ├── results.csv                 # model comparison table
│   └── figures/                    # charts used in this README
├── requirements.txt
├── LICENSE
└── README.md
```

## How to run

```bash
git clone https://github.com/Rania-k/employee-attrition-prediction.git
cd employee-attrition-prediction
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook notebooks/employee_attrition.ipynb
```

Then **Kernel → Restart & Run All**. The notebook downloads the dataset on first run (about 230 KB) and finishes in about a minute on a laptop. All random seeds are fixed, so the numbers above are reproducible.

## Data

IBM HR Analytics Employee Attrition & Performance, a fictional dataset created by IBM data scientists. See [`data/README.md`](data/README.md).

## License

Code released under the [MIT License](LICENSE).
