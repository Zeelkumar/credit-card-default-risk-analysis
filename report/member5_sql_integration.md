# SQL Database and Dashboard Integration
Author: Zeelkumar Patel — Member 5

## Purpose

The integration component connects the team’s cleaned dataset,
model-evaluation outputs, explanations, and decision analysis in one
Streamlit dashboard. SQLite provides structured storage for the cleaned
customer data and preserves the team’s shared train/test assignments.

## Database Design and Preparation

The database-building script reads credit_default_clean.csv and
train_test_split_ids.csv. Before loading the data, it checks that customer
IDs are present and unique, IDs match between the two files, outcome
labels contain only 0 and 1, and split assignments contain the expected
24,000 training and 6,000 test customers.

The SQLite database contains two related tables:

- customers: the cleaned customer records.
- split_assignments: each customer’s existing train/test assignment.

The tables are linked through ID. A unique index enforces customer-ID
uniqueness, while the split table uses a primary key, a foreign key,
and a constraint restricting split labels to train or test.

A development_customers view joins the two tables and selects only
training customers. The dashboard’s SQL overview queries this view,
excluding test customers from its descriptive development analysis.

The database is generated locally using src/build_database.py and is
excluded from Git. The original CSV files remain unchanged.

## SQL Summary Results

The development view contains 24,000 customers, including 5,309 defaults,
giving an observed default rate of 22.12%.

SQL queries also summarize customer counts, default counts, and default
rates by September repayment-status code. For example, the observed
default rate is 34.37% for code 1 and 69.36% for code 2. These are
descriptive associations, not causal effects or model predictions.
Rates for categories with few customers require caution.

## Dashboard Integration

The dashboard entry point, dashboard/app.py, connects four modules:

1. Data Overview: SQL-backed development summaries and repayment-status
   default rates.
2. Model Performance: development evaluation results for Logistic
   Regression, Random Forest, XGBoost, and two tuned tree-model versions.
3. Explainability: saved TreeSHAP charts for the initial XGBoost model.
4. Decision Analysis: interactive exploration of hypothetical error costs,
   risk cutoffs, and demographic group performance.

The performance and decision modules use saved development outputs.
The explanation tab displays three charts exported from the existing
SHAP notebook, together with metadata identifying the model, sample size,
sampling seed, and example probabilities.

The SHAP tab describes the initial XGBoost model on 500 sampled
development customers. It does not explain tuned XGBoost or provide
final test evaluation. Contributions are expressed in log-odds.

## Verification and Reproducibility

Local checks confirmed successful database creation and the expected
split counts. The SQL overview showed 24,000 development customers,
5,309 defaults, and a 22.12% default rate.

The combined dashboard launched locally. The five-model comparison,
decision-analysis controls, cost chart, and SHAP importance chart
displayed. Switching individual SHAP examples updated the chart and
predicted probability: 87.7% for the highest-risk sampled record and
1.8% for the lowest-risk sampled record. The SQL overview chart also
rendered correctly.

The README documents Windows environment setup, dependency installation,
database generation, dashboard launch, and SHAP chart regeneration.
Changes were committed to member5-integration and submitted for review
through GitHub.

## Limitations and Remaining Work

These checks confirm local execution and display behaviour; they are
not a complete independent audit of every analytical method.

The database is a generated snapshot and must be rebuilt when its input
files change. Saved dashboard outputs must also be regenerated after
relevant analytical changes.

The explanation tab currently covers initial XGBoost. Explanations for
the final selected model remain a separate project task. Final model
and cutoff choices must be fixed before final test evaluation.

Costs are hypothetical relative units rather than actual financial
losses. The historical dataset describes customers of a Taiwanese bank
in 2005, so the results should not be interpreted as current Canadian
default rates.
