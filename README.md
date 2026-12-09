# Credit Card Default Risk Analysis

### Machine Learning | Explainable AI | SQL | Business Intelligence

An end-to-end credit risk analytics project developed as part of
the Master of Data Analytics capstone at the University of
Niagara Falls Canada.

## Project Overview

This project investigates how machine learning can predict
credit card default risk and how analytical insights can
support financial decision-making.

The project combines data preparation, exploratory analysis,
predictive modeling, explainable AI, SQL-based analytics and
interactive dashboard development.

## Business Objectives

- Identify factors associated with credit card default.
- Compare machine learning models for risk prediction.
- Evaluate classification thresholds and business trade-offs.
- Improve model interpretability using SHAP.
- Present analytical insights through an interactive dashboard.

## Dataset

Source: UCI Machine Learning Repository
Default of Credit Card Clients (Yeh & Lien, 2009).

- Total records: 30,000
- Development records: 24,000
- Held-out test records: 6,000
- Development default rate: 22.12%
- Train/test split: 80/20, stratified

## Technologies Used

- Python
- SQL and SQLite
- Pandas and NumPy
- Scikit-learn
- XGBoost
- SHAP
- Streamlit
- Matplotlib and Plotly
- Git and GitHub

## Project Workflow

1. Data preparation and validation
2. Exploratory data analysis
3. SQL database development
4. Machine learning model development
5. Model tuning and evaluation
6. Explainable AI analysis
7. Threshold and decision analysis
8. Dashboard integration

## Final Model Results

The team's selected model was tuned XGBoost.

| Metric | Threshold 0.50 | Threshold 0.18 |
|---|---:|---:|
| Accuracy | 81.88% | 70.47% |
| Precision | 66.81% | 40.34% |
| Recall | 35.95% | 70.01% |
| F1 Score | 46.74% | 51.18% |
| ROC-AUC | 0.7796 | 0.7796 |

The lower classification threshold improved default detection
while increasing false positives, demonstrating the trade-off
between predictive performance and business objectives.

## My Individual Contributions

As Member 5 of the capstone team, my responsibilities included:

- Developing the SQLite database integration.
- Implementing data validation and integrity checks.
- Preserving consistent training and testing assignments.
- Creating SQL queries for customer and repayment analysis.
- Developing the SQL-backed Data Overview dashboard.
- Integrating model evaluation, explainability and decision
  analysis into the Streamlit application.
- Supporting project documentation, reproducibility and
  collaborative development through GitHub.

## Interactive Dashboard

The integrated dashboard contains four analytical sections:

1. Data Overview
2. Model Performance
3. Explainability
4. Decision Analysis

Dashboard screenshots and supporting documentation will be
added after the portfolio files are reviewed.

## Limitations

- The dataset represents Taiwanese bank customers in 2005.
- Findings should not be interpreted as current Canadian
  credit risk estimates.
- Financial error costs are hypothetical.
- Observed relationships do not establish causation.
- The dashboard's original explainability section uses
  initial XGBoost development results, rather than the
  final tuned model's held-out test results.

## Project Acknowledgment

This was a collaborative academic capstone project.

The overall model results represent the team's work.
My individual contributions are identified above.

## Author

Zeelkumar Patel

Master of Data Analytics - Coursework Completed

[LinkedIn](https://www.linkedin.com/in/zeelkumar-patel-zp11113138/)
