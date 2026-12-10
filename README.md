# Predicting Credit Card Default Risk Using Machine Learning and Explainable AI
DAMO 699 Capstone

**Research question:** How accurately can machine learning models predict credit card default, and which factors contribute most to default risk?

**Data:** Default of Credit Card Clients, UCI Machine Learning Repository (Yeh & Lien, 2009)

## Folders
- data/raw: original dataset (never edited)
- data/processed: cleaned data and shared train/test split
- notebooks: analysis and modelling notebooks
- outputs: charts (figures) and result tables
- dashboard: Streamlit app
- report: report section drafts
- src: shared Python code used by all members

## Team rules
1. Everyone uses the same cleaned data and the same train/test split (80/20, stratified, random_state = 42).
2. The test set stays untouched until model choices are final.
3. Work on your own branch and merge into main through a pull request.


## Run the integrated dashboard on Windows

Run these commands from the project root in PowerShell:

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m src.build_database
.\.venv\Scripts\python.exe -m streamlit run dashboard/app.py
```

If the project environment already exists, skip the first command.

The dashboard contains:
- Data Overview: SQL summaries of development customers.
- Model Performance: comparison of five model versions.
- Explainability: saved TreeSHAP charts for initial XGBoost.
- Decision Analysis: hypothetical error costs, cutoff exploration, and group comparisons.

The SQLite database is generated locally and excluded from Git.
Rebuild it after changes to the cleaned data or split assignments.

The explanation charts and metadata are included in the repository.
To regenerate them, run notebooks/xgboost_shap.ipynb, including its
export cell, using the project Python environment.

These dashboard results describe development data. The SHAP tab
explains initial XGBoost, not tuned XGBoost. Costs are hypothetical
relative units, not actual financial losses.


## Dashboard Preview

### Data Overview
![Data Overview](images/data-overview.png)

### Model Performance
![Model Performance](images/model-performance.png)

### Explainability
![Explainability](images/explainability.png)

### Decision Analysis
![Decision Analysis](images/decision-analysis.png)


## Data Source and License

Dataset: Default of Credit Card Clients

- Creator: I-Cheng Yeh (2009)
- Source: UCI Machine Learning Repository
- DOI: https://doi.org/10.24432/C55S3H
- License: Creative Commons Attribution 4.0 International
- License URL: https://creativecommons.org/licenses/by/4.0/

The original dataset was cleaned, transformed and split for
academic machine learning and business analytics purposes.

The database and prediction outputs are derived from this
publicly available research dataset.

This project is intended for academic and portfolio
demonstration purposes, not production lending decisions.


[![Live Dashboard](https://img.shields.io/badge/Streamlit-Live_Dashboard-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://zeelkumar-credit-risk-analysis.streamlit.app/)


## Run the Dashboard Locally

### Prerequisites
- Python 3.11
- Git

### Installation

1. Clone the repository:
   git clone https://github.com/Zeelkumar/credit-card-default-risk-analysis.git

2. Navigate to the project:
   cd credit-card-default-risk-analysis

3. Create a virtual environment:
   python3.11 -m venv .venv

4. Activate the virtual environment (macOS/Linux):
   source .venv/bin/activate

5. Install dependencies:
   pip install -r requirements.txt

6. Launch the dashboard:
   python -m streamlit run dashboard/app.py

## Live Application

Access the interactive dashboard:
https://zeelkumar-credit-risk-analysis.streamlit.app/



## Featured Projects

### Credit Card Default Risk Analysis

An end-to-end Master's capstone project combining SQL,
Python, Machine Learning and Explainable AI.

**Project highlights:**
- Analysis of 30,000 credit card customer records
- SQL and SQLite database integration
- XGBoost model with ROC-AUC of 0.7796
- Interactive Streamlit dashboard
- Classification threshold and business cost analysis

[![GitHub](https://img.shields.io/badge/GitHub-View_Project-181717?style=for-the-badge&logo=github)](https://github.com/Zeelkumar/credit-card-default-risk-analysis)

[![Streamlit](https://img.shields.io/badge/Streamlit-Live_Dashboard-FF4B4B?style=for-the-badge&logo=streamlit)](https://zeelkumar-credit-risk-analysis.streamlit.app/)
