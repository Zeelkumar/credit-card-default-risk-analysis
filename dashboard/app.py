import streamlit as st

from data_overview import render_data_overview
from model_performance import render_model_performance
from decision_analysis import render_decision_analysis
from explainability import render_explainability


st.set_page_config(
    page_title="Credit Default Analysis",
    layout="wide",
)

st.title("Credit Card Default Analysis")
st.caption("DAMO 699 | Group 2")

overview_tab, performance_tab, explanation_tab, decision_tab = st.tabs([
    "Data Overview",
    "Model Performance",
    "Explainability",
    "Decision Analysis",
])

with overview_tab:
    render_data_overview()

with performance_tab:
    render_model_performance()

with explanation_tab:
    render_explainability()

with decision_tab:
    render_decision_analysis()