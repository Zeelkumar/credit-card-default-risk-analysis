import json
from pathlib import Path

import streamlit as st


ROOT = Path(__file__).resolve().parents[1]
FIGURES = ROOT / "outputs" / "figures"
METADATA = (
    ROOT / "outputs" / "tables"
    / "shap_tuned_xgboost_metadata.json"
)


def render_explainability():
    st.header("Model Explanations")

    st.info(
        "These explanations describe tuned XGBoost. "
        "They use 500 sampled development "
        "customers and are not final test results."
    )

    if not METADATA.is_file():
        st.warning(
            "Explanation files are missing. Run "
            "python -m src.explain_tuned_xgboost from the repository root."
        )
        return

    with METADATA.open(encoding="utf-8") as file:
        metadata = json.load(file)

    st.caption(
        f"Model: {metadata['model']} | "
        f"Sample: {metadata['sample_size']} development customers | "
        f"Sampling seed: {metadata['sample_seed']}"
    )

    def show_chart(filename):
        path = FIGURES / filename
        if path.is_file():
            st.image(str(path))
        else:
            st.warning(f"Missing chart: {filename}")

    st.subheader("Overall Feature Importance")
    show_chart("shap_tuned_xgboost_global.png")

    st.write(
        "Longer bars indicate larger average contributions to model "
        "predictions in this sample. Absolute importance shows the "
        "size of an effect, not whether it raises or lowers risk."
    )
    st.caption(
        "Feature names include encoded categories. For example, "
        "PAY_1_2 represents repayment-status code 2 for September. "
        "Encoded categories are shown separately."
    )

    st.subheader("Individual Examples")

    examples = metadata["examples"]
    selected = st.selectbox(
        "Choose an example",
        range(len(examples)),
        format_func=lambda index: examples[index]["label"],
        key="shap_example",
    )

    example = examples[selected]
    st.metric(
        "Predicted default probability",
        f"{example['probability']:.1%}",
    )
    show_chart(example["figure"])

    st.write(
        "Red contributions raise predicted default log-odds; "
        "blue contributions lower them. These contributions are "
        "not percentage-point changes in probability."
    )

    st.caption(
        "These are the highest- and lowest-risk records within the "
        "500-customer sample. Only the eight largest contributions "
        "are displayed for each example. SHAP explains model "
        "predictions; it does not establish causation."
    )