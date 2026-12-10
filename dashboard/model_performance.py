from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from sklearn.metrics import ConfusionMatrixDisplay, RocCurveDisplay

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "outputs" / "tables"

MODEL_LABELS = {
    "logistic_baseline": "Logistic Regression",
    "random_forest": "Random Forest",
    "xgboost": "XGBoost",
    "random_forest_tuned": "Random Forest — Tuned",
    "xgboost_tuned": "XGBoost — Tuned",
}


def render_model_performance():
    st.header("Model Performance")
    render_final_results()
    st.divider()
    st.caption(
        "Development validation results for three model types and five versions. "
        "Initial models use five-fold cross-validation; tuned models use "
        "nested cross-validation with the same outer folds. "
        "These are not final test results."
    )

    comparison_rows = []
    available_models = []

    for model_name, label in MODEL_LABELS.items():
        metrics_path = TABLES / f"{model_name}_metrics.csv"
        predictions_path = TABLES / f"{model_name}_oof.csv"

        if metrics_path.is_file() and predictions_path.is_file():
            scores = pd.read_csv(metrics_path).iloc[0]

            comparison_rows.append({
                "Model": label,
                "ROC-AUC": scores["roc_auc"],
                "Average precision": scores["average_precision"],
                "Brier score": scores["brier"],
                "Accuracy": scores["accuracy"],
                "Precision": scores["precision"],
                "Recall": scores["recall"],
                "F1": scores["f1"],
                "Cutoff": scores["threshold"],
            })
            available_models.append(model_name)

    if not available_models:
        st.error("No model metrics and prediction files were found.")
        return

    missing_models = [
        label for name, label in MODEL_LABELS.items()
        if name not in available_models
    ]
    if missing_models:
        st.warning("Missing results: " + ", ".join(missing_models))

    st.subheader("Development Comparison")

    comparison = pd.DataFrame(comparison_rows)

    st.dataframe(
        comparison.style.format({
            "ROC-AUC": "{:.4f}",
            "Average precision": "{:.4f}",
            "Brier score": "{:.4f}",
            "Accuracy": "{:.1%}",
            "Precision": "{:.1%}",
            "Recall": "{:.1%}",
            "F1": "{:.4f}",
            "Cutoff": "{:.2f}",
        }),
        hide_index=True,
        use_container_width=True,
    )

    st.caption(
        "Higher ROC-AUC and average precision are better; lower Brier score "
        "is better. Classification metrics use each row's displayed cutoff. "
        "Small differences alone do not establish a meaningful advantage."
    )

    selected_model = st.selectbox(
        "Inspect a model",
        options=available_models,
        format_func=lambda name: MODEL_LABELS[name],
        key="performance_model_selector",
    )

    scores = pd.read_csv(
        TABLES / f"{selected_model}_metrics.csv"
    ).iloc[0]

    predictions = pd.read_csv(
        TABLES / f"{selected_model}_oof.csv"
    )

    st.subheader(MODEL_LABELS[selected_model])

    auc, accuracy, precision, recall = st.columns(4)
    auc.metric("ROC-AUC", f"{scores['roc_auc']:.3f}")
    accuracy.metric("Accuracy", f"{scores['accuracy']:.1%}")
    precision.metric("Precision", f"{scores['precision']:.1%}")
    recall.metric("Recall", f"{scores['recall']:.1%}")

    threshold = float(scores["threshold"])
    no_default_accuracy = predictions["y_true"].eq(0).mean()

    st.caption(
        f"Results cover {len(predictions):,} development customers. "
        f"Predicting no default for everyone would achieve "
        f"{no_default_accuracy:.1%} accuracy and catch zero defaults. "
        f"At cutoff {threshold:.2f}, this model caught "
        f"{scores['recall']:.1%} of actual defaults."
    )

    matrix_column, roc_column = st.columns(2)

    with matrix_column:
        st.subheader("Confusion Matrix")

        # Reconstruct classifications from the saved validation predictions.
        predicted_labels = (
            predictions["probability"] >= threshold
        ).astype(int)

        fig, ax = plt.subplots(figsize=(5, 4))
        ConfusionMatrixDisplay.from_predictions(
            predictions["y_true"],
            predicted_labels,
            labels=[0, 1],
            display_labels=["No default", "Default"],
            cmap="Blues",
            colorbar=False,
            values_format="d",
            ax=ax,
        )
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with roc_column:
        st.subheader("ROC Curve")
        fig, ax = plt.subplots(figsize=(5, 4))

        RocCurveDisplay.from_predictions(
            predictions["y_true"],
            predictions["probability"],
            name=MODEL_LABELS[selected_model],
            ax=ax,
        )

        ax.plot(
            [0, 1],
            [0, 1],
            "--",
            color="gray",
            label="Random ranking",
        )
        ax.legend(loc="lower right")
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    st.write(
        f"At cutoff {threshold:.2f}, the model caught "
        f"{int(scores['tp']):,} defaults, missed "
        f"{int(scores['fn']):,}, and raised "
        f"{int(scores['fp']):,} false alarms."
    )

    st.download_button(
        "Download development comparison",
        data=comparison.to_csv(index=False).encode("utf-8"),
        file_name="development_model_comparison_dashboard.csv",
        mime="text/csv",
        key="performance_comparison_download",
    )



def render_final_results():
    st.subheader("Final Test Evaluation — Tuned XGBoost")
    st.caption("Reserved 6,000-customer test set. Model and 0.18 decision cutoff were fixed using development results. The 0.50 cutoff is a reference, not a new selection.")
    metrics_path = TABLES / "final_test_metrics.csv"
    predictions_path = TABLES / "final_test_predictions.csv"
    if not metrics_path.is_file() or not predictions_path.is_file():
        st.info("Final-test outputs are missing. Run: python -m src.final_evaluation")
    else:
        scores = pd.read_csv(metrics_path)
        predictions = pd.read_csv(predictions_path)
        chosen = scores.loc[scores["threshold"].sub(0.18).abs().lt(1e-8)]
        if chosen.empty:
            st.error("Final-test metrics do not include the fixed 0.18 cutoff.")
        else:
            row = chosen.iloc[0]
            if (not predictions["split"].eq("final_test").all()
                or not predictions["model"].eq("xgboost_tuned").all()
                or len(predictions) != 6000 or not predictions["ID"].is_unique):
                st.error("Unexpected final-test prediction identity, split, or row count.")
                return
            cols = st.columns(4)
            for col, label, value in zip(cols,
                ["Test ROC-AUC", "Test average precision", "Test Brier score", "Recall at 0.18"],
                [f"{row['roc_auc']:.4f}", f"{row['average_precision']:.4f}", f"{row['brier']:.4f}", f"{row['recall']:.1%}"]):
                col.metric(label, value)
            st.dataframe(scores, hide_index=True, use_container_width=True)
            fig, ax = plt.subplots(figsize=(5, 4))
            ConfusionMatrixDisplay.from_predictions(
                predictions["y_true"], (predictions["probability"] >= 0.18).astype(int),
                labels=[0, 1], display_labels=["No default", "Default"],
                cmap="Blues", colorbar=False, values_format="d", ax=ax)
            ax.set_title("Final test set — fixed cutoff 0.18")
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)
            st.write(f"Detected {int(row['tp']):,} defaults; missed {int(row['fn']):,}; raised {int(row['fp']):,} false alarms.")
            if "cost_fn5_fp1" in scores:
                reference = scores.loc[scores["threshold"].sub(0.50).abs().lt(1e-8)]
                if not reference.empty and float(reference.iloc[0]["cost_fn5_fp1"]) > 0:
                    reduction = 1 - float(row["cost_fn5_fp1"]) / float(reference.iloc[0]["cost_fn5_fp1"])
                    st.caption(f"Hypothetical 5:1 missed-default/false-alarm costs: {reduction:.1%} lower cost than cutoff 0.50. Relative units, not actual money.")
            st.download_button("Download final-test metrics", scores.to_csv(index=False).encode("utf-8"),
                file_name="final_test_metrics.csv", mime="text/csv", key="final_metrics_download")

    st.subheader("Development Probability Calibration")
    st.caption("Diagnostics on out-of-fold development predictions for five model versions. These are not test results; no recalibration method was fitted. Lower Brier and log loss indicate better overall probability quality. The binned gap depends on binning.")
    calibration_path = TABLES / "calibration_summary.csv"
    figure_path = ROOT / "outputs/figures/development_calibration_comparison.png"
    if calibration_path.is_file():
        st.dataframe(pd.read_csv(calibration_path), hide_index=True, use_container_width=True)
    else:
        st.info("Calibration summary missing. Use your calibration PR outputs or run: python -m src.calibration_analysis")
    if figure_path.is_file():
        st.image(str(figure_path))
    else:
        st.info("Calibration chart is missing from outputs/figures.")


if __name__ == "__main__":
    render_model_performance()