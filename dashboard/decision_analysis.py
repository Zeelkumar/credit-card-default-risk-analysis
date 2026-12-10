"""Decision-analysis tab (Member 4).

Shows what a risk cutoff means in practice, using the threshold table from
src/threshold_analysis.py, and whether the resulting rule behaves the same
across demographic groups.

Run on its own:  streamlit run dashboard/decision_analysis.py
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.group_comparison import (  # noqa: E402
    BASE_RATIO,
    BLUE,
    GROUP_ORDERS,
    HEADLINE_MODEL,
    ORANGE,
    group_comparison,
    load_demographics,
    load_predictions,
)

TABLES = ROOT / "outputs" / "tables"
MODEL_NAMES = {
    "logistic_baseline": "Logistic Regression",
    "random_forest": "Random Forest",
    "xgboost": "XGBoost",
    "random_forest_tuned": "Random Forest (tuned)",
    "xgboost_tuned": "XGBoost (tuned)",
}


@st.cache_data
def load_thresholds():
    return pd.read_csv(TABLES / "threshold_analysis.csv")


@st.cache_data
def load_groups():
    return load_demographics()


@st.cache_data
def load_model_predictions(model_name):
    return load_predictions(model_name)


def render_decision_analysis():
    st.header("Decision Analysis")
    st.caption(
        "Turns predicted risk into a decision rule. Based on cross-validation "
        "predictions for 24,000 development customers; the 6,000 test "
        "customers are not used here."
    )

    if not (TABLES / "threshold_analysis.csv").is_file():
        st.error("Threshold table is missing. Run `python -m src.threshold_analysis` first.")
        return

    thresholds = load_thresholds()
    models = list(thresholds["model"].unique())

    # --- Controls ---------------------------------------------------------
    model_column, ratio_column = st.columns(2)
    model_name = model_column.selectbox(
        "Model", models,
        index=models.index(HEADLINE_MODEL) if HEADLINE_MODEL in models else 0,
        format_func=lambda name: MODEL_NAMES.get(name, name),
    )
    ratio = ratio_column.slider(
        "How many times worse is a missed default than a false alarm?",
        min_value=1, max_value=10, value=BASE_RATIO,
        help="Hypothetical cost assumption. 1 = both errors cost the same.",
    )

    # Keep cutoffs 0.01-0.99 (the table also holds 'flag everyone/nobody' rows).
    sweep = thresholds.loc[
        (thresholds["model"] == model_name) & thresholds["threshold"].between(0.01, 0.99)
    ].copy()
    n = int(sweep[["tn", "fp", "fn", "tp"]].iloc[0].sum())
    sweep["cost"] = (sweep["fp"] + ratio * sweep["fn"]) / n * 1000
    sweep["false_alarm_rate"] = sweep["fp"] / (sweep["fp"] + sweep["tn"])
    best_cutoff = float(sweep.loc[sweep["cost"].idxmin(), "threshold"])

    cutoff = st.slider(
        "Risk cutoff (flag a customer when predicted risk is at or above this)",
        min_value=0.01, max_value=0.99, value=best_cutoff, step=0.01,
        key=f"cutoff_{model_name}_{ratio}",  # resets to the best cutoff when inputs change
    )
    st.caption(
        f"Lowest-cost cutoff for a {ratio}:1 cost ratio: **{best_cutoff:.2f}** "
        f"(theory for well-calibrated probabilities: {1 / (1 + ratio):.2f})."
    )

    # --- What this cutoff means -------------------------------------------
    chosen = sweep.loc[(sweep["threshold"] - cutoff).abs().idxmin()]
    at_half = sweep.loc[(sweep["threshold"] - 0.50).abs().idxmin()]

    caught, alarms, flagged, cost = st.columns(4)
    caught.metric("Defaults caught", f"{chosen['recall']:.0%}",
                  f"{(chosen['recall'] - at_half['recall']) * 100:+.0f} pts vs 0.50 cutoff")
    alarms.metric("Good customers flagged", f"{chosen['false_alarm_rate']:.0%}",
                  f"{(chosen['false_alarm_rate'] - at_half['false_alarm_rate']) * 100:+.0f} pts vs 0.50 cutoff",
                  delta_color="inverse")
    flagged.metric("Customers flagged", f"{chosen['flagged_rate']:.0%}")
    cost.metric("Cost per 1,000 customers", f"{chosen['cost']:,.0f}",
                f"{chosen['cost'] / at_half['cost'] - 1:+.0%} vs 0.50 cutoff",
                delta_color="inverse")

    st.write(
        f"At a cutoff of {cutoff:.2f}, out of every 1,000 customers the model "
        f"misses about **{chosen['fn'] / n * 1000:.0f}** who go on to default and "
        f"wrongly flags about **{chosen['fp'] / n * 1000:.0f}** who would have paid."
    )

    # --- Cost curve ---------------------------------------------------------
    st.subheader("Cost at every cutoff")
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.plot(sweep["threshold"], sweep["cost"], color=BLUE, linewidth=2)
    ax.plot(chosen["threshold"], chosen["cost"], "o", color=ORANGE, markersize=9,
            markeredgecolor="white", markeredgewidth=2)
    ax.axvline(0.50, color="grey", linestyle="--", linewidth=1)
    ax.text(0.51, ax.get_ylim()[1] * 0.95, "default 0.50", color="grey", fontsize=9, va="top")
    ax.set_xlabel("Risk cutoff (orange dot = your selection)")
    ax.set_ylabel("Cost per 1,000 customers\n(1 unit = one false alarm)")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, None)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e6e6e6", linewidth=0.8)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    # --- Groups -------------------------------------------------------------
    st.subheader("Does the rule treat groups consistently?")
    table, _ = group_comparison(load_model_predictions(model_name), load_groups(), cutoff)
    attribute = st.radio("Compare by", list(GROUP_ORDERS), horizontal=True)
    part = table.loc[table["attribute"].isin(["Overall", attribute])]

    display = pd.DataFrame({
        "Group": part["group"],
        "Customers": part["customers"].map("{:,}".format),
        "Actual default rate": part["default_rate"].map("{:.1%}".format),
        "Defaults caught": part["recall"].map("{:.1%}".format),
        "Good customers flagged": part["false_alarm_rate"].map("{:.1%}".format),
        "ROC-AUC": part["roc_auc"].map("{:.3f}".format),
        "Note": part["small_group"].map({True: "Small group: read with care", False: ""}),
    })
    st.dataframe(display, hide_index=True)

    st.caption(
        "Costs are hypothetical scenarios, not real bank figures. The data "
        "describe one Taiwanese bank in 2005, so this tab demonstrates a "
        "decision framework rather than a rule ready for a Canadian lender."
    )


if __name__ == "__main__":
    render_decision_analysis()
