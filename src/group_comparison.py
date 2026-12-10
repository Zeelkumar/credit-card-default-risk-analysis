"""Member 4: group comparisons and decision checks.

Builds on the threshold analysis in src/threshold_analysis.py (PR #6).
That script finds a candidate risk cutoff for each cost scenario. This one
asks what happens when that cutoff is actually used:

  1. Is the candidate cutoff stable, and does it match what theory predicts?
  2. Does the model perform consistently across sex, age, education and
     marital-status groups? (proposal sub-question 5)
  3. What changes if the model is not given the demographic variables?
     (promised in the proposal's ethics section)

Development (training) data only. The 6,000 test customers are not used.

Run from the repo root, after src.threshold_analysis:
    python -m src.group_comparison
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import brier_score_loss, roc_auc_score


ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "outputs" / "tables"
FIGURES = ROOT / "outputs" / "figures"
FIGURES.mkdir(parents=True, exist_ok=True)

BLUE, ORANGE = "#2a78d6", "#eb6834"  # same colours as the EDA charts

# ---------------------------------------------------------------------------
# Settings the team can change in one place
# ---------------------------------------------------------------------------
HEADLINE_MODEL = "xgboost_tuned"  # update if the final model choice changes
BASE_RATIO = 5  # base-case scenario: a missed default costs 5 false alarms

# Same labels and age bands as the EDA notebook.
GROUP_ORDERS = {
    "Sex": ["Male", "Female"],
    "Age group": ["21-29", "30-39", "40-49", "50-59", "60+"],
    "Education": ["Graduate school", "University", "High school", "Other"],
    "Marital status": ["Married", "Single", "Other"],
}
SMALL_GROUP_DEFAULTS = 100  # fewer actual defaulters than this = read with care

# Columns removed for the "model without demographic variables" check.
SENSITIVE_COLUMNS = ["SEX", "AGE", "EDUCATION", "MARRIAGE"]


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def load_candidates():
    """Candidate cutoffs chosen in the threshold analysis (PR #6)."""
    path = TABLES / "threshold_cost_candidates.csv"
    assert path.is_file(), "Run `python -m src.threshold_analysis` first."
    return pd.read_csv(path)


def load_predictions(model_name):
    """One model's out-of-fold predictions for the 24,000 development customers."""
    predictions = pd.read_csv(TABLES / f"{model_name}_oof.csv")
    assert predictions["ID"].is_unique, "Duplicate customer IDs in predictions."
    assert len(predictions) == 24000, "Expected 24,000 development customers."
    return predictions.sort_values("ID").reset_index(drop=True)


def load_training_data():
    data = pd.read_csv(ROOT / "data/processed/credit_default_clean.csv")
    split_ids = pd.read_csv(ROOT / "data/processed/train_test_split_ids.csv")
    train = data.merge(split_ids, on="ID", validate="one_to_one")
    return train.loc[train["split"] == "train"].sort_values("ID").reset_index(drop=True)


def load_demographics():
    """Training customers with readable group labels."""
    train = load_training_data()
    groups = pd.DataFrame({"ID": train["ID"]})
    groups["Sex"] = train["SEX"].map({1: "Male", 2: "Female"})
    groups["Age group"] = pd.cut(
        train["AGE"], bins=[20, 29, 39, 49, 59, 80],
        labels=GROUP_ORDERS["Age group"],
    ).astype(str)
    groups["Education"] = train["EDUCATION"].map(
        {1: "Graduate school", 2: "University", 3: "High school", 4: "Other"}
    )
    groups["Marital status"] = train["MARRIAGE"].map(
        {1: "Married", 2: "Single", 3: "Other"}
    )
    assert groups.notna().all().all(), "A customer is missing a group label."
    return groups


# ---------------------------------------------------------------------------
# Part 1: is the candidate cutoff trustworthy?
# ---------------------------------------------------------------------------
def total_cost(y_true, probability, cutoff, ratio):
    """Cost in the same units as the threshold analysis: FP = 1, FN = ratio."""
    flagged = np.asarray(probability) >= cutoff
    y_true = np.asarray(y_true)
    false_alarms = int((flagged & (y_true == 0)).sum())
    missed = int((~flagged & (y_true == 1)).sum())
    return false_alarms + ratio * missed


def best_cutoff(y_true, probability, ratio):
    """Lowest-cost cutoff on a 0.01 grid (ties go to the higher cutoff)."""
    grid = np.round(np.arange(0.01, 1.00, 0.01), 2)
    costs = [total_cost(y_true, probability, cutoff, ratio) for cutoff in grid]
    lowest = min(costs)
    return float(max(c for c, cost in zip(grid, costs) if cost == lowest))


def cutoff_checks(candidates):
    """Two checks on every candidate cutoff.

    Theory: with well-calibrated probabilities the lowest-cost cutoff is
    1 / (1 + ratio) (Elkan, 2001). A candidate close to this is evidence
    that the model's probabilities can be trusted as probabilities.

    Held-out: the candidate was picked on the same customers it was scored
    on, which flatters it. Here the cutoff is picked on four folds and
    applied to the fifth, so the cost comes from customers it never saw.
    """
    rows = []
    for _, candidate in candidates.iterrows():
        predictions = load_predictions(candidate["model"])
        ratio = int(candidate["missed_default_cost"])
        chosen, held_out_cost = [], 0

        for fold_id in sorted(predictions["fold_id"].unique()):
            inside = predictions.loc[predictions["fold_id"] != fold_id]
            outside = predictions.loc[predictions["fold_id"] == fold_id]
            cutoff = best_cutoff(inside["y_true"], inside["probability"], ratio)
            chosen.append(cutoff)
            held_out_cost += total_cost(outside["y_true"], outside["probability"], cutoff, ratio)

        rows.append({
            "model": candidate["model"],
            "missed_default_cost": ratio,
            "candidate_threshold": candidate["candidate_threshold"],
            "theoretical_threshold": round(1 / (1 + ratio), 3),
            "fold_threshold_min": min(chosen),
            "fold_threshold_max": max(chosen),
            "development_cost_units": int(candidate["development_cost_units"]),
            "held_out_cost_units": held_out_cost,
            "held_out_increase": held_out_cost / candidate["development_cost_units"] - 1,
            "saving_vs_0_50": 1 - held_out_cost / candidate["cost_at_0_50"],
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Part 2: does the model treat groups consistently?
# ---------------------------------------------------------------------------
def wilson_interval(successes, total, z=1.96):
    """95% confidence interval for a proportion (works for small groups)."""
    if total == 0:
        return np.nan, np.nan
    share = successes / total
    centre = share + z**2 / (2 * total)
    spread = z * np.sqrt(share * (1 - share) / total + z**2 / (4 * total**2))
    scale = 1 + z**2 / total
    return (centre - spread) / scale, (centre + spread) / scale


def group_comparison(predictions, groups, cutoff):
    """Performance of one model within each demographic group at one cutoff."""
    scored = predictions.merge(groups, on="ID", validate="one_to_one")
    scored["flagged"] = scored["probability"] >= cutoff

    def describe(attribute, group_name, part):
        defaults = part["y_true"] == 1
        tp = int((part["flagged"] & defaults).sum())
        fp = int((part["flagged"] & ~defaults).sum())
        n_defaults, n_good = int(defaults.sum()), int((~defaults).sum())
        recall_low, recall_high = wilson_interval(tp, n_defaults)
        alarm_low, alarm_high = wilson_interval(fp, n_good)
        return {
            "attribute": attribute,
            "group": group_name,
            "customers": len(part),
            "defaults": n_defaults,
            "small_group": n_defaults < SMALL_GROUP_DEFAULTS,
            "default_rate": defaults.mean(),
            "mean_predicted_risk": part["probability"].mean(),  # calibration check
            "flagged_rate": part["flagged"].mean(),
            "recall": tp / n_defaults,                           # defaults caught
            "recall_ci_low": recall_low,
            "recall_ci_high": recall_high,
            "false_alarm_rate": fp / n_good,                     # good customers flagged
            "false_alarm_ci_low": alarm_low,
            "false_alarm_ci_high": alarm_high,
            "precision": tp / (tp + fp) if tp + fp else np.nan,
            "roc_auc": roc_auc_score(part["y_true"], part["probability"]),
            "brier": brier_score_loss(part["y_true"], part["probability"]),
        }

    rows = [describe("Overall", "All customers", scored)]
    for attribute, order in GROUP_ORDERS.items():
        for group_name in order:
            rows.append(describe(attribute, group_name, scored.loc[scored[attribute] == group_name]))

    table = pd.DataFrame(rows)
    table.insert(0, "threshold", cutoff)
    table.insert(0, "model", predictions["model"].iloc[0])
    return table, scored


def group_gaps(table, scored):
    """Largest gap between groups, and whether it could be chance.

    Recall gap ("equal opportunity"): are actual defaulters caught equally?
    False-alarm gap: are good customers wrongly flagged equally?
    Together these are the "separation" criterion recommended for credit
    scoring by Kozodoi, Jacob and Lessmann (2022).
    """
    rows = []
    defaulters = scored.loc[scored["y_true"] == 1]
    good = scored.loc[scored["y_true"] == 0]

    for attribute in GROUP_ORDERS:
        part = table.loc[table["attribute"] == attribute]
        large = part.loc[~part["small_group"]]

        # Chi-square: is being flagged independent of the group?
        recall_p = stats.chi2_contingency(pd.crosstab(defaulters[attribute], defaulters["flagged"]))[1]
        alarm_p = stats.chi2_contingency(pd.crosstab(good[attribute], good["flagged"]))[1]

        rows.append({
            "model": table["model"].iloc[0],
            "threshold": table["threshold"].iloc[0],
            "attribute": attribute,
            "recall_gap": part["recall"].max() - part["recall"].min(),
            "recall_gap_p_value": recall_p,
            "false_alarm_gap": part["false_alarm_rate"].max() - part["false_alarm_rate"].min(),
            "false_alarm_gap_p_value": alarm_p,
            # Same gaps using only groups with enough defaulters to trust.
            "recall_gap_excl_small": large["recall"].max() - large["recall"].min(),
            "false_alarm_gap_excl_small": large["false_alarm_rate"].max() - large["false_alarm_rate"].min(),
            "roc_auc_min": part["roc_auc"].min(),
            "roc_auc_max": part["roc_auc"].max(),
            "has_small_group": bool(part["small_group"].any()),
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Part 3: model without the demographic variables
# ---------------------------------------------------------------------------
def tuned_xgboost_settings():
    """Final tuned XGBoost settings saved by src/tune_tree_models.py."""
    settings = pd.read_csv(TABLES / "tree_tuning_selected_settings.csv")
    row = settings.loc[
        (settings["model"] == "xgboost_tuned")
        & (settings["stage"] == "final_development_fit")
    ].iloc[0]

    whole_numbers = {"max_depth", "n_estimators"}
    params = {}
    for column, value in row.items():
        if column.startswith("classifier__") and pd.notna(value):
            name = column.replace("classifier__", "")
            params[name] = int(value) if name in whole_numbers else float(value)
    return params


def out_of_fold_xgboost(train, folds, drop_columns, params):
    """Out-of-fold XGBoost probabilities on the team's shared folds."""
    from sklearn.base import clone
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder
    from xgboost import XGBClassifier

    train = train.merge(folds, on="ID", validate="one_to_one")
    X = train.drop(columns=["ID", "DEFAULT", "split", "fold_id", *drop_columns])
    y = train["DEFAULT"].astype(int)

    # Same preprocessing as src/tree_models.py.
    all_categorical = ["SEX", "EDUCATION", "MARRIAGE",
                       "PAY_1", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]
    categorical_columns = [c for c in all_categorical if c in X.columns]
    numeric_columns = [c for c in X.columns if c not in categorical_columns]

    pipeline = Pipeline([
        ("preprocessing", ColumnTransformer([
            ("numeric", SimpleImputer(strategy="median"), numeric_columns),
            ("categorical", Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]), categorical_columns),
        ])),
        ("classifier", XGBClassifier(
            objective="binary:logistic", eval_metric="logloss",
            tree_method="hist", random_state=42, n_jobs=2, **params,
        )),
    ])

    probabilities = np.full(len(train), np.nan)
    for fold_id in range(1, 6):
        validation = train["fold_id"].eq(fold_id).to_numpy()
        fold_model = clone(pipeline).fit(X.loc[~validation], y.loc[~validation])
        probabilities[validation] = fold_model.predict_proba(X.loc[validation])[:, 1]

    return pd.DataFrame({
        "ID": train["ID"], "y_true": y, "probability": probabilities,
        "fold_id": train["fold_id"],
    })


def fairness_ablation(groups, cutoff):
    """Tuned XGBoost with and without sex, age, education and marital status.

    Both versions are refit here with identical settings and folds, and
    judged at the same cutoff, so the only difference between them is the
    four demographic columns.
    """
    train = load_training_data()
    folds = pd.read_csv(TABLES / "development_folds.csv")
    params = tuned_xgboost_settings()

    versions = {
        "With demographics": [],
        "Without demographics": SENSITIVE_COLUMNS,
    }
    rows = []
    for label, drop_columns in versions.items():
        print(f"  Fitting tuned XGBoost: {label.lower()}...", flush=True)
        predictions = out_of_fold_xgboost(train, folds, drop_columns, params)
        predictions["model"] = label

        table, scored = group_comparison(predictions, groups, cutoff)
        gaps = group_gaps(table, scored).set_index("attribute")
        overall = table.iloc[0]

        row = {
            "version": label,
            "roc_auc": overall["roc_auc"],
            "brier": overall["brier"],
            "threshold": cutoff,
            "recall": overall["recall"],
            "false_alarm_rate": overall["false_alarm_rate"],
            "cost_units": total_cost(predictions["y_true"], predictions["probability"], cutoff, BASE_RATIO),
        }
        for attribute in GROUP_ORDERS:
            key = attribute.lower().replace(" ", "_")
            # Small groups are left out so one noisy group does not drive the result.
            row[f"recall_gap_{key}"] = gaps.loc[attribute, "recall_gap_excl_small"]
            row[f"false_alarm_gap_{key}"] = gaps.loc[attribute, "false_alarm_gap_excl_small"]
        rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Chart
# ---------------------------------------------------------------------------
def chart_groups(table, cutoff):
    """Recall and false-alarm rate by group, with 95% confidence intervals."""
    overall = table.loc[table["attribute"] == "Overall"].iloc[0]
    measures = [
        ("recall", "recall_ci_low", "recall_ci_high", "Defaults caught (recall)", ORANGE),
        ("false_alarm_rate", "false_alarm_ci_low", "false_alarm_ci_high",
         "Good customers flagged (false alarms)", BLUE),
    ]
    widths = [len(order) for order in GROUP_ORDERS.values()]
    fig, axes = plt.subplots(2, 4, figsize=(14, 6.4), sharey="row",
                             gridspec_kw={"width_ratios": widths})

    for row, (value, low, high, label, colour) in enumerate(measures):
        for col, (attribute, order) in enumerate(GROUP_ORDERS.items()):
            ax = axes[row, col]
            part = table.loc[table["attribute"] == attribute].set_index("group").loc[order]
            x = np.arange(len(order))
            ax.errorbar(x, part[value], yerr=[part[value] - part[low], part[high] - part[value]],
                        fmt="o", color=colour, ecolor="#9a9a9a", elinewidth=1.5,
                        capsize=4, markersize=8)
            for i, v in enumerate(part[value]):
                ax.text(i + 0.14, v, f"{v:.0%}", va="center", fontsize=9, color="#333333")
            ax.axhline(overall[value], color="grey", linestyle="--", linewidth=1)
            ax.set_xlim(-0.5, len(order) - 0.3)
            ax.set_xticks(x, order if row == 1 else [""] * len(order), rotation=30, ha="right")
            if row == 0:
                ax.set_title(attribute, loc="left", fontweight="bold")
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(axis="y", color="#e6e6e6", linewidth=0.8)
            ax.set_axisbelow(True)
        axes[row, 0].set_ylabel(label)
        axes[row, 0].yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
        axes[row, 0].set_ylim(0, 1 if row == 0 else max(0.5, table["false_alarm_ci_high"].max() * 1.1))

    fig.suptitle(
        f"Model performance by group at the {cutoff:.2f} cutoff "
        "(dashed line = all customers, bars = 95% confidence interval)",
        x=0.01, ha="left", fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(FIGURES / "group_comparison.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
def main():
    candidates = load_candidates()
    groups = load_demographics()

    # Part 1: checks on the candidate cutoffs.
    checks = cutoff_checks(candidates)
    checks.to_csv(TABLES / "threshold_cutoff_checks.csv", index=False)

    # Part 2: group comparisons.
    # Every model at its base-case cutoff, plus the headline model at the
    # other cost scenarios to see whether the gaps depend on the cutoff.
    group_tables, gap_tables = [], []
    for _, candidate in candidates.iterrows():
        is_base = candidate["missed_default_cost"] == BASE_RATIO
        is_headline = candidate["model"] == HEADLINE_MODEL
        if not (is_base or is_headline):
            continue

        predictions = load_predictions(candidate["model"])
        table, scored = group_comparison(predictions, groups, float(candidate["candidate_threshold"]))
        gaps = group_gaps(table, scored)
        for frame in (table, gaps):
            frame.insert(1, "missed_default_cost", int(candidate["missed_default_cost"]))
        group_tables.append(table)
        gap_tables.append(gaps)

    group_table = pd.concat(group_tables, ignore_index=True)
    gap_table = pd.concat(gap_tables, ignore_index=True)
    group_table.to_csv(TABLES / "group_comparison.csv", index=False)
    gap_table.to_csv(TABLES / "group_gaps.csv", index=False)

    headline = group_table.loc[
        (group_table["model"] == HEADLINE_MODEL)
        & (group_table["missed_default_cost"] == BASE_RATIO)
    ]
    cutoff = float(headline["threshold"].iloc[0])
    chart_groups(headline, cutoff)

    # Part 3: with and without the demographic variables.
    print("\nRefitting tuned XGBoost for the demographic-variables check:")
    ablation = fairness_ablation(groups, cutoff)
    ablation.to_csv(TABLES / "fairness_ablation.csv", index=False)

    # Console summary.
    pd.set_option("display.width", 220)
    print(f"\nCutoff checks for {HEADLINE_MODEL}:")
    print(checks.loc[checks["model"] == HEADLINE_MODEL].drop(columns="model")
          .round(3).to_string(index=False))

    print(f"\n{HEADLINE_MODEL} by group at the {cutoff:.2f} cutoff "
          f"(missed default = {BASE_RATIO} units):")
    print(headline[[
        "attribute", "group", "customers", "defaults", "default_rate",
        "recall", "false_alarm_rate", "roc_auc", "small_group",
    ]].round(3).to_string(index=False))

    print("\nGaps between groups (headline model, every cost scenario):")
    print(gap_table.loc[gap_table["model"] == HEADLINE_MODEL, [
        "missed_default_cost", "threshold", "attribute",
        "recall_gap_excl_small", "recall_gap_p_value",
        "false_alarm_gap_excl_small", "false_alarm_gap_p_value",
    ]].round(4).to_string(index=False))

    print("\nWith vs without demographic variables:")
    print(ablation.round(4).T.to_string(header=False))

    print("\nSaved group tables, cutoff checks and group_comparison.png.")
    print("Costs are hypothetical relative units. The test set was not used.")


if __name__ == "__main__":
    main()
