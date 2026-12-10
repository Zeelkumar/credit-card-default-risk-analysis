from pathlib import Path
import sqlite3

import pandas as pd
import streamlit as st


ROOT = Path(__file__).resolve().parents[1]
DATABASE = ROOT / "data" / "processed" / "credit_default.db"


def render_data_overview():
    st.header("Data Overview")
    st.caption(
        "SQL summaries of the 24,000 development customers. "
        "Test customers are excluded from these analyses."
    )

    if not DATABASE.is_file():
        st.warning(
            "Database missing. Run: python -m src.build_database"
        )
        return

    # Open the database in read-only mode.
    with sqlite3.connect(
        DATABASE.as_uri() + "?mode=ro",
        uri=True,
    ) as connection:
        summary = pd.read_sql_query("""
            SELECT
                COUNT(*) AS customers,
                SUM("DEFAULT") AS defaults,
                AVG("DEFAULT") AS default_rate
            FROM development_customers
        """, connection).iloc[0]

        repayment = pd.read_sql_query("""
            SELECT
                PAY_1 AS repayment_status,
                COUNT(*) AS customers,
                SUM("DEFAULT") AS defaults,
                AVG("DEFAULT") AS default_rate
            FROM development_customers
            GROUP BY PAY_1
            ORDER BY PAY_1
        """, connection)

    first, second, third = st.columns(3)
    first.metric("Development customers", f"{int(summary['customers']):,}")
    second.metric("Actual defaults", f"{int(summary['defaults']):,}")
    third.metric("Default rate", f"{summary['default_rate']:.2%}")

    st.subheader("Default Rate by September Repayment Status")
    st.caption(
        "PAY_1 is the renamed PAY_0 column. "
        "Positive codes indicate months of payment delay. "
        "Non-positive codes are retained as recorded."
    )

    chart = repayment.set_index("repayment_status")[["default_rate"]]
    chart.index = chart.index.astype(str)
    st.bar_chart(chart)

    st.caption(
        "The chart uses proportions: 0.20 means a 20% default rate. "
        "These are observed group rates, not model predictions."
    )

    display_table = repayment.copy()
    display_table["default_rate"] = display_table["default_rate"].map(
        lambda value: f"{value:.2%}"
    )
    st.dataframe(display_table, hide_index=True, use_container_width=True)

    st.info(
        "This historical dataset covers customers of a bank in Taiwan "
        "in 2005. These rates should not be interpreted as current "
        "Canadian default rates."
    )


if __name__ == "__main__":
    render_data_overview()