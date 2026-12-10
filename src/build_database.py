from pathlib import Path
import sqlite3

import pandas as pd


# Find the project folder, regardless of where the command is run.
ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
DATABASE = PROCESSED / "credit_default.db"


def main():
    # Read the team's existing cleaned data and split.
    customers = pd.read_csv(PROCESSED / "credit_default_clean.csv")
    assignments = pd.read_csv(PROCESSED / "train_test_split_ids.csv")

    # Check the inputs before creating the database.
    if customers["ID"].isna().any() or not customers["ID"].is_unique:
        raise ValueError("Customer IDs must be present and unique.")

    if assignments["ID"].isna().any() or not assignments["ID"].is_unique:
        raise ValueError("Split IDs must be present and unique.")

    if set(customers["ID"]) != set(assignments["ID"]):
        raise ValueError("Customer IDs and split IDs do not match.")

    if not customers["DEFAULT"].isin([0, 1]).all():
        raise ValueError("DEFAULT must contain only 0 and 1.")

    if not assignments["split"].isin(["train", "test"]).all():
        raise ValueError("Split labels must be train or test.")

    if assignments["split"].value_counts().to_dict() != {
        "train": 24000,
        "test": 6000,
    }:
        raise ValueError("Expected 24,000 training and 6,000 test rows.")

    with sqlite3.connect(DATABASE) as connection:
        connection.execute("PRAGMA foreign_keys = ON")

        # Rebuild these project-owned tables when the script is rerun.
        connection.execute("DROP VIEW IF EXISTS development_customers")
        connection.execute("DROP TABLE IF EXISTS split_assignments")
        connection.execute("DROP TABLE IF EXISTS customers")

        # Store the cleaned customer records.
        customers.to_sql(
            "customers",
            connection,
            index=False,
            if_exists="fail",
        )

        connection.execute(
            "CREATE UNIQUE INDEX customer_id_unique ON customers (ID)"
        )

        # Link each split assignment to its customer.
        connection.execute("""
            CREATE TABLE split_assignments (
                ID INTEGER PRIMARY KEY,
                split TEXT NOT NULL CHECK (split IN ('train', 'test')),
                FOREIGN KEY (ID) REFERENCES customers(ID)
            )
        """)

        connection.executemany(
            "INSERT INTO split_assignments (ID, split) VALUES (?, ?)",
            [
                (int(customer_id), split)
                for customer_id, split
                in assignments[["ID", "split"]].itertuples(
                    index=False, name=None
                )
            ],
        )

        # Use this view for development analysis to exclude test customers.
        connection.execute("""
            CREATE VIEW development_customers AS
            SELECT c.*
            FROM customers AS c
            JOIN split_assignments AS s ON c.ID = s.ID
            WHERE s.split = 'train'
        """)

        split_summary = pd.read_sql_query("""
            SELECT split, COUNT(*) AS customers
            FROM split_assignments
            GROUP BY split
            ORDER BY split
        """, connection)

        development_summary = pd.read_sql_query("""
            SELECT
                COUNT(*) AS development_customers,
                SUM("DEFAULT") AS defaults,
                ROUND(100.0 * AVG("DEFAULT"), 2) AS default_rate_percent
            FROM development_customers
        """, connection)

        connection.commit()

    print(f"Database created: {DATABASE}")
    print("\nShared split:")
    print(split_summary.to_string(index=False))
    print("\nTraining data summary:")
    print(development_summary.to_string(index=False))


if __name__ == "__main__":
    main()
