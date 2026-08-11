import sqlite3
import pandas as pd
from pathlib import Path

DATA = Path("data")

def main():
    df = pd.read_csv(DATA / "spacex_clean.csv")

    db = sqlite3.connect(DATA / "spacex.db")
    df.to_sql("spacex", db, if_exists="replace", index=False)

    queries = {
        "launches_by_year": """
            SELECT year, COUNT(*) AS total_launches
            FROM spacex
            GROUP BY year
            ORDER BY year;
        """,
        "success_rate": """
            SELECT landing_success,
                   COUNT(*) AS launches
            FROM spacex
            GROUP BY landing_success;
        """,
        "launches_by_rocket": """
            SELECT rocket_id, COUNT(*) AS total_launches
            FROM spacex
            GROUP BY rocket_id
            ORDER BY total_launches DESC;
        """
    }

    for name, query in queries.items():
        result = pd.read_sql_query(query, db)
        result.to_csv(DATA / f"sql_{name}.csv", index=False)
        print(f"\n{name}\n", result.head())

    db.close()

if __name__ == "__main__":
    main()
