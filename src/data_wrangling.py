import pandas as pd
import numpy as np
from pathlib import Path

DATA = Path("data")
DATA.mkdir(exist_ok=True)

def main():
    source = DATA / "spacex_launches_raw.csv"

    if not source.exists():
        raise FileNotFoundError(
            "Run src/data_collection.py first."
        )

    df = pd.read_csv(source)

    # Basic cleaning
    df["date_utc"] = pd.to_datetime(df["date_utc"], errors="coerce")
    df["year"] = df["date_utc"].dt.year
    df["month"] = df["date_utc"].dt.month

    # Target: 1 = successful launch, 0 = unsuccessful/unknown
    df["landing_success"] = df["success"].fillna(False).astype(int)

    # Useful derived fields
    df["payload_count"] = df["payload_ids"].fillna("[]").apply(
        lambda x: len(x.strip("[]").split(",")) if x.strip("[]") else 0
    )

    df = df.drop_duplicates()
    df = df.dropna(subset=["flight_number", "date_utc"])

    df.to_csv(DATA / "spacex_clean.csv", index=False)
    print(df.head())
    print(f"Saved cleaned dataset: {DATA / 'spacex_clean.csv'}")

if __name__ == "__main__":
    main()
