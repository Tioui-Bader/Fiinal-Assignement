import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

DATA = Path("data")
FIG = Path("figures")
FIG.mkdir(exist_ok=True)


def main():
    df = pd.read_csv(DATA / "spacex_clean.csv")
    df["date_utc"] = pd.to_datetime(df["date_utc"], errors="coerce")

    # Launches by year
    yearly = df.groupby("year").size()
    yearly.plot(kind="bar", figsize=(10, 5))
    plt.title("SpaceX Launches by Year")
    plt.xlabel("Year")
    plt.ylabel("Number of Launches")
    plt.tight_layout()
    plt.savefig(FIG / "launches_by_year.png")
    plt.close()

    # Success distribution - handle missing/unknown values
    if "landing_success" in df.columns:
        counts = df["landing_success"].value_counts(dropna=False).sort_index()
        labels = []
        values = []
        for idx, val in counts.items():
            if pd.isna(idx):
                labels.append("Unknown")
            elif idx == 0:
                labels.append("Failure")
            elif idx == 1:
                labels.append("Success")
            else:
                labels.append(str(idx))
            values.append(val)

        plt.figure(figsize=(7, 5))
        plt.bar(labels, values)
        plt.title("Landing Success Distribution (first-stage)")
        plt.ylabel("Number of Launches")
        plt.tight_layout()
        plt.savefig(FIG / "success_distribution.png")
        plt.close()

    print("EDA figures saved in figures/")


if __name__ == "__main__":
    main()
