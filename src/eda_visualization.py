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

    # Success distribution
    success = df["landing_success"].value_counts().sort_index()
    success.index = ["Failure/Unknown", "Success"]
    success.plot(kind="bar", figsize=(7, 5))
    plt.title("Launch Success Distribution")
    plt.ylabel("Number of Launches")
    plt.tight_layout()
    plt.savefig(FIG / "success_distribution.png")
    plt.close()

    print("EDA figures saved in figures/")

if __name__ == "__main__":
    main()
