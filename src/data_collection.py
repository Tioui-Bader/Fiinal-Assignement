import requests
import pandas as pd
from pathlib import Path

OUT = Path("data")
OUT.mkdir(exist_ok=True)

URL = "https://api.spacexdata.com/v4/launches"

def main():
    response = requests.get(URL, timeout=30)
    response.raise_for_status()
    launches = response.json()

    rows = []
    for launch in launches:
        rocket = launch.get("rocket")
        success = launch.get("success")
        rows.append({
            "flight_number": launch.get("flight_number"),
            "name": launch.get("name"),
            "date_utc": launch.get("date_utc"),
            "success": success,
            "rocket_id": rocket,
            "launchpad_id": launch.get("launchpad"),
            "payload_ids": launch.get("payloads"),
            "orbit": None,
        })

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "spacex_launches_raw.csv", index=False)
    print(f"Saved {len(df)} launches to {OUT / 'spacex_launches_raw.csv'}")

if __name__ == "__main__":
    main()
