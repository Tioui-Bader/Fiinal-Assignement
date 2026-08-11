import json
import time
from pathlib import Path

import pandas as pd
import requests


OUT = Path("data")
OUT.mkdir(exist_ok=True)

URL = "https://api.spacexdata.com/v4/launches"


def fetch_launches(retries: int = 3, backoff: float = 1.0):
    """Fetch launches from SpaceX API with simple retry/backoff."""
    last_exc = None
    for attempt in range(1, retries + 1):
        try:
            resp = requests.get(URL, timeout=30)
            resp.raise_for_status()
            return resp.json()
        except Exception as exc:  # keep broad to surface network errors
            last_exc = exc
            if attempt < retries:
                time.sleep(backoff * attempt)
            else:
                raise


def main():
    try:
        launches = fetch_launches()

        # Save raw JSON for inspection
        raw_file = OUT / "spacex_launches_raw.json"
        raw_file.write_text(json.dumps(launches, indent=2), encoding="utf-8")

        rows = []
        for launch in launches:
            rows.append(
                {
                    "flight_number": launch.get("flight_number"),
                    "name": launch.get("name"),
                    "date_utc": launch.get("date_utc"),
                    "launch_success": launch.get("success"),
                    "rocket_id": launch.get("rocket"),
                    "launchpad_id": launch.get("launchpad"),
                    # keep payload ids and cores as JSON strings so wrangling can parse them
                    "payload_ids": json.dumps(launch.get("payloads", [])),
                    "cores": json.dumps(launch.get("cores", [])),
                    # orbit is available via payload objects; leave None for now
                    "orbit": None,
                }
            )

        df = pd.DataFrame(rows)
        csv_file = OUT / "spacex_launches_raw.csv"
        df.to_csv(csv_file, index=False)
        print(f"Number of launches collected: {len(df)}")
        print("Source: SpaceX API - https://api.spacexdata.com/v4/launches")
        print(f"Raw JSON saved: {raw_file}")
        print(f"Raw CSV saved: {csv_file}")

    except Exception as exc:
        # Provide a helpful message and list potential local fallbacks
        print("\nERROR: Failed to fetch launches from SpaceX API.")
        print(f"Reason: {exc}")
        print("\nNo data was written. Looking for local fallback raw files in data/...")
        found = []
        for candidate in (OUT / "spacex_launches_raw.json", OUT / "spacex_launches_raw.csv", OUT / "falcon9_wikipedia_raw.csv"):
            if candidate.exists():
                found.append(candidate)
        if found:
            print("Found local raw files:")
            for f in found:
                print(f" - {f}")
            print("You can run src/data_wrangling.py to process available local raw data.")
        else:
            print("No local raw files found. To proceed you must either:")
            print(" - fix network/API access and re-run this script, or")
            print(" - place a real raw dataset (spacex_launches_raw.json or .csv) into the data/ folder.")
        # exit non-zero so calling processes know collection failed
        raise


if __name__ == "__main__":
    main()
