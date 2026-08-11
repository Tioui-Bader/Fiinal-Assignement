import json
from pathlib import Path

import pandas as pd


DATA = Path("data")
DATA.mkdir(exist_ok=True)


def _parse_list_field(val):
    """Parse a field that may be a JSON list, a Python-list-like string, or an actual list."""
    if pd.isna(val):
        return []
    if isinstance(val, list):
        return val
    if isinstance(val, (dict, int, float)):
        return [val]
    s = str(val).strip()
    if not s:
        return []
    try:
        parsed = json.loads(s)
        if isinstance(parsed, list):
            return parsed
        return [parsed]
    except Exception:
        # fallback: strip brackets and split
        if s.startswith("[") and s.endswith("]"):
            inner = s[1:-1].strip()
            if not inner:
                return []
            parts = [p.strip().strip('"').strip("'") for p in inner.split(",")]
            return [p for p in parts if p]
        return [s]


def _derive_landing_success(cores_field):
    """Derive first-stage landing success from the cores field.

    Returns 1, 0, or pd.NA when unknown.
    """
    cores = _parse_list_field(cores_field)
    if not cores:
        return pd.NA

    # Each core item may be a dict with keys like 'landing_success'
    for core in cores:
        if isinstance(core, dict):
            if "landing_success" in core and core.get("landing_success") is not None:
                return 1 if core.get("landing_success") else 0

    # If explicit landing_success not present, do not infer from 'launch success'
    return pd.NA


def main():
    # Look for known real raw sources in order of preference
    source_csv = DATA / "spacex_launches_raw.csv"
    source_json = DATA / "spacex_launches_raw.json"
    wiki_csv = DATA / "falcon9_wikipedia_raw.csv"

    if source_csv.exists():
        df = pd.read_csv(source_csv)
        source_used = source_csv
    elif source_json.exists():
        # load JSON as list of dicts
        df = pd.read_json(source_json)
        source_used = source_json
    elif wiki_csv.exists():
        df = pd.read_csv(wiki_csv)
        source_used = wiki_csv
    else:
        # No real raw data available locally and API may be down
        raise FileNotFoundError(
            "No local raw dataset found. Run src/data_collection.py (requires SpaceX API) or place a real raw dataset into data/."
        )

    print(f"Using raw source: {source_used}")
    # Basic cleaning and flexible column handling for multiple raw sources
    # --- date ---
    # Try to find a date column (common names: date_utc, Date and time (UTC), Date)
    date_col = None
    for c in df.columns:
        if "date" in str(c).lower():
            date_col = c
            break

    if date_col:
        # remove bracketed citations and excessive notes before parsing
        import re

        def _clean_date_text(x):
            try:
                s = str(x)
                s = re.sub(r"\[.*?\]", "", s)
                s = s.replace("\n", " ").strip()
                return s
            except Exception:
                return x

        df[date_col] = df[date_col].apply(_clean_date_text)
        df["date_utc"] = pd.to_datetime(df[date_col], errors="coerce")
    else:
        df["date_utc"] = pd.to_datetime(df.get("date_utc"), errors="coerce")

    df["year"] = df["date_utc"].dt.year
    df["month"] = df["date_utc"].dt.month

    # --- launch site / pad ---
    launch_site_col = None
    for c in df.columns:
        if "launch" in str(c).lower() and ("site" in str(c).lower() or "pad" in str(c).lower()):
            launch_site_col = c
            break
    if launch_site_col:
        df["launch_site"] = df[launch_site_col]

    # --- rocket id/name ---
    if "rocket_id" not in df.columns and "rocket" in df.columns:
        df["rocket_id"] = df["rocket"]

    # --- orbit ---
    if "orbit" not in df.columns:
        for c in df.columns:
            if "orbit" in str(c).lower():
                df["orbit"] = df[c]
                break

    # --- flight number mapping ---
    # map common flight number column names to `flight_number`
    for c in df.columns:
        if "flight" in str(c).lower() and "no" in str(c).lower():
            try:
                df["flight_number"] = pd.to_numeric(df[c], errors="coerce")
                break
            except Exception:
                pass

    # --- payload_count ---
    if "payload_ids" in df.columns:
        df["payload_count"] = df.get("payload_ids").apply(_parse_list_field).apply(len)
    else:
        # try to infer from payload description column
        payload_col = None
        for c in df.columns:
            if "payload" in str(c).lower():
                payload_col = c
                break

        def _infer_payload_count_from_text(text):
            try:
                s = str(text)
                # look for '21 satellites' or '24 Starlink' patterns
                import re

                m = re.search(r"(\d{1,4})\s*(?:satellit|payload|sat)", s, flags=re.I)
                if m:
                    return int(m.group(1))
                # fallback: 1 if non-empty
                if s.strip():
                    return 1
            except Exception:
                pass
            return 0

        if payload_col:
            df["payload_count"] = df[payload_col].apply(_infer_payload_count_from_text)
        else:
            df["payload_count"] = 0

    # --- payload_mass ---
    # map any payload mass-like column to `payload_mass`
    payload_mass_col = None
    for c in df.columns:
        if "payload" in str(c).lower() and "mass" in str(c).lower():
            payload_mass_col = c
            break
    if payload_mass_col:
        df["payload_mass"] = df[payload_mass_col]

    if "payload_mass" in df.columns:
        def _parse_mass(m):
            try:
                s = str(m)
                import re
                mnum = re.search(r"([0-9,.]+)\s*kg", s.replace('\xa0',' '), flags=re.I)
                if mnum:
                    num = mnum.group(1).replace(",", "")
                    return float(num)
                # try bare number
                num = re.search(r"([0-9,.]+)", s)
                if num:
                    return float(num.group(1).replace(",", ""))
            except Exception:
                pass
            return pd.NA

        df["payload_mass"] = df["payload_mass"].apply(_parse_mass)

    # --- landing_success derivation ---
    # Priority: 'cores' field (API style) -> 'Booster landing' (Wikipedia) -> leave NaN
    if "cores" in df.columns:
        df["landing_success"] = df.get("cores").apply(_derive_landing_success)
    else:
        # try to find wiki-style booster landing column
        booster_col = None
        for c in df.columns:
            if "booster" in str(c).lower() and "landing" in str(c).lower():
                booster_col = c
                break

        def _landing_from_booster_text(txt):
            if pd.isna(txt):
                return pd.NA
            s = str(txt).lower()
            if "success" in s:
                return 1
            if "fail" in s or "failure" in s or "destroy" in s or "no attempt" in s:
                return 0
            return pd.NA

        if booster_col:
            df["landing_success"] = df[booster_col].apply(_landing_from_booster_text)
        else:
            df["landing_success"] = pd.NA

    # Keep rows with essential identifiers
    df = df.drop_duplicates()
    df = df.dropna(subset=["date_utc"], how="any")

    # Save cleaned dataset only if there are rows
    out_file = DATA / "spacex_clean.csv"
    if len(df) == 0:
        print("No rows after wrangling. Not writing spacex_clean.csv")
        return

    df.to_csv(out_file, index=False)

    # Print summary for user
    print(f"Saved cleaned dataset: {out_file}")
    print(f"Rows: {len(df)}")
    print(f"Columns: {len(df.columns)}")
    print("Columns list:", df.columns.tolist())
    print("Target (landing_success) value counts:")
    print(df["landing_success"].value_counts(dropna=False))


if __name__ == "__main__":
    main()
