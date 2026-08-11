import json
import requests
import folium
import pandas as pd
from pathlib import Path

DATA = Path("data")
OUT = Path("figures")
OUT.mkdir(exist_ok=True)

# Fallback approximate coordinates used only when real coords are unavailable
LAUNCH_SITES = {
    "Cape Canaveral": (28.5623, -80.5774),
    "Kennedy Space Center": (28.6084, -80.6043),
    "Vandenberg": (34.6321, -120.6108),
    "Starbase": (25.9972, -97.1561),
}


def _load_launchpad_coords():
    """Try to load launchpad coordinates from data files or the SpaceX API.

    Returns a dict mapping launchpad_id -> (lat, lon, name)
    """
    coords = {}
    # check for a local JSON or CSV file first
    json_file = DATA / "spacex_launchpads.json"
    csv_file = DATA / "launchpads.csv"
    if json_file.exists():
        try:
            data = json.loads(json_file.read_text(encoding="utf-8"))
            for item in data:
                pid = item.get("id") or item.get("launchpad_id")
                lat = item.get("latitude") or item.get("lat")
                lon = item.get("longitude") or item.get("lon")
                name = item.get("name") or item.get("full_name")
                if pid and lat and lon:
                    coords[pid] = (lat, lon, name)
        except Exception:
            pass
    elif csv_file.exists():
        try:
            df = pd.read_csv(csv_file)
            for _, r in df.iterrows():
                pid = r.get("id") or r.get("launchpad_id")
                lat = r.get("latitude") or r.get("lat")
                lon = r.get("longitude") or r.get("lon")
                name = r.get("name")
                if pid and lat and lon:
                    coords[pid] = (lat, lon, name)
        except Exception:
            pass
    else:
        # Try the SpaceX API as a last resort
        try:
            resp = requests.get("https://api.spacexdata.com/v4/launchpads", timeout=15)
            resp.raise_for_status()
            pads = resp.json()
            for p in pads:
                pid = p.get("id")
                lat = p.get("latitude")
                lon = p.get("longitude")
                name = p.get("name") or p.get("full_name")
                if pid and lat and lon:
                    coords[pid] = (lat, lon, name)
        except Exception:
            # network unavailable or API error; fall back to defaults
            pass

    return coords


def main():
    # Attempt to load real coordinates
    coords = _load_launchpad_coords()

    # Build the map
    m = folium.Map(location=[30, -100], zoom_start=4)

    if coords:
        for pid, (lat, lon, name) in coords.items():
            folium.Marker([lat, lon], popup=f"{name} ({pid})", tooltip=name).add_to(m)
    else:
        # Fall back to approximate named sites
        for name, (lat, lon) in LAUNCH_SITES.items():
            folium.Marker([lat, lon], popup=name, tooltip=name).add_to(m)

    out_path = OUT / "spacex_launch_sites.html"
    m.save(out_path)
    print(f"Map saved to {out_path}")


if __name__ == "__main__":
    main()
