import folium
import pandas as pd
from pathlib import Path

DATA = Path("data")
OUT = Path("figures")
OUT.mkdir(exist_ok=True)

# Coordinates for major Falcon 9 launch locations used in the capstone.
LAUNCH_SITES = {
    "Cape Canaveral": (28.5623, -80.5774),
    "Kennedy Space Center": (28.6084, -80.6043),
    "Vandenberg": (34.6321, -120.6108),
    "Starbase": (25.9972, -97.1561),
}

def main():
    m = folium.Map(location=[30, -100], zoom_start=4)

    for name, (lat, lon) in LAUNCH_SITES.items():
        folium.Marker(
            [lat, lon],
            popup=name,
            tooltip=name
        ).add_to(m)

    m.save(OUT / "spacex_launch_sites.html")
    print(f"Map saved to {OUT / 'spacex_launch_sites.html'}")

if __name__ == "__main__":
    main()
