import pandas as pd
import requests
from bs4 import BeautifulSoup
from pathlib import Path

OUT = Path("data")
OUT.mkdir(exist_ok=True)

URL = "https://en.wikipedia.org/wiki/List_of_Falcon_9_and_Falcon_Heavy_launches"

def main():
    html = requests.get(
        URL,
        timeout=30,
        headers={"User-Agent": "Mozilla/5.0"}
    ).text

    soup = BeautifulSoup(html, "html.parser")
    tables = soup.find_all("table", class_="wikitable")

    frames = []
    for table in tables:
        try:
            frames.append(pd.read_html(str(table))[0])
        except ValueError:
            pass

    if not frames:
        raise RuntimeError("No Wikipedia tables could be read.")

    df = pd.concat(frames, ignore_index=True)
    df.to_csv(OUT / "falcon9_wikipedia_raw.csv", index=False)

    print(f"Scraped {len(df)} rows.")
    print(f"Saved to {OUT / 'falcon9_wikipedia_raw.csv'}")

if __name__ == "__main__":
    main()
