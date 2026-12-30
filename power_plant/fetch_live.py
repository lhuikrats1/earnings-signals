"""Ask EPA's official API for one quarter, using your own free key from .env.

Usage: python fetch_live.py 2026Q4
Get a key: https://www.epa.gov/power-sector/cam-api-portal  then put it in .env
"""

import os
import sys
from pathlib import Path

import pandas as pd
import requests

from fetch_data import DATA_FOLDER, MEROM_PLANT_ID

API_URL = "https://api.epa.gov/easey/streaming-services/emissions/apportioned/hourly"
ENV_FILE = Path(__file__).parent / ".env"
LIVE_FOLDER = DATA_FOLDER / "raw" / "epa_live"


def read_api_key():
    """Take CAMPD_API_KEY from the environment, or else from the .env file."""
    if os.environ.get("CAMPD_API_KEY"):
        return os.environ["CAMPD_API_KEY"]
    if ENV_FILE.exists():
        for line in ENV_FILE.read_text().splitlines():
            name, _, value = line.partition("=")
            if name.strip() == "CAMPD_API_KEY" and value.strip():
                return value.strip().strip("\"'")
    sys.exit("No key: copy .env.example to .env and paste your key after CAMPD_API_KEY=")


def download_quarter(quarter, api_key):
    params = {
        "facilityId": MEROM_PLANT_ID,
        "beginDate": quarter.start_time.strftime("%Y-%m-%d"),
        "endDate": quarter.end_time.strftime("%Y-%m-%d"),
    }
    # The key goes in a header, so it never appears in a URL or an error message.
    response = requests.get(API_URL, params=params, headers={"X-Api-Key": api_key}, timeout=300)
    response.raise_for_status()
    return pd.DataFrame(response.json())


def main():
    if len(sys.argv) != 2:
        sys.exit("Usage: python fetch_live.py 2026Q4")
    quarter = pd.Period(sys.argv[1], freq="Q")
    hourly = download_quarter(quarter, read_api_key())
    if hourly.empty:
        print(quarter, "has no data posted yet")
        return
    LIVE_FOLDER.mkdir(parents=True, exist_ok=True)
    # The download date is in the name: it records when the data was actually available.
    path = LIVE_FOLDER / f"merom_{quarter}_fetched_{pd.Timestamp.today():%Y-%m-%d}.parquet"
    hourly.to_parquet(path, index=False)
    print(len(hourly), "rows saved to", path.name, "- last day:", hourly["date"].max())


if __name__ == "__main__":
    main()
