"""Download MISO hourly real-time prices for Merom, keeping only the nodes we need.

MISO publishes one file per day with every node; older months come as one zip per month.
All times are Eastern Standard Time, the same clock as the EPA data.
"""

import io
import zipfile
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import requests

from fetch_data import DATA_FOLDER, TEST_QUARTERS, TRAIN_QUARTERS

MISO_URL = "https://docs.misoenergy.org/marketreports"
NODES = ["HE.MEROM1", "HE.MEROM2", "INDIANA.HUB"]
PRICE_FOLDER = DATA_FOLDER / "raw" / "miso"


def get_file(name):
    """Return a file's bytes, or None if MISO doesn't have it."""
    response = requests.get(f"{MISO_URL}/{name}", timeout=120)
    if response.status_code == 404:
        return None
    response.raise_for_status()
    return response.content


def parse_day(content, day):
    """Turn one daily file into rows of (local_time, node, price)."""
    lines = content.decode("latin-1").splitlines()
    header_row = next(i for i, line in enumerate(lines) if line.startswith("Node,"))
    table = pd.read_csv(io.StringIO("\n".join(lines[header_row:])))
    table = table[table["Node"].isin(NODES) & (table["Value"] == "LMP")]
    long = table.melt(id_vars="Node", value_vars=[f"HE {h}" for h in range(1, 25)],
                      var_name="hour_ending", value_name="price")
    # "HE 1" is the hour from 00:00 to 01:00, which EPA calls hour 0.
    hour = long["hour_ending"].str.split().str[1].astype(int) - 1
    local_time = day + pd.to_timedelta(hour, unit="h")
    return pd.DataFrame({"local_time": local_time, "node": long["Node"], "price": long["price"]})


def download_month(month):
    days = pd.date_range(month.start_time, month.end_time.normalize(), freq="D")
    names = [f"{day:%Y%m%d}_rt_lmp_final.csv" for day in days]
    with ThreadPoolExecutor(max_workers=4) as pool:
        contents = list(pool.map(get_file, names))
    if any(content is None for content in contents):  # older month: use the zip
        archive = get_file(f"{month:%Y%m}_rt_lmp_final_csv.zip")
        if archive is None:
            raise RuntimeError(f"No complete price data for {month}")
        with zipfile.ZipFile(io.BytesIO(archive)) as zipped:
            inside = {member.split("/")[-1][:8]: member for member in zipped.namelist()}
            contents = [zipped.read(inside[f"{day:%Y%m%d}"]) for day in days]
    return pd.concat([parse_day(c, day) for c, day in zip(contents, days)], ignore_index=True)


def main():
    PRICE_FOLDER.mkdir(parents=True, exist_ok=True)
    for name, quarters in [("train", TRAIN_QUARTERS), ("test", TEST_QUARTERS)]:
        months = pd.period_range(quarters[0].start_time, quarters[-1].end_time, freq="M")
        paths = [PRICE_FOLDER / f"{month}.parquet" for month in months]
        for month, path in zip(months, paths):
            if not path.exists():  # a rerun only fetches what is missing
                download_month(month).to_parquet(path, index=False)
                print(month, "saved", flush=True)
        prices = pd.concat([pd.read_parquet(p) for p in paths], ignore_index=True)
        prices = prices.sort_values(["local_time", "node"], ignore_index=True)
        prices.to_parquet(DATA_FOLDER / f"{name}_prices.parquet", index=False)
        print(name, len(prices), "price rows")


if __name__ == "__main__":
    main()
