"""Get hourly data for Merom (Hallador's plant) and split it into train and test quarters.

Source: PUDL (Catalyst Cooperative), a free public copy of EPA CAMPD. No API key needed.
"""

from pathlib import Path

import pandas as pd
import pyarrow.dataset as ds
from pyarrow import fs

PUDL_FILE = "pudl.catalyst.coop/stable/core_epacems__hourly_emissions.parquet"
MEROM_PLANT_ID = 6213
EPA_UTC_OFFSET = pd.Timedelta(hours=5)  # EPA uses Indiana standard time all year

DATA_FOLDER = Path(__file__).parent / "data"
RAW_FILE = DATA_FOLDER / "raw" / "merom_pudl.parquet"

TRAIN_QUARTERS = pd.period_range("2022Q4", "2024Q4", freq="Q")  # 9 quarters
TEST_QUARTERS = pd.period_range("2025Q1", "2026Q3", freq="Q")  # 7 quarters


def download_merom():
    """Read only Merom's rows from the big public file (all US plants)."""
    s3 = fs.S3FileSystem(anonymous=True, region="us-west-2")
    dataset = ds.dataset(PUDL_FILE, filesystem=s3, format="parquet")
    only_merom = (
        (ds.field("state") == "IN")
        & (ds.field("year") >= 2022)
        & (ds.field("plant_id_eia") == MEROM_PLANT_ID)
    )
    return dataset.to_table(filter=only_merom).to_pandas()


def add_local_time(hourly):
    """Add the plant's local hour and quarter, so quarters match company reports."""
    local_time = hourly["operating_datetime_utc"] - EPA_UTC_OFFSET
    return hourly.assign(local_time=local_time, quarter=local_time.dt.to_period("Q").astype(str))


def select_quarters(hourly, quarters):
    chosen = hourly[hourly["quarter"].isin(quarters.astype(str))]
    return chosen.sort_values(["local_time", "emissions_unit_id_epa"], ignore_index=True)


def main():
    if not RAW_FILE.exists():  # delete the file to fetch a newer release
        RAW_FILE.parent.mkdir(parents=True, exist_ok=True)
        download_merom().to_parquet(RAW_FILE, index=False)
    hourly = add_local_time(pd.read_parquet(RAW_FILE))
    for name, quarters in [("train", TRAIN_QUARTERS), ("test", TEST_QUARTERS)]:
        split = select_quarters(hourly, quarters)
        split.to_parquet(DATA_FOLDER / f"{name}_hourly.parquet", index=False)
        print(name, split["quarter"].nunique(), "quarters,", len(split), "rows")


if __name__ == "__main__":
    main()
