"""Live check for Q4 2026. Run it once a day until it has made its prediction.

Each run logs whether EPA has posted the quarter. The first time the data is complete, it
records the prediction using live_q4_2026/frozen_rule.json and never overwrites it.
Uses your key from .env if there is one, otherwise EPA's public demo key (10 a day).
"""

import json
import os
from pathlib import Path

import pandas as pd
import requests

from fetch_live import ENV_FILE, download_quarter, read_api_key
from fetch_prices import download_month
from signal_model import shortfall

FOLDER = Path(__file__).parent / "live_q4_2026"
LOG_FILE = FOLDER / "checks.csv"
PREDICTION_FILE = FOLDER / "prediction.json"
QUARTER = pd.Period("2026Q4", freq="Q")
ALL_UNIT_HOURS = 92 * 24 * 2  # days in Q4 x hours x two units


def log(status, rows=0):
    """Append one line, so we know the first day the data appeared."""
    line = pd.DataFrame([{"checked_at": pd.Timestamp.now().floor("s"), "status": status, "rows": rows}])
    line.to_csv(LOG_FILE, mode="a", header=not LOG_FILE.exists(), index=False)
    print(status, f"({rows} of {ALL_UNIT_HOURS} unit-hours)")


def plant_hours(epa_rows, prices, node):
    """Turn EPA API rows and MISO prices into one row per hour: gross_mwh and price."""
    local_time = pd.to_datetime(epa_rows["date"]) + pd.to_timedelta(epa_rows["hour"].astype(int), unit="h")
    gross_mwh = epa_rows["grossLoad"].astype(float).fillna(0) * epa_rows["opTime"].astype(float).fillna(0)
    plant = gross_mwh.groupby(local_time).sum().rename("gross_mwh")
    price = prices[prices["node"] == node].set_index("local_time")["price"]
    hours = pd.concat([plant, price.reindex(plant.index)], axis=1)
    if hours["price"].isna().any():
        raise ValueError("some hours have no price")
    return hours


def predict(hours, rule):
    missing_mwh, cost = shortfall(hours, rule["committed_mw"], rule["net_to_gross"])
    return {
        "predicted_on": str(pd.Timestamp.now().floor("s")),
        "missing_mwh_k": round(missing_mwh / 1000, 1),
        "shortfall_cost_usd_k": round(cost / 1000),
        "predicted_purchased_cost_usd_k": round(rule["slope_a"] * cost / 1000),
    }


def main():
    FOLDER.mkdir(exist_ok=True)
    if PREDICTION_FILE.exists():
        print("Prediction already recorded:\n" + PREDICTION_FILE.read_text())
        return
    has_key = os.environ.get("CAMPD_API_KEY") or ENV_FILE.exists()
    try:
        epa_rows = download_quarter(QUARTER, read_api_key() if has_key else "DEMO_KEY")
    except requests.RequestException as error:
        status = getattr(error.response, "status_code", "no connection")
        log(f"check failed: {status}")
        return
    if len(epa_rows) < ALL_UNIT_HOURS:
        log("not complete yet", len(epa_rows))
        return
    log("complete", len(epa_rows))
    epa_rows.to_parquet(FOLDER / "epa_q4_as_first_seen.parquet", index=False)
    months = pd.period_range(QUARTER.start_time, QUARTER.end_time, freq="M")
    prices = pd.concat([download_month(month) for month in months], ignore_index=True)
    rule = json.loads((FOLDER / "frozen_rule.json").read_text())
    prediction = predict(plant_hours(epa_rows, prices, rule["price_node"]), rule)
    PREDICTION_FILE.write_text(json.dumps(prediction, indent=2))
    print("PREDICTION RECORDED:\n" + PREDICTION_FILE.read_text())


if __name__ == "__main__":
    main()
