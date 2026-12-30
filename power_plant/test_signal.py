"""One-time out-of-sample test of the forward-sales signal. Rule fixed before the first run.

PASS: in at least 5 of the 7 test quarters, the signal (shortfall cost) moves the same way
year on year as Hallador's actual purchased-power cost.
Also reported, not part of pass/fail: dollar predictions against two naive baselines.
"""

import numpy as np
import pandas as pd

from fetch_data import DATA_FOLDER, TEST_QUARTERS
from signal_model import add_predictions, build_signal, committed_from_forward_sales, load_hourly

PASS_MARK = 5


def main():
    reported = pd.read_csv(DATA_FOLDER.parent / "hallador_reported.csv",
                           parse_dates=["earnings_date"]).set_index("quarter")
    hourly = pd.concat([load_hourly("train"), load_hourly("test")], ignore_index=True)
    table = build_signal(hourly, reported, committed_from_forward_sales())
    table["predicted"] = add_predictions(table, fit_from="2024Q1")  # earlier quarters only
    table["last_quarter"] = reported["purchased_cost_usd_k"].shift(1)
    table["year_earlier"] = reported["purchased_cost_usd_k"].shift(4)

    signal_change = table["shortfall_cost_usd_k"] - table["shortfall_cost_usd_k"].shift(4)
    actual_change = table["actual_cost_usd_k"] - table["year_earlier"]
    table["direction_right"] = np.sign(signal_change) == np.sign(actual_change)

    test = table.loc[TEST_QUARTERS.astype(str)]
    print(test.round(0).to_string())
    hits = int(test["direction_right"].sum())
    print(f"\nDirection right: {hits} of {len(test)} -> {'PASS' if hits >= PASS_MARK else 'FAIL'}")
    rose = int((actual_change.loc[test.index] > 0).sum())
    print(f"Guessing 'cost rose' every quarter would score {rose} of {len(test)}")
    for column in ["predicted", "last_quarter", "year_earlier"]:
        error = (test[column] - test["actual_cost_usd_k"]).abs().mean()
        print(f"{column:13s} mean absolute error ${error:,.0f}k")
    print("correlation, signal vs actual cost:",
          round(test["shortfall_cost_usd_k"].corr(test["actual_cost_usd_k"]), 2))
    table.to_csv(DATA_FOLDER / "results" / "signal_test.csv")


if __name__ == "__main__":
    main()
