"""Shortfall-cost signal: what would it cost Hallador to replace the power Merom did not make?

For each quarter, using only information available before that quarter's results:
  committed MW = contracted MWh in the latest forward sales table / hours it covers
                 (the older version used the previous quarter's MWh sold)
  net MW       = EPA gross MW x (previous quarter's reported / EPA generation)
  shortfall    = max(0, committed MW - net MW), hour by hour
  signal       = sum of shortfall x real-time price at Merom
  prediction   = a x signal, where a is fitted on earlier quarters only

Run `python signal_model.py` for the training quarters.
"""

import pandas as pd

from fetch_data import DATA_FOLDER

PRICE_NODE = "HE.MEROM1"
EPA_POSTING_DELAY = pd.Timedelta(days=45)  # assumed: when a quarter's data is usable


def load_hourly(split):
    """One row per hour: plant gross MWh (both units) and the Merom price."""
    units = pd.read_parquet(DATA_FOLDER / f"{split}_hourly.parquet")
    units["gross_mwh"] = units["gross_load_mw"].fillna(0) * units["operating_time_hours"]
    plant = units.groupby(["local_time", "quarter"], as_index=False)["gross_mwh"].sum()
    prices = pd.read_parquet(DATA_FOLDER / f"{split}_prices.parquet")
    prices = prices.loc[prices["node"] == PRICE_NODE, ["local_time", "price"]]
    merged = plant.merge(prices, on="local_time", how="left", validate="one_to_one")
    if merged["price"].isna().any():
        raise ValueError(f"{split}: some hours have no price")
    return merged


def shortfall(hours, committed_mw, net_to_gross):
    """Missing MWh and what it would cost to buy them, for one quarter."""
    missing_mwh = (committed_mw - hours["gross_mwh"] * net_to_gross).clip(lower=0)
    return missing_mwh.sum(), (missing_mwh * hours["price"]).sum()


def committed_from_forward_sales():
    """Average MW Hallador said it had already sold, per quarter."""
    table = pd.read_csv(DATA_FOLDER.parent / "forward_sales.csv", index_col="quarter",
                        parse_dates=["period_start", "period_end"])
    hours = ((table["period_end"] - table["period_start"]).dt.days + 1) * 24
    return table["contracted_mwh_m"] * 1e6 / hours


def committed_from_previous_sales(reported):
    """Average MW Hallador actually sold in the quarter before."""
    quarters = pd.PeriodIndex(reported.index, freq="Q")
    hours = ((quarters.end_time.normalize() - quarters.start_time).days + 1) * 24
    sold_mw = reported["sold_mwh_k"] * 1000 / hours
    return pd.Series(sold_mw.values, index=(quarters + 1).astype(str)).dropna()


def build_signal(hourly, reported, committed):
    """One row per quarter that has a previous reported quarter to learn from."""
    epa_gross_k = hourly.groupby("quarter")["gross_mwh"].sum() / 1000
    rows = []
    for quarter, hours in hourly.groupby("quarter"):
        previous = str(pd.Period(quarter, freq="Q") - 1)
        if quarter not in committed.index or pd.isna(reported["generated_mwh_k"].get(previous)):
            continue
        committed_mw = committed[quarter]
        net_to_gross = reported.at[previous, "generated_mwh_k"] / epa_gross_k[previous]
        missing_mwh, cost = shortfall(hours, committed_mw, net_to_gross)
        usable_date = pd.Period(quarter, freq="Q").end_time.normalize() + EPA_POSTING_DELAY
        rows.append({
            "quarter": quarter,
            "committed_mw": committed_mw,
            "availability_shortfall_mwh_k": missing_mwh / 1000,
            "shortfall_cost_usd_k": cost / 1000,
            "purchased_mwh_k": reported.at[quarter, "purchased_mwh_k"],
            "actual_cost_usd_k": reported.at[quarter, "purchased_cost_usd_k"],
            "days_of_lead": (reported.at[quarter, "earnings_date"] - usable_date).days,
        })
    return pd.DataFrame(rows).set_index("quarter")


def fit_slope(past):
    """Least squares through the origin: actual cost = a x shortfall cost."""
    signal = past["shortfall_cost_usd_k"]
    return (signal * past["actual_cost_usd_k"]).sum() / (signal**2).sum()


def add_predictions(table, fit_from):
    """Predict each quarter from earlier quarters only (expanding window)."""
    predictions = {}
    for quarter in table.index:
        past = table[(table.index >= fit_from) & (table.index < quarter)]
        if len(past):
            predictions[quarter] = fit_slope(past) * table.at[quarter, "shortfall_cost_usd_k"]
    return pd.Series(predictions, dtype=float)


def main():
    reported = pd.read_csv(DATA_FOLDER.parent / "hallador_reported.csv",
                           parse_dates=["earnings_date"]).set_index("quarter")
    hourly = load_hourly("train")
    versions = {"forward_sales": committed_from_forward_sales(),
                "previous_sales": committed_from_previous_sales(reported)}
    for name, committed in versions.items():
        table = build_signal(hourly, reported, committed)
        # 2023 reported zero purchases, so only 2024 can teach the size of `a`.
        table["predicted"] = add_predictions(table, fit_from="2024Q1")
        table["naive_last_quarter"] = reported["purchased_cost_usd_k"].shift(1)
        print(f"\n=== committed volume from {name} ===")
        print(table.round(0).to_string())
        scored = table.dropna(subset=["predicted"])
        for column in ["predicted", "naive_last_quarter"]:
            error = (scored[column] - scored["actual_cost_usd_k"]).abs().mean()
            print(f"{column:20s} mean absolute error ${error:,.0f}k over {len(scored)} quarters")
        in_2024 = table[table.index >= "2024Q1"]
        for column, target in [("shortfall_cost_usd_k", "actual_cost_usd_k"),
                               ("availability_shortfall_mwh_k", "purchased_mwh_k")]:
            print(f"2024 correlation, {column} vs {target}: {in_2024[column].corr(in_2024[target]):.2f}")
        table.to_csv(DATA_FOLDER / "results" / f"signal_train_{name}.csv")


if __name__ == "__main__":
    main()
