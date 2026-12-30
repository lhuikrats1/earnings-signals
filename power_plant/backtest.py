"""Trade HNRG around earnings using the signal. Rule fixed before any price was loaded.

RULE  predicted cost > last quarter's actual cost -> SHORT (bad news coming), else LONG.
      Enter at the close 3 trading days before the release date.
      Exit at the close 1 trading day after it.
      Cost: 1% per round trip (small cap: spread, slippage, borrowing).

"realistic": only quarters where EPA data (45 days after quarter end) was out before entry.
"optimistic": pretends the data was always there in time. NOT achievable as far as we know.
"""

import pandas as pd
import requests

from fetch_data import DATA_FOLDER

DAYS_BEFORE, DAYS_AFTER = 3, 1
ROUND_TRIP_COST = 0.01
PRICE_FILE = DATA_FOLDER / "raw" / "stock_prices.parquet"


def download_closes(ticker):
    """Daily closes adjusted for splits and dividends, from Yahoo Finance."""
    response = requests.get(
        f"https://query1.finance.yahoo.com/v8/finance/chart/{ticker}",
        params={"range": "5y", "interval": "1d"}, headers={"User-Agent": "Mozilla/5.0"}, timeout=60)
    response.raise_for_status()
    result = response.json()["chart"]["result"][0]
    dates = pd.to_datetime(result["timestamp"], unit="s").normalize()
    return pd.Series(result["indicators"]["adjclose"][0]["adjclose"], index=dates, name=ticker).dropna()


def window(closes, release_date):
    """(entry day, stock return, QQQ return) for one earnings release."""
    release = closes.index.searchsorted(release_date)  # first trading day on/after the release
    entry, leave = closes.index[release - DAYS_BEFORE], closes.index[release + DAYS_AFTER]
    change = closes.loc[leave] / closes.loc[entry] - 1
    return entry, change["HNRG"], change["QQQ"]


def summarise(name, trades):
    returns = trades["net_return"]
    print(f"\n--- {name}: {len(returns)} trades")
    if len(returns) < 2:
        print(f"total {returns.sum():+.1%}. Sharpe cannot be computed from fewer than 2 trades.")
        return
    sharpe = returns.mean() / returns.std() * 4**0.5  # 4 releases a year
    error = 4**0.5 / len(returns) ** 0.5  # rough standard error of that Sharpe
    print(f"mean {returns.mean():+.1%} per trade, {int((returns > 0).sum())} winners, "
          f"compounded {(1 + returns).prod() - 1:+.1%}")
    print(f"annualised Sharpe {sharpe:.2f}, give or take about {2 * error:.1f} (95%)")


def main():
    signal = pd.read_csv(DATA_FOLDER / "results" / "signal_test.csv", index_col=0)
    reported = pd.read_csv(DATA_FOLDER.parent / "hallador_reported.csv",
                           parse_dates=["earnings_date"], index_col="quarter")
    closes = pd.concat([download_closes("HNRG"), download_closes("QQQ")], axis=1).dropna()
    closes.to_parquet(PRICE_FILE)

    rows = []
    for quarter, row in signal.dropna(subset=["predicted"]).iterrows():
        entry, stock, qqq = window(closes, reported.at[quarter, "earnings_date"])
        usable = pd.Period(quarter, freq="Q").end_time.normalize() + pd.Timedelta(days=45)
        side = -1 if row["predicted"] > row["last_quarter"] else 1
        rows.append({"quarter": quarter, "side": "short" if side < 0 else "long",
                     "data_in_time": usable < entry, "stock_return": stock, "qqq_return": qqq,
                     "net_return": side * stock - ROUND_TRIP_COST,
                     "always_short": -stock - ROUND_TRIP_COST})
    trades = pd.DataFrame(rows).set_index("quarter")
    print(trades.round(3).to_string())

    test = trades[trades.index >= "2025Q1"]
    summarise("realistic, all quarters with a prediction", trades[trades["data_in_time"]])
    summarise("optimistic, test quarters", test)
    summarise("benchmark: always short, test quarters", test.assign(net_return=test["always_short"]))
    summarise("benchmark: hold QQQ in the same windows", test.assign(net_return=test["qqq_return"]))
    trades.to_csv(DATA_FOLDER / "results" / "backtest.csv")


if __name__ == "__main__":
    main()
