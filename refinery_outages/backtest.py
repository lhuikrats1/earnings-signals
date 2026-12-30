"""Do refiner stocks lag other refiners after a serious outage?

RULE (fixed before any price was loaded):
  * on the trade date's close, short the stock and buy an equal mix of the other refiners
  * hold 60 trading days (the academic study found about three months of drift)
  * cost per round trip, both legs together: 0.3% for VLO/MPC/PSX, 0.8% for DK
TRAIN = trade dates 2013-2020, TEST = 2021 onwards. No parameter is fitted.
PASS (test): the average event beats zero after costs AND the t-statistic is at least 2.

Usage: python backtest.py
"""

import pandas as pd
import requests

from events import DATA_FOLDER, load_reports, serious_outages

REFINERS = ["VLO", "MPC", "PSX", "PBF", "DK"]
HOLD_DAYS = 60
EXTRA_HORIZONS = [5, 20]  # shown for information, not part of pass/fail
COST = {"VLO": 0.003, "MPC": 0.003, "PSX": 0.003, "DK": 0.008}
PRICE_FILE = DATA_FOLDER / "raw" / "stock_prices.parquet"
SPLIT_DATE = pd.Timestamp("2021-01-01")


def download_closes(ticker):
    """Daily closes adjusted for splits and dividends, from Yahoo Finance."""
    response = requests.get(
        f"https://query1.finance.yahoo.com/v8/finance/chart/{ticker}",
        params={"period1": int(pd.Timestamp("2012-06-01").timestamp()),
                "period2": int(pd.Timestamp.now().timestamp()), "interval": "1d"},
        headers={"User-Agent": "Mozilla/5.0"}, timeout=60)
    response.raise_for_status()
    result = response.json()["chart"]["result"][0]
    dates = pd.to_datetime(result["timestamp"], unit="s").normalize()
    return pd.Series(result["indicators"]["adjclose"][0]["adjclose"], index=dates, name=ticker).dropna()


def load_closes():
    if not PRICE_FILE.exists():
        closes = pd.concat([download_closes(t) for t in REFINERS + ["QQQ"]], axis=1)
        closes.to_parquet(PRICE_FILE)
    return pd.read_parquet(PRICE_FILE).dropna()


def event_returns(outages, closes):
    """Stock return minus peer return after each outage, for every horizon."""
    rows = []
    for outage in outages.itertuples():
        entry = closes.index.searchsorted(outage.trade_date)
        if entry + HOLD_DAYS >= len(closes):
            continue  # holding period not finished yet
        peers = [t for t in REFINERS if t != outage.ticker]
        row = {"ticker": outage.ticker, "trade_date": closes.index[entry]}
        for days in EXTRA_HORIZONS + [HOLD_DAYS]:
            change = closes.iloc[entry + days] / closes.iloc[entry] - 1
            row[f"abnormal_{days}d"] = change[outage.ticker] - change[peers].mean()
        row["net_profit"] = -row[f"abnormal_{HOLD_DAYS}d"] - COST[outage.ticker]
        rows.append(row)
    return pd.DataFrame(rows)


def t_statistic(events, column):
    """Events in the same quarter move together, so test the quarterly averages."""
    quarterly = events.groupby(events["trade_date"].dt.to_period("Q"))[column].mean()
    return quarterly.mean() / quarterly.std() * len(quarterly) ** 0.5


def daily_strategy(events, closes):
    """Daily return of holding every open trade in equal size (nothing open = 0)."""
    returns = closes.pct_change()
    total = pd.Series(0.0, index=closes.index)
    open_trades = pd.Series(0, index=closes.index)
    for event in events.itertuples():
        entry = closes.index.get_loc(event.trade_date)
        held = closes.index[entry + 1: entry + HOLD_DAYS + 1]  # earns from the next day
        peers = [t for t in REFINERS if t != event.ticker]
        leg = returns.loc[held, peers].mean(axis=1) - returns.loc[held, event.ticker]
        leg.iloc[0] -= COST[event.ticker]
        total[held] += leg
        open_trades[held] += 1
    return total / open_trades.clip(lower=1)


def sharpe(daily_returns):
    return daily_returns.mean() / daily_returns.std() * 252 ** 0.5


def report(name, events, closes):
    daily = daily_strategy(events, closes)
    period = daily.loc[events["trade_date"].min(): events["trade_date"].max() + pd.Timedelta(days=90)]
    print(f"\n=== {name}: {len(events)} events")
    for days in EXTRA_HORIZONS + [HOLD_DAYS]:
        column = f"abnormal_{days}d"
        print(f"{days:2d} days after: stock minus peers {events[column].mean():+.2%} "
              f"(t = {t_statistic(events, column):+.1f}), negative in {(events[column] < 0).mean():.0%}")
    print(f"average profit per trade after costs {events['net_profit'].mean():+.2%} "
          f"(t = {t_statistic(events, 'net_profit'):+.1f})")
    print(f"strategy Sharpe {sharpe(period):.2f} | QQQ Sharpe, same dates "
          f"{sharpe(closes['QQQ'].pct_change().loc[period.index]):.2f}")
    print("by ticker:", events.groupby("ticker")["net_profit"].agg(["count", "mean"]).round(4).to_dict("index"))


def main():
    closes = load_closes()
    events = event_returns(serious_outages(load_reports()), closes)
    events.to_csv(DATA_FOLDER / "results" / "event_returns.csv", index=False)
    train = events[events["trade_date"] < SPLIT_DATE]
    test = events[events["trade_date"] >= SPLIT_DATE]
    report("TRAIN 2013-2020", train, closes)
    report("TEST 2021 onwards", test, closes)
    passed = test["net_profit"].mean() > 0 and t_statistic(test, "net_profit") >= 2
    print("\nVERDICT:", "PASS" if passed else "FAIL")


if __name__ == "__main__":
    main()
