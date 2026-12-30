# Real-world earnings signals

Can free regulatory data tell you something about a company before the market prices it in?

**Two ideas tested, neither showed an edge.**

## Who did what

- **Mine:** I brought the research report with the candidate ideas, chose which to test first and the train and test periods, asked for contracted volumes to be tried, and decided to drop the first idea and move to the second.
- **AI:** Claude wrote the code, chose the detailed method and pass rules, ran the tests and made the charts and statistics.

## Data used

- Hourly output of the Merom power plant (EPA, via PUDL): 70,128 rows.
- Hourly electricity prices at three MISO nodes: 105,192 rows.
- Reported figures from Hallador Energy's SEC filings.
- Texas refinery emission reports and daily stock prices.

Price file, first rows:

| Time | Node | Price ($/MWh) |
| --- | --- | --- |
| 2022-10-01 00:00:00 | HE.MEROM1 | 49.63 |
| 2022-10-01 00:00:00 | HE.MEROM2 | 49.63 |
| 2022-10-01 00:00:00 | INDIANA.HUB | 53.7 |
| 2022-10-01 01:00:00 | HE.MEROM1 | 35.37 |
| 2022-10-01 01:00:00 | HE.MEROM2 | 35.37 |

Refinery outage file, first rows:

| Ticker | Refinery | Start | Hours | Reported cause |
| --- | --- | --- | --- | --- |
| VLO | Valero Corpus Christi West | 2013-01-22 | 140 | The power supply to the Powerhouse Unit was interrupted after Reactor ... |
| PSX | Phillips 66 Sweeny | 2013-03-10 | 285 | At approximately 10:00AM on March 10, 2013, there was an insulator fai... |
| PSX | Phillips 66 Sweeny | 2013-05-11 | 336 | Two 138kV lines (referred to as S and T-lines) run between the Sweeny ... |
| MPC | Marathon Galveston Bay | 2013-07-31 | 40 | The Fluid Catalytic Cracking Unit #3 (FCCU-3) experienced a unit upset... |
| PSX | Phillips 66 Borger | 2013-10-12 | 65 | Process upsetFollow-up (10/22/2013) A steam letdown valve (600# to 250... |

## 1. Power plant output and purchased-power cost

Code: [`power_plant/`](power_plant)

Reported generation was 90 to 92% of the EPA figure in all 15 quarters checked, so the data tracks the plant well. Turning missing output into cost did not work.

![Actual cost, the signal and a naive guess](img/hal_test.png)

*Actual cost, the signal and a naive guess*

| Test quarters, 2025 to Q3 2026 | Result |
| --- | --- |
| Direction right, year on year | 5 of 7 |
| Score from always saying cost rose | 5 of 7 |
| Average miss of the signal | $4.9M |
| Average miss of repeating last quarter | $4.3M |

The signal said cost rose in all seven quarters, so passing the pre-set rule meant nothing.

## 2. Refinery outages and stock returns

Code: [`refinery_outages/`](refinery_outages)

A serious outage was defined before loading any price: at least 24 hours, naming a major unit, a power loss or a fire. Each trade shorted the stock against other refiners for 60 trading days.

![Trade results and outages per company](img/tceq_returns.png)

*Trade results and outages per company*

| Period | Trades | Mean | Median | Std dev | Winners | t-statistic | 95% interval |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2013 to 2020 | 58 | -0.64% | +0.12% | 8.2% | 50% | -0.74 | -2.3% to +1.1% |
| 2021 onwards | 48 | -0.66% | -3.14% | 13.2% | 40% | -0.35 | -4.4% to +3.0% |

The t-statistics cluster trades by quarter. Both are near zero.

## Run it

```bash
pip install -r requirements.txt
cd power_plant
python fetch_data.py       # plant output (EPA, via PUDL)
python fetch_prices.py     # MISO power prices
python signal_model.py     # training quarters
python test_signal.py      # the one-time test
```

The raw data is not stored here.

## Limits

- Seven test quarters is very little evidence for the first idea.
- A drift of 1 to 2% could hide in the second.
- Refinery reports came from a <a href="https://github.com/greg-randall/tceq-air-quality-events">third-party copy</a> of the state database, not checked against the original.

---

Not investment advice.
