"""Turn TCEQ emission reports into a list of serious refinery outages.

DEFINITION (fixed before any stock price was loaded):
  * an unplanned "EMISSIONS EVENT" at one of the refineries below, while that company owned it
  * lasting at least 24 hours
  * whose cause/actions text names a major processing unit, a power loss or a fire
  * only the first such event per company in any 30 days
The date we may trade on is 15 days after the event ends (the final report is due within
14 days), or the report date if later. So no detail is used before it was public.

Data: https://github.com/greg-randall/tceq-air-quality-events (third-party copy of TCEQ).
"""

from pathlib import Path

import pandas as pd

DATA_FOLDER = Path(__file__).parent / "data"
RAW_FILE = DATA_FOLDER / "raw" / "incidents.csv.zip"

# refinery id: (name, ticker, first date the ticker owned it)
REFINERIES = {
    "RN102584026": ("Valero Port Arthur", "VLO", "2013-01-01"),
    "RN100210517": ("Valero McKee", "VLO", "2013-01-01"),
    "RN100211663": ("Valero Corpus Christi East", "VLO", "2013-01-01"),
    "RN100214386": ("Valero Corpus Christi West", "VLO", "2013-01-01"),
    "RN100219310": ("Valero Houston", "VLO", "2013-01-01"),
    "RN100238385": ("Valero Texas City", "VLO", "2013-01-01"),
    "RN100542802": ("Valero Three Rivers", "VLO", "2013-01-01"),
    "RN102535077": ("Marathon Galveston Bay", "MPC", "2013-02-01"),
    "RN100213016": ("Marathon El Paso", "MPC", "2018-10-01"),
    "RN102495884": ("Phillips 66 Borger", "PSX", "2013-01-01"),
    "RN101619179": ("Phillips 66 Sweeny", "PSX", "2013-01-01"),
    "RN100250869": ("Delek Big Spring", "DK", "2017-07-01"),
    "RN100222512": ("Delek Tyler", "DK", "2013-01-01"),
}
SERIOUS_WORDS = (r"\bfccu?\b|fluid(?:ized)? catalytic|cat(?:alytic)? cracker|crude (?:unit|distillation)|"
                 r"\bcoker\b|coking unit|hydrocracker|reformer|alkylation|"
                 r"power (?:outage|failure|loss|interruption)|loss of (?:electrical )?power|\bfire\b")
MINIMUM_HOURS = 24
QUIET_DAYS = 30
DAYS_UNTIL_PUBLIC = 15


def load_reports():
    reports = pd.read_csv(RAW_FILE, low_memory=False)
    for column in ["event_start", "event_end"]:
        reports[column] = pd.to_datetime(reports[column], format="%m/%d/%Y %I:%M %p", errors="coerce")
    reports["report_date"] = pd.to_datetime(reports["report_date"], format="%m/%d/%Y", errors="coerce")
    return reports


def serious_outages(reports):
    """Apply the definition above, one row per outage."""
    known = reports[reports["rn"].isin(REFINERIES) & (reports["event_type"] == "EMISSIONS EVENT")]
    known = known.assign(refinery=known["rn"].map(lambda rn: REFINERIES[rn][0]),
                         ticker=known["rn"].map(lambda rn: REFINERIES[rn][1]),
                         owned_from=pd.to_datetime(known["rn"].map(lambda rn: REFINERIES[rn][2])))
    hours = (known["event_end"] - known["event_start"]).dt.total_seconds() / 3600
    text = known["cause"].fillna("") + " " + known["actions"].fillna("")
    keep = ((known["event_start"] >= known["owned_from"]) & (hours >= MINIMUM_HOURS)
            & text.str.contains(SERIOUS_WORDS, case=False, regex=True))
    outages = known[keep].assign(hours=hours[keep])
    public = outages["event_end"].dt.normalize() + pd.Timedelta(days=DAYS_UNTIL_PUBLIC)
    outages["trade_date"] = public.where(public > outages["report_date"], outages["report_date"])
    return first_per_company(outages.sort_values("trade_date"))


def first_per_company(outages):
    """Drop repeats: at most one outage per company in any QUIET_DAYS."""
    last_kept, rows = {}, []
    for index, row in outages.iterrows():
        previous = last_kept.get(row["ticker"])
        if previous is None or (row["trade_date"] - previous).days >= QUIET_DAYS:
            last_kept[row["ticker"]] = row["trade_date"]
            rows.append(index)
    columns = ["incident_id", "ticker", "refinery", "event_start", "event_end", "hours", "trade_date", "cause"]
    return outages.loc[rows, columns].reset_index(drop=True)


def main():
    outages = serious_outages(load_reports())
    outages.to_csv(DATA_FOLDER / "results" / "outages.csv", index=False)
    print(len(outages), "outages")
    print(outages.groupby([outages["trade_date"].dt.year, "ticker"]).size().unstack(fill_value=0))


if __name__ == "__main__":
    main()
