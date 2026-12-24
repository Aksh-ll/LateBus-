"""Test the saved model on days after its training ended.

Usage: python test_new_days.py          practice test only
       python test_new_days.py final    the locked test, for when all choices are made
"""
import json
import sys
from pathlib import Path

import lightgbm as lgb
import pandas as pd

from train_month import PRACTICE_END, TZ, add_features, load


def main():
    info = json.loads(Path("models/bus_delay_model.json").read_text(encoding="utf-8"))
    model = lgb.Booster(model_file="models/bus_delay_model.txt")
    trained_until = info["trained_until"]

    # start one file early, only to know how late buses were running just before the test
    files = sorted([*Path("data/clean").glob("dayton_*.parquet"), *Path("data/new_days").glob("dayton_*.parquet")],
                   key=lambda p: p.stem)
    first_day = pd.Timestamp(trained_until, unit="s").normalize() - pd.Timedelta(days=1)
    files = [p for p in files if pd.Timestamp(p.stem.split("_")[1]) >= first_day]
    final = len(sys.argv) > 1 and sys.argv[1] == "final"
    if not final:
        files = [p for p in files if p.stem.split("_")[1] <= PRACTICE_END]
    data = add_features(load(files))

    # only predictions made after everything the model has seen
    test = data[data["predict_at"] > trained_until].copy()
    locked = pd.Timestamp(PRACTICE_END, tz=TZ).timestamp()
    test = test[test["predict_at"] >= locked] if final else test[test["predict_at"] < locked]
    if test.empty:
        sys.exit("no days to test: the saved model already trained on the practice days")
    test["route_id"] = pd.Categorical(test["route_id"], categories=info["routes"])

    guesses = pd.DataFrame({
        "always on time": 0.0,
        "as late as it is now": test["bus_delay_now"].fillna(test["route_delay_now"]).fillna(0),
        "Dayton's prediction": test["dayton_delay"],
        "Dayton + median fix": test["dayton_delay"] + info["dayton_shift"],
        "our model": model.predict(test[info["features"]]),
    }, index=test.index)
    misses = guesses.sub(test["delay"], axis=0).abs()

    times = pd.to_datetime(test["scheduled_time"], unit="s", utc=True).dt.tz_convert(TZ)
    print(f"from {times.min()} to {times.max()}\naverage miss in minutes (lower is better)")
    main_group = test["has_id"] & ~test["fake"]
    groups = {
        "buses with an ID (main score)": main_group,
        "all buses": ~test["fake"],
        "buses with an ID, fake rows kept": test["has_id"],
        "all buses, fake rows kept": test["has_id"] | True,
    }
    for name, rows in groups.items():
        average = misses[rows].mean()
        gain = 100 * (1 - average["our model"] / average["Dayton's prediction"])
        print(f"\n{name}: {int(rows.sum())} arrivals, better than Dayton by {gain:.1f}%")
        print(average.round(3).to_string())

    # where do we win and lose?
    test, misses, times = test[main_group], misses[main_group], times[main_group]
    late = pd.cut(test["delay"], [-float("inf"), -1, 1, 3, 5, 10, float("inf")],
                  labels=["over 1 early", "within 1", "1-3 late", "3-5 late", "5-10 late", "over 10 late"])
    for name, group in {"day": times.dt.date, "route": test["route_id"].astype(str),
                        "hour": times.dt.hour, "how late (minutes)": late}.items():
        table = misses[["Dayton's prediction", "our model"]].groupby(group, observed=True).mean()
        table["gain %"] = 100 * (1 - table["our model"] / table["Dayton's prediction"])
        table["arrivals"] = test.groupby(group, observed=True).size()
        table.index.name = name
        print("\n" + table.round({"Dayton's prediction": 2, "our model": 2, "gain %": 1}).to_string())


if __name__ == "__main__":
    main()
