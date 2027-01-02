"""Test the saved model on days after its training ended.

Usage: python test_new_days.py               practice test only
       python test_new_days.py 2026-12-20    one day before the final test, to check the script works
       python test_new_days.py final         the final test, for when all choices are made
"""
import json
import sys
from pathlib import Path

import lightgbm as lgb
import pandas as pd

from road_slowness import ROAD_FEATURES, add_road, load_paths
from train_month import PRACTICE_END, TZ, build_files

FINAL_START = "2026-12-24"  # never load these days except for the final test


def midnight(day):
    return pd.Timestamp(day, tz=TZ).timestamp()


def pick_days(choice, trained_until):
    """First and last moment to score, and the first and last file needed for that."""
    day_before = pd.Timestamp(trained_until, unit="s").normalize() - pd.Timedelta(days=1)
    if choice == "":
        return trained_until, midnight(PRACTICE_END), day_before, pd.Timestamp(PRACTICE_END)
    if choice == "final":
        return midnight(FINAL_START), float("inf"), pd.Timestamp(FINAL_START) - pd.Timedelta(days=1), pd.Timestamp.max
    day = pd.Timestamp(choice)
    if day >= pd.Timestamp(FINAL_START):
        sys.exit(f"{choice} is part of the final test, so it cannot be checked on its own")
    next_day = day + pd.Timedelta(days=1)
    # files end in the evening, so the next file holds the rest of this day
    last_file = min(next_day, pd.Timestamp(FINAL_START) - pd.Timedelta(days=1))
    return midnight(day), midnight(next_day), day - pd.Timedelta(days=1), last_file


def main():
    info = json.loads(Path("models/bus_delay_model.json").read_text(encoding="utf-8"))
    model = lgb.Booster(model_file="models/bus_delay_model.txt")
    trained_until = info["trained_until"]

    # start one file early, only to know how late buses were running just before the test
    start, end, first_file, last_file = pick_days(sys.argv[1] if len(sys.argv) > 1 else "", trained_until)
    files = {p.stem: p for folder in ("data/new_days", "data/clean") for p in Path(folder).glob("dayton_*.parquet")}
    files = [files[name] for name in sorted(files) if first_file <= pd.Timestamp(name.split("_")[1]) <= last_file]
    if not files:
        sys.exit("no cleaned files for these days")
    paths = load_paths()
    data = build_files(files, lambda batch, arrivals: add_road(batch, arrivals, paths), ROAD_FEATURES)

    # only predictions made after everything the model has seen
    test = data[data["predict_at"] > trained_until].copy()
    test = test[(test["predict_at"] >= start) & (test["predict_at"] < end)]
    if test.empty:
        sys.exit("no days to test: the saved model already trained on these days")
    test["route_id"] = pd.Categorical(test["route_id"].astype(str), categories=info["routes"])

    guesses = pd.DataFrame({
        "always on time": 0.0,
        "as late as it is now": test["bus_delay_now"].fillna(test["route_delay_now"]).fillna(0),
        "Dayton's prediction": test["dayton_delay"],
        "Dayton + median fix": test["dayton_delay"] + info["dayton_shift"],
        "our model": model.predict(test[info["features"]]),
    }, index=test.index)
    misses = guesses.sub(test["delay"], axis=0).abs()

    times = pd.to_datetime(test["predict_at"] + 20 * 60, unit="s", utc=True).dt.tz_convert(TZ)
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
