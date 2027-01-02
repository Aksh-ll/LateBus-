"""Does the road slowness clue help? Same rows, settings and seed, with and without it.

Usage: python compare_road.py <cleaned folder> <file to keep the finished table in>
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from road_slowness import ROAD_FEATURES, add_road, load_paths
from train_month import FEATURES, PRACTICE_END, PRACTICE_START, TZ, build, make_model


def show(name, groups, misses):
    table = misses.groupby(groups, observed=True).mean()
    table["new - old"] = table["new model"] - table["old model"]
    table.insert(0, "arrivals", misses.groupby(groups, observed=True).size())
    table.index.name = name
    print("\n" + table.round(3).to_string(), flush=True)


def main():
    table = Path(sys.argv[2])
    if not table.exists():
        paths = load_paths()
        build(sys.argv[1], "", PRACTICE_END, lambda batch, arrivals: add_road(batch, arrivals, paths),
              ROAD_FEATURES).to_parquet(table)
    data = pd.read_parquet(table)
    start, end = (pd.Timestamp(day, tz=TZ).timestamp() for day in (PRACTICE_START, PRACTICE_END))
    data = data[~data["fake"]]
    train = data[data["arrival_time"] < start]
    test = data[(data["predict_at"] >= start) & (data["predict_at"] < end) & data["has_id"]].copy()
    del data
    print("train rows:", len(train), "| test rows:", len(test))
    for name, rows in {"train": train, "test": test}.items():
        none = rows["road_lost_min"].isna()
        print(f"{name}: {none.sum()} rows have no road data ({100 * none.mean():.1f}%), of which "
              f"{int(rows['road_coverage'].isna().sum())} have no known stop or no road ahead | "
              f"average coverage {rows['road_coverage'].mean():.3f}, average age {rows['road_age_min'].mean():.1f} min")

    misses = pd.DataFrame({"Dayton": (test["dayton_delay"] - test["delay"]).abs()})
    for name, features in {"old model": FEATURES, "new model": FEATURES + ROAD_FEATURES}.items():
        model = make_model().fit(train[features], train["delay"])
        misses[name] = np.abs(model.predict(test[features]) - test["delay"])
        share = pd.Series(model.booster_.feature_importance("gain"), features)
        print(f"\n{name} trained. Share of improvement from each clue (%):", flush=True)
        print((100 * share / share.sum()).round(1).to_string())

    when = pd.to_datetime(test["predict_at"], unit="s", utc=True).dt.tz_convert(TZ)
    due = when + pd.Timedelta(minutes=20)
    show("overall", pd.Series("all", test.index), misses)
    second = when >= pd.Timestamp("2026-12-02", tz=TZ)
    show("week", second.map({False: "Nov 25 - Dec 1", True: "Dec 2 - Dec 8"}), misses)
    show("how late", pd.cut(test["delay"], [-np.inf, -1, 1, 3, 5, 10, np.inf],
                            labels=["over 1 early", "within 1", "1-3 late", "3-5 late", "5-10 late", "over 10 late"]), misses)
    show("more than 5 late", (test["delay"] > 5).map({True: "yes", False: "no"}), misses)
    show("hour", due.dt.hour, misses)
    show("day", when.dt.date, misses)


if __name__ == "__main__":
    main()
