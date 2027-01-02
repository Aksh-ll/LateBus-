"""Try ideas: train on days before the practice test, then score the practice test.

Days from PRACTICE_END on are locked. They are never loaded for scoring here.

Usage: python train_month.py <cleaned folder> [first day to use, like 2026-11-23]
"""
import sys
from pathlib import Path

import pandas as pd
from lightgbm import LGBMRegressor

TZ = "America/New_York"
KEYS = ["trip_id", "service_date", "stop_id", "stop_sequence"]
PRACTICE_START = "2026-11-25"
PRACTICE_END = "2026-12-09"  # the locked test starts here
# Dayton's prediction (dayton_delay) is left out on purpose: we only compare against it
FEATURES = ["route_id", "stop_sequence", "minute_of_day", "day_of_week", "bus_delay_now", "route_delay_now"]
DAYS_PER_BATCH = 4  # work on a few days at a time to save memory


def is_missing(ids):
    return ids.isna() | ids.isin(["", "nan", "None"])


def load(files):
    days = pd.concat([pd.read_parquet(p) for p in files]).sort_values("feed_timestamp")

    # each file ends in the evening, so a trip can be split across two files
    seen = days.dropna(subset=["dayton_time"]).drop_duplicates(KEYS)[KEYS + ["dayton_time", "live_vehicle"]]
    arrivals = days.drop(columns=["dayton_time", "live_vehicle"]).drop_duplicates(KEYS, keep="last")
    arrivals = arrivals.merge(seen, on=KEYS, how="left")

    arrivals = arrivals[(arrivals["arrival_time"] - arrivals["feed_timestamp"]).abs() <= 120]
    arrivals = arrivals.dropna(subset=["scheduled_time"]).copy()
    arrivals["scheduled_time"] = arrivals["scheduled_time"].astype("int64")
    arrivals["delay"] = (arrivals["arrival_time"] - arrivals["scheduled_time"]) / 60

    # a bus with no ID that is "exactly on time" is usually the timetable repeated, not a real arrival
    untracked = is_missing(arrivals["vehicle_id"]) | (arrivals["dayton_time"].notna() & is_missing(arrivals["live_vehicle"]))
    arrivals["fake"] = untracked & (arrivals["delay"] == 0)
    return arrivals


def add_features(arrivals):
    data = arrivals.dropna(subset=["dayton_time"]).copy()
    data["predict_at"] = data["scheduled_time"] - 20 * 60
    data["dayton_delay"] = (data["dayton_time"] - data["scheduled_time"]) / 60
    local = pd.to_datetime(data["scheduled_time"], unit="s", utc=True).dt.tz_convert(TZ)
    data["minute_of_day"] = local.dt.hour * 60 + local.dt.minute
    data["day_of_week"] = data["service_date"].dt.day_of_week
    data = data.drop(columns=["vehicle_id"]).rename(columns={"live_vehicle": "vehicle_id"})
    data["has_id"] = ~is_missing(data["vehicle_id"])

    # latest known delay of this bus, and of the last bus on this route
    # an arrival only counts as known once it has happened AND the feed has reported it
    past = arrivals.loc[~arrivals["fake"], ["vehicle_id", "route_id", "delay"]]
    past["seen_at"] = arrivals[["arrival_time", "feed_timestamp"]].max(axis=1)
    past = past.sort_values("seen_at")
    for key, name in [("vehicle_id", "bus_delay_now"), ("route_id", "route_delay_now")]:
        known = past[~is_missing(past[key])][[key, "seen_at", "delay"]].rename(columns={"delay": name})
        data = pd.merge_asof(data.sort_values("predict_at"), known, left_on="predict_at",
                             right_on="seen_at", by=key, tolerance=3600).drop(columns="seen_at")
    return data


def build(folder, first_day="", last_day="9999", extra=None, extra_columns=()):
    """Make the table of clues from every cleaned day in a folder."""
    files = [p for p in sorted(Path(folder).glob("dayton_*.parquet")) if first_day <= p.stem.split("_")[1] <= last_day]
    return build_files(files, extra, extra_columns)


def build_files(files, extra=None, extra_columns=()):
    """Work in small batches of days, reading one extra day on each side.

    `extra` can be a function that adds more columns, like the road slowness clue.
    """
    starts = [pd.Timestamp(p.stem.split("_")[1], tz="UTC").timestamp() for p in files]
    parts = []
    for i in range(0, len(files), DAYS_PER_BATCH):
        end = i + DAYS_PER_BATCH
        arrivals = load(files[max(0, i - 1):end + 1])
        batch = add_features(arrivals)
        if i > 0:
            batch = batch[batch["predict_at"] >= starts[i]]
        if end < len(files):
            batch = batch[batch["predict_at"] < starts[end]]
        if extra:
            batch = extra(batch, arrivals)
        numbers = [f for f in FEATURES if f != "route_id"] + ["delay", "dayton_delay"]
        batch[numbers] = batch[numbers].astype("float32")
        parts.append(batch[FEATURES + list(extra_columns) + ["delay", "dayton_delay", "has_id", "fake", "arrival_time", "predict_at"]])
    data = pd.concat(parts, ignore_index=True)
    data["route_id"] = data["route_id"].astype("category")
    return data


def dayton_shift(train):
    """How far off Dayton's prediction usually is in the training days (median, in minutes)."""
    tracked = train[train["has_id"]]
    return float((tracked["delay"] - tracked["dayton_delay"]).median())


def make_model():
    return LGBMRegressor(objective="mae", n_estimators=300, learning_rate=0.05, num_leaves=63,
                         min_child_samples=200, random_state=0, n_jobs=6, verbose=-1)


def main():
    first_day = sys.argv[2] if len(sys.argv) > 2 else ""
    data = build(sys.argv[1], first_day, PRACTICE_END)
    print("rows:", len(data), flush=True)
    start, end = (pd.Timestamp(day, tz=TZ).timestamp() for day in (PRACTICE_START, PRACTICE_END))
    data = data[~data["fake"]]
    train = data[data["arrival_time"] < start]
    # only score buses with an ID: without one, Dayton just repeats the timetable
    test = data[(data["predict_at"] >= start) & (data["predict_at"] < end) & data["has_id"]]
    model = make_model().fit(train[FEATURES], train["delay"])

    guesses = pd.DataFrame({
        "always on time": 0.0,
        "as late as it is now": test["bus_delay_now"].fillna(train["delay"].median()),
        "Dayton's prediction": test["dayton_delay"],
        "Dayton + median fix": test["dayton_delay"] + dayton_shift(train),
        "our model": model.predict(test[FEATURES]),
    }, index=test.index)
    misses = guesses.sub(test["delay"], axis=0).abs()
    average = misses.mean()
    dayton = average["Dayton's prediction"]
    print(f"\npractice test {PRACTICE_START} up to {PRACTICE_END} | train rows: {len(train)} | test rows: {len(test)}")
    print(average.round(3).to_string())
    print(f"better than Dayton by {100 * (1 - average['our model'] / dayton):.1f}%")
    days = pd.to_datetime(test["predict_at"], unit="s", utc=True).dt.tz_convert(TZ).dt.date
    print(misses.groupby(days.rename("day")).mean().round(2).to_string())


if __name__ == "__main__":
    main()
