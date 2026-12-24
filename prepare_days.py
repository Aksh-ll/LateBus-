"""Turn each raw day into a small table: one row per bus per stop.

Usage: python prepare_days.py <raw folder> <output folder>
Days that are already done are skipped.
"""
import sys
import zipfile
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

TZ = "America/New_York"
MINUTES_AHEAD = 20
KEYS = ["trip_id", "service_date", "stop_id", "stop_sequence"]


def load_schedules(folder="data"):
    """Every timetable we have, labelled with the date it starts and its file name."""
    tables = []
    for path in sorted(Path(folder).glob("dayton_gtfs_*.zip")):
        with zipfile.ZipFile(path) as z:
            table = pd.read_csv(z.open("stop_times.txt"), dtype={"trip_id": str, "stop_id": str},
                                usecols=["trip_id", "stop_id", "stop_sequence", "arrival_time"])
        table["scheduled_offset"] = pd.to_timedelta(table.pop("arrival_time"))
        start = pd.Timestamp(path.stem.split("_")[2])
        tables.append((start, path.stem, table))
    return tables


def add_schedule(last, schedules):
    """Use the newest timetable that had started by each day.

    If two start on the same date, use the one that matches more of that day's stops.
    """
    parts = []
    for day, rows in last.groupby("service_date"):
        newest = max(start for start, _, _ in schedules if start <= day)
        options = []
        for start, name, table in schedules:
            if start == newest:
                merged = rows.merge(table, on=["trip_id", "stop_id", "stop_sequence"], how="left")
                merged["timetable"] = name
                options.append(merged)
        parts.append(max(options, key=lambda m: m["scheduled_offset"].notna().mean()))
    return pd.concat(parts, ignore_index=True)


def prepare(path, schedules):
    cols = ["trip_id", "route_id", "vehicle_id", "stop_id", "stop_sequence", "feed_timestamp", "arrival_time"]
    text = ["trip_id", "route_id", "vehicle_id", "stop_id"]
    # reading text columns as categories saves a lot of memory
    df = pq.read_table(path, columns=cols, read_dictionary=text).to_pandas().dropna(subset=["arrival_time"])
    df["arrival_time"] = df["arrival_time"].astype("int64")
    df["feed_timestamp"] = df["feed_timestamp"].astype("int64")
    local = pd.to_datetime(df["arrival_time"], unit="s", utc=True).dt.tz_convert(TZ)
    df["service_date"] = (local - pd.Timedelta(hours=4)).dt.tz_localize(None).dt.normalize()
    del local
    df = df.sort_values("feed_timestamp")

    # latest row for each bus at each stop
    last = df.drop_duplicates(KEYS, keep="last").copy()

    # what Dayton predicted 20 minutes before the scheduled time
    for col in ["trip_id", "route_id", "vehicle_id", "stop_id"]:
        last[col] = last[col].astype("str")
    last = add_schedule(last, schedules)
    # timetable times count from 12 hours before noon, which stays correct when clocks change
    noon = (last["service_date"] + pd.Timedelta(hours=12)).dt.tz_localize(TZ)
    scheduled = noon - pd.Timedelta(hours=12) + last.pop("scheduled_offset")
    last["scheduled_time"] = (scheduled - pd.Timestamp(0, tz="UTC")).dt.total_seconds()

    lookup = last[KEYS + ["scheduled_time"]].dropna()
    lookup["predict_at"] = lookup["scheduled_time"].astype("int64") - MINUTES_AHEAD * 60
    for col in ["trip_id", "stop_id"]:
        lookup[col] = pd.Categorical(lookup[col], categories=df[col].cat.categories)
    live = df.rename(columns={"arrival_time": "dayton_time", "vehicle_id": "live_vehicle"})
    live = live[KEYS + ["feed_timestamp", "dayton_time", "live_vehicle"]]
    seen = pd.merge_asof(lookup.sort_values("predict_at"), live, left_on="predict_at",
                         right_on="feed_timestamp", by=KEYS, tolerance=120)
    seen = seen[KEYS + ["dayton_time", "live_vehicle"]]
    for col in ["trip_id", "stop_id", "live_vehicle"]:
        seen[col] = seen[col].astype("str")
    return last.merge(seen, on=KEYS, how="left")


if __name__ == "__main__":
    raw, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    schedules = load_schedules()
    for path in sorted(raw.glob("dayton_*.parquet")):
        target = out / path.name
        if target.exists():
            continue
        day = prepare(path, schedules)
        day.to_parquet(target)
        print(path.stem, "rows:", len(day), "matched:", round(day["scheduled_time"].notna().mean(), 3),
              "with Dayton prediction:", int(day["dayton_time"].notna().sum()),
              "timetables:", sorted(set(day["timetable"])), flush=True)
