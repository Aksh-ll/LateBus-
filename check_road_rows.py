"""Print 5 real predictions with the trips used for each stretch, and re-check many rows the slow, simple way.

Usage: python check_road_rows.py [two days, like 2026-10-13 2026-10-14]
"""
import sys

import numpy as np
import pandas as pd

from road_slowness import ROAD_FEATURES, add_road, fill_timetable, load_paths, look_ahead, prepare_road
from train_month import TZ, add_features, load


def clock(seconds):
    return pd.to_datetime(seconds, unit="s", utc=True).tz_convert(TZ).strftime("%H:%M:%S")


def slow_answer(row, plan, seen):
    """Same rules as the fast code, written as a plain loop straight from the arrivals."""
    lost, ages, total = [], [], 0
    for own_run, a, b in plan:
        total += 1
        best = None
        for run, a_time, a_seen, a_delay, b_time, b_seen, b_delay in seen.get((a, b), []):
            if run == own_run or a_seen > row.predict_at or b_seen > row.predict_at:
                continue
            if row.predict_at - b_time <= 3600 and (best is None or (b_time, max(a_seen, b_seen), run) > best[:3]):
                best = (b_time, max(a_seen, b_seen), run, b_delay - a_delay)
        if best:
            ages.append((row.predict_at - best[0]) / 60)
            lost.append(best[3])
    return (sum(lost), len(lost) / total, sum(ages) / len(ages)) if lost else (np.nan, 0 if total else np.nan, np.nan)


paths = load_paths()
days = sys.argv[1:] or ["2026-10-13", "2026-10-14"]
arrivals = fill_timetable(load([f"data/clean/dayton_{day}.parquet" for day in days]), paths)
data = add_features(arrivals)
data = data[data["has_id"] & ~data["fake"]]
sample = data.sample(3000, random_state=1).reset_index(drop=True)
answers = add_road(sample, arrivals, paths)[ROAD_FEATURES]
rows, done = prepare_road(sample, arrivals, paths)
ahead = look_ahead(rows, done, paths)

# slow re-check
stops = {}
real = arrivals[~arrivals["fake"]].copy()
real["seen"] = real[["arrival_time", "feed_timestamp"]].max(axis=1)
for s in real.itertuples():
    run = f"{s.trip_id} {s.service_date:%Y-%m-%d}"
    stops[run, s.stop_sequence] = (s.stop_id, s.arrival_time, s.seen, s.delay)
table = {(t, k): list(g) for (t, k), g in paths.groupby(["timetable", "trip_id"])["stop_id"]}
timetable_of = dict(zip(arrivals["trip_id"] + " " + arrivals["service_date"].dt.strftime("%Y-%m-%d"), arrivals["timetable"]))
numbers = {key: list(g) for key, g in paths.groupby(["timetable", "trip_id"])["stop_sequence"]}
seen = {}
for (run, n), (b, *b_info) in stops.items():
    key = (timetable_of[run], run[:-11])
    place = numbers[key].index(n)  # some timetables skip a stop number, so look up the stop before
    if place > 0 and (run, numbers[key][place - 1]) in stops:
        a, *a_info = stops[run, numbers[key][place - 1]]
        seen.setdefault((a, b), []).append((run, *a_info, *b_info))
by_bus = {k: g.sort_values(["seen", "stop_sequence"]) for k, g in real.groupby("vehicle_id")}
wrong = 0
for i, row in enumerate(sample.itertuples()):
    history = by_bus.get(row.vehicle_id)
    history = history[(history["seen"] <= row.predict_at) & (history["seen"] >= row.predict_at - 3600)] if history is not None else []
    plan = []
    if len(history):
        last = history.iloc[-1]
        me, earlier = f"{row.trip_id} {row.service_date:%Y-%m-%d}", f"{last.trip_id} {last.service_date:%Y-%m-%d}"
        target = table[row.timetable, row.trip_id][:numbers[row.timetable, row.trip_id].index(row.stop_sequence) + 1]
        if me == earlier:
            path = target[numbers[row.timetable, row.trip_id].index(last.stop_sequence):]
            plan = [(me, a, b) for a, b in zip(path, path[1:])]
        else:
            key = (timetable_of[earlier], last.trip_id)
            path = table[key][numbers[key].index(last.stop_sequence):]
            plan = [(earlier, a, b) for a, b in zip(path, path[1:])] + [(me, a, b) for a, b in zip(target, target[1:])]
    if not np.allclose(slow_answer(row, plan, seen), answers.iloc[i].to_numpy(float), equal_nan=True, atol=1e-3):
        wrong += 1
print(f"slow re-check: {wrong} of {len(sample)} rows differ")
picked = done.loc[ahead.loc[ahead["pick"] >= 0, "pick"], "known_at"].to_numpy()
asked = rows["predict_at"].to_numpy()[ahead.loc[ahead["pick"] >= 0, "row"]]
print("trips used that were seen after prediction time:", int((picked > asked).sum()), "of", len(picked))

# 5 rows short enough to check by hand
size = ahead.groupby("row").size()
status = (rows["known_run"] == rows["run"])
short = size[(size >= 4) & (size <= 9)].index
same, other = [r for r in short if status[r]][:3], [r for r in short if not status[r]][:5]
for r in (same + other)[:5]:
    row = rows.loc[r]
    print(f"\nroute {row.route_id}, trip {row.run}, bus {row.vehicle_id}, target stop #{row.stop_sequence} ({row.stop_id})")
    print(f"  prediction time {clock(row.predict_at)}, bus last known at stop {paths.stop_id[int(row.known_spot)]} "
          f"on trip {row.known_run}, seen {clock(row.known_seen_at)}")
    for a in ahead[ahead["row"] == r].itertuples():
        line = f"  {paths.stop_id[a.spot]:>5} > {paths.stop_id[a.spot + 1]:<5} "
        if a.pick < 0:
            print(line + "no data")
            continue
        d = done.loc[a.pick]
        print(line + f"trip {d.run[:-11]:<8} A {clock(d.a_time)} seen {clock(d.a_seen)} late {d.a_delay:6.2f} | "
              f"B {clock(d.b_time)} seen {clock(d.b_seen)} late {d.b_delay:6.2f} | lost {d.lost:5.2f}")
    print("  features:", answers.loc[r].round(3).to_dict())
