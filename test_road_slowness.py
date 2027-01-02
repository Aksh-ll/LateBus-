"""Small made-up examples to prove the road feature never peeks. Run: python test_road_slowness.py"""
import numpy as np
import pandas as pd

from road_slowness import add_road, make_paths, prepare_road, look_ahead

DAY = pd.Timestamp("2026-10-14")
MIDNIGHT = int(DAY.tz_localize("America/New_York").timestamp())


def clock(text):
    hours, minutes = text.split(":")
    return MIDNIGHT + (int(hours) * 60 + int(minutes)) * 60


def stop(trip, number, stop_id, arrived, delay, seen=None, bus=None):
    """One arrival. If `seen` is not given, the feed reported it right away."""
    return {"trip_id": trip, "service_date": DAY, "timetable": "t", "stop_sequence": number, "stop_id": stop_id,
            "vehicle_id": bus or "bus " + trip, "arrival_time": clock(arrived), "delay": float(delay),
            "feed_timestamp": clock(seen or arrived), "fake": False}


def run(others, target_stops=("P", "A", "B"), target_arrivals=()):
    """Predict trip "me" at its last stop, at 5:00. It was last seen at A at 4:58."""
    trips = {"me": list(target_stops)}
    for s in others:
        trips.setdefault(s["trip_id"], {})
        trips[s["trip_id"]][s["stop_sequence"]] = s["stop_id"]
    table = pd.DataFrame([{"trip_id": t, "stop_sequence": n, "stop_id": s} for t, stops in trips.items()
                          for n, s in (stops.items() if isinstance(stops, dict) else enumerate(stops, 1))])
    paths = make_paths([(DAY, "t", table)])
    arrivals = pd.DataFrame(others + [stop("me", 2, target_stops[1], "4:58", 2), *target_arrivals])
    data = pd.DataFrame([{"trip_id": "me", "service_date": DAY, "timetable": "t", "vehicle_id": "bus me",
                          "stop_sequence": len(target_stops), "predict_at": clock("5:00")}])
    rows, done = prepare_road(data, arrivals, paths)
    picks = look_ahead(rows, done, paths)["pick"]
    used = [done["run"].iloc[p].split()[0] if p >= 0 else None for p in picks]
    return used, add_road(data, arrivals, paths).iloc[0]


def three_buses(seen_449=None, a_seen_449=None):
    return [stop("bus428", 1, "A", "4:25", 0), stop("bus428", 2, "B", "4:28", 1),
            stop("bus449", 1, "A", "4:45", 1, a_seen_449), stop("bus449", 2, "B", "4:49", 4, seen_449),
            stop("bus504", 1, "A", "4:55", 0), stop("bus504", 2, "B", "5:04", 9)]


# 1. everything seen right away: use the 4:49 bus, because 5:04 has not happened yet
used, row = run(three_buses())
assert used == ["bus449"] and row.road_lost_min == 3 and row.road_coverage == 1 and row.road_age_min == 11

# 2. the 4:49 arrival was only reported at 5:02: use the 4:28 bus
used, row = run(three_buses(seen_449="5:02"))
assert used == ["bus428"] and row.road_lost_min == 1 and row.road_age_min == 32

# 3. same, but it is the arrival at A that was reported late
used, _ = run(three_buses(a_seen_449="5:02"))
assert used == ["bus428"]

# 4. too old: B was reached 61 minutes ago. Exactly 60 is still allowed
used, row = run([stop("old", 1, "A", "3:55", 0), stop("old", 2, "B", "3:59", 5)])
assert used == [None] and np.isnan(row.road_lost_min) and row.road_coverage == 0
used, _ = run([stop("old", 1, "A", "3:55", 0), stop("old", 2, "B", "4:00", 5)])
assert used == ["old"]

# 5. a trip that was reported late but reached B earlier must not replace a newer one
used, _ = run([stop("new", 1, "A", "4:40", 0), stop("new", 2, "B", "4:50", 0),
               stop("older", 1, "A", "4:35", 0), stop("older", 2, "B", "4:45", 0, "4:59")])
assert used == ["new"]

# 6. the bus being predicted is never used for itself, even if it drove the same stretch earlier
loop = [stop("me", 1, "A", "4:50", 0), stop("me", 2, "B", "4:58", 9)]
table = pd.DataFrame({"trip_id": "me", "stop_sequence": [1, 2, 3, 4], "stop_id": ["A", "B", "A", "B"]})
other = [stop("other", 1, "A", "4:30", 0), stop("other", 2, "B", "4:35", 1)]
table = pd.concat([table, pd.DataFrame({"trip_id": "other", "stop_sequence": [1, 2], "stop_id": ["A", "B"]})])
paths = make_paths([(DAY, "t", table)])
data = pd.DataFrame([{"trip_id": "me", "service_date": DAY, "timetable": "t", "vehicle_id": "bus me",
                      "stop_sequence": 4, "predict_at": clock("5:00")}])
row = add_road(data, pd.DataFrame(loop + other), paths).iloc[0]
assert row.road_lost_min == 1 and row.road_coverage == 0.5  # B>A has no data, A>B comes from "other"

# 7. the bus is still on its earlier trip (stops X, Y): count X>Y, then the target trip from its start
table = pd.DataFrame([("before", 1, "W"), ("before", 2, "X"), ("before", 3, "Y"), ("me", 1, "Y"), ("me", 2, "Z"),
                      ("other", 1, "X"), ("other", 2, "Y"), ("other", 3, "Z")],
                     columns=["trip_id", "stop_sequence", "stop_id"])
paths = make_paths([(DAY, "t", table)])
data["stop_sequence"] = 2
arrivals = [stop("before", 2, "X", "4:55", 0, bus="bus me"), stop("other", 1, "X", "4:30", 0),
            stop("other", 2, "Y", "4:35", 2), stop("other", 3, "Z", "4:40", 6)]
row = add_road(data, pd.DataFrame(arrivals), paths).iloc[0]
assert row.road_lost_min == 6 and row.road_coverage == 1 and row.road_age_min == 22.5

print("all 7 tests passed")
