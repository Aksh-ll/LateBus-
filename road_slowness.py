"""Road slowness: how much time did other buses just lose on the road ahead of this bus?

A "stretch" is two stops in a row, A then B. A trip that is 2 minutes late at A
and 3 minutes late at B lost 1 minute on that stretch.
"""
import numpy as np
import pandas as pd

from prepare_days import load_schedules
from train_month import is_missing

ROAD_FEATURES = ["road_lost_min", "road_coverage", "road_age_min"]
MAX_AGE = 60 * 60  # ignore trips that reached B more than an hour ago
ROWS_AT_ONCE = 100_000  # each row looks at about 30 stretches, so go in chunks to save memory


def make_paths(schedules):
    """Put every trip's timetable stops in one long list. A stop's place in the list is its "spot"."""
    paths = pd.concat([table.assign(timetable=name) for _, name, table in schedules])
    paths = paths[["timetable", "trip_id", "stop_sequence", "stop_id"]]
    paths = paths.sort_values(["timetable", "trip_id", "stop_sequence"], ignore_index=True)
    paths["spot"] = np.arange(len(paths))
    trips = paths.groupby(["timetable", "trip_id"])["spot"]
    paths["first_spot"], paths["last_spot"] = trips.transform("min"), trips.transform("max")

    # number each stretch by its two stop IDs, so different routes on the same road share a number
    names = paths["stop_id"] + ">" + paths["stop_id"].shift(-1)
    paths["stretch"] = pd.factorize(names)[0]
    paths.loc[paths["spot"] == paths["last_spot"], "stretch"] = -1  # nothing after the last stop
    return paths


def fill_timetable(rows, paths):
    """The first days we cleaned (Nov 23 on) do not say which timetable was used, so work it out.

    Same rule as prepare_days.py: the newest timetable that had started by that day.
    """
    name = rows["timetable"] if "timetable" in rows else pd.Series(None, rows.index, dtype="object")
    if not name.isna().any():
        return rows
    starts = {t: pd.Timestamp(t.split("_")[2]) for t in paths["timetable"].unique()}
    filled = name.astype("object")
    for day in rows.loc[name.isna(), "service_date"].unique():
        newest = max(start for start in starts.values() if start <= day)
        options = [t for t, start in starts.items() if start == newest]
        if len(options) > 1:
            raise ValueError(f"cannot tell which timetable was used on {day}")
        filled[name.isna() & (rows["service_date"] == day)] = options[0]
    return rows.assign(timetable=filled.astype("str"))


def add_spots(rows, paths):
    """Find each row's place in the timetable list, and name its run (one trip on one day)."""
    rows = rows.assign(stop_sequence=rows["stop_sequence"].astype("int64"))
    spots = paths[["timetable", "trip_id", "stop_sequence", "spot", "first_spot", "last_spot"]]
    rows = rows.merge(spots, on=["timetable", "trip_id", "stop_sequence"], how="left", validate="many_to_one")
    if rows["spot"].isna().any():
        raise ValueError(f"{rows['spot'].isna().sum()} stops are not in the timetable")
    rows["run"] = rows["trip_id"] + " " + rows["service_date"].dt.strftime("%Y-%m-%d")
    return rows


def finished_stretches(stops, paths):
    """One row for each time a trip drove a stretch, with the time it lost there."""
    stops = stops.sort_values(["run", "spot"])
    before = stops.shift(1)
    done = pd.DataFrame({
        "run": stops["run"],
        "a_time": before["arrival_time"], "a_seen": before["seen_at"], "a_delay": before["delay"],
        "b_time": stops["arrival_time"], "b_seen": stops["seen_at"], "b_delay": stops["delay"],
        "a_spot": before["spot"],
    })
    # both stops must be known, on the same trip, with no stop missing in between
    done = done[(before["run"] == stops["run"]) & (stops["spot"] == before["spot"] + 1)].copy()
    done["stretch"] = paths["stretch"].to_numpy()[done.pop("a_spot").astype("int64")]
    done["lost"] = done["b_delay"] - done["a_delay"]
    done["known_at"] = done[["a_seen", "b_seen"]].max(axis=1)  # we need to have seen BOTH arrivals
    done = done.astype({c: "int64" for c in ["a_time", "a_seen", "b_time", "b_seen", "known_at"]})
    done = done.sort_values(["stretch", "known_at", "b_time", "run"], ignore_index=True)

    # after each new arrival, note the trip that reached B last, and the runner-up from another trip
    # (the runner-up is needed when the best one is the very bus we are predicting)
    # if two trips reached B in the same second, the one reported last wins
    stretch, run, b_time = done["stretch"].tolist(), done["run"].tolist(), done["b_time"].tolist()
    best, runner_up = [], []
    top = second = -1
    for i in range(len(done)):
        if i == 0 or stretch[i] != stretch[i - 1]:
            top, second = i, -1
        elif b_time[i] >= b_time[top]:
            if run[i] != run[top]:
                second = top
            top = i
        elif run[i] != run[top] and (second == -1 or b_time[i] > b_time[second]):
            second = i
        best.append(top)
        runner_up.append(second)
    done["best"], done["runner_up"] = best, runner_up
    return done


def pick_trips(done, stretch, predict_at, own_run):
    """For each question, the row in `done` of the latest OTHER trip known by then, or -1 if none."""
    if done.empty or len(stretch) == 0:
        return np.full(len(stretch), -1)
    # join stretch and time into one sortable number, then find the last row known by predict_at
    start = min(done["known_at"].min(), predict_at.min())
    span = max(done["known_at"].max(), predict_at.max()) - start + 1
    spot = np.searchsorted(done["stretch"].to_numpy() * span + done["known_at"].to_numpy() - start,
                           stretch * span + predict_at - start, side="right") - 1
    found = (spot >= 0) & (done["stretch"].to_numpy()[spot] == stretch)

    run = done["run"].to_numpy(dtype=object)
    pick = done["best"].to_numpy()[spot]
    pick = np.where(run[pick] == own_run, done["runner_up"].to_numpy()[spot], pick)
    too_old = predict_at - done["b_time"].to_numpy()[pick] > MAX_AGE
    return np.where(found & (pick >= 0) & ~too_old, pick, -1)


def number_range(starts, ends):
    """[2, 7], [5, 9] -> which row each number belongs to, and the numbers 2 3 4 7 8."""
    size = np.maximum(ends - starts, 0)
    row = np.repeat(np.arange(len(size)), size)
    return row, np.arange(size.sum()) - np.repeat(np.cumsum(size) - size, size) + starts[row]


def look_ahead(rows, done, paths):
    """List every stretch between each bus and its target stop, with the trip picked for it."""
    known = rows["known_spot"].notna().to_numpy()
    same = (rows["run"] == rows["known_run"]).to_numpy()
    target = rows["spot"].fillna(0).to_numpy("int64")
    bus = rows["known_spot"].fillna(0).to_numpy("int64")

    # from the bus to the target, or to the end of its trip if it is still on an earlier trip
    end = np.where(same, target, rows["known_last"].fillna(0).to_numpy("int64"))
    row1, spot1 = number_range(np.where(known, bus, end), end)
    # in that case also add the target trip, from its first stop
    begin = rows["first_spot"].fillna(0).to_numpy("int64")
    row2, spot2 = number_range(np.where(known & ~same, begin, target), target)

    own = np.concatenate([rows["known_run"].to_numpy(dtype=object)[row1], rows["run"].to_numpy(dtype=object)[row2]])
    row, spot = np.concatenate([row1, row2]), np.concatenate([spot1, spot2])
    stretch = paths["stretch"].to_numpy()[spot]
    pick = pick_trips(done, stretch, rows["predict_at"].to_numpy("int64")[row], own)
    return pd.DataFrame({"row": row, "spot": spot, "pick": pick})


def prepare_road(data, arrivals, paths):
    """Get the two tables we need: rows with the bus's latest known stop, and finished stretches."""
    data, arrivals = fill_timetable(data, paths), fill_timetable(arrivals, paths)
    stops = add_spots(arrivals[~arrivals["fake"]], paths)
    stops["seen_at"] = stops[["arrival_time", "feed_timestamp"]].max(axis=1)
    done = finished_stretches(stops, paths)

    # the bus's latest known stop, found the same way as bus_delay_now
    latest = stops[~is_missing(stops["vehicle_id"])].sort_values(["seen_at", "spot"])
    latest = latest[["vehicle_id", "seen_at", "run", "spot", "last_spot"]].rename(
        columns={"seen_at": "known_seen_at", "run": "known_run", "spot": "known_spot", "last_spot": "known_last"})
    rows = add_spots(data.assign(order=np.arange(len(data))), paths)
    rows = pd.merge_asof(rows.sort_values("predict_at"), latest, left_on="predict_at", right_on="known_seen_at",
                         by="vehicle_id", tolerance=3600)
    return rows.sort_values("order", ignore_index=True), done


def add_road(data, arrivals, paths):
    """Add the three road features to `data`. The rows and their order stay the same."""
    rows, done = prepare_road(data, arrivals, paths)
    lost, b_time = done["lost"].to_numpy(), done["b_time"].to_numpy()
    parts = []
    for i in range(0, len(rows), ROWS_AT_ONCE):
        chunk = rows.iloc[i:i + ROWS_AT_ONCE]
        ahead = look_ahead(chunk, done, paths)
        total = np.bincount(ahead["row"], minlength=len(chunk))
        hit = ahead[ahead["pick"] >= 0]
        row, pick = hit["row"].to_numpy(), hit["pick"].to_numpy()
        age = (chunk["predict_at"].to_numpy()[row] - b_time[pick]) / 60
        count = np.bincount(row, minlength=len(chunk))
        with np.errstate(divide="ignore", invalid="ignore"):
            parts.append(pd.DataFrame({
                "road_lost_min": np.where(count > 0, np.bincount(row, lost[pick], len(chunk)), np.nan),
                "road_coverage": count / total,  # missing if there is no road ahead or no known stop
                "road_age_min": np.bincount(row, age, len(chunk)) / count,
            }))
    road = pd.concat(parts).to_numpy("float32")
    return data.assign(**{name: road[:, i] for i, name in enumerate(ROAD_FEATURES)})


def load_paths():
    return make_paths(load_schedules())
