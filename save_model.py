"""Train the model and save it for the app.

Usage: python save_model.py <cleaned folder> [stop before this day, like 2026-12-09]
"""
import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from road_slowness import ROAD_FEATURES, add_road, load_paths
from train_month import FEATURES, PRACTICE_END, TZ, build, dayton_shift, make_model

MODEL_FILE = Path("models/bus_delay_model.txt")
INFO_FILE = Path("models/bus_delay_model.json")
ALL_FEATURES = FEATURES + ROAD_FEATURES


def main():
    paths = load_paths()
    # read the same days as compare_road.py, so we save exactly the model that was compared
    # (when two arrivals are seen in the same second, their order depends on which days are read together)
    last_day = max(sys.argv[2], PRACTICE_END) if len(sys.argv) > 2 else "9999"
    data = build(sys.argv[1], last_day=last_day,
                 extra=lambda batch, arrivals: add_road(batch, arrivals, paths), extra_columns=ROAD_FEATURES)
    data = data[~data["fake"]]
    if len(sys.argv) > 2:
        # never train on this day or later, so those days stay a fair test
        data = data[data["arrival_time"] < pd.Timestamp(sys.argv[2], tz=TZ).timestamp()]
    model = make_model().fit(data[ALL_FEATURES], data["delay"])

    MODEL_FILE.parent.mkdir(exist_ok=True)
    model.booster_.save_model(MODEL_FILE)

    # what the app needs to know to use the model
    scheduled = pd.to_datetime(data["predict_at"].agg(["min", "max"]) + 20 * 60, unit="s", utc=True).dt.tz_convert(TZ)
    info = {
        "features": ALL_FEATURES,
        "routes": list(data["route_id"].cat.categories),
        "minutes_ahead": 20,
        "predicts": "delay in minutes (positive means late)",
        "training_rows": len(data),
        "first_scheduled_arrival": str(scheduled["min"]),
        "last_scheduled_arrival": str(scheduled["max"]),
        "dayton_shift": dayton_shift(data),
        "trained_until": int(data["arrival_time"].max()),
    }
    INFO_FILE.write_text(json.dumps(info, indent=2), encoding="utf-8")

    # load it back and make sure it gives the same answers
    sample = data.sample(50_000, random_state=0)
    loaded = lgb.Booster(model_file=MODEL_FILE)
    same = np.allclose(loaded.predict(sample[ALL_FEATURES]), model.predict(sample[ALL_FEATURES]))
    print("rows:", len(data), "| saved model gives the same answers:", same)


if __name__ == "__main__":
    main()
