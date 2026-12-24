"""Train the model and save it for the app.

Usage: python save_model.py <cleaned folder> [stop before this day, like 2026-12-09]
"""
import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from train_month import FEATURES, TZ, build, dayton_shift, make_model

MODEL_FILE = Path("models/bus_delay_model.txt")
INFO_FILE = Path("models/bus_delay_model.json")


def main():
    data = build(sys.argv[1], last_day=sys.argv[2] if len(sys.argv) > 2 else "9999")
    data = data[~data["fake"]]
    if len(sys.argv) > 2:
        # hold back everything from this day on, so it can be used as a fair test
        data = data[data["arrival_time"] < pd.Timestamp(sys.argv[2], tz=TZ).timestamp()]
    model = make_model().fit(data[FEATURES], data["delay"])

    MODEL_FILE.parent.mkdir(exist_ok=True)
    model.booster_.save_model(MODEL_FILE)

    # what the app needs to know to use the model
    scheduled = pd.to_datetime(data["predict_at"].agg(["min", "max"]) + 20 * 60, unit="s", utc=True).dt.tz_convert(TZ)
    info = {
        "features": FEATURES,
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
    same = np.allclose(loaded.predict(sample[FEATURES]), model.predict(sample[FEATURES]))
    print("rows:", len(data), "| saved model gives the same answers:", same)


if __name__ == "__main__":
    main()
