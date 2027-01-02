# LateBus Dayton

Predicts how late a Dayton, Ohio bus will be, 20 minutes before its scheduled arrival, and compares the result with the transit agency's own live prediction.

**Status:** the model works and is being improved. The web app is not built yet.

## Results so far

Average miss in minutes (lower is better), on 874,220 arrivals from Nov 25 to Dec 8, 2026. The model was trained only on earlier days.

| Method | Average miss |
|---|---|
| Always on time | 2.70 |
| As late as it is right now | 2.61 |
| Greater Dayton RTA's prediction | 1.93 |
| LateBus before road slowness | 1.80 |
| **LateBus** | **1.77** |

LateBus had an 8.3% lower average miss than the agency's prediction. It never uses that prediction as an input.

The newest input, road slowness, cut the average miss from 1.802 to 1.767 minutes and helped in both weeks. For buses more than 5 minutes late, the miss went from 4.28 to 4.20 minutes, but the agency is still better there at 3.63.

These two weeks are also used to choose what goes into the model, so this is a practice score. The final test will use days from Dec 24, 2026 onward.

## How it works

1. **Collect:** daily files of archived live predictions for Greater Dayton RTA, from July 10, 2026 onward.
2. **Clean:** over a billion rows of repeated predictions become one row per bus per stop.
3. **Find the delay:** the feed's last prediction, made within 2 minutes of the arrival, stands in for the actual time. The scheduled time comes from the published timetable.
4. **Train:** a LightGBM model learns from about 8.7 million past arrivals.
5. **Test:** always on later days than it was trained on.

**Model inputs:** route, stop position in the trip, time of day, day of week, the bus's latest known delay, the latest known delay on the route, and road slowness.

**Road slowness** is the time other buses recently lost on the stops between this bus and its target stop. A bus counts only if the feed had already reported it at prediction time, and only if it passed within the last hour. The model also gets how much of the road has data and how old that data is.

## Problems found along the way

- **The lead was inflated at first.** For buses with no vehicle ID, the live feed only repeats the schedule. Those buses are left out of the main score.
- **A small look at the future.** Some arrivals are confirmed up to 2 minutes after they happen. The model now uses an arrival only once the feed has confirmed it.
- **Are the arrival times right?** A check against bus GPS locations on two days found a typical difference of 7 to 8 seconds.

## Known limits

- The agency's prediction is still better for early buses and for buses more than 5 minutes late.
- **Scheduled waits can look like a fast road.** Buses wait at some stops to get back on schedule. A late bus that skips the wait seems to "gain" minutes there (one gained 8), but a bus that is on time would not. Road slowness does not separate these waits from real traffic yet.
- Road slowness data is about 30 minutes old on average, and 7.8% of test arrivals have none.
- Only tested 20 minutes ahead.
- All test days so far are in late November and December.
- Weather did not improve an early version, so it is not used yet.

## Run it

The raw data is not included because of its size.

```
pip install pandas pyarrow lightgbm scikit-learn
python prepare_days.py <raw folder> <cleaned folder>
python test_road_slowness.py
python save_model.py <cleaned folder> 2026-11-25
python test_new_days.py
```

`save_model.py` trains on days before the date given. `test_new_days.py` reads the cleaned days from `data/clean` and scores the saved model on the two practice weeks. The timetable zip files go in `data/`. `compare_road.py` compares the model with and without road slowness.

## Next

- Separate scheduled waits from real slow traffic in road slowness
- Test 10, 30, and 40 minutes ahead
- Run the final test on unseen days
- Build a web app with live predictions

## Data

Live predictions come from the [gtfsrt.io](https://gtfsrt.io) archive. Timetables come from Greater Dayton RTA's published GTFS files.

This is a student project and is not affiliated with Greater Dayton RTA.
