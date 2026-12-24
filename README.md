# LateBus Dayton

Predicts how late a Dayton, Ohio bus will be, 20 minutes before its scheduled arrival, and compares the result with the transit agency's own live prediction.

**Status:** the model works and is being improved. The web app is not built yet.

## Results so far

Average miss in minutes (lower is better), on 874,220 arrivals from Nov 25 to Dec 8, 2026. The model was trained only on earlier days.

| Method | Average miss |
|---|---|
| Always on time | 2.70 |
| As late as it is right now | 2.62 |
| Greater Dayton RTA's prediction | 1.93 |
| **LateBus** | **1.80** |

LateBus had a 6.4% lower average miss than the agency's prediction. It never uses that prediction as an input.

These two weeks are also used to choose what goes into the model, so this is a practice score. The final test will use days from Dec 24, 2026 onward.

## How it works

1. **Collect:** daily files of archived live predictions for Greater Dayton RTA, from July 10, 2026 onward.
2. **Clean:** millions of repeated predictions become one row per bus per stop.
3. **Find the delay:** the feed's last prediction, made within 2 minutes of the arrival, stands in for the actual time. The scheduled time comes from the published timetable.
4. **Train:** a LightGBM model learns from about 8.7 million past arrivals.
5. **Test:** always on later days than it was trained on.

**Model inputs:** route, stop position in the trip, time of day, day of week, the bus's latest known delay, and the latest known delay on the route.

## Problems found along the way

- **The lead was inflated at first.** For buses with no vehicle ID, the live feed only repeats the schedule. Those buses are left out of the main score.
- **A small look at the future.** Some arrivals are confirmed up to 2 minutes after they happen. The model now uses an arrival only once the feed has confirmed it.
- **Are the arrival times right?** A check against bus GPS locations on two days found a typical difference of 7 to 8 seconds.

## Known limits

- The agency's prediction is still better for early buses and for buses more than 5 minutes late.
- Only tested 20 minutes ahead.
- All test days so far are in late November and December.
- Weather did not improve an early version, so it is not used yet.

## Run it

The raw data is not included because of its size.

```
pip install pandas pyarrow lightgbm
python prepare_days.py <raw folder> <cleaned folder>
python train_month.py <cleaned folder>
```

## Next

- Add road slowness: how much time other buses just lost on the road ahead
- Test 10, 30, and 40 minutes ahead
- Run the final test on unseen days
- Build a web app with live predictions

## Data

Live predictions come from the [gtfsrt.io](https://gtfsrt.io) archive. Timetables come from Greater Dayton RTA's published GTFS files.

This is a student project and is not affiliated with Greater Dayton RTA.
