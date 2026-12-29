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

The newest input, road slowness, cut the average miss from 1.802 to 1.767 minutes and helped in both weeks. For buses more than 5 minutes late, the miss went from 4.28 to 4.20 minutes, but the agency is still better there at 3.62.

These two weeks are also used to choose what goes into the model, so this is a practice score. The final test will use days from Dec 24, 2026 onward.

## How it works

1. **Collect:** daily files of archived live predictions for Greater Dayton RTA, from July 10, 2026 onward.
2. **Clean:** millions of repeated predictions become one row per bus per stop.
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

## How to run

Tested with Python 3.14, pandas 3.1, pyarrow 27, LightGBM 4.7 and scikit-learn 1.10 on Windows.

### Quick check (no data needed)

This installs the packages and runs seven small made-up examples of the road slowness input.

```
git clone https://github.com/Aksh-ll/LateBus-.git
cd LateBus-
python -m pip install pandas pyarrow lightgbm scikit-learn
python test_road_slowness.py
```

It should print `all 7 tests passed`.

### Full run (13 GB download)

**Before you start:** do not run this inside a synced folder like OneDrive, Dropbox or iCloud Drive, or it will try to upload all 13 GB. Have at least 15 GB of free disk space. It was built on a computer with 16 GB of memory.

After the quick check, run these from the project folder, in this order. In Windows PowerShell, type `curl.exe` instead of `curl`.

**1. Download the timetables.** The file names matter: the date is the first day each timetable was used.

```
curl -f --create-dirs https://files.mobilitydatabase.org/mdb-403/mdb-403-202605230008/mdb-403-202605230008.zip -o data/dayton_gtfs_2026-05-24_v325.zip
curl -f --create-dirs https://files.mobilitydatabase.org/mdb-403/mdb-403-202607300121/mdb-403-202607300121.zip -o data/dayton_gtfs_2026-05-24_v326.zip
curl -f --create-dirs https://files.mobilitydatabase.org/mdb-403/mdb-403-202609090018/mdb-403-202609090018.zip -o data/dayton_gtfs_2026-09-06.zip
curl -f --create-dirs https://files.mobilitydatabase.org/mdb-403/mdb-403-202611120032/mdb-403-202611120032.zip -o data/dayton_gtfs_2026-11-15.zip
```

**2. Download 153 days of live predictions**, about 85 MB each. Each command downloads a range of dates and names the files `dayton_YYYY-MM-DD.parquet`.

```
curl -f --create-dirs --remove-on-error "http://parquet.gtfsrt.io/trip_updates/date=2026-07-[10-31]/base64url=aHR0cHM6Ly9yaWRldGltZS5ncmVhdGVyZGF5dG9ucnRhLm9yZy9ndGZzcnQvdHJpcHM/data.parquet" -o "data/raw/dayton_2026-07-#1.parquet"
curl -f --create-dirs --remove-on-error "http://parquet.gtfsrt.io/trip_updates/date=2026-[08-11]-[01-31]/base64url=aHR0cHM6Ly9yaWRldGltZS5ncmVhdGVyZGF5dG9ucnRhLm9yZy9ndGZzcnQvdHJpcHM/data.parquet" -o "data/raw/dayton_2026-#1-#2.parquet"
curl -f --create-dirs --remove-on-error "http://parquet.gtfsrt.io/trip_updates/date=2026-12-[01-09]/base64url=aHR0cHM6Ly9yaWRldGltZS5ncmVhdGVyZGF5dG9ucnRhLm9yZy9ndGZzcnQvdHJpcHM/data.parquet" -o "data/raw/dayton_2026-12-#1.parquet"
```

The second command shows a 404 error for Sep 31 and Nov 31, which do not exist. That is expected. If a download stops partway, delete the last file in `data/raw`, then change the dates in the command to carry on from that day.

**3. Prepare, train and score.**

```
python prepare_days.py data/raw data/clean
python save_model.py data/clean 2026-11-25
python test_new_days.py
```

- `prepare_days.py` makes one small table per day, at roughly 6 seconds per day.
- `save_model.py` trains on the days before Nov 25 and saves the model in `models`. This took about 6 minutes.
- `test_new_days.py` scores the practice test, Nov 25 to Dec 8. "Our model" under "buses with an ID (main score)" should be about 1.767.

The download ends on Dec 9 because the archive's days run from 7 PM to 7 PM Eastern in winter, so the evening of Dec 8 is in the Dec 9 file. Nothing after Dec 8 is scored.

Run `test_new_days.py` with nothing after it, as shown. Adding `final` runs the final test, which is being saved until all choices are made.

## Next

- Separate scheduled waits from real slow traffic in road slowness
- Test 10, 30, and 40 minutes ahead
- Run the final test on unseen days
- Build a web app with live predictions

## Data

Live predictions come from the [gtfsrt.io](https://gtfsrt.io) archive. Timetables are Greater Dayton RTA's published GTFS files, saved by the [Mobility Database](https://mobilitydatabase.org/feeds/gtfs/mdb-403). The RTA's own link only offers the current timetable, so the older versions come from there.

This is a student project and is not affiliated with Greater Dayton RTA.
