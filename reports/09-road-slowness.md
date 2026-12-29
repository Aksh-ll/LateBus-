# LateBus: road slowness

**Decision: keep it.** The new clue lowers the average miss from 1.802 to **1.767** minutes, against 1.926 for Dayton's own prediction. Our lead grows from 6.4% to 8.3%. The gain is real but small, and Dayton is still better on early buses and on buses more than 5 minutes late.

All scores are average miss in minutes (MAE, lower is better), 20 minutes before scheduled arrival. The model trains on Jul 10 to Nov 24, 2026 (8,699,154 rows) and is scored on Nov 25 to Dec 8 (874,220 arrivals of buses with an ID). The old and new models use the same rows, settings and random seed.

## 1. What was added
Road slowness is the time other buses recently lost on the road ahead.

1. Find the bus's latest known stop at prediction time.
2. List each stretch (two stops in a row, A then B) from there to the target stop.
3. For each stretch, take the other trip that reached B most recently, on any route. Time lost is its delay at B minus its delay at A.
4. Ignore it if it reached B more than 60 minutes before prediction time.

| Input | Meaning |
|---|---|
| `road_lost_min` | total time lost over the stretches with data |
| `road_coverage` | share of the stretches with data, 0 to 1 |
| `road_age_min` | average minutes since those trips reached B |

**No look-ahead:** a trip counts only if its arrivals at both A and B had been seen by prediction time. The bus being predicted is never used for itself. Dayton's prediction is not an input.

**Buses still on an earlier trip:** in two sample days this was about 40% of arrivals. For them, the road ahead is the rest of the earlier trip plus the target trip from its first stop.

## 2. Results

| | Arrivals | Dayton | Old model | New model | Change |
|---|---|---|---|---|---|
| **Overall** | 874,220 | 1.926 | 1.802 | **1.767** | -0.035 |
| Nov 25 to Dec 1 | 438,514 | 1.922 | 1.779 | 1.736 | -0.042 |
| Dec 2 to Dec 8 | 435,706 | 1.930 | 1.826 | 1.797 | -0.028 |
| **More than 5 min late** | 132,699 | 3.625 | 4.278 | 4.204 | -0.075 |

The new model beat the old one on all 14 days. Changes are calculated before rounding.

### By how late the bus really was

| Actual delay | Arrivals | Dayton | Old model | New model | Change |
|---|---|---|---|---|---|
| Over 1 min early | 38,014 | 2.130 | 3.021 | 2.871 | -0.150 |
| Within 1 min | 264,848 | 1.615 | 1.470 | 1.412 | -0.058 |
| 1-3 min late | 284,129 | 1.452 | 0.885 | 0.903 | +0.018 |
| 3-5 min late | 154,530 | 1.823 | 1.632 | 1.600 | -0.033 |
| 5-10 min late | 115,229 | 2.832 | 3.404 | 3.333 | -0.071 |
| Over 10 min late | 17,470 | 8.854 | 10.042 | 9.945 | -0.097 |

Buses 1 to 3 minutes late got slightly worse. Every other group improved.

### By hour of day

| Hour | Arrivals | Dayton | Old model | New model | Change |
|---|---|---|---|---|---|
| 0 | 16,548 | 1.939 | 1.883 | 1.880 | -0.003 |
| 1 | 52 | 1.782 | 1.663 | 1.709 | +0.046 |
| 4 | 280 | 2.208 | 1.514 | 1.525 | +0.011 |
| 5 | 21,629 | 1.764 | 1.601 | 1.591 | -0.010 |
| 6 | 48,629 | 1.779 | 1.718 | 1.693 | -0.026 |
| 7 | 54,093 | 1.878 | 1.727 | 1.707 | -0.020 |
| 8 | 53,338 | 1.893 | 1.759 | 1.718 | -0.041 |
| 9 | 55,126 | 1.918 | 1.744 | 1.705 | -0.039 |
| 10 | 53,053 | 1.736 | 1.627 | 1.589 | -0.038 |
| 11 | 53,951 | 1.805 | 1.758 | 1.738 | -0.020 |
| 12 | 53,682 | 1.806 | 1.802 | 1.756 | -0.045 |
| 13 | 54,164 | 1.846 | 1.797 | 1.755 | -0.042 |
| 14 | 50,692 | 1.963 | 1.891 | 1.865 | -0.026 |
| 15 | 51,525 | 2.094 | 2.008 | 1.951 | -0.057 |
| 16 | 51,291 | 1.993 | 1.974 | 1.930 | -0.044 |
| 17 | 52,908 | 2.059 | 1.972 | 1.926 | -0.045 |
| 18 | 53,017 | 2.203 | 1.971 | 1.923 | -0.048 |
| 19 | 32,997 | 1.929 | 1.819 | 1.761 | -0.058 |
| 20 | 30,815 | 2.059 | 1.864 | 1.823 | -0.040 |
| 21 | 29,256 | 1.861 | 1.644 | 1.632 | -0.012 |
| 22 | 27,838 | 2.073 | 1.720 | 1.701 | -0.020 |
| 23 | 29,336 | 1.948 | 1.506 | 1.485 | -0.022 |

Every hour improved except 1 AM and 4 AM, which have too few arrivals to judge.

## 3. Keep or drop
The rule was set before the test: keep the clue only if the overall miss drops in both weeks and buses more than 5 minutes late improve.

| Rule | Result |
|---|---|
| Better in week 1 | Yes, 1.779 to 1.736 |
| Better in week 2 | Yes, 1.826 to 1.797 |
| Better for buses more than 5 minutes late | Yes, 4.278 to 4.204 |

The clue was scored once with this design. It was not tuned on the practice test.

## 4. Final saved model
Loaded from disk, the saved model scores **1.767** on the practice test, 8.3% better than Dayton. Its file is identical to the model compared above.

The first retrain scored 1.768. When two arrivals are seen in the same second, their order depends on which days are read together. `save_model.py` now reads the same days as the comparison and still trains only on rows before Nov 25. Differences of about 0.001 are noise.

## 5. Checks
- **Baseline:** 1.802 was reproduced before any change.
- **Made-up examples:** all 7 tests pass. With buses reaching B at 4:28, 4:49 and 5:04 and a prediction at 5:00, the code picks 4:49. If the 4:49 arrival is not seen until 5:02, it picks 4:28.
- **Real rows:** a separate, simple version of the calculation gave the same answer on all 9,000 sampled rows, from three pairs of days. None of the trips used in those rows was seen after prediction time.
- **Missing data:** 11.8% of training rows (1,022,274) and 7.8% of test rows (67,983) have no road data.
- **Bug found and fixed:** 17 cleaned files (Nov 23 to Dec 9) did not say which timetable they used, which left the clue blank for the whole practice test. The code now works out the timetable. Recalculated scheduled times had no disagreements across 1,231,334 rows.
- **Script check:** `test_new_days.py` also ran on Dec 20 (1.667, Dayton 1.867). That day had been seen before, so it is not new evidence.

## 6. Known limits
- **Scheduled waits can look like a fast road.** Buses wait at some stops to get back on schedule. A late bus that shortens its wait seems to gain time there (one gained 8 minutes), but a bus that is on time would not. The clue does not separate these waits from real traffic.
- **The clue is often old.** It averages about 30 minutes old, and about 82% of the stretches ahead have data.
- **Early and very late buses are still the main weakness.** Dayton is better on both.
- **This is a practice score.** These two weeks are also used to choose inputs. The final test, Dec 24 onward, has not been opened or scored.
- **Narrow test.** Only 20 minutes ahead has been tested, and only in late November and December.
