> These results were replaced by report 09 (09-road-slowness.md).
# LateBus: look-ahead fix and error breakdown

Practice test only: Nov 25 to Dec 8, 2026. The model trains on July 10 to Nov 24. No new inputs were added, and the locked days (Dec 9 onward) were not scored. Scores are average miss in minutes (MAE, lower is better), 20 minutes before scheduled arrival.

## 1. Look-ahead fix
A past arrival now counts as known only from the later of its arrival_time and feed_timestamp. About 9.5% of arrivals were confirmed after they happened (median 31 seconds, at most 120).

| Our model | Before | After | Dayton |
|---|---|---|---|
| Buses with an ID (874,220) | 1.803 | 1.802 | 1.926 |
| All buses (909,816) | 1.832 | 1.831 | 2.007 |

The look-ahead was not inflating the score.

## 2. Baselines

| Method | With an ID | All buses |
|---|---|---|
| Always on time | 2.699 | 2.750 |
| As late as it is now | 2.606 | 2.654 |
| Dayton's prediction | 1.926 | 2.007 |
| Dayton + training median (+0.067 min) | 1.930 | 2.008 |
| **Our model** | **1.802 (6.4% better)** | **1.831 (8.8% better)** |

The median is taken over training rows with an ID. A constant correction does not improve Dayton's prediction, so it does not explain our lead.

## 3. Vehicle ID check
Confirmed. The ID comes from the last snapshot at or before the 20-minute mark, no more than 120 seconds old. For 4,000 sampled arrivals on Dec 2, the ID and Dayton's prediction matched the raw data every time.

One related step does use later information: rows with no ID (then or at arrival) and a delay of exactly 0 are dropped as fake. This removes 1,094 rows from the main score. Keeping them changes little:

| Fake rows kept | Arrivals | Dayton | Our model | Gain |
|---|---|---|---|---|
| With an ID | 875,314 | 1.928 | 1.803 | 6.5% |
| All buses | 913,774 | 2.002 | 1.836 | 8.3% |

## 4. Error by how late the bus really was

| Actual delay | Arrivals | Dayton | Our model | Gain |
|---|---|---|---|---|
| Over 1 min early | 38,014 | 2.13 | 3.02 | -42.0% |
| Within 1 min | 264,848 | 1.62 | 1.47 | 9.1% |
| 1-3 min late | 284,129 | 1.45 | 0.89 | 39.0% |
| 3-5 min late | 154,530 | 1.82 | 1.63 | 10.3% |
| 5-10 min late | 115,229 | 2.83 | 3.40 | -20.2% |
| Over 10 min late | 17,470 | 8.85 | 10.04 | -13.4% |

**This is the main weakness.** The model wins on typical delays and loses on early and very late buses. Buses over 5 minutes late are 15% of arrivals. Grouping by the actual outcome favors guesses near the middle for typical buses and penalizes them for unusual ones, so some of this pattern is expected.

## 5. Error by hour

| Hour | Arrivals | Dayton | Our model | Gain |
|---|---|---|---|---|
| 0 | 16,548 | 1.94 | 1.91 | 1.7% |
| 1 | 52 | 1.78 | 1.78 | 0.3% |
| 4 | 280 | 2.21 | 1.51 | 31.4% |
| 5 | 21,629 | 1.76 | 1.61 | 8.9% |
| 6 | 48,629 | 1.78 | 1.72 | 3.5% |
| 7 | 54,093 | 1.88 | 1.73 | 8.1% |
| 8 | 53,338 | 1.89 | 1.76 | 7.2% |
| 9 | 55,126 | 1.92 | 1.74 | 9.2% |
| 10 | 53,053 | 1.74 | 1.63 | 6.1% |
| 11 | 53,951 | 1.81 | 1.76 | 2.5% |
| 12 | 53,682 | 1.81 | 1.80 | 0.5% |
| 13 | 54,164 | 1.85 | 1.80 | 2.6% |
| 14 | 50,692 | 1.96 | 1.89 | 3.5% |
| 15 | 51,525 | 2.09 | 2.01 | 4.0% |
| 16 | 51,291 | 1.99 | 1.97 | 1.0% |
| 17 | 52,908 | 2.06 | 1.98 | 4.0% |
| 18 | 53,017 | 2.20 | 1.98 | 10.3% |
| 19 | 32,997 | 1.93 | 1.81 | 6.0% |
| 20 | 30,815 | 2.06 | 1.86 | 9.9% |
| 21 | 29,256 | 1.86 | 1.63 | 12.3% |
| 22 | 27,838 | 2.07 | 1.71 | 17.6% |
| 23 | 29,336 | 1.95 | 1.51 | 22.3% |

The lead is largest from 6 PM to midnight and smallest from 11 AM to 5 PM.

## 6. Error by route

| Route | Arrivals | Dayton | Our model | Gain |
|---|---|---|---|---|
| 01 | 38,922 | 2.70 | 2.25 | 16.5% |
| 02 | 53,956 | 1.89 | 1.75 | 7.6% |
| 03 | 24,278 | 2.16 | 1.93 | 10.7% |
| 04 | 43,087 | 2.18 | 1.99 | 9.0% |
| 06 | 47,490 | 1.96 | 1.88 | 4.4% |
| 07 | 61,565 | 2.11 | 1.96 | 7.2% |
| 08 | 60,841 | 2.16 | 1.91 | 11.8% |
| 09 | 53,879 | 1.62 | 1.56 | 3.9% |
| 12 | 69,673 | 1.87 | 1.81 | 3.3% |
| 16 | 62,485 | 1.91 | 1.84 | 3.8% |
| 17 | 66,347 | 1.87 | 1.89 | -1.1% |
| 18 | 60,145 | 1.80 | 1.77 | 2.0% |
| 19 | 57,793 | 1.94 | 1.83 | 5.5% |
| 22 | 45,660 | 1.92 | 1.74 | 9.1% |
| 43 | 4,122 | 1.87 | 1.92 | -2.6% |
| 44 | 5,265 | 2.36 | 2.01 | 15.0% |
| 55 | 816 | 1.94 | 1.67 | 13.7% |
| 71 | 54,185 | 1.57 | 1.42 | 9.6% |
| FLYER | 23,411 | 1.10 | 1.12 | -1.1% |
| X12 | 34,161 | 1.83 | 1.74 | 5.2% |
| X6 | 6,139 | 1.77 | 1.75 | 0.7% |

We beat Dayton on 18 of 21 routes. Routes 17, 43 and FLYER are slightly worse.

## 7. For the next step
New inputs should be judged on two things: the overall score (1.802 to beat) and the error on buses more than 5 minutes late.
