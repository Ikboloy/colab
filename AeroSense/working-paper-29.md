# Does longer aircraft report history improve short-horizon prediction of nonzero maxEDR?
Ikboloy Sobirova · [ORCID](https://orcid.org/0009-0009-8032-9837) · Independent research · Working paper v1, 29 December 2026 · Not peer reviewed

## Abstract
On a June 2020 temporal holdout, extending the history of aircraft reports from five to thirty minutes increased average precision from 41.36% to 64.01% at five minutes and from 21.77% to 35.22% at ten minutes. The observed gains concern recurring reports. None of seven variants detected a positive target without a recorded positive in the preceding thirty minutes at the selected thresholds.

## Design
NOAA MADIS ACARS, 00 UTC hour only. NumPy, SciPy, scikit-learn and internet. Train Jan 10–15 and 21–24, select cutoffs Feb 1–7, test June 1–30 2020. Target: recorded maxEDR > 0 exactly 5 or 10 minutes later for the same aircraft, unique timestamps at 8.5–11.5 km and endpoint altitude difference ≤300 m.

For a matched comparison require forecast time at or after 00:30 and observations in both older intervals. All models use the same rows. Baseline: 13 onboard summaries. Add peak, mean, positive fraction, count and age of latest positive (upper bound if absent) for ages [5,15) and then [15,30) minutes. Coverage may have gaps. Quiet means no positive report aged under five minutes; it does not prove calm air.

Maximize validation recall under 0.5% validation false-positive rate (FPR) and freeze thresholds. AP = average precision. The matched subset excludes shorter tracks; overlapping windows and unverified receipt times limit inference. Not a flight safety forecast.

At 15 and 30 minutes compare the original baseline, timing alone (availability, elapsed time and age of last usable weather report) and timing plus two changes. Use first and last complete QC-filtered reports within 150 m of current altitude and at least three minutes apart. Divide temperature difference (K) and horizontal wind vector difference magnitude (m/s) by elapsed minutes. Zero placeholders with a missing indicator. These are changes along a moving aircraft's path, not local time derivatives or vertical shear. NoPriorTP requires no positive in available reports across 30 minutes.

Each horizon uses a separate gradient boosting classifier with 80 depth-two trees, minimum leaf size 20 and seed 15. Missing numeric values use training medians. Training/validation counts were 15,659/10,106 and 10,510/6,567 respectively. The June sample contained 296 positives among 5,894 pairs at +5 and 184 among 4,087 at +10. These are overlapping pairs, not independent flights.

## Results
Horizon | History and features | TP | FP | Recall % | FPR % | AP %
---|---|---:|---:|---:|---:|---:
5 min | 5m · base | 99 | 40 | 33.45 | 0.715 | 41.358
5 min | 15m · base | 109 | 40 | 36.82 | 0.715 | 56.792
5 min | 15m · timing | 113 | 47 | 38.18 | 0.840 | 56.846
5 min | 15m · weather | 122 | 51 | 41.22 | 0.911 | 57.552
5 min | 30m · base | 102 | 32 | 34.46 | 0.572 | 64.009
5 min | 30m · timing | 110 | 37 | 37.16 | 0.661 | 63.631
5 min | 30m · weather | 114 | 38 | 38.51 | 0.679 | 64.564
10 min | 5m · base | 20 | 25 | 10.87 | 0.641 | 21.77
10 min | 15m · base | 42 | 45 | 22.83 | 1.153 | 30.64
10 min | 15m · timing | 44 | 38 | 23.91 | 0.974 | 32.124
10 min | 15m · weather | 32 | 47 | 17.39 | 1.204 | 32.058
10 min | 30m · base | 51 | 60 | 27.72 | 1.537 | 35.215
10 min | 30m · timing | 48 | 39 | 26.09 | 0.999 | 40.391
10 min | 30m · weather | 46 | 38 | 25.00 | 0.974 | 39.559

## Interpretation
At +10, adding timing to 30 minutes of history reduced false positives from 60 to 39 while losing three true positives. Adding weather changes to timing reduced AP by 0.832 percentage points at this horizon but raised it by 0.933 points at +5. The direction is inconsistent. Weather coverage also changes with window length, so these contrasts cannot isolate a physical mechanism.

All June false-positive rates exceeded the validation ceiling. Detection was 0/22 and 0/15 in the no-prior-positive subsets. Missing reports prevent interpreting these as confirmed new turbulence events. The small counts and dependence between windows preclude strong generalization. A future replication should hold out additional UTC hours, compare against a persistence rule and estimate paired uncertainty by resampling complete days. No operational use is supported.

## Reproduction
[Experiment 29: source URLs, input hashes, filters, training and saved outputs](./AeroSense_29.ipynb) · [Interactive results](https://ikboloy.github.io/aero29.html). Run the notebook from a fresh kernel with internet access. Values here are descriptive summaries of the saved run.
