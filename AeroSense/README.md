# AeroSense AI | Experimental turbulence modelling

Can prior motion and report latency improve estimates of a moving patch of turbulent energy? Experiments combine simulation and observational benchmarks. **Not validated for aviation decisions.**

[Interactive dashboard](https://ikboloy.github.io/aero29.html) · [Hugging Face Space](https://huggingface.co/spaces/Ikbola/AeroSense-29) · [Working paper](https://github.com/Ikboloy/colab/blob/main/AeroSense/working-paper-29.md)

**Latest result · June holdout:** Longer histories helped identify recurring signals. No variant detected a positive target after 30 minutes without a recorded positive. [Run experiment 29](https://colab.research.google.com/github/Ikboloy/colab/blob/main/AeroSense/AeroSense_29.ipynb) · [Compare results](#29--june-replication)

[Open experiment 13 in Colab](https://colab.research.google.com/github/Ikboloy/colab/blob/main/AeroSense/AeroSense_13.ipynb) · [Observed EDR results](#13--observed-peak-edr)

Run any notebook top to bottom in Google Colab or Jupyter with Python 3.11, NumPy and Matplotlib. Experiments 13–29 need SciPy and internet access for NOAA archives. No API keys needed.

| Experiment | Finding |
|---|---|
| [01 · Model 2D transport and decay](AeroSense_01.ipynb) | At 20 m/s crosswind, relative energy at the original point after 600 s was 29.42%. |
| [02 · Extend Gaussian transport to 3D shear](AeroSense_02.ipynb) | 15/15 checks recovered the 2D limit. |
| [03 · Compare temperature and pressure against soundings](AeroSense_03.ipynb) | 36 levels across six sample profiles: pressure MAE 7.56 → 0.398 hPa with an extra local observation. |
| [04 · Check PDE residuals and wind sensitivity](AeroSense_04.ipynb) | 36-point PDE check: halving step sizes reduced max residual by ~4×. |
| [05 · Audit pilot report latency and pair availability](AeroSense_05.ipynb) | 29 high-altitude PIREPs: median archive delay 851 s. No suitable pairs. |
| [06 · Compare delay-aware and naive simulations](AeroSense_06.ipynb) | Delay correction helped drifting simulations but lost to zero for stationary cases. |
| [07 · Train a synthetic regime gate and stress-test switches](AeroSense_07.ipynb) | 83.95% synthetic regime classification, not turbulence warning accuracy. |
| [08 · Calibrate forecast intervals and evaluate shift](AeroSense_08.ipynb) | Intervals undercovered when motion switched. See below. |
| [09 · Compare coverage and width](AeroSense_09.ipynb) | Two-regime calibration recovered ~90% switch coverage at the cost of wider intervals. |
| [10 · Sequence gates](AeroSense_10.ipynb) | Logistic led stable cases; equal weights led forced switches. |
| [11 · Observed daily wind](AeroSense_11.ipynb) | Linear regression led both 2015 holdouts. |
| [12 · Upper-air shear and stability](AeroSense_12.ipynb) | 44 matched levels; peak shear depends on layer thickness. |
| [13 · Observed peak EDR](AeroSense_13.ipynb) | About 98% zero targets; inspect positive cases separately. |
| [14 · Six-date EDR classification](AeroSense_14.ipynb) | Fewer false alarms but more misses; F1 improved only at 5 min. |
| [15 · Tree ensembles and thresholds](AeroSense_15.ipynb) | Catching more positives increased false alarms. Requires scikit-learn. |
| [16 · False-positive budget](AeroSense_16.ipynb) | Pooled FPR stayed below 1%, but both horizons exceeded it on Jan 21. Requires scikit-learn. |
| [17 · Adaptive thresholds](AeroSense_17.ipynb) | At 5 minutes, 12 more hits cost 85 extra false positives. Requires scikit-learn. |
| [18 · Wind and temperature](AeroSense_18.ipynb) | Sparse weather coverage; no gain after quiet histories. Requires scikit-learn. |
| [19 · Previous-day NCEP weather](AeroSense_19.ipynb) | Higher 10-minute recall with more false positives. Requires scikit-learn and netCDF4. |
| [20 · Later-week evaluation](AeroSense_20.ipynb) | Onboard leads at both matched false-positive rates. Requires scikit-learn and netCDF4. |
| [21 · PyTorch LSTM](AeroSense_21.ipynb) | Slight AP gains but fewer hits at frozen thresholds. Requires PyTorch and scikit-learn. |
| [22 · LSTM stability](AeroSense_22.ipynb) | Five seeds, two unseen weeks; no clear recall advantage. Requires PyTorch and scikit-learn. |
| [23 · Self-attention](AeroSense_23.ipynb) | March holdout: LSTM led frozen recall; Transformer did not consistently improve it. Requires PyTorch and scikit-learn. |
| [24 · Daily threshold calibration](AeroSense_24.ipynb) | Fewer 10-minute false alarms, more 5-minute false alarms. Requires scikit-learn. |
| [25 · Sample-count calibration](AeroSense_25.ipynb) | Longer windows did not improve both recall and false alarms. Requires scikit-learn. |
| [26 · Equal-weight ensemble](AeroSense_26.ipynb) | Matched LSTM recall with no reduction in false positives. Requires PyTorch and scikit-learn. |
| [27 · Shared misses](AeroSense_27.ipynb) | No detections after five minutes without positive reports. Requires PyTorch and scikit-learn. |
| [28 · Longer EDR histories](AeroSense_28.ipynb) | May recall improved for recurring signals; no hits after 30 minutes without positives. Requires scikit-learn. |
| [29 · June replication](AeroSense_29.ipynb) | Wind and temperature changes helped five-minute recall but hurt ten-minute recall. Requires scikit-learn. |

## 08 · Can the model flag unreliable predictions?

6,000 training / 2,000 calibration / 2,000 test simulations. Same events reused across scenarios and horizons. Horizons start at message receipt. Only the delay sample comes from reported flight data. The target is normalized excess energy, not EDR.

| Horizon | Regime | 90% interval coverage | MAE all | MAE retained | MAE flagged |
|---|---|---:|---:|---:|---:|
| 5 min | Stable | 91.15% | 3.249 | 2.227 | 7.429 |
| 5 min | Reversed | 66.15% | 6.741 | 5.112 | 13.400 |
| 10 min | Stable | 90.60% | 2.649 | 1.670 | 6.602 |
| 10 min | Reversed | 67.35% | 5.264 | 3.849 | 10.977 |

Coverage uses all cases. MAE is measured in percentage points of initial peak energy. The uncertainty filter retained 80.35% and 80.15% respectively. Filtering changes the sample, not the predictions. Abrupt reversals are deliberately hidden from the predictor; high confidence cannot rule them out.

## 09 · How much wider must intervals be?

Fresh paired simulations (10,000 events, seed 21). Both methods use identical point forecasts. The second uses the larger of two calibration quantiles from stable and switched scenarios. Width is in percentage points of initial peak energy.

| Horizon | Stable coverage | Switch coverage | Mean width |
|---|---:|---:|---:|
| 5 min | 90.46% → 98.94% | 64.49% → 90.22% | 12.69 → 23.34 |
| 10 min | 90.46% → 98.91% | 65.57% → 90.15% | 9.47 → 17.17 |

This improves marginal coverage, not point accuracy. Simultaneous coverage of both scenarios remained below 90% (89.36%, 89.29%).

## 10 · Do neural gates improve point forecasts?

Same physical experts, 6,000 training events and 5,000 fresh paired simulations. Mean absolute error in percentage points of initial peak energy (lower is better); neural rows average three fits.

| Gate | Stable 5 min | Stable 10 min | Switch 5 min | Switch 10 min |
|---|---:|---:|---:|---:|
| Logistic | 3.4282 | 2.7253 | 6.8602 | 5.3788 |
| LSTM | 3.4525 | 2.7391 | 6.8253 | 5.3521 |
| Transformer | 3.5760 | 2.8290 | 6.5846 | 5.1672 |
| Equal | 4.6970 | 3.6831 | 4.6886 | 3.6961 |

Six synthetic steps contain no additional regime signal beyond total displacement. Equal weighting hedges against a forced switch but loses under stability. The switch is hidden, so these results do not support selecting a model using future regime labels.

## 11 · Can sequence models beat simple next-day wind forecasts?

[NOAA observations via Vega](https://vega.github.io/vega-datasets/datasets/weather/). Train on Seattle 2012–14 (1,089 seven-day windows), then predict each day of 2015 from the preceding week without refitting (365 per city). New York is geographically held out. Neural MAEs average three fits.

| Model | Seattle MAE (m/s) | New York MAE (m/s) |
|---|---:|---:|
| Persistence | 1.1082 | 1.6701 |
| Seattle training mean | 1.0501 | 1.8414 |
| Linear | 0.9429 | 1.4338 |
| LSTM | 0.9548 | 1.6669 |
| Transformer | 0.9783 | 1.6720 |

Linear regression had the lowest error in both cities. One year of surface wind does not validate short-horizon turbulence forecasts.

## 12 · How sensitive is shear to vertical spacing?

Matched temperature, pressure and wind at 44 heights in five MetPy profiles from 03–04. Of 39 adjacent layers, 17 were at least 300 m thick. The maximum over all layers (395.57 m/s per km) came from only 9 m of separation and is sensitive to rounding.

At minimum thicknesses of 150, 300 and 500 m the same [May 4 sample](https://github.com/Unidata/MetPy/blob/main/staticdata/may4_sounding.txt) layer led: 9,330–10,049 m, 300 → 269 hPa, −43.5 → −49.0 °C, 38 → 73 kt at 245°. Vector shear was 25.04 m/s per km and dry bulk Richardson number 0.151. These are descriptive diagnostics, not confirmed turbulence.

## 13 · Observed peak EDR

[NOAA MADIS ACARS](https://madis-data.ncep.noaa.gov/madisPublic1/data/archive/2020/01/09/point/acars/netcdf/) · 9 January 2020, 00 UTC. 7,611 usable maxEDR records; 5,174 at 8.5–11.5 km. Pair unique observations by encoded aircraft ID and exact lag with ≤300 m altitude change. Errors in m²ᐟ³/s.

| Lag | Pairs / IDs | Positive targets | Last value MAE | Trailing 3 min MAE | Last value MAE on positives |
|---|---:|---:|---:|---:|---:|
| 5 min | 3,569 / 109 | 69 | 0.00138 | 0.00148 | 0.04142 |
| 10 min | 2,660 / 98 | 52 | 0.00142 | 0.00151 | 0.03638 |

Persistence had lower MAE, smoothing had lower RMSE. Zeros dominate; a positive target is not a severity classification. Overlapping observations, one hour only. No usable receipt times or matching profiles from 12. This is an observation-time baseline, not validation of earlier AI models.

## 14 · Does recent EDR history improve on persistence?

[Run in Colab](https://colab.research.google.com/github/Ikboloy/colab/blob/main/AeroSense/AeroSense_14.ipynb). NOAA MADIS 00 UTC hour on six dates in January 2020. Fit on 10–12, select thresholds by F1 on 13, test on 14–15. Positive = recorded maxEDR > 0, not a hazard threshold.

| Lag / pairs | Method | Hits | False alarms | Misses | F1 |
|---|---|---:|---:|---:|---:|
| 5 min / 6,489 | Persistence | 65 | 164 | 134 | 0.3037 |
| 5 min / 6,489 | Logistic | 55 | 29 | 144 | 0.3887 |
| 10 min / 4,756 | Persistence | 23 | 138 | 106 | 0.1586 |
| 10 min / 4,756 | Logistic | 11 | 18 | 118 | 0.1392 |

The classifier missed most positive reports. These are overlapping along-track pairs, not independent events. No usable receipt times.

## 15 · What does improved recall cost?

[Run in Colab](https://colab.research.google.com/github/Ikboloy/colab/blob/main/AeroSense/AeroSense_15.ipynb). January 2020, first UTC hour only. Train 10–13, tune 14–15, test 16/18/19/20 (17 returned 404). R40 targets ≥40% validation recall; F1 tunes for validation F1. Selected test results below; full comparisons and thresholds in notebook.

| Minutes | Method | Hits | Misses | False alarms | F1 |
|---|---|---:|---:|---:|---:|
| 5 | Persistence | 148 | 257 | 364 | .3228 |
| 5 | Forest, no count, R40 | 191 | 214 | 515 | .3438 |
| 5 | Boosting, F1 | 135 | 270 | 102 | .4206 |
| 10 | Persistence | 59 | 212 | 318 | .1821 |
| 10 | Logistic, F1 | 50 | 221 | 114 | .2299 |
| 10 | Boosting, R40 | 227 | 44 | 7341 | .0579 |

Of 13,723 five-minute pairs and 10,241 ten-minute pairs, 405 and 271 respectively had recorded peak EDR > 0. These are correlated reports, not independent hazards. Higher F1 did not imply fewer misses.

## 16 · Does a 1% false-positive limit transfer to new dates?

[Run in Colab](https://colab.research.google.com/github/Ikboloy/colab/blob/main/AeroSense/AeroSense_16.ipynb). January 2020, 00 UTC hour only. Train 10–15, select on 16 and 18–20, test 21–24. Maximize validation recall with at most 1% of zero targets flagged. Both horizons selected gradient boosting; the ten-minute variant omitted report count.

| Minutes | Model | Hits | Misses | False positives | Recall | FPR |
|---|---|---:|---:|---:|---:|---:|
| 5 | Persistence | 105 | 294 | 369 | 26.32% | 2.596% |
| 5 | Boosting | 101 | 298 | 110 | 25.31% | 0.774% |
| 10 | Persistence | 46 | 258 | 286 | 15.13% | 2.695% |
| 10 | Boosting | 42 | 262 | 106 | 13.82% | 0.999% |

On Jan 21 FPR reached 1.441% and 1.951%, respectively. On Jan 24 the ten-minute model missed all 55 positive reports. Recorded nonzero EDR is not a hazard classification. No real-time validation.

## 17 · Does recalibrating each day help?

[Run in Colab](https://colab.research.google.com/github/Ikboloy/colab/blob/main/AeroSense/AeroSense_17.ipynb). On Jan 24, 51 of 55 ten-minute positives had no positive report in the available five-minute history. The highest positive-case score (0.111377) fell below the fixed cutoff (0.117560). This explains the decision, not the atmospheric cause.

NOAA MADIS, Jan 25–31 2020, 00 UTC hour only. Keep experiment 16's weights fixed. Select an adaptive cutoff each day using the previous four sampled hours on separate dates, maximizing recall under 1% pooled calibration FPR.

| Lag | Threshold | Hits | Misses | False positives | Recall | FPR | Days above 1% |
|---|---|---:|---:|---:|---:|---:|---:|
| 5 min | Fixed | 101 | 437 | 143 | 18.77% | 0.576% | 1/7 |
| 5 min | Adaptive | 113 | 425 | 228 | 21.00% | 0.919% | 3/7 |
| 10 min | Fixed | 35 | 383 | 174 | 8.37% | 0.922% | 2/7 |
| 10 min | Adaptive | 36 | 382 | 164 | 8.61% | 0.869% | 2/7 |

Keep the fixed baseline. Neither rule detected any of the 42 five-minute or 36 ten-minute positive reports on Jan 30. These overlapping observations measure nonzero EDR, not independent hazardous events.

## 18 · Can weather help after five minutes without positive EDR reports?

[Run in Colab](https://colab.research.google.com/github/Ikboloy/colab/blob/main/AeroSense/AeroSense_18.ipynb). NOAA MADIS, 00 UTC hour. Fit on Jan 10–15 and 21–24, tune on Jan 25–31, test Feb 1–7 2020. Baseline includes altitude. Availability adds presence and age of a complete weather report. Weather also includes temperature, wind speed and vector components.

| Lag | Inputs | Hits | False positives | Recall | FPR | Hits after quiet history |
|---|---|---:|---:|---:|---:|---:|
| 5 min | Baseline | 485 | 459 | 45.24% | 1.983% | 1/559 |
| 5 min | Availability | 478 | 433 | 44.59% | 1.871% | 1/559 |
| 5 min | Weather | 493 | 518 | 45.99% | 2.238% | 1/559 |
| 10 min | Baseline | 151 | 222 | 20.86% | 1.296% | 2/457 |
| 10 min | Availability | 162 | 206 | 22.38% | 1.203% | 0/457 |
| 10 min | Weather | 157 | 212 | 21.69% | 1.238% | 0/457 |

Only 18/559 and 8/457 positive targets after quiet histories had usable weather in the preceding window. No model maintained the 1% validation FPR budget on test. Nonzero reports do not establish hazardous turbulence.

## 19 · Does previous-day weather help?

[Run in Colab](https://colab.research.google.com/github/Ikboloy/colab/blob/main/AeroSense/AeroSense_19.ipynb). Same split as 18. Matched previous UTC day NOAA NCEP daily mean temperature and horizontal winds by nearest grid coordinates and approximate pressure level for all 24,219 five-minute and 17,853 ten-minute test pairs.

| Horizon | Features | Hits | False positives | Recall | FPR | Hits after quiet history |
|---|---|---:|---:|---:|---:|---:|
| 5 min | Onboard | 493 | 518 | 45.99% | 2.238% | 1/559 |
| 5 min | Onboard + NCEP | 493 | 568 | 45.99% | 2.454% | 4/559 |
| 10 min | Onboard | 157 | 212 | 21.69% | 1.238% | 0/457 |
| 10 min | Onboard + NCEP | 169 | 262 | 23.34% | 1.530% | 3/457 |

At 10 minutes, 12 additional hits cost 50 additional false positives. Both horizons exceeded the validation target of 1% FPR on test. Retain the onboard comparator. These are overlapping reports of nonzero maxEDR, not independent hazardous events. Reused dates and unverified data latency limit interpretation.

## 20 · Does NCEP help at equal false-positive rates?

[Run in Colab](https://colab.research.google.com/github/Ikboloy/colab/blob/main/AeroSense/AeroSense_20.ipynb). Same training as 19. New test dates: Feb 8–14 2020, 00 UTC hour. Target: nonzero maxEDR. Compare January calibration (1% FPR ceiling) with Feb 1–7 calibration (0.5% ceiling). Freeze both before testing.

| Horizon | Model | Test pairs | False positives Jan → Feb policy | Hits Jan → Feb policy | Interpolated recall at 0.5% / 1% test FPR |
|---|---|---:|---:|---:|---:|
| 5 min | Onboard | 26,557 | 296 → 61 | 168 → 90 | 24.21% / 27.53% |
| 5 min | + NCEP | 26,557 | 437 → 48 | 172 → 73 | 23.05% / 26.87% |
| 10 min | Onboard | 20,019 | 115 → 55 | 36 → 26 | 7.52% / 11.89% |
| 10 min | + NCEP | 20,019 | 169 → 53 | 35 → 23 | 6.55% / 10.19% |

The stricter policy misses more positives. Both calibration period and budget changed. Matched ROC comparisons are descriptive, not frozen policy results. Retain onboard as reference; one week of overlapping records does not establish general superiority.

## 21 · Does the LSTM improve on boosting?

[Run in Colab](https://colab.research.google.com/github/Ikboloy/colab/blob/main/AeroSense/AeroSense_21.ipynb). Same February policy and test week as 20. Each model maximizes recall under 0.5% validation FPR. GB+bins and the hybrid LSTM receive identical minute bins plus onboard summaries. AP is average precision. Last column is descriptive test ROC interpolation, separate from frozen counts.

| Horizon | Model | Hits | False positives | AP | Recall at 0.5% FPR |
|---|---|---:|---:|---:|---:|
| 5 min | GB | 90 | 61 | 20.28% | 24.21% |
| 5 min | GB+bins | 84 | 49 | 19.96% | 25.04% |
| 5 min | LSTM | 89 | 62 | 21.10% | 24.54% |
| 10 min | GB | 26 | 55 | 6.91% | 7.52% |
| 10 min | GB+bins | 27 | 56 | 6.90% | 7.52% |
| 10 min | LSTM | 13 | 33 | 7.07% | 8.01% |

Keep GB as reference. At ten minutes the LSTM missed 399 of 412 positive reports. One seed and reused dates do not establish generalization.

## 22 · Does the LSTM advantage persist?

[Run in Colab](https://colab.research.google.com/github/Ikboloy/colab/blob/main/AeroSense/AeroSense_22.ipynb). Same training and validation as 21; thresholds frozen after validation. Test Feb 15–21 and 22–28, 2020, 00 UTC hour only. Pooled recall for nonzero maxEDR, LSTM mean ± sample SD across seeds 21–25.

| Horizon | Pairs | GB | GB + minute bins | LSTM | LSTM minus GB, percentage points (95% interval) |
|---|---:|---:|---:|---:|---:|
| 5 min | 50,738 | 14.05% | 14.87% | 14.62 ± 0.35% | +0.56 (−0.86 to +2.04) |
| 10 min | 38,324 | 5.40% | 4.87% | 4.43 ± 0.85% | −0.98 (−2.49 to +0.44) |

Both intervals include zero (5,000 paired day bootstrap draws, conditional on trained models; only 14 days, potentially correlated). At five minutes, adding minute bins to GB increased hits from 155 to 164 and reduced false positives from 91 to 76. At ten minutes hits fell from 41 to 37. Keep GB as reference; validate the five-minute candidate on another period.

## 23 · Does self-attention improve recall?

[Run in Colab](https://colab.research.google.com/github/Ikboloy/colab/blob/main/AeroSense/AeroSense_23.ipynb). Test March 1–14, 2020, 00 UTC hour. Same training and calibration as 22. Each threshold was fixed using a 0.5% validation FPR ceiling. Entries are test recall / false-positive rate for nonzero maxEDR. Neural results average seeds 21–23.

| Horizon | Pairs | GB | GB + bins | LSTM | Transformer |
|---|---:|---:|---:|---:|---:|
| 5 min | 52,506 | 19.714% / 0.163% | 20.012% / 0.163% | 22.295% / 0.180% | 20.826% / 0.169% |
| 10 min | 39,522 | 9.551% / 0.392% | 9.143% / 0.363% | 10.095% / 0.377% | 9.714% / 0.359% |

Transformer minus LSTM recall: −1.47 percentage points at five minutes (95% paired day bootstrap interval −2.24 to −0.66), −0.38 at ten (−1.45 to +1.05). Transformer had fewer false positives on average than LSTM. Neither comparison with GB + bins excluded zero. At ten minutes all four exceeded 0.5% FPR in week two despite lower pooled rates. Evaluate threshold drift before changing the reference. Only 14 days; reports overlap and the target is not a hazard classification.

## 24 · Can daily recalibration stabilize false alarms?

[Run in Colab](https://colab.research.google.com/github/Ikboloy/colab/blob/main/AeroSense/AeroSense_24.ipynb). For the original GB at ten minutes, all 150 false positives on March 1–14 followed a nonzero EDR report in the last five minutes. Among negative targets with such history, the false-positive rate rose from 33/1,926 to 117/2,161 between weeks. This localizes the change without identifying its physical cause.

March 15–28, 2020, 00 UTC hour. Compare the frozen February cutoff with daily recalibration on the prior seven days and a guarded version taking the higher cutoff. Same fitted model, same 24,998 and 18,756 pairs per horizon respectively.

| Horizon | Policy | Hits | False positives | Recall | FPR | Days above 0.5% FPR |
|---|---|---:|---:|---:|---:|---:|
| 5 min | Fixed or guarded | 148 | 58 | 19.92% | 0.239% | 3/14 |
| 5 min | Rolling | 195 | 114 | 26.24% | 0.470% | 6/14 |
| 10 min | Fixed | 79 | 100 | 15.08% | 0.548% | 9/14 |
| 10 min | Rolling | 67 | 63 | 12.79% | 0.346% | 4/14 |
| 10 min | Guarded | 66 | 63 | 12.60% | 0.346% | 4/14 |

No universal replacement: rolling lost 12 hits at ten minutes and added 56 false positives at five. Week two had fewer pairs and rolling FPR exceeded 0.7% at both horizons. Check sensitivity to daily sample size before changing policy.

## 25 · Should sparse weeks use longer calibration windows?

[Run in Colab](https://colab.research.google.com/github/Ikboloy/colab/blob/main/AeroSense/AeroSense_25.ipynb). April 1–14, 2020, 00 UTC hour. Same GB and fixed threshold as 24. Expand seven prior days until 6,000 negative outcomes or 21 days. Both horizons required extension every day (5 min: 10–20 days; 10 min: 11–21 days). On April 14 the ten-minute window reached the cap with only 5,793 negatives.

| Horizon | Policy | Hits / positives | False positives | Recall | FPR |
|---|---|---:|---:|---:|---:|
| 5 min | Fixed | 65/205 | 14 | 31.71% | 0.408% |
| 5 min | Seven days | 63/205 | 11 | 30.73% | 0.321% |
| 5 min | By count | 65/205 | 17 | 31.71% | 0.495% |
| 10 min | Fixed | 34/156 | 40 | 21.79% | 1.574% |
| 10 min | Seven days | 13/156 | 16 | 8.33% | 0.629% |
| 10 min | By count | 21/156 | 28 | 13.46% | 1.101% |

On 3,636 and 2,698 pairs respectively, count-based calibration did not dominate either reference. All ten-minute policies exceeded 0.5% pooled FPR. Keep the existing baselines. These overlapping pairs measure nonzero recorded maxEDR, not independent hazardous events.

## 26 · Does averaging three models help?

[Run in Colab](https://colab.research.google.com/github/Ikboloy/colab/blob/main/AeroSense/AeroSense_26.ipynb). April 15–28, 2020, 00 UTC hour. Fit as in 23. Average probabilities within each neural family across seeds 21–23, then equally weight GB, LSTM and Transformer. Freeze each threshold on February 1–7 at a validation FPR ceiling of 0.5%.

| Model | 5 min hits / 137 | False positives | 10 min hits / 103 | False positives |
|---|---:|---:|---:|---:|
| GB | 8 | 11 | 4 | 28 |
| LSTM | 9 | 14 | 4 | 13 |
| Transformer | 8 | 14 | 2 | 8 |
| Ensemble | 9 | 14 | 4 | 15 |

On 3,316 and 2,589 test pairs, ensemble recall was 6.57% and 3.88%. Its ten-minute FPR was 0.603%, above target. The ensemble did not outperform LSTM at these thresholds. The ten-minute bootstrap contrast with GB collapsed to zero because daily hit counts matched; this does not establish equivalence. Keep GB as reference. Investigate missed nonzero EDR reports by recent EDR history before adding complexity.

## 27 · Which reports do all four methods miss?

[Run in Colab](https://colab.research.google.com/github/Ikboloy/colab/blob/main/AeroSense/AeroSense_27.ipynb). Retrospective audit of experiment 26, April 15–28, 2020. Counts are positive targets missed by **all four** methods / positive targets in each group at the original thresholds.

| History at forecast time | +5 min | +10 min |
|---|---:|---:|
| No positive in preceding five minutes including now | 115/115 | 93/93 |
| Earlier positive, now zero | 3/3 | 4/4 |
| Positive now | 9/19 | 2/6 |
| Total | 127/137 | 99/103 |

Among future positives, the first group's share rose from 52.15% to 83.94% at five minutes and 63.12% to 90.29% at ten between February validation and April testing. All five minute bins contained observations in 104/115 and 89/93 cases respectively. Missing bins alone cannot explain these misses.

Raising the ensemble validation FPR budget from 0.5% to 2% produced no hits in the first group. Overall hits / false positives changed from 9 / 14 to 19 / 61 at five minutes and 4 / 15 to 4 / 71 at ten. Keep the original thresholds for comparison. Test longer histories on later dates. This describes recorded maxEDR, not physical onset or independent hazardous events.

## 28 · Can older reports help after five quiet minutes?

[Run in Colab](https://colab.research.google.com/github/Ikboloy/colab/blob/main/AeroSense/AeroSense_28.ipynb). May 1–28, 2020. Compare GB on identical rows with observations in both older intervals. Refit on similarly restricted January rows and freeze cutoffs on February validation at ≤0.5% FPR. Different cohort from 27; compare within this table only.

| Horizon | History | Hits | Recall | False positives | FPR | Hits after five quiet minutes |
|---|---|---:|---:|---:|---:|---:|
| +5 min | 5 min | 5/78 | 6.41% | 13 | 0.456% | 0/67 |
| +5 min | 15 min | 13/78 | 16.67% | 13 | 0.456% | 8/67 |
| +5 min | 30 min | 24/78 | 30.77% | 18 | 0.632% | 19/67 |
| +10 min | 5 min | 1/44 | 2.27% | 14 | 0.739% | 0/43 |
| +10 min | 15 min | 14/44 | 31.82% | 10 | 0.528% | 13/43 |
| +10 min | 30 min | 20/44 | 45.45% | 20 | 1.055% | 19/43 |

Of 2,927 and 1,939 pairs, only 78 and 44 had positive targets. All quiet-window hits followed a positive 5–30 minutes earlier. No model caught any of the 14 or 11 positives without such history across the full window. Thirty minutes increased recall but exceeded the validation FPR target at both horizons. Validate 15 minutes on later dates. Quiet describes available reports, not continuous calm or physical onset.

## 29 · June replication

[Notebook and outputs](AeroSense_29.ipynb). Same January training and February validation as 28. June 1–30, 2020, 00 UTC only. Each cell shows **hits / false positives**. Timing adds weather availability, observation span and age. Weather further adds along-track temperature and wind vector changes per minute.

| History | +5 min (296 positive / 5,894 pairs) | +10 min (184 positive / 4,087 pairs) |
|---|---:|---:|
| 5 min | 99 / 40 | 20 / 25 |
| 15 min | 109 / 40 | 42 / 45 |
| 15 min + timing | 113 / 47 | 44 / 38 |
| 15 min + weather | 122 / 51 | 32 / 47 |
| 30 min | 102 / 32 | 51 / 60 |
| 30 min + timing | 110 / 37 | 48 / 39 |
| 30 min + weather | 114 / 38 | 46 / 38 |

At +5 min the highest recall was 41.22% (15 min + weather), at +10 min 27.72% (30 min baseline). Every variant exceeded 0.5% test FPR. Usable 15-minute weather changes covered only 490 and 350 pairs respectively. No method detected any of the 22 or 15 positives after 30 minutes without a recorded positive. Keep the baseline; this tests recurrence, not validated hazard onset.
