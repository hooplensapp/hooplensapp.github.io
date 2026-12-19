# Hoop Lens Tennis: walk-forward backtest

Window **2023-01 to 2026-06**, levels G,M,A,F, 4000 sims/match, generated 2026-12-19 20:25 UTC.

## Verdict (plain English)

- Match winner vs market: no closing odds in the evaluated rows, so the most important honesty check could not be run.

**Per prop stat:**

- **games_won**: CANDIDATE: beats naive trailing-10 baseline (CRPS 2.159 vs 2.642); roughly calibrated (ECE 0.034, n=41165); >=58% picks hit 73.2% of 31810 (significantly above the 54.2% break-even)
- **aces**: CANDIDATE: beats naive trailing-10 baseline (CRPS 1.602 vs 1.924); well calibrated (ECE 0.013, n=39729); >=58% picks hit 70.9% of 29501 (significantly above the 54.2% break-even)
- **dfs**: CANDIDATE: beats naive trailing-10 baseline (CRPS 1.179 vs 1.279); roughly calibrated (ECE 0.046, n=38918); >=58% picks hit 65.2% of 25285 (significantly above the 54.2% break-even)
- **bp_won**: CANDIDATE: beats naive trailing-10 baseline (CRPS 0.966 vs 1.161); well calibrated (ECE 0.023, n=38938); >=58% picks hit 72.9% of 27578 (significantly above the 54.2% break-even)
- **fantasy**: CANDIDATE: beats naive trailing-10 baseline (CRPS 5.597 vs 6.764); well calibrated (ECE 0.005, n=42499); >=58% picks hit 69.5% of 28495 (significantly above the 54.2% break-even)
- **total_games**: CANDIDATE: beats naive trailing-10 baseline (CRPS 3.461 vs 4.044); roughly calibrated (ECE 0.046, n=20919); >=58% picks hit 70.1% of 10102 (significantly above the 54.2% break-even)

**Caveats:**

- Prop lines here are SYNTHETIC (trailing-10 averages rounded to .5), not real PrizePicks lines. Real lines are sharper, so hit rates here are an upper bound on what to expect live.
- The model is refit monthly in this backtest; trailing lines use matches up to the day before, so the lines have slightly fresher information than the model (conservative for the model).
- Retired matches are excluded from prop grading (PrizePicks generally voids them); included for match winner.

## Run & sampling

- Eligible matches: 22747, evaluated: 22747 (all), prediction errors: 0.
- Runtime 1377s (fit 714s, predict 645s, 28.3 ms/match wall, 2 worker(s)); budget 40.0 min.
- Note: derived games/sets from raw score on 901 rows

## 1. Match winner vs closing odds

Log loss lower is better. Diff = model − market with bootstrap 90% CI (negative = model better). ROI column = flat-stake bets where model edge > 4% over de-vigged close. ⚠️ = small sample.

| slice | matches | w/ odds | model LL | market LL | LL diff [90% CI] | best blend LL | bets / ROI @4% |
|---|---|---|---|---|---|---|---|
| overall | 22747 | 0 | 0.6178 | n/a | n/a | n/a | n/a |
| tour=atp | 13958 | 0 | 0.6176 | n/a | n/a | n/a | n/a |
| tour=wta | 8789 | 0 | 0.6181 | n/a | n/a | n/a | n/a |
| surface=Clay | 6891 | 0 | 0.6189 | n/a | n/a | n/a | n/a |
| surface=Grass | 2428 | 0 | 0.6199 | n/a | n/a | n/a | n/a |
| surface=Hard | 13428 | 0 | 0.6168 | n/a | n/a | n/a | n/a |
| level=A | 11693 | 0 | 0.6270 | n/a | n/a | n/a | n/a |
| level=F | 135 | 0 | 0.6295 | n/a | n/a | n/a | n/a |
| level=G | 4995 | 0 | 0.5870 | n/a | n/a | n/a | n/a |
| level=M | 5924 | 0 | 0.6253 | n/a | n/a | n/a | n/a |
| best_of=3 | 20907 | 0 | 0.6233 | n/a | n/a | n/a | n/a |
| best_of=5 | 1840 | 0 | 0.5556 | n/a | n/a | n/a | n/a |
| history=established | 20589 | 0 | 0.6208 | n/a | n/a | n/a | n/a |
| history=thin(<20 prior matches) | 2158 | 0 | 0.5887 | n/a | n/a | n/a | n/a |


## 2. Prop calibration vs synthetic trailing-10 lines

CRPS/MAE lower is better; naive = trailing-10 values (ensemble) / their mean (point). Picks = model P(over) ≥ 58% (over) or ≤ 42% (under); break-even 54.2%.

| stat | slice | graded | push | ECE | over rate | picks | hit rate [90% CI] | MAE model/naive | CRPS model/naive |
|---|---|---|---|---|---|---|---|---|---|
| games_won | overall | 41165 | 5.3% | 0.034 | 53.7% | 31810 | 73.2% [72.8%, 73.6%] | 3.01 / 3.58 | 2.16 / 2.64 |
| games_won | tour=atp | 25493 | 5.4% | 0.035 | 51.2% | 19773 | 74.0% [73.5%, 74.5%] | 3.07 / 3.72 | 2.19 / 2.78 |
| games_won | tour=wta | 15672 | 5.1% | 0.031 | 57.8% | 12037 | 71.9% [71.2%, 72.6%] | 2.91 / 3.35 | 2.11 / 2.41 |
| aces | overall | 39729 | 7.3% | 0.013 | 44.8% | 29501 | 70.9% [70.4%, 71.3%] | 2.27 / 2.62 | 1.60 / 1.92 |
| aces | tour=atp | 25187 | 5.7% | 0.021 | 45.8% | 19326 | 72.1% [71.5%, 72.6%] | 2.64 / 3.11 | 1.87 / 2.29 |
| aces | tour=wta | 14542 | 10.0% | 0.026 | 43.0% | 10175 | 68.6% [67.9%, 69.4%] | 1.65 / 1.82 | 1.16 / 1.31 |
| dfs | overall | 38918 | 9.2% | 0.046 | 45.3% | 25285 | 65.2% [64.7%, 65.7%] | 1.66 / 1.76 | 1.18 / 1.28 |
| dfs | tour=atp | 24143 | 9.6% | 0.051 | 45.3% | 16445 | 66.2% [65.5%, 66.8%] | 1.55 / 1.66 | 1.10 / 1.21 |
| dfs | tour=wta | 14775 | 8.5% | 0.038 | 45.5% | 8840 | 63.4% [62.6%, 64.3%] | 1.85 / 1.91 | 1.31 / 1.40 |
| bp_won | overall | 38938 | 9.1% | 0.023 | 47.6% | 27578 | 72.9% [72.5%, 73.4%] | 1.38 / 1.61 | 0.97 / 1.16 |
| bp_won | tour=atp | 24125 | 9.7% | 0.032 | 44.9% | 17294 | 73.8% [73.2%, 74.3%] | 1.28 / 1.53 | 0.89 / 1.10 |
| bp_won | tour=wta | 14813 | 8.3% | 0.012 | 51.9% | 10284 | 71.5% [70.8%, 72.2%] | 1.54 / 1.75 | 1.08 / 1.27 |
| fantasy | overall | 42499 | 0.8% | 0.005 | 49.4% | 28495 | 69.5% [69.1%, 70.0%] | 8.46 / 10.06 | 5.60 / 6.76 |
| fantasy | tour=atp | 26478 | 0.8% | 0.006 | 49.0% | 17572 | 70.0% [69.5%, 70.6%] | 8.38 / 10.07 | 5.56 / 6.81 |
| fantasy | tour=wta | 16021 | 0.8% | 0.012 | 49.9% | 10923 | 68.7% [68.0%, 69.4%] | 8.60 / 10.06 | 5.66 / 6.70 |
| total_games | overall | 20919 | 2.3% | 0.046 | 45.3% | 10102 | 70.1% [69.4%, 70.9%] | 5.07 / 5.74 | 3.46 / 4.04 |
| total_games | tour=atp | 13129 | 2.0% | 0.041 | 46.2% | 7256 | 73.3% [72.4%, 74.1%] | 5.26 / 6.23 | 3.59 / 4.43 |
| total_games | tour=wta | 7790 | 2.8% | 0.055 | 43.8% | 2846 | 62.1% [60.6%, 63.6%] | 4.76 / 4.93 | 3.25 / 3.41 |


Other splits (surface / level / best_of / history) are in the JSON under props.<stat>.by_*.


<details><summary>Reliability: games_won</summary>

| bin | n | mean P(over) | observed over |
|---|---|---|---|
| 0.0-0.1 | 327 | 0.059 | 0.064 |
| 0.1-0.2 | 1163 | 0.157 | 0.148 |
| 0.2-0.3 | 3477 | 0.258 | 0.206 |
| 0.3-0.4 | 5495 | 0.350 | 0.303 |
| 0.4-0.5 | 5756 | 0.453 | 0.421 |
| 0.5-0.6 | 5679 | 0.549 | 0.520 |
| 0.6-0.7 | 5946 | 0.652 | 0.617 |
| 0.7-0.8 | 6343 | 0.749 | 0.716 |
| 0.8-0.9 | 4703 | 0.846 | 0.820 |
| 0.9-1.0 | 2276 | 0.940 | 0.920 |

</details>


<details><summary>Reliability: aces</summary>

| bin | n | mean P(over) | observed over |
|---|---|---|---|
| 0.0-0.1 | 1419 | 0.062 | 0.097 |
| 0.1-0.2 | 3756 | 0.155 | 0.175 |
| 0.2-0.3 | 5599 | 0.253 | 0.271 |
| 0.3-0.4 | 6773 | 0.351 | 0.370 |
| 0.4-0.5 | 6877 | 0.449 | 0.447 |
| 0.5-0.6 | 5882 | 0.548 | 0.540 |
| 0.6-0.7 | 4509 | 0.647 | 0.638 |
| 0.7-0.8 | 2941 | 0.745 | 0.729 |
| 0.8-0.9 | 1463 | 0.844 | 0.837 |
| 0.9-1.0 | 510 | 0.939 | 0.943 |

</details>


<details><summary>Reliability: dfs</summary>

| bin | n | mean P(over) | observed over |
|---|---|---|---|
| 0.0-0.1 | 164 | 0.077 | 0.165 |
| 0.1-0.2 | 1261 | 0.163 | 0.198 |
| 0.2-0.3 | 3808 | 0.256 | 0.272 |
| 0.3-0.4 | 6593 | 0.354 | 0.346 |
| 0.4-0.5 | 8541 | 0.450 | 0.420 |
| 0.5-0.6 | 8269 | 0.548 | 0.487 |
| 0.6-0.7 | 5515 | 0.645 | 0.572 |
| 0.7-0.8 | 3111 | 0.745 | 0.647 |
| 0.8-0.9 | 1363 | 0.839 | 0.750 |
| 0.9-1.0 | 293 | 0.928 | 0.860 |

</details>


<details><summary>Reliability: bp_won</summary>

| bin | n | mean P(over) | observed over |
|---|---|---|---|
| 0.0-0.1 | 429 | 0.072 | 0.042 |
| 0.1-0.2 | 2135 | 0.158 | 0.116 |
| 0.2-0.3 | 4229 | 0.254 | 0.211 |
| 0.3-0.4 | 5979 | 0.352 | 0.310 |
| 0.4-0.5 | 7009 | 0.451 | 0.424 |
| 0.5-0.6 | 7017 | 0.549 | 0.533 |
| 0.6-0.7 | 5872 | 0.647 | 0.651 |
| 0.7-0.8 | 4022 | 0.746 | 0.755 |
| 0.8-0.9 | 1874 | 0.842 | 0.844 |
| 0.9-1.0 | 372 | 0.928 | 0.933 |

</details>


<details><summary>Reliability: fantasy</summary>

| bin | n | mean P(over) | observed over |
|---|---|---|---|
| 0.0-0.1 | 449 | 0.069 | 0.058 |
| 0.1-0.2 | 1956 | 0.157 | 0.159 |
| 0.2-0.3 | 4244 | 0.255 | 0.250 |
| 0.3-0.4 | 6629 | 0.353 | 0.361 |
| 0.4-0.5 | 8641 | 0.451 | 0.459 |
| 0.5-0.6 | 8594 | 0.549 | 0.554 |
| 0.6-0.7 | 6642 | 0.646 | 0.646 |
| 0.7-0.8 | 3706 | 0.744 | 0.749 |
| 0.8-0.9 | 1413 | 0.838 | 0.842 |
| 0.9-1.0 | 225 | 0.926 | 0.924 |

</details>


<details><summary>Reliability: total_games</summary>

| bin | n | mean P(over) | observed over |
|---|---|---|---|
| 0.0-0.1 | 12 | 0.085 | 0.000 |
| 0.1-0.2 | 185 | 0.164 | 0.178 |
| 0.2-0.3 | 879 | 0.261 | 0.241 |
| 0.3-0.4 | 3700 | 0.360 | 0.310 |
| 0.4-0.5 | 8134 | 0.451 | 0.404 |
| 0.5-0.6 | 4720 | 0.544 | 0.487 |
| 0.6-0.7 | 1416 | 0.636 | 0.580 |
| 0.7-0.8 | 265 | 0.740 | 0.702 |
| 0.8-0.9 | 302 | 0.857 | 0.848 |
| 0.9-1.0 | 1306 | 0.967 | 0.944 |

</details>


## 3. Data coverage (tour level, no walkovers)

| year | tour | matches | full serve stats | results only | % full | closing odds | total-games line |
|---|---|---|---|---|---|---|---|
| 2015 | atp | 4467 | 3578 | 889 | 80.1 | 0 | 0 |
| 2015 | wta | 2487 | 1942 | 545 | 78.1 | 0 | 0 |
| 2016 | atp | 3926 | 3477 | 449 | 88.6 | 0 | 0 |
| 2016 | wta | 2534 | 2530 | 4 | 99.8 | 0 | 0 |
| 2017 | atp | 3948 | 3485 | 463 | 88.3 | 0 | 0 |
| 2017 | wta | 2549 | 2545 | 4 | 99.8 | 0 | 0 |
| 2018 | atp | 4074 | 3823 | 251 | 93.8 | 0 | 0 |
| 2018 | wta | 2546 | 2539 | 7 | 99.7 | 0 | 0 |
| 2019 | atp | 3776 | 3765 | 11 | 99.7 | 0 | 0 |
| 2019 | wta | 2401 | 2394 | 7 | 99.7 | 0 | 0 |
| 2020 | atp | 1980 | 1979 | 1 | 99.9 | 0 | 0 |
| 2020 | wta | 1078 | 1078 | 0 | 100.0 | 0 | 0 |
| 2021 | atp | 3867 | 3796 | 71 | 98.2 | 0 | 0 |
| 2021 | wta | 2175 | 2154 | 21 | 99.0 | 0 | 0 |
| 2022 | atp | 4001 | 3991 | 10 | 99.8 | 0 | 0 |
| 2022 | wta | 2342 | 2319 | 23 | 99.0 | 0 | 0 |
| 2023 | atp | 4079 | 4078 | 1 | 100.0 | 0 | 0 |
| 2023 | wta | 2516 | 2513 | 3 | 99.9 | 0 | 0 |
| 2024 | atp | 4182 | 4182 | 0 | 100.0 | 0 | 0 |
| 2024 | wta | 2600 | 2587 | 13 | 99.5 | 0 | 0 |
| 2025 | atp | 3848 | 3847 | 1 | 100.0 | 0 | 0 |
| 2025 | wta | 2409 | 2407 | 2 | 99.9 | 0 | 0 |
| 2026 | atp | 1849 | 1725 | 124 | 93.3 | 0 | 0 |
| 2026 | wta | 1264 | 1112 | 152 | 88.0 | 0 | 0 |


aces / dfs / bp_won can only be backtested where full serve stats exist; games_won / total_games need only the score.


<details><summary>Per-month sampling</summary>

| month | eligible | evaluated | fit s | predict s |
|---|---|---|---|---|
| 2023-01 | 798 | 798 | 18.8 | 24.2 |
| 2023-02 | 709 | 709 | 17.3 | 18.9 |
| 2023-03 | 449 | 449 | 18.0 | 12.0 |
| 2023-04 | 671 | 671 | 18.0 | 17.8 |
| 2023-05 | 726 | 726 | 16.9 | 21.5 |
| 2023-06 | 426 | 426 | 17.5 | 11.5 |
| 2023-07 | 957 | 957 | 17.5 | 28.6 |
| 2023-08 | 711 | 711 | 17.6 | 21.2 |
| 2023-09 | 361 | 361 | 18.8 | 9.7 |
| 2023-10 | 679 | 679 | 17.6 | 18.5 |
| 2023-11 | 108 | 108 | 20.0 | 3.2 |
| 2023-12 | 0 | 0 | 0.0 | 0.0 |
| 2024-01 | 812 | 812 | 16.9 | 24.2 |
| 2024-02 | 704 | 704 | 17.8 | 18.8 |
| 2024-03 | 448 | 448 | 17.5 | 12.0 |
| 2024-04 | 696 | 696 | 17.6 | 18.3 |
| 2024-05 | 724 | 724 | 19.0 | 21.3 |
| 2024-06 | 415 | 415 | 19.2 | 11.6 |
| 2024-07 | 854 | 854 | 16.0 | 25.1 |
| 2024-08 | 741 | 741 | 20.9 | 22.1 |
| 2024-09 | 381 | 381 | 20.5 | 10.1 |
| 2024-10 | 670 | 670 | 20.4 | 17.9 |
| 2024-11 | 107 | 107 | 20.8 | 3.0 |
| 2024-12 | 230 | 230 | 18.2 | 6.4 |
| 2025-01 | 599 | 599 | 17.2 | 18.5 |
| 2025-02 | 634 | 634 | 14.9 | 17.0 |
| 2025-03 | 645 | 645 | 13.1 | 17.6 |
| 2025-04 | 449 | 449 | 16.8 | 12.1 |
| 2025-05 | 725 | 725 | 15.8 | 21.7 |
| 2025-06 | 779 | 779 | 16.9 | 23.7 |
| 2025-07 | 584 | 584 | 15.3 | 15.3 |
| 2025-08 | 700 | 700 | 17.8 | 21.0 |
| 2025-09 | 353 | 353 | 19.1 | 9.4 |
| 2025-10 | 666 | 666 | 19.2 | 18.3 |
| 2025-11 | 108 | 108 | 18.5 | 3.0 |
| 2025-12 | 15 | 15 | 19.4 | 0.7 |
| 2026-01 | 714 | 714 | 19.1 | 21.6 |
| 2026-02 | 665 | 665 | 18.5 | 18.2 |
| 2026-03 | 645 | 645 | 18.0 | 17.3 |
| 2026-04 | 474 | 474 | 13.7 | 13.1 |
| 2026-05 | 615 | 615 | 18.4 | 18.4 |
| 2026-06 | 0 | 0 | 0.0 | 0.0 |

</details>

