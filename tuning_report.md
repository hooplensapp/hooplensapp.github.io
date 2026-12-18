# Overnight tuning report (Dec 18 2026, 12:01 AM)

Best settings: **slower+more** {"learning_rate": 0.025, "max_iter": 1200}

Averaged over PTS, REB, AST, PRA, 3PM on the most recent 15% of games (players projected 18+ min).
Positive % = better than the current settings.

| config        |   logloss |    mae |   logloss_vs_current_% |   mae_vs_current_% |
|:--------------|----------:|-------:|-----------------------:|-------------------:|
| slower+more   |    0.6344 | 2.8993 |                 0.0925 |             0.1176 |
| more reg      |    0.6348 | 2.8997 |                 0.0264 |             0.1059 |
| smaller trees |    0.6348 | 2.9008 |                 0.0198 |             0.0665 |
| bigger trees  |    0.6349 | 2.9014 |                 0.011  |             0.0462 |
| current       |    0.635  | 2.9027 |                 0      |             0      |
| deep+reg      |    0.6357 | 2.8998 |                -0.1219 |             0.1007 |

## By stat

| config        |    AST |   FG3M |    PRA |    PTS |    REB |
|:--------------|-------:|-------:|-------:|-------:|-------:|
| bigger trees  | 0.6182 | 0.5638 | 0.6704 | 0.6773 | 0.6448 |
| current       | 0.6203 | 0.5629 | 0.6696 | 0.6768 | 0.6453 |
| deep+reg      | 0.6216 | 0.5625 | 0.6703 | 0.6771 | 0.6472 |
| more reg      | 0.6198 | 0.5623 | 0.67   | 0.6765 | 0.6454 |
| slower+more   | 0.6191 | 0.5626 | 0.6697 | 0.6763 | 0.6443 |
| smaller trees | 0.62   | 0.5627 | 0.6702 | 0.6765 | 0.6449 |