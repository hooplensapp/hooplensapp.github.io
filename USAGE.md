# NBA Stat Predictor: fantasy start/sit and player props

This program predicts each player's minutes, points, rebounds, assists, 3-pointers made, steals, blocks, turnovers, PRA (points + rebounds + assists), PR, PA, RA, stocks (steals + blocks) and fantasy points for upcoming games. For every stat it gives a projection, a floor and ceiling, and the probability of going over any line.

## Setup (once)
You need Python 3.10 or later on a computer. It won't run on a phone.
```
pip install -r requirements.txt
python main.py update        # downloads 3 seasons from NBA.com (about 10-20 min, it waits between requests)
python main.py backtest      # tests how accurate it is on recent games it never saw
python main.py train         # fits the final models (a few minutes)
```
Run `update` and `train` again every morning to pick up last night's games.

## Daily use
```
# Every projection for a date, with injured players marked out
python main.py project --date 2026-12-16 --out "Joel Embiid, Ja Morant"

# Start/sit for your roster, one day or a full week (the number of games counts)
python main.py startsit --roster roster_example.txt --date 2026-12-16 --days 7

# Prop lines -> P(over), P(under), and your edge against the book's odds
python main.py props --file props_example.csv --date 2026-12-16

# Optional: real Vegas spreads and totals give a sharper read on how each game will play out
python main.py project --date 2026-12-16 --lines vegas_example.csv

# Fantasy scoring: espn (default), yahoo, sleeper, draftkings. You can edit config.py
python main.py startsit --roster roster.txt --scoring yahoo
```
Results print to the screen and are saved in `output/`.

**Important:** the injury report isn't downloaded automatically. Put each night's ruled-out players in `--out`. The model then gives their minutes and usage to the teammates who are still playing. This is the biggest single factor in prediction accuracy.

## Real sportsbook lines (automatic)
1. Get a free key at the-odds-api.com. The free plan gives 500 credits a month.
2. In the nba_predictor folder, make a file called `odds_key.txt` that contains only your key. **Don't share it.**
3. Every afternoon or evening, after books post lines:
```
python main.py update
python main.py fetchprops
```
This pulls tonight's PRA and points lines, picks the smarter side for each, logs the picks to the tracker, and rebuilds `output/dashboard.html`. In the dashboard, choose **Best bets (book lines)**.
- More stats: `--stats PRA,PTS,REB,AST`. Each stat costs about 1 credit per game, so 4 stats on a 10-game night is 40 credits.
- **PrizePicks:** `python main.py fetchprops --books prizepicks` (or `bash hooplens.sh prizepicks`). PrizePicks has no per-pick odds, so picks are judged against the ~54.2% a 5- or 6-pick Flex needs per pick. A 2-pick Power Play needs ~57.7%.
- Your book first: `--books draftkings,fanduel` (others: hardrockbet, betmgm, williamhill_us, espnbet, fanatics, betrivers).
- The credits you have left are printed after every run.

## Results tracker (is it actually beating the books?)
1. **Before games:** put tonight's real sportsbook lines in `props_today.csv`, one per row: `player,stat,line,over_odds,under_odds`. Odds are optional. Stats: PTS REB AST FG3M PRA PR PA RA STL BLK STOCKS TOV.
2. Run `python main.py props --file props_today.csv`. It shows each pick and logs it.
   **The day's first run is the official card:** its picks are locked at that line and price, even if the books move the line later. Later runs that day (the 6 pm scratch check, manual reruns) only remove picks for players now Out/Doubtful (injury report or `--out`) or projected under 18 minutes, add lines that weren't posted at the first run, and record the latest price for closing-line value (CLV: + means the books moved toward our pick after we logged it). Nothing changes after 6:50 pm ET. `HL_LOCK_OVERRIDE=1` skips that clock check; it's for tests and offline runs only, never the nightly job.
3. **Next day:** run `python main.py update`, then `python main.py grade`.
4. Open `output/tracker.html` to see your record, win %, units won and ROI. The page also breaks results down by stat and by how confident the model was, and shows how far off the projections were.

At -110 odds you need to win **52.4%** of picks to break even. Give it at least 100 picks before trusting the numbers. Every `project` run also logs projections, so the projection accuracy fills in even if you never enter lines.

## What the model accounts for (about 200 features)
| Group | Factors |
|---|---|
| Form | Last 3 and last 10 games, short and long weighted averages, season average, per-36 rates, game-to-game volatility, minutes trend |
| Role | Usage, share of the team's shots, true shooting %, free throw rate, 3-point %, games played |
| Splits | Home vs away difference, history against this opponent |
| Schedule | Days of rest, back-to-backs, 3 games in 4 nights, 4 in 6, rest advantage over the opponent, returning from an absence |
| Travel | Miles since the last game, time zones crossed (eastward counted separately), altitude (Denver, Utah), road trip and home stand length |
| Opponent | Offensive and defensive rating, pace, points/rebounds/assists/3s allowed per 100 possessions, missed shots forced (rebound chances), defense vs guards, forwards and centers |
| Game script | Expected team score, spread and total, blowout risk (from ratings, or from real Vegas lines if you supply them) |
| Lineups | Minutes and usage missing from the player's own team (injuries or rest), and missing from the opponent |
| Tracking | Rebound chances, contested rebound %, average rebound distance, potential assists, passes, assist points created |
| Shot zones | The player's shot mix (restricted area, paint, mid-range, corner 3, above-the-break 3) against the opponent's FG% allowed in each zone |

Tracking and shot-zone data are saved as monthly snapshots. Each game only uses data that was available before it was played. That keeps the backtest honest.

## How it works
1. **Mean:** a gradient-boosted tree model for each stat. Counting stats use Poisson loss.
2. **Spread:** a negative binomial distribution for counting stats and a normal distribution for minutes and fantasy points. Both are fitted on recent games the model hadn't seen. They produce P(over), the floor (10th percentile) and the ceiling (90th percentile).
3. **Backtest:** trains on older games and scores the most recent 20%. It compares mean absolute error against a last-10-game average and checks how well the probabilities are calibrated (Brier score).

## Files
`fetch.py` downloads the data · `features.py` builds every factor · `model.py` contains the models and probabilities · `main.py` is the command-line tool · `simulate.py` creates a simulated league for offline testing (`python main.py demo`) · `config.py` holds scoring, arena locations and settings.

## Limits
- NBA.com sometimes blocks automated requests or changes its endpoints. If `update` fails, wait and try again, or run it with `--no-snapshots` to get just the box scores.
- Referees, mid-game injuries and coaching decisions aren't modeled.
- Sportsbook lines are sharper than a last-10 average. Trust only edges that hold up in your own backtest. A stated edge isn't a guaranteed one.
