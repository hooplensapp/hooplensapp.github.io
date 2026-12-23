# Using Hoop Lens on a computer

The website runs without this (see `README.md`). You need it only for the Chromebook upload, or to try things.

## Chromebook
`bash ~/nba_predictor/hooplens.sh` updates itself, downloads NBA.com's box scores and tracking data (GitHub's servers can't reach
NBA.com's stats) and uploads them; the website then rebuilds by itself. Once a week is enough: between uploads ESPN's box scores fill in.
`hooplens.sh train` retrains on the Chromebook (10-25 minutes).

## By hand
Python 3.10 or later:
```
pip install -r requirements.txt
python main.py update                       # box scores; the first time takes 10-20 minutes
python main.py train                        # fit the model
python injuries.py                          # newest injury report (Out / Doubtful players are left out of the projections)
python main.py project --date 2026-12-26    # every projection for a date; --out "Name, Name" rules out more players
python main.py startsit --roster roster_example.txt --days 7      # fantasy, a week ahead (--scoring yahoo|sleeper|draftkings)
python main.py props --file props_example.csv                     # your own lines: player,stat,line,over_odds,under_odds
python main.py grade                        # next day, after update: record, units, projection accuracy
python main.py backtest                     # accuracy on recent games the model never saw
```
Results are printed and saved in `output/` (`dashboard.html` is the app, `tracker.html` the record).

**Real lines** come from the-odds-api.com. Put your key in `odds_key.txt` (never share it), then `python main.py fetchprops`. The free plan has
500 credits a month: one market costs about 1 credit per game. The website uses the same credits, so don't pull here in season.

## How picks work
- The day's first pull is the official card. A pick stays locked at that line and price. Later runs only remove players who are ruled out, add
  lines posted later, and record the latest price, which shows whether the books moved our way.
- A pick is locked for good when its game starts.
- At -110 you need to win 52.4% to break even; a PrizePicks Flex leg needs about 54.2%. Judge nothing on fewer than 100 picks.

## What the projections look at
Recent form and minutes, role and usage, home and away, rest and travel, opponent defense by position and pace, expected game script, who is out on
both teams, rebound and passing tracking, shot zones. Each game uses only what was known before it.
