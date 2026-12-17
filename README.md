# Hoop Lens

NBA player-prop and fantasy projections. A model trained on box scores, matchups, rest, travel,
lineups, tracking data and shot zones ranks tonight's sportsbook and PrizePicks lines by edge.

**How it runs:** a GitHub Actions workflow (`.github/workflows/nightly.yml`) runs every afternoon and evening, Eastern time:
1. It downloads new NBA box scores.
2. It grades yesterday's picks against the final box scores.
3. It pulls tonight's prop lines from The Odds API (key stored as the `ODDS_API_KEY` secret).
4. It rebuilds the app and publishes it to GitHub Pages.

The model retrains every Sunday, or when you run the workflow manually with "retrain" ticked.

Running it on your own computer: see `USAGE.md`, or run `bash hooplens.sh`.

Projections are estimates, not guarantees. 21+. Gambling problem? Call 1-800-GAMBLER.
