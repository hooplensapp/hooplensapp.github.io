# Hoop Lens

NBA player props, PrizePicks first: tonight's PrizePicks lines next to the sportsbooks' prices, our own projections, player
research, and a public record of every pick, losses included. Live at https://hooplensapp.github.io/

**How it runs.** `.github/workflows/nightly.yml`, by itself, in Eastern time:

| When | What | Credits |
|---|---|---|
| about 1 am, once the last game is final | grade the night, update the record | free |
| from 12:15 am, once lines are posted | pull the day's lines and lock the official card (once a day) | yes |
| 9:30 am, 2 pm, 90 min before each group of tip-offs | rebuild with the newest injury report | free |
| from 2 h before the main tip-offs | re-check the lines that matter (once a day) | a few |
| days without games | say so and show the next slate | free |

GitHub starts scheduled runs hours late, so no trigger has a fixed job. One goes off every 20 minutes; `gate.py` checks the clock, the
schedule and what is already done, and starts the full run only when something is due. The times are settings at the top of the workflow.

**Files:** `gate.py` what is due · `nightly.py` pulls, rebuilds, marks done · `state.py` saves the record · `espn.py`, `pbp.py`, `injuries.py`,
`fetch.py` data · `odds.py` lines · `model.py`, `features.py` projections · `tracker.py` picks and grading · `dashboard.py` + `*_template.html`
the app · `build_site.py` website · `health.py` checks (public result: `/health.json`) · `discord_post.py` posts.

**Branches:** `main` code · `state` picks, lines, what's done · `data` game logs. The robot replaces `state` and `data` on every save.

**If a run is red:** open it; the summary says why in one line. The next trigger tries again by itself.
Rebuild by hand: Actions > Nightly Hoop Lens > Run workflow (`board` never uses credits). How late triggers are: `python gate.py lags`.
If nothing is committed for 60 days, GitHub pauses the schedule: enable it again on the Actions page.

On your own computer: see `USAGE.md`. Tests: `python -m pytest tests`.

Estimates, not guarantees. 21+. Not affiliated with PrizePicks. Gambling problem? Call 1-800-GAMBLER.
