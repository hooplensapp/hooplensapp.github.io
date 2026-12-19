# Hoop Lens Tennis: PrizePicks rules + The Odds API coverage

Researched 2026-12-19 from public pages only. Code: `tennis/rules.py`. Tests: `tests/test_tennis_rules.py`.

## 1. PrizePicks tennis stat types (Player Picks)

PrizePicks' current list: Total Games (live available), Total Games Won (live available), Total Sets (live available), Aces, Break Points Won, Fantasy Score, Total Tie Breaks, Double Faults.
Source: https://www.prizepicks.com/playbook-article/stack-tennis-winners-player-picks-on-prizepicks-us-open (2026-08-26)

| PrizePicks stat | internal key | definition used | status |
|---|---|---|---|
| Fantasy Score | `fantasy` | formula in section 2 | verified |
| Total Games | `total_games` | games played in the match by both players combined, with a tiebreak counted as 1 game | scope inferred (see note) |
| Total Games Won | `games_won` | the player's own games won; a won tiebreak counts as 1 game (7-6 = 7) | standard meaning, unverified on PP |
| Total Sets | `total_sets` | sets played in the match | unverified on PP |
| Aces | `aces` | aces served by the player | standard meaning |
| Double Faults | `dfs` | double faults by the player | standard meaning |
| Break Points Won | `bp_won` | breaks of serve converted, i.e. games won on the opponent's serve | unverified on PP |
| Total Tie Breaks | `total_tb` | tiebreaks played in the match | unverified (it could mean tiebreaks won by the player) |

- **Total Games is match-level.** PrizePicks Playbook picks show it as one match number, for example "Fritz vs. Bellucci Pick — 33.5 Total Games" and "Paul vs. Alcaraz Pick – 36 Total Games". Total Games Won is per player, for example "Total Games Won: Alcaraz 21 | Djokovic 18.5".
  Sources: https://www.prizepicks.com/playbook-article/us-open-predictions-picks-osaka-vs-siniakova-fritz-vs-bellucci-thursday-september-3 , https://www.prizepicks.com/playbook-article/tommy-paul-vs-carlos-alcaraz-prediction-pick-us-open-sunday-september-6 , https://www.prizepicks.com/playbook-article/carlos-alcaraz-novak-djokovic-prediction-australian-open-final
- **Whole-number lines happen** (36, 23, 38, 21), so exact ties are possible.
- **How PrizePicks grades a tie ("Tied Projection").** A tie means the stat matches the projection exactly, to the decimal. It counts as neither right nor wrong and lowers the payout like a DNP. Code: `is_push`.
  Source: https://www.prizepicks.com/help-center/dnps-reboots-and-ties
- **Tiebreak = 1 game** is how other sites state it, for example Underdog: 7-6, 7-6 scores as 14 games won and 12 lost.
  Source: https://help.underdogfantasy.com/en/articles/11071477-pick-em-scoring-tennis
- **Break Points Won.** Underdog and Boom define it as games won while the opponent is serving.
  Source: https://intercom.help/boomfantasy/en/articles/9950359-tennis
- **"1st set games" and similar set-level stats** are not on PrizePicks' published list. No public source confirms them.
- **Team Picks (not player props)** for tennis: Match Winners, Game Spreads, Qualifiers, Futures, Player Futures, Set Winners, Exact Match Score. Only match-winner picks can be combined with Player Picks, and only as Power Play. Source: the 2026-08-26 article above.

## 2. Fantasy Score formula (verified)

```
FS = 10 (match played) + 1*games_won - 1*games_lost + 3*sets_won - 3*sets_lost + 0.5*aces - 0.5*double_faults
```

- **Source of the weights.** PrizePicks Playbook notes say: "players earn 10 points to start (match played), games won/lost are +1/-1, sets won/lost at +3/-3, aces are 0.5, while double faults count for -0.5."
  Sources: https://www.prizepicks.com/playbook-article/alex-de-minaur-vs-stefanos-tsitsipas-prediction-pick-atp-washington-tuesday-july-28 (2026-07-28) , https://www.prizepicks.com/playbook-article/tennis-predictions-today-tiafoe-vs-cilic-tararudee-vs-anisimova-tuesday-august-4
- **Checked against PrizePicks' own example.** Fils d. Tiafoe 7-6(11), 5-7, 6-2 with 21 aces and 4 double faults, "leading to a 24.5 fantasy score". The formula gives 10 + (18-15) + 3*(2-1) + 10.5 - 2 = 24.5.
  Source: https://www.prizepicks.com/playbook-article/arthur-fils-vs-frances-tiafoe-prediction-pick-cincinnati-open-sunday-august-23
- **No match-win bonus, no straight-sets bonus, no break bonus.** The Fils example adds up exactly without any of them. RotoWire also says there is "no bonus/penalty for a match won or lost". In code, `won_match`, `straight_sets` and `breaks_won` are accepted but weighted 0.
- **Best-of-5 uses the same weights.** No source shows separate Slam weights, unlike DraftKings. So a 3-set Slam win scores far more than a Bo3 win.
- **Older weights.** In 2019 PrizePicks scored aces at +1 and double faults at -1 (https://www.rotowire.com/tennis/article/dfs-tennis-101-intro-to-prizepicks-45931). These are kept as `FANTASY_WEIGHTS_2019`, for old-line backtests only.

## 3. DNP / void / retirement rules

**Verified, PrizePicks general rules:**
- A player who does not take part for even one second is DNP'd.
- "picks may be DNPd when a game is canceled or postponed to a new day", depending on the sport, per the league scoring chart.
- A DNP or void removes the pick and drops the lineup one tier. For example a 3-pick Power Play becomes a 2-pick, and a 2-pick is refunded.
- Sources: https://prizepicks.com/help-center/dnps , https://www.prizepicks.com/help-center/dnps-reboots-and-ties
- **The Reboot injury policy covers NFL/NBA/WNBA/MLB/CFB only, not tennis.** Source: https://www.prizepicks.com/reboots

**UNVERIFIED, PrizePicks tennis-specific rules.** PrizePicks keeps the tennis rules in the in-app tennis scoring chart. No public PrizePicks page states how retirements are handled. `grade_status()` therefore implements these defaults:

| case | default grade | basis |
|---|---|---|
| Walkover (never started) | void (DNP) | PP general DNP rule: the player never played |
| Retirement / default mid-match | void (`RETIREMENT_POLICY="void"`) | industry standard. Sleeper: "If a Tennis match is not completed due to a player's retirement, disqualification, or withdrawal, any picks involving that player are voided." (https://support.sleeper.com/en/articles/11180527-sleeper-player-picks-tennis-scoring-rules) |
| Retirement after the pick was already decided | optional `policy="void_unless_decided"` gives action | Underdog voids "unless the market has already been determined" (https://help.underdogfantasy.com/en/articles/11071477-pick-em-scoring-tennis) |
| Suspended, then resumed and completed | action | sportsbook standard, and `completed=1`. Sleeper voids if a match lasts beyond 4 days. |
| Abandoned / never completed | void | |

For backtests: drop `retired==1` and `walkover==1` rows from scoring, since they would be voided, but keep them in the fitting history. The prediction side can still expose `retire_risk`.

## 4. Goblins / Demons

- **What PrizePicks publishes.** Goblin and Demon lines exist for Player Picks generally, and they can be picked More or Less since September 2026.
  Sources: https://www.prizepicks.com/help-center/demons-and-goblins , https://www.prizepicks.com/playbook-article/demons-and-goblins-explained-introducing-less-and-more-picks
- **UNVERIFIED for tennis.** No public source confirms or rules out tennis goblins and demons. The app should handle `odds_type` in {standard, goblin, demon} if the board feed includes it.

## 5. The Odds API, tennis

- **Sport keys.** There is one key per tournament, in the form `tennis_{atp|wta}_{tournament}`, for example `tennis_atp_aus_open_singles`, `tennis_wta_aus_open_singles` and `tennis_atp_french_open`.
  - Coverage is Grand Slams, ATP 1000, ATP 500, WTA 1000 and WTA 500 only, so there are no 250s, Challengers or ITF events.
  - "Data will only be returned if the tournament is in season."
  - Sources: https://the-odds-api.com/sports/tennis-odds.html , https://the-odds-api.com/sports-odds-data/sports-apis.html
- **Listing in-season keys.** `GET /v4/sports` is free (0 credits). Filter for keys starting with `tennis_`. Adding `all=true` also returns out-of-season keys. `GET /v4/sports/{sport}/events` is free too.
  Source: https://the-odds-api.com/liveapi/guides/v4/
- **Featured markets on `/odds`:**
  - `h2h` (match winner) is the main coverage.
  - `spreads` (game handicap) and `totals` (total games O/U) are "available from some bookmakers". The docs example shows spread ±5.5 and total 38.5.
  - Source: https://the-odds-api.com/sports/tennis-odds.html
- **Per-event markets** (`/events/{id}/odds`) marked "Valid for tennis": `h2h_s1`, `h2h_s2`, `spreads_s1`, `totals_s1`, `alternate_set_spreads`, `alternate_set_totals`, `alternate_totals_s1`, `alternate_totals_s2`.
  Source: https://the-odds-api.com/sports-odds-data/betting-markets.html
- **No tennis player props.** The player-props section lists NFL/NCAAF/CFL, NBA/NCAAB/WNBA, MLB, NHL, AFL, rugby league and soccer only. So no tennis aces, games won or PrizePicks tennis lines come through this API.
  - The `us_dfs` region does list a `prizepicks` bookmaker, but only for player props, so tennis does not apply.
  - Source: https://the-odds-api.com/sports-odds-data/bookmaker-apis.html
- **Regions:** us, us2, us_dfs, us_ex, uk, eu, au, ca, de, fi, fr, se. Pinnacle is in `eu`, which is the sharp reference for de-vigging h2h.
- **Cost:**
  - `/odds` costs markets × regions. For example, `h2h,spreads,totals` with `uk` costs 3.
  - Event odds cost unique markets returned × regions, and an empty response costs 0.
  - `/scores` costs 1, or 2 with `daysFrom`.
  - Historical calls cost 10× and need a paid plan.
  - When using the `bookmakers` parameter, every 10 bookmakers count as 1 region.
  - Remaining quota comes back in the headers `x-requests-remaining`, `x-requests-used` and `x-requests-last`.
  - Source: https://the-odds-api.com/liveapi/guides/v4/
  - Cheapest useful daily pull per in-season tournament: `h2h,totals` with `eu` costs 2 credits.

## 6. 2027 calendar

- **Australian Open 2027:** Opening Week 11–16 Jan, main draw 17–31 Jan, at Melbourne Park.
  Sources: https://www.melbournepark.com.au/event/australian-open-2027/ , https://ausopen.com/node/261931
  - TennisMajors gives "10 to 31 January", which is a minor conflict. Use the official dates.
- **Season start:** United Cup 1 Jan 2027 (Perth/Sydney). Brisbane and Hong Kong (ATP 250) start 4 Jan, and Adelaide starts 11 Jan.
  Sources: https://www.tennismajors.com/atp/atp-and-wta-2027-calendars-all-the-tournaments-and-dates-of-the-season-868131.html , https://en.tennistemple.com/actu/atp-unveils-2027-calendar-as-2026-season/xpOS
- **Expected Odds API key for the 2027 AO:** `tennis_atp_aus_open_singles` and `tennis_wta_aus_open_singles`. The January warm-ups (250s, United Cup) are not covered.

## UNVERIFIED (check the in-app PrizePicks tennis scoring chart)
1. How PrizePicks grades a mid-match retirement or default (void vs. stands vs. stands-if-decided). Code default: void.
2. How PrizePicks handles suspended or postponed matches, including the time limit and whether a match carried to the next day stays live.
3. Exact PrizePicks wording for Total Games (combined is inferred), Total Tie Breaks (match vs. player), Break Points Won (breaks converted is assumed) and Total Sets.
4. Whether tiebreaks count as 1 game on PrizePicks. This is assumed and is consistent with the verified Fils fantasy example.
5. Whether goblins and demons are offered on tennis.
6. Whether any set-level stats (for example 1st-set games) exist on PrizePicks. None are publicly listed.
7. Whether the Fantasy Score weights could change again (they changed between 2019 and 2026). Re-check before each season.
