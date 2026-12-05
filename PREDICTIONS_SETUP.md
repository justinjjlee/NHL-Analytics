# NHL game predictions (`packages/nhl_model`)

## TL;DR

- Moneyline, totals and goal-differential predictions for any date's slate, trained only on games played before that date.
- Benchmarked against de-vigged DraftKings pre-game lines. **The model has not shown an edge over the market.**
  - The headline number on the predictions page is a **market-anchored blend**: the market price with a 10% weight on the model.
  - The raw model is shown next to it.
- Large model-vs-market gaps are flagged **⚠ check news**. They usually mean the model is missing information, not that it has found value.
- The real test of edge is **closing-line value (CLV)**. Every run is logged so it can be measured.
- **Player props:** skater shots on goal, goals, assists, points and blocked shots, plus goalie saves, for every player on the slate. They beat a naive recent-average projection in every backtest season. Live DraftKings prop prices (via ESPN) are shown next to them and logged, but the model has not yet been tested against those prices. See [Player props](#player-props).

## Run it

From the repo root:

```bash
pip install -r requirements.txt
python packages/nhl_model/nhl_model/scripts/predict_tomorrow.py --date 2026-11-29
```

- **Output:** `outputs/predictions_<date>.csv`. Columns:
  - Model: `pred_home_win_prob`, `pred_total_goals`, `pred_goal_diff`, `p_over_<line>`.
  - Market at run time: `market_home`, `dk_home`/`dk_away`, `ou_line`, `p_over_market`, `odds_updated_utc`.
  - Blend: `pred_home_win_prob_blend`.
  - Goalies: `goalie_name_*` and `goalie_source_*`.
- **Log:** every run also appends to `outputs/prediction_log.csv`. Use `--log ""` to skip it.
- **No odds:** `--no-market` skips the live odds fetch.
- **Scheduled runs:** `scheduled_predictions.py` and `run_local.ps1` run the same thing for today.

### Is it any good? Closing-line value

```bash
python packages/nhl_model/nhl_model/scripts/clv_report.py            # after the games have closed
```

For each logged game, the report compares three prices:

- the market price when the prediction ran;
- the closing line, meaning the last pre-game snapshot in `latest/box/<season>_odds_US.csv`;
- the result.

**What to look for:** when the model disagrees with the market by 4 or more points, does the line move toward the model before puck drop?

- A mean CLV more than 2 standard errors above zero, over a few hundred games, would be real evidence of an edge.
- Accuracy over the same number of games is mostly noise.

### Top picks (page)

The page screens every priced side on the slate: home and away moneyline, over and under. Fixed rules in [src/picks.py](packages/nhl_model/nhl_model/src/picks.py) decide what qualifies.

| Rule | Why |
|---|---|
| Probability = the blend (model weight 0.1 on moneylines, `blend_weight_totals` = **0** on totals) | Those are the weights the backtest fits. A totals weight of 0 means the totals model adds nothing beyond the line. |
| EV = p × decimal price − 1 ≥ **2%** | The bookmaker's margin is already in the price |
| Raw model within 8 points of the market | Bigger gaps are usually missing news |
| Both goalies from ESPN, not `projected` | The backtest used actual starters |
| Game not final; best side per game; top 5 | |

- **Empty is the normal result.** With a 0.1 weight, the raw model would need to beat a −110 line by about **30 points** before the blend clears 2% EV. That is far outside the 8-point news filter.
- **Replayed walk-forward** (`pick_rule` in `model_card.json`):
  - 0 bets in 2025–26 and 2026–27.
  - Without the news filter: 14 moneyline bets in 2025–26, ROI +40% ± 62%. That is noise.
- **When no side qualifies,** the page shows the five sides closest to qualifying, and why each one failed.
- **🚜 Explain with Zamboni** sends the screen's facts to the local LLM ([dev/zamboni/picks_explainer.py](dev/zamboni/picks_explainer.py)). The server comes from `ZAMBONI_LLM_URL`, with Ollama as the default.
  - The LLM never picks or re-ranks.
  - A reply is dropped, after one retry, if:
    - it cites a number that isn't in the facts;
    - it cites a number from a different game than the sentence names (single digits count);
    - it uses an unknown name;
    - it suggests a pick when none qualified.
  - When a reply is dropped, the facts are shown instead.
  - Use `zamboni:latest` (7B), not `zamboni-fast`. The 3B model passes the number checks but sometimes gets the wording wrong. A cold load can take about 2 minutes, which is why the timeout is 300 s.

### Where else the model shows up

| Place | What it shows | Source |
|---|---|---|
| **Game Recaps** | "Pre-game model vs result" panel. Cards: favourites won, blend vs market log loss, the model's side when it disagreed with the market, over/under lean, biggest upset. Also a game-by-game table and a code-written summary, and one line on each game card | [src/scorecard.py](packages/nhl_model/nhl_model/src/scorecard.py) |
| **Model Predictions → Cards** | One card per game: projected score (totals + goal-differential models), blend win bar, FAIR price (from the blend) vs the DraftKings price with EV, total with the model's P(over), goalies with status, data timestamps, ◆ PICK only when the top-picks screen passes, ⚠ CHECK NEWS for 8+ pt gaps, and a Details panel (probabilities, pick-screen reasons, goalie sources, injuries). Only DraftKings prices for now; [`book_prices()`](app/exe/game_cards.py) is where other books plug in | [app/exe/game_cards.py](app/exe/game_cards.py) |
| **Model Predictions** | `Result` and `Total result` columns as games finish (✓ means the favourite won or the over/under lean was right), plus a running "favourite won x of y" | NHL schedule feed, refreshed every 5 minutes |
| **Agent Zamboni chat** | Answers questions like "who does the model like tonight", "any picks", "how did the model do last night" and "TOR win probability" from the predictions file, the pick screen and the scorecard | [dev/zamboni/model_skill.py](dev/zamboni/model_skill.py) |

- **Pre-game source, best first:**
  1. The last live run before puck drop, from `outputs/prediction_log.csv`.
  2. `backtest_predictions.csv`, written by `backtest.py`. These are walk-forward predictions for 2023-24 onward: trained only on earlier seasons and using actual starters, so they are not live predictions. Recaps label which source a slate used.
- **Missing files:** if both are missing (for example, a deploy without these files), the model sections are hidden.
- **The LLM never writes the facts.**
  - **Game Recaps:** the summary is written by code. "Zamboni's take" only rewrites it in a broadcast voice ([`rewrite_results`](dev/zamboni/picks_explainer.py)).
  - **Why only a rewrite:** in testing, the 7B model failed 0 of 7 tries at summarizing the raw numbers. It swapped favourite and underdog counts, did its own arithmetic and graded the model on one night. Rewriting the correct summary passed 6 of 6.
  - **Checks on every reply:**
    - every number has to come from the facts for the game the sentence names;
    - no new names;
    - no verdict words such as "poorly", "struggled" or "correctly predicted";
    - favourite and underdog counts have to match;
    - no mention of the market on a night with no stored line;
    - no betting suggestions.
  - **When a reply is dropped:** only the code-written summary is shown.
- **Zamboni chat:** the deterministic answer is the model data itself, and brief mode summarizes it under the same synthesizer checks.

### Data sources

- **History:** completed games from `latest/box/<season>_box.csv`, 2013 onward. This is the same data the backtest uses.
  - Before November 2026 the live script trained only on API games since October 2023. That made it a different model from the one that was benchmarked.
- **Recent and unplayed games:** `api-web.nhle.com` for the 45 days before the target date, with ESPN as fallback.
  - ESPN team codes are mapped to NHL tricodes.
  - Unplayed ESPN games no longer count as 0–0 finals.
- **Shots, goalies and xG:** `latest/box/*_box_player.csv` and `*_box_team.csv`.
- **Market:** DraftKings, fetched when the prediction runs.
  - First the NHL partner feed (`api-web.nhle.com/v1/partner-game/US/now`).
  - Then ESPN's scoreboard for any game the NHL feed lacks ([src/espn_odds.py](packages/nhl_model/nhl_model/src/espn_odds.py)).
  - Then [The Odds API](https://the-odds-api.com) for any game still missing, only when `THE_ODDS_API_KEY` is set, because each call costs credits. The NHL feed only switches to the next slate around 7 pm ET the evening before, and often lists only part of it. Before December 2026, a morning run or an afternoon game therefore had no line, and the page said "No DraftKings prices on this slate".
  - The source is stored per game in `odds_source` and shown in the page's summary line.
- **Injuries (page only):** the ESPN injuries endpoint. This is not a model feature; see [rejected features](#tested-and-not-adopted).

### Starting goalies

The NHL API does not publish starters before a game. Starters come from one of three places:

| `--starters` | Source | `goalie_source_*` |
|---|---|---|
| `auto` (default) | [Daily Faceoff](https://www.dailyfaceoff.com/starting-goalies), using the JSON embedded in its page, plus the ESPN scoreboard `probables`. Mapped to NHL player IDs ([src/starters.py](packages/nhl_model/nhl_model/src/starters.py)). The higher status wins and ties go to Daily Faceoff. When the sites name different goalies, the page shows ⚡ | `Confirmed`, `Likely`, `Expected` or `Unconfirmed` |
| a CSV path (`game_pk,home_goalie_id,away_goalie_id`) | You. Overrides ESPN | `manual` |
| `none`, or ESPN missing a game | Most frequent starter in the team's last 10 games; the backup on the second night of a back-to-back | `projected` |

- **Why it matters:** the projection was right only 66% of the time (2024–26).
- **The backtest uses actual starters,** so live predictions only match backtest quality when starters are known.
- **Run late:** lineups are usually confirmed 1–3 hours before puck drop, and the line is closer to closing then.
- **Goalie watch:** [scripts/goalie_watch.py](packages/nhl_model/nhl_model/scripts/goalie_watch.py) checks both sources every 30 minutes until the last game starts.
  - It only checks games that haven't started.
  - When a starter or status changes, it re-runs the slate, which also refreshes the line and the CLV log.
  - Games already under way keep their last pre-game row (`freeze_started`).
  - `run_local.ps1` starts it in the background. Turn it off with `-NoGoalieWatch`. Its log is `outputs/goalie_watch.log`, and its state, shown on the page, is `outputs/goalie_watch.json`.
  - Options: `--interval 15` checks more often; `--once` runs a single check.
- **Top picks** need both goalies `Confirmed`.

## What the model uses

All features are pre-game: they are built only from earlier games, and season stats reset each season.

| Feature | Used by | Notes |
|---|---|---|
| Elo | all | Home-ice advantage, margin-of-victory multiplier, 25% regression to the mean between seasons |
| Goals for/against form | all | EWMA with a 10-game half-life, shrunk toward the league mean early in a season |
| Rest days, back-to-back flags, playoff flag | all | Checked by rest state over 2016–26 and well calibrated |
| Shot-share form | all | Shots-on-goal share, EWMA, shrunk toward 0.5 |
| Starting goalie GSAA | all | Shrunk career save % minus league save %, times 30 shots |
| League scoring rate | totals | Mean total goals over the previous 600 league games. Without it, totals ran about 0.2 goals low |
| xG-share form | backtest only | Computed in `backtest.py`. Not used live because it adds almost nothing |

The models are scikit-learn models:

| Prediction | Model |
|---|---|
| Moneyline | Logistic regression |
| Total goals | Poisson regression |
| Over/under | One logistic regression per half-goal line, 4.5 to 7.5 (`OverModel`) |
| Goal differential | Ridge regression |

`OverModel` replaces Poisson tail probabilities, which were badly calibrated because NHL totals are less spread out than a Poisson distribution.

## How it performs

- **Reproduce:** run `python scripts/backtest.py` from `packages/nhl_model/nhl_model`.
- **Method:** walk-forward. Each season is predicted by a model trained only on earlier seasons, back to 2013.
- **Model card:** the run rewrites `model_card.json`, and the predictions page reads its numbers from there.

| Season | Model log loss | Pre-game market log loss | Games with a pre-game line |
|---|---|---|---|
| 2024–25 | 0.658 | 0.655 | 1,256 (90%) |
| 2025–26 | 0.688 | 0.682 | 1,272 (91%) |
| 2026–27 (to Nov 28) | 0.675 | 0.682 | 176 (43%) |

- **2026–27 coverage is too low to compare.** Most games have only in-game odds snapshots, because those were overwritten before the November 2026 puller fix.
- **Those 176 games are not evidence that the model beats the market.**

### Edge test

- **Method:** fit a market + model blend on the first half of the market games, then score it on the second half.
- **Result:** the blend does **not** beat the market alone (0.688 vs 0.684). No demonstrated edge.

### The blend shown on the page

- The model weight is fitted on 2024–25 and 2025–26 market games: **0.1**.
- On 2026–27, held out, the blend scores 0.6809 against 0.6819 for the market alone. That difference is within noise.
- The blend is a market price nudged by the model, not an independent forecast.

### When the model disagrees with the market

Across 2024–27 market games, the market is usually closer to the result. This table is from the walk-forward backtest:

| Gap (model − market) | Games | Model | Market | Actual home win |
|---|---|---|---|---|
| ≥ 8 pts below | 110 | 40.7% | 51.9% | 52.7% |
| 4–8 below | 374 | 46.1% | 51.7% | 49.5% |
| within 4 | 1,741 | 54.1% | 54.0% | 54.1% |
| 4–8 above | 383 | 60.1% | 54.5% | 57.2% |
| ≥ 8 pts above | 96 | 59.6% | 48.9% | 55.2% |

The page flags 8+ point gaps and shows the ESPN injury list for those teams.

### Totals vs the market's over/under line

Log loss of P(over) at the posted line. 0.693 is a coin flip; lower is better.

| Season | Games | Model | Market |
|---|---|---|---|
| 2025–26 | 1,249 | 0.694 (was 0.701 with Poisson tails) | 0.689 |
| 2026–27 | 176 | 0.697 | 0.685 |

The totals model is worse than the line. Treat it as context.

### Flat betting at real prices

- At a 5% expected-value threshold:
  - 2024–25: −1.5%
  - 2025–26: +7.0% over 370 bets, about 1.3 standard deviations from zero, so not significant
  - 2026–27: 40 bets, too few to mean anything

### Tested and not adopted

[scripts/feature_experiments.py](packages/nhl_model/nhl_model/scripts/feature_experiments.py) reruns these tests. Changes are in 2018–26 walk-forward log loss; positive is better.

| Candidate | Change | Verdict |
|---|---|---|
| Travel distance and time-zone shift | +0.00001 | no effect |
| League home-win rate, previous 600 games | −0.00017 | worse |
| Missing players, actual game-day lineups | +0.00091, better in 8/9 seasons | best case is still tiny |
| Missing players, previous game's lineup (usable pre-game) | +0.00053, better in 5/9 seasons | noise |
| Stronger regularization, recency weighting, Platt recalibration | within ±0.001 | no gain |

Tuning the same inputs cannot produce an edge. The remaining room is information the market has before the model does, which is what CLV tracking measures.

## Player props

Every run of `predict_tomorrow.py` also writes `outputs/props_<date>.csv` (skip it with `--no-props`). The **Player props** tab on the predictions page reads that file. Goalie-watch re-runs refresh it, and games already under way keep their earlier rows. The code is in [src/props.py](packages/nhl_model/nhl_model/src/props.py).

| Stat | Who | Lines with P(over) |
|---|---|---|
| Shots on goal | skaters | 0.5 to 4.5 |
| Goals, assists | skaters | 0.5, 1.5 |
| Points | skaters | 0.5, 1.5, 2.5 |
| Blocked shots | skaters | 0.5, 1.5, 2.5 |
| Saves | starting goalie | 19.5 to 31.5 |

- **Model, per stat:** a Poisson GLM on rate times opportunity.
  - **Rate:** the player's per-60 rate, an EWMA shrunk toward the previous season's forward or defence average.
  - **Opportunity:** recent and longer-run ice time.
  - **Context:** team and opponent shots and goals for and against, relative to the league's last 40 game-days. Home ice. Defenceman flag.
  - **Saves:** the starter's shrunk save %, his recent workload, the opponent's shots-for and his own team's shots-against. League shot volume enters as a fixed offset.
  - **Tails:** a negative binomial with a dispersion fitted on the training rows. Points come out Poisson.
- **Why relative context:** league-wide shots per skater-game fell from 1.76 (2021–22) to 1.51 (2026–27). With absolute team and opponent rates, the two elasticities summed to more than 1 and double-counted that fall. Saves were projected 0.8 too low in 2025–26. Adding a league-level term for skaters was tested; its bias flipped sign in 2025–27, so it was left out.
- **Lineups:** a team's skaters are the ones who played its most recent game, minus players ESPN lists as Out or IR. Day-To-Day players are kept and flagged. A player traded since then counts for his new team. Late scratches and call-ups are missed.
- **Goalies:** the starter comes from the same source as the game model (Daily Faceoff, ESPN, or projected). The backtest uses actual starters. A pulled goalie lands under his saves line, and that risk is part of the fitted distribution.

### How the props perform

- **Reproduce:** run `python scripts/props_backtest.py` from `packages/nhl_model/nhl_model`. It rewrites `props_card.json`, which the page reads.
- **Method:** walk-forward 2023–24 to 2026–27, trained on seasons from 2016.
- **Baseline:** the player's shrunk recent per-game average, given its own fitted dispersion. This is roughly where a prop line starts.
- **Result:** the model beats the baseline on every stat, line and season. The table pools all four test seasons.

| Stat | Line | Over rate | Model P(over) | Log loss gain vs baseline |
|---|---|---|---|---|
| Shots on goal | 2.5 | 22.7% | 23.5% | +0.0046 |
| Points | 0.5 | 34.5% | 35.2% | +0.0048 |
| Goals | 0.5 | 15.1% | 15.2% | +0.0027 |
| Assists | 0.5 | 23.9% | 24.3% | +0.0040 |
| Blocked shots | 1.5 | 20.7% | 21.2% | +0.0021 |
| Saves | 25.5 | 46.1% | 45.5% | +0.0287 |

- **Known bias:** the model projects slightly high when league volume is falling. Shots on goal were about 4% high in 2023–25, and blocked shots about 5% high in 2025–26.
- **Saves shape:** the lower tail is a little too heavy. Over 19.5 hits 78.6% against 77.2% projected, because pulled goalies make saves left-skewed and a negative binomial is right-skewed.
- **No market test yet:** see [Prop prices](#prop-prices). Nothing here shows an edge over a sportsbook, and the page never marks a prop as a pick.

### Prop prices

Every run also writes `outputs/prop_prices_<date>.csv` and appends the same rows to `outputs/prop_odds_log.csv`, stamped with `fetched_utc`. Goalie-watch re-runs every 30 minutes therefore build a price history up to puck drop. The **DraftKings lines** view of the Player props tab reads the file.

- **Source:** DraftKings prop prices from ESPN's public odds API, with no key ([src/espn_odds.py](packages/nhl_model/nhl_model/src/espn_odds.py)). Players are matched to projections by game, team and name. A name shared by two players on one team is dropped.
- **Markets:**
  - Over/under: shots on goal, points, assists and saves (saves for only a few goalies).
  - One-sided "N+" milestones: shots, points, assists, goals and saves.
  - Anytime goal.
  - No blocked-shots market is offered.
- **Over/under sides:** ESPN does not label them. The over is listed first: on 2026-12-05 that held for 538 of 546 pairs, checked against the one-sided milestone price for the same player, and the other 8 were coin-flips the check could not separate. The parser still checks every pair against its milestone, swapping or dropping any pair the milestone clearly contradicts.
- **Market %:** for over/under lines, both prices scaled to sum to 100%. For one-sided lines, the raw implied probability, so it still includes DraftKings' margin.
- **Model %:** the model's count distribution at the posted line (`<stat>_disp` in the props file is the fitted dispersion). **Gap** = model % − market %. **Model EV** = model P × decimal price − 1, for the side the model prefers.
- **First slate (2026-12-05):** the model's P(over) correlates 0.8–0.9 with the margin-free market on the main lines. On average it is 2–3.5 points lower on overs. Books are commonly said to shade player-prop overs, but the backtest showed the model running slightly *high*, so the cause is open. Until the log has been scored against results, a large gap or EV is not evidence of an edge.

## Data notes

- **Odds CSV, fixed November 2026.**
  - **Lost data:** the CSV dropped the feed's `qualifier`, so the over/under line and the puck-line side were lost.
  - **Wrong 3-way prices:** about 45% of `MONEY_LINE_3_WAY` rows held the draw price instead of the team price.
  - **New columns:** `home_odds_qualifier`, `away_odds_qualifier` and `line` (the total, or the home puck-line handicap). The draw is its own market, `MONEY_LINE_3_WAY_DRAW`. The shared parser is [odds_parse.py](src/data/apinhle/odds_parse.py).
  - **Repair:** `src/data/apinhle/repair_odds.py` rebuilt the 2025 and 2026 US and CA files from the raw JSON. Every row matched a raw snapshot.
  - **2024 file:** `2024_odds.csv` has no raw JSON, so it still has no lines.
- **Odds snapshots.**
  - The feed is scraped on a schedule. Rows updated after puck drop are in-game prices, and every consumer ignores them.
  - The puller keeps the latest pre-game snapshot per game.
  - The workflow pulls at 16:00, 20:00, 22:30, 23:30, 00:30, 01:30 and 02:30 UTC, so the stored line is close to the true close.
  - Raw JSON snapshots carry `lastUpdatedUTC` and `bettingPartner`.
- **Extra odds sources (December 2026).** The NHL feed only switches to the next slate around 7 pm ET the evening before and often lists only part of it, so many games never got a stored pre-game line. The puller now also takes lines from two other sources, through [odds_sources.py](src/data/apinhle/odds_sources.py):
  - **ESPN:** DraftKings moneyline, total and puck line, written to the US file. No key is needed. It covers today's and tomorrow's games (Eastern).
  - **The Odds API:** DraftKings to US and FanDuel to CA (the CA feed is FanDuel). It runs only when the `THE_ODDS_API_KEY` repository secret is set.
    - Each call costs markets × regions credits. The default `h2h,totals` costs 2, about 430 credits a month at this schedule, inside the 500-credit free tier.
    - The `ODDS_API_MARKETS` repository variable can add `spreads`, which makes each call cost 3 credits.
  - **Merging:** rows use the same schema and partner names, so the dedupe keeps the newest pre-game price per game, market and partner, whichever source it came from. `market.wide` also orders rows by `lastUpdatedUTC`, so the newest price wins.
  - **The `source` column:** a new column records where each row came from (`nhl`, `espn` or `the-odds-api`). Older rows are `nhl`.
  - **No raw JSON:** only the NHL feed keeps raw JSON. `repair_odds.py` keeps the other rows as they are.
- **OddsPapi (December 2026).** [oddspapi.py](src/data/apinhle/oddspapi.py) uses the free OddsPapi plan, with `ODDSPAPI_KEY` from the environment or the repo-root `.env`.
  - **Free plan:** 250 requests a month. One `/odds-by-tournaments` request returns every upcoming NHL game for one bookmaker. `/historical-odds`, which holds every price change, is free.
  - **History reaches back to about January 2026.** Pinnacle and FanDuel game lines are there from then. DraftKings game lines and player props are complete from the 2026 playoffs on.
  - **What is stored:**
    - **US file:** DraftKings game lines.
    - **CA file:** FanDuel moneylines. FanDuel's totals and puck line are under OddsPapi markets outside the catalogue.
    - **`<season>_odds_pinnacle.csv`:** Pinnacle game lines, in their own file because consumers read one book per file.
    - **`<season>_prop_odds.csv`:** DraftKings and Pinnacle over/under player props, with opening and closing prices, covering shots, points, goals, assists, saves and DraftKings blocked shots.
  - **Main lines:** a game's main total and ±1.5 puck line are the ones priced closest to even. Closing prices are the last active price before the actual puck drop.
  - **Player names:** historical props carry only an OddsPapi player ID. Each live pull adds names to `oddspapi_players.csv`, and older rows pick up a name once that player has been seen live.
  - **Workflow:** the odds workflow runs a live pull of DraftKings and Pinnacle at most every 4 hours, about 186 requests a month. It skips the pull within 10 requests of the limit. It also stores free closing prices for registered games that finished at least 4 hours earlier. The `ODDSPAPI_KEY` repository secret must be set.
  - **Backfill:** `python src/data/apinhle/backfill_oddspapi.py --from 2026-01-01 --to <date>` costs 1 request. It can be restarted, because `oddspapi_fixtures.csv` records the games already stored.
  - **Terms:** OddsPapi forbids redistributing its data as a standalone product. Keep these files out of any public dataset.
- **Team stats.** Before November 2026, `data_pull_box.py` built team-level hits, shots, blocks, giveaways, takeaways and power-play goals from about 3 players per team.
  - The puller is fixed.
  - `src/data/apinhle/repair_box_team.py` rebuilds those columns from the player files.
- **Working directory.** Run the data scripts from the repo root. `config.py` uses `./latest` relative to the current directory.

## Tests

```bash
python -m pytest packages/nhl_model/nhl_model/tests/ -q -p no:cacheprovider
```

The tests cover:
- ESPN odds parsing (over/under pairing, milestone check, game lines) and the price join;
- target leakage;
- season resets;
- unplayed-game features;
- Eastern-time slate selection;
- NHLe parsing;
- real-price bet settlement;
- leak-free shot, goalie and xG features;
- starter projection;
- odds parsing and repair (lines, the draw/team 3-way split);
- the pre-game market filter;
- the leak-free league scoring rate;
- over/under monotonicity;
- history merging;
- CLV arithmetic;
- injury team mapping;
- player props: no use of a row's own stats, the first-season prior, lineups (trades, Out/IR, goalie override), negative binomial tails, the saves offset, and the pre-slate data cutoff.
