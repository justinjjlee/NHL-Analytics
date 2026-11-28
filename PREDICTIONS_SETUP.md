# NHL game predictions (`packages/nhl_model`)

## TL;DR

- Moneyline, totals and goal-differential predictions for any date's slate, trained only on games played before that date.
- Benchmarked against de-vigged DraftKings pre-game lines. **The model is close to the market but has not shown a reliable edge.**
  Treat its output as a second opinion, not a betting signal.

## Run it

From the repo root:

```bash
pip install -r requirements.txt
python packages/nhl_model/nhl_model/scripts/predict_tomorrow.py --date 2026-11-29
```

- Output goes to `outputs/predictions_<date>.csv`. Columns include `pred_home_win_prob`, `pred_total_goals`, `pred_goal_diff`, and each side's `goalie_name_*` and `goalie_source_*`.
- `scheduled_predictions.py` runs the same thing for today.

### Data sources

- **Schedule and scores:** `api-web.nhle.com`, with ESPN as fallback. `statsapi.web.nhl.com` was retired in 2023.
- **Shots, goalies and xG:** `latest/box/*_box_player.csv` and `*_box_team.csv`, which are kept current by the repo's GitHub Actions.

### Starting goalies

The NHL API does not publish starters before a game. Starters come from one of three places:

| `--starters` | Source | `goalie_source_*` |
|---|---|---|
| `auto` (default) | ESPN scoreboard `probables`, mapped to NHL player IDs ([src/starters.py](packages/nhl_model/nhl_model/src/starters.py)) | `Confirmed` or `Expected` |
| a CSV path (`game_pk,home_goalie_id,away_goalie_id`) | You. Overrides ESPN | `manual` |
| `none`, or ESPN missing a game | Most frequent starter in the team's last 10 games; the backup on the second night of a back-to-back | `projected` |

- **Why it matters:** the projection was right only 66% of the time (2024–26).
- **The backtest uses actual starters,** so live predictions only match backtest quality when starters are known.
- **Run late:** lineups are usually confirmed 1–3 hours before puck drop.

## What the model uses

All features are pre-game: they are built only from earlier games, and season stats reset each season.

| Feature | Notes |
|---|---|
| Elo | Home-ice advantage, margin-of-victory multiplier, 25% regression to the mean between seasons |
| Goals for/against form | EWMA with a 10-game half-life, shrunk toward the league mean early in a season |
| Rest days, back-to-back flags, playoff flag | |
| Shot-share form | Shots-on-goal share, EWMA, shrunk toward 0.5 |
| Starting goalie GSAA | Shrunk career save % minus league save %, times 30 shots |
| xG-share form | From upstream's play-by-play xG model. It is computed in `backtest.py`, but **`predict_tomorrow.py` does not use it** because it adds almost nothing |

The models are scikit-learn: logistic regression for the moneyline, Poisson regression for totals and ridge regression for goal differential.

## How it performs

- Reproduce the table with `python scripts/backtest.py`, run from `packages/nhl_model/nhl_model`.
- It is a walk-forward test: each season is predicted by a model trained only on earlier seasons, back to 2013.

| Season | Model log loss | Pre-game market log loss | Games with a pre-game line |
|---|---|---|---|
| 2024–25 | 0.658 | 0.655 | 1,256 |
| 2025–26 | 0.688 | 0.682 | 1,272 |
| 2026–27 (to Nov 28) | 0.675 | 0.682 | 176 |

### Edge test

- The edge test blends the market and the model on the first half of the data, then scores the blend on the second half.
- The blend does **not** beat the market alone (0.688 vs 0.684). Conclusion: no demonstrated edge.

### Flat betting at real prices

- At a 5% expected-value threshold:
  - 2024–25: −1.5%
  - 2025–26: +7.0% over 370 bets, about 1.3 standard deviations from zero, so not significant
  - 2026–27: 40 bets, too few to mean anything
- Totals and goal-differential models beat predicting the league mean, but only slightly (1–10% lower squared error).

### Caveats

- **Odds snapshots.** The odds feed is scraped on a schedule, and part of it is in-game prices (56% of 2026–27 rows). The backtest keeps only lines last updated before puck drop. Those are often several hours early, so they are softer than closing lines.
- **Odds puller fixed.** `data_pull_box_odds.py` now keeps the latest pre-game snapshot instead of the newest one, and timestamps the raw JSON. A second daily pull runs at 23:30 UTC, close to the usual puck drop. The lost 2026–27 pre-game lines could not be recovered.
- **What to measure.** Judge the model by closing-line value against true closing prices, not by accuracy.

## Data notes

- **Team stats.** Before November 2026, `data_pull_box.py` built team-level hits, shots, blocks, giveaways, takeaways and power-play goals from about 3 players per team, so team files showed about 3 shots per game.
  - The puller is fixed.
  - `src/data/apinhle/repair_box_team.py` rebuilds those columns from the player files, which were always correct. It has been run for 2013–2026.
- **Working directory.** Run the data scripts from the repo root. `config.py` uses `./latest` relative to the current directory.

## Tests

```bash
python -m pytest packages/nhl_model/nhl_model/tests/ -q -p no:cacheprovider
```

The tests cover:
- target leakage;
- season resets;
- unplayed-game features;
- Eastern-time slate selection;
- NHLe parsing;
- real-price bet settlement;
- leak-free shot, goalie and xG features;
- starter projection.
