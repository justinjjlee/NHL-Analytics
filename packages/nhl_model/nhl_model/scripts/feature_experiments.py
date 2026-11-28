"""Candidate moneyline features that were tested and NOT adopted (2026-11-28). Rerun to re-check.

Walk-forward 2018-2026 (train on earlier seasons), log loss vs the current feature set:
  * travel distance + time-zone shift since the previous game ........ +0.00001 (no effect)
  * league home-win rate over the previous 600 games ................. -0.00017 (worse)
  * missing players, ACTUAL game-day lineups (upper bound) ............ +0.00091, 8/9 seasons
  * missing players, previous game's lineup (usable pre-game) ......... +0.00053, 5/9 seasons (noise)
Even perfect lineup knowledge is worth ~0.001 log loss, so injury data is shown on the predictions
page as context rather than wired in as a feature.

Usage (from packages/nhl_model/nhl_model):  python scripts/feature_experiments.py
"""
import sys, warnings
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent)); sys.path.insert(0, str(Path(__file__).resolve().parent))
warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
from backtest import load_games, BOX
from src.evaluate import score
from src.features import FEATURES, build_features
from src.game_stats import STAT_FEATURES, add_shot_goalie_features, load_player_box
from src.models import MoneylineModel
from src.market import load_market
FULL = FEATURES + STAT_FEATURES
C = {'ANA': (33.8078, -117.8766), 'BOS': (42.3663, -71.0626), 'BUF': (42.8753, -78.8768), 'CAR': (35.8033, -78.7218), 'CBJ': (39.9692, -83.0062), 'CGY': (51.038, -114.0514), 'CHI': (41.8807, -87.6744), 'COL': (39.7486, -105.0078), 'DAL': (32.7903, -96.8102), 'DET': (42.341, -83.0555), 'EDM': (53.5469, -113.4989), 'FLA': (26.1584, -80.3254), 'LAK': (34.0431, -118.2672), 'MIN': (44.9448, -93.101), 'MTL': (45.4961, -73.5699), 'NJD': (40.7336, -74.1711), 'NSH': (36.1592, -86.7791), 'NYI': (40.7117, -73.7259), 'NYR': (40.7505, -73.9935), 'OTT': (45.2969, -75.927), 'PHI': (39.9012, -75.172), 'PIT': (40.4396, -79.9888), 'SEA': (47.6222, -122.3538), 'SJS': (37.3327, -121.9013), 'STL': (38.6268, -90.2027), 'TOR': (43.6434, -79.379), 'TBL': (27.9427, -82.4518), 'UTA': (40.7683, -111.9009), 'VAN': (49.2779, -123.109), 'VGK': (36.103, -115.1787), 'WPG': (49.8925, -97.1439), 'WSH': (38.8981, -77.021), 'ARI': (33.5319, -112.2611), 'PHX': (33.5319, -112.2611)}
g = load_games()
pl = load_player_box(BOX)
df = add_shot_goalie_features(build_features(g), pl)

# ---- travel: distance from previous game's venue, time-zone shift (lon/15), per team
logs = pd.concat([pd.DataFrame({'row': df.index, 'team': df.home_team, 'venue': df.home_team, 'd': df.game_date, 'side': 'home'}),
                  pd.DataFrame({'row': df.index, 'team': df.away_team, 'venue': df.home_team, 'd': df.game_date, 'side': 'away'})]).sort_values(['d', 'row'])
lat = logs.venue.map(lambda v: C.get(v, (np.nan, np.nan))[0]); lon = logs.venue.map(lambda v: C.get(v, (np.nan, np.nan))[1])
logs['lat'], logs['lon'] = lat.values, lon.values
pv = logs.groupby('team')[['lat', 'lon', 'd']].shift()
gap = (logs.d - pv.d).dt.days
la1, la2, dl = np.radians(pv.lat), np.radians(logs.lat), np.radians(logs.lon - pv.lon)
km = 6371 * 2 * np.arcsin(np.sqrt(np.sin((la2 - la1) / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin(dl / 2) ** 2))
logs['travel'] = np.where(gap <= 4, np.log1p(km.fillna(0)), 0.0)  # only recent travel matters
logs['tz'] = np.where(gap <= 4, ((logs.lon - pv.lon) / 15).fillna(0), 0.0)
for s in ('home', 'away'):
    p = logs[logs.side == s].set_index('row')
    df[f'travel_{s}'], df[f'tz_{s}'] = p.travel, p.tz
df['travel_diff'] = df.travel_away - df.travel_home
df['tz_abs_diff'] = df.tz_away.abs() - df.tz_home.abs()

# ---- league home-win rate over the prior 600 played games (prior-only)
pl_ = df.home_score.notna()
hw = (df.home_score > df.away_score).where(pl_).astype(float)
df['league_home_rate'] = hw.shift().rolling(600, min_periods=100).mean().fillna(0.54)

# ---- missing-player proxy (uses actual lineups = upper bound of injury/lineup info)
pts = pd.concat([pd.read_csv(f, usecols=['gameid','playerId','teamloc','position','points'], low_memory=False) for f in sorted(BOX.glob('*_box_player.csv'))]).drop_duplicates(['gameid','playerId'])
sk = pts[pts.position != 'G'][['gameid', 'playerId', 'teamloc', 'points']].copy()
sk['points'] = pd.to_numeric(sk.points, errors='coerce').fillna(0)
side_team = pd.concat([df[['game_pk', 'home_team', 'game_date']].rename(columns={'home_team': 'team'}).assign(teamloc='home'),
                       df[['game_pk', 'away_team', 'game_date']].rename(columns={'away_team': 'team'}).assign(teamloc='away')])
sk = sk.merge(side_team, left_on=['gameid', 'teamloc'], right_on=['game_pk', 'teamloc'])
games_tm = side_team.sort_values('game_date')
# for each team-game: points share over the team's prior 10 games by players NOT dressed in this game
res = {}
res_cf = {}
for team, gt in games_tm.groupby('team'):
    pks = gt.game_pk.tolist()
    s = sk[sk.team == team]
    by_game = {k: v for k, v in s.groupby('game_pk')}
    for i, pk in enumerate(pks):
        prev = [by_game[p] for p in pks[max(0, i - 10):i] if p in by_game]
        if pk not in by_game or len(prev) < 5:
            continue
        h = pd.concat(prev).groupby('playerId').points.sum()
        tot = h.sum()
        dressed = set(by_game[pk].playerId)
        res[(pk, team)] = h[~h.index.isin(dressed)].sum() / tot if tot > 0 else 0.0
        # pre-game proxy: lineup of the team's previous game (players who just missed a game stay out)
        lastd = set(prev[-1].playerId)
        res_cf[(pk, team)] = h[~h.index.isin(lastd)].sum() / tot if tot > 0 else 0.0
df['missing_home'] = [res.get((p, t), 0.0) for p, t in zip(df.game_pk, df.home_team)]
df['missing_away'] = [res.get((p, t), 0.0) for p, t in zip(df.game_pk, df.away_team)]
df['missing_diff'] = df.missing_away - df.missing_home
df['missing_cf_diff'] = [res_cf.get((p, t), 0.0) for p, t in zip(df.game_pk, df.away_team)] - np.array([res_cf.get((p, t), 0.0) for p, t in zip(df.game_pk, df.home_team)])

df = df[df.home_score.notna()].copy(); df['y'] = (df.home_score > df.away_score).astype(int)
mk = load_market(BOX)[['game_pk', 'p_market']]
sets = {'current': FULL, '+travel': FULL + ['travel_diff', 'tz_abs_diff'],
        '+league_home_rate': FULL + ['league_home_rate'],
        '+missing players (actual lineups)': FULL + ['missing_diff'],
        '+missing (prev-game lineup, pre-game)': FULL + ['missing_cf_diff']}
rows = []
for name, feats in sets.items():
    for s in range(2018, 2027):
        tr, te = df[df.season < s], df[df.season == s].copy()
        te['p'] = MoneylineModel().fit(tr[feats], tr.y).predict_proba(te[feats])[:, 1]
        m = te.merge(mk, on='game_pk')
        rows.append({'set': name, 'season': s, 'n': len(te), 'll': score(te.y, te.p)['logloss'],
                     'mkt_ll_model': score(m.y, m.p)['logloss'] if len(m) else np.nan,
                     'mkt_ll_market': score(m.y, m.p_market)['logloss'] if len(m) else np.nan})
r = pd.DataFrame(rows)
piv = r.pivot(index='season', columns='set', values='ll')
print(piv.round(4).to_string())
print('\nmean ll 2018-26 (weighted by n):')
print((r.assign(w=r.ll * r.n).groupby('set').w.sum() / r.groupby('set').n.sum()).round(5))
print('\nper-season improvement vs current (positive = better), seasons improved / 9:')
for c in piv.columns:
    d = piv['current'] - piv[c]; print(f'{c:40s} mean {d.mean():+.5f}  wins {int((d > 0).sum())}/9')
print('\nmarket games 2024-26:'); print(r[r.season >= 2024].groupby('set')[['mkt_ll_model', 'mkt_ll_market']].mean().round(4))
print('\nmissing_diff describe:', df.missing_diff.describe().round(3).to_dict())
