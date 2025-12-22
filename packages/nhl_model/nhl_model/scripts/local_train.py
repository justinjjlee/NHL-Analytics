from datetime import datetime, timedelta
import pandas as pd
from src.features import compute_elo, rolling_team_stats, add_goalie_features
from src.models import MoneylineModel, RegModel, eval_moneyline, eval_reg
import os

# create small synthetic season
teams = ["Team A", "Team B", "Team C", "Team D"]
rows = []
pk = 100000
date = datetime(2022,10,1)
for i in range(40):
    h = teams[i % len(teams)]
    a = teams[(i+1) % len(teams)]
    hs = (i % 5)
    as_ = ((i+2) % 6)
    rows.append({"game_pk": pk+i, "game_date": date + timedelta(days=i), "home_team": h, "away_team": a, "home_score": hs, "away_score": as_})

df = pd.DataFrame(rows)

df = compute_elo(df)
df = rolling_team_stats(df)
df = add_goalie_features(df)

df = df.dropna(subset=["gf_roll_home", "gf_roll_away", "elo_diff"]) 
X = df[["elo_diff", "gf_roll_home", "ga_roll_home", "win_pct_roll_home",
            "gf_roll_away", "ga_roll_away", "win_pct_roll_away", "rest_days_home", "rest_days_away",
            "gf_season_avg_home", "ga_season_avg_home", "gf_season_avg_away", "ga_season_avg_away"]]
X = X.fillna(0)

y_money = df["home_score"]>df["away_score"]
y_total = df["home_score"]+df["away_score"]
y_spread = df["home_score"]-df["away_score"]

# simple split
split = int(len(df)*0.7)
X_train, X_test = X.iloc[:split], X.iloc[split:]

y_m_train, y_m_test = y_money.iloc[:split], y_money.iloc[split:]

y_t_train, y_t_test = y_total.iloc[:split], y_total.iloc[split:]

y_s_train, y_s_test = y_spread.iloc[:split], y_spread.iloc[split:]

ml = MoneylineModel(); ml.fit(X_train, y_m_train)
tot = RegModel(); tot.fit(X_train, y_t_train)
sp = RegModel(); sp.fit(X_train, y_s_train)

sample = df.iloc[split:].copy()
sample_features = X_test
sample["pred_home_win_prob"] = ml.predict_proba(sample_features)[:,1]
sample["pred_total_goals"] = tot.predict(sample_features)
sample["pred_goal_diff"] = sp.predict(sample_features)

os.makedirs('outputs', exist_ok=True)
sample.to_csv('outputs/predictions_synthetic.csv', index=False)
print('Wrote outputs/predictions_synthetic.csv')
