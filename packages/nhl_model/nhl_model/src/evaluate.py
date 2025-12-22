import pandas as pd

def backtest_by_month(predictions_df: pd.DataFrame):
    # simple per-month aggregation
    df = predictions_df.copy()
    df['month'] = pd.to_datetime(df['game_date']).dt.to_period('M')
    return df.groupby('month').agg({'pred_home_win_prob': 'mean', 'home_win': 'mean'})


def simulate_bets(predictions_df: pd.DataFrame, threshold: float = 0.6):
    # simple strategy: bet home team when pred prob > threshold
    df = predictions_df.copy()
    df['bet_home'] = (df['pred_home_win_prob'] > threshold).astype(int)
    # outcome: 1 if bet and home won
    df['return'] = df['bet_home'] * ((df['home_win'] * 1.9) - 1.0)  # naive payout
    return df['return'].sum()
