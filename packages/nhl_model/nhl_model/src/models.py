import joblib
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingRegressor
import numpy as np

class MoneylineModel:
    def __init__(self):
        self.pipe = Pipeline([('scaler', StandardScaler()), ('clf', LogisticRegression(max_iter=200))])

    def fit(self, X, y):
        self.pipe.fit(X, y)

    def predict_proba(self, X):
        return self.pipe.predict_proba(X)

    def save(self, path):
        joblib.dump(self.pipe, path)


class RegModel:
    def __init__(self):
        self.pipe = Pipeline([('scaler', StandardScaler()), ('reg', HistGradientBoostingRegressor())])

    def fit(self, X, y):
        self.pipe.fit(X, y)

    def predict(self, X):
        return self.pipe.predict(X)

    def save(self, path):
        joblib.dump(self.pipe, path)


# evaluation helpers

def eval_moneyline(model, X, y):
    probs = model.predict_proba(X)[:, 1]
    pred = (probs > 0.5).astype(int)
    acc = (pred == y).mean()
    # log loss approximation
    eps = 1e-15
    probs = np.clip(probs, eps, 1 - eps)
    ll = -np.mean(y * np.log(probs) + (1 - y) * np.log(1 - probs))
    return {"acc": float(acc), "logloss": float(ll)}


def eval_reg(model, X, y):
    pred = model.predict(X)
    mse = ((pred - y) ** 2).mean()
    return {"mse": float(mse)}
