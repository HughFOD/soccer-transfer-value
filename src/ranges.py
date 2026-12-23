"""v21: a likely range for every estimate (80% target coverage).

The width depends on how predictable the player is: a spread model (LightGBM) learns the size of the out-of-fold
error, |log(estimate / Transfermarkt)|, from age, minutes, league, how stale his valuation is, injury, contract,
popularity and whether he has a value history. A multiplier then scales those widths so that 80% of players' values
fall inside (split-conformal: the multiplier for each fold is set on the other folds). Coverage is reported overall,
by league and by age, so it can be checked rather than assumed.
"""
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import KFold

SPREAD_FEATS = ["age", "min_cur", "min_prev", "minutes_share_cur", "months_since_valuation", "injured_now",
                "contract_years_left", "log_prev_val", "lg_ES1", "lg_L1", "lg_IT1", "lg_FR1", "pos_DF", "pos_MF", "pos_GK",
                "wiki_views_12m", "wiki_langs", "u_pooled_90s", "n_valuations"]
COVER = 0.80


def spread_X(df):
    X = pd.DataFrame({c: df[c] if c in df else np.nan for c in SPREAD_FEATS}).astype(float)
    X["has_history"] = df["prev_val"].notna().astype(float).to_numpy() if "prev_val" in df else 1.0
    return X


def fit(df, oof, y, seed=0, apply_df=None, center=None):
    """oof, y: log estimate and log Transfermarkt value. Returns (lo, hi) in log units and a coverage report.
    v23: with apply_df/center (today's forecast rows and their log forecasts), the spread model and multiplier
    learned on the point-in-time rows give the ranges around the forecasts instead."""
    X = spread_X(df)
    r = np.abs(oof - y)
    scale = np.zeros(len(y))
    folds = list(KFold(5, shuffle=True, random_state=seed).split(X))
    for tr, te in folds:   # out-of-fold spread predictions (predict log |error|, robust to outliers)
        m = lgb.LGBMRegressor(n_estimators=300, learning_rate=0.03, num_leaves=8, min_child_samples=30,
                              subsample=0.8, subsample_freq=1, verbose=-1, random_state=seed)
        m.fit(X.iloc[tr], np.log(r[tr] + 0.02))
        scale[te] = np.exp(m.predict(X.iloc[te]))
    ratio = r / scale
    q = np.zeros(len(y))
    for tr, te in folds:   # conformal multiplier from the other folds
        q[te] = np.quantile(ratio[tr], COVER)
    half = q * scale
    lo, hi = oof - half, oof + half
    inside = (y >= lo) & (y <= hi)
    rep = {"all": round(float(inside.mean()), 3)}
    if "league" in df:
        for lg in sorted(df.league.dropna().unique()):
            mk = (df.league == lg).to_numpy(); rep[lg] = round(float(inside[mk].mean()), 3)
    for name, mk in [("age<=21", (df.age <= 21).to_numpy()), ("age 22-28", ((df.age > 21) & (df.age <= 28)).to_numpy()),
                     ("age>28", (df.age > 28).to_numpy())]:
        rep[name] = round(float(inside[mk].mean()), 3)
    width = np.exp(hi) / np.exp(lo)
    rep["median width (hi/lo)"] = round(float(np.median(width)), 2)
    if apply_df is not None:
        m = lgb.LGBMRegressor(n_estimators=300, learning_rate=0.03, num_leaves=8, min_child_samples=30,
                              subsample=0.8, subsample_freq=1, verbose=-1, random_state=seed)
        m.fit(X, np.log(r + 0.02))
        half_fc = np.quantile(ratio, COVER) * np.exp(m.predict(spread_X(apply_df)))
        lo, hi = center - half_fc, center + half_fc
        rep["median width forecast (hi/lo)"] = round(float(np.median(np.exp(2 * half_fc))), 2)
    # final model on everything for the multiplier shown on the site
    return lo, hi, rep
