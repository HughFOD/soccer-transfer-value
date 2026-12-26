"""v25: the average of three LightGBM forecasts of the log change since the previous Transfermarkt value.
1 rel    L1 on every earlier update, weighted by 1/new value ratio, which targets percent error
2 spec   L1 on earlier updates from the same time of year only (within 35 days, any year)
3 dist   same time of year: odds of 20 sizes of change, "no change" being one; the forecast minimises expected percent
         error, with every miss counted as at most 25% so that long shots do not drag it
Transfermarkt's rounds differ by season: in December and June many values are confirmed unchanged, in March and October
almost none are. Models 2 and 3 learn each kind of round separately. Settings were chosen on the DEV rounds (rounds.py)."""
import numpy as np, lightgbm as lgb

WINDOW, CAP = 35, .25
EDGES = np.array([-9, -1, -.6, -.42, -.3, -.21, -.13, -.06, -1e-6, 1e-6, .06, .12, .17, .21, .27, .38, .5, .7, 1, 1.4, 9])
K = len(EDGES) - 1
GRID = np.sort(np.r_[np.linspace(-1.5, 1.6, 156), 0.])
L1 = dict(objective='l1', learning_rate=.05, num_leaves=31, min_child_samples=40, feature_fraction=.5, bagging_fraction=.7, bagging_freq=1,
          lambda_l2=3, verbose=-1, seed=7, deterministic=True, max_bin=127, force_col_wise=True, max_cat_to_onehot=16)
MC = {**L1, 'objective': 'multiclass', 'num_class': K, 'learning_rate': .08, 'num_leaves': 15, 'min_child_samples': 60,
      'feature_fraction': .4, 'bagging_fraction': .6, 'max_bin': 63}
ROUNDS = dict(rel=400, spec=500, dist=60)


def near(t, day):
    x = np.abs(t.dt.dayofyear.values - day); return np.minimum(x, 365 - x) <= WINDOW


def predict(train, test, cols, day, threads=2):
    """train: rows dated before the round. day: day of year the round is centred on. Returns the three log changes."""
    y = train.ychg.values; X = train[cols]; s = near(train.t, day); th = dict(num_threads=threads)
    o = {'rel': lgb.train({**L1, **th}, lgb.Dataset(X, y, weight=np.exp(-np.clip(y, -1.5, 1.5))), ROUNDS['rel']).predict(test[cols]),
         'spec': lgb.train({**L1, **th}, lgb.Dataset(X[s], y[s]), ROUNDS['spec']).predict(test[cols])}
    c = np.clip(np.searchsorted(EDGES, y[s], side='right') - 1, 0, K - 1)
    centre = np.array([y[s][c == k].mean() if (c == k).any() else (EDGES[max(k, 1)] + EDGES[min(k + 1, K - 1)]) / 2 for k in range(K)])
    P = lgb.train({**MC, **th}, lgb.Dataset(X[s], c), ROUNDS['dist']).predict(test[cols])
    loss = np.minimum(np.abs(np.exp(GRID[:, None] - centre[None]) - 1), CAP)
    o['dist'] = GRID[(P @ loss.T).argmin(1)]
    return o


def blend(o): return (o['rel'] + o['spec'] + o['dist']) / 3
