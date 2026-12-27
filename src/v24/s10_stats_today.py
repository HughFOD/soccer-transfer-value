"""Step 10: today's stats view for the live players (what the site shows). Same stats-view model as s06 (LightGBM L1 on
the log level, no own TM-history columns; it does see club context: teammates' TM values, transfer fees, Wikipedia),
refit on all past updates + all live players' latest points (weight tw), applied to the features as of AS_OF.
Writes cache/stats_today.csv (id, stats_lv, w_min, n_hist, age, pg) and cache/stats_importance.json (gain shares)."""
import json, numpy as np, pandas as pd
from common import *
SEL = json.load(open(SEL_PATH)); cfg, NIT = SEL['cfg'], SEL['n_iter']
E, Tg, F = load()
E = E[E.t >= cfg['since']]
cs = feats(Tg, 'stats'); p = params(cfg['leaves'], cfg['mcs'])
X = pd.concat([E[cs], Tg[cs]]); y = np.r_[E.y_lv, Tg.y_lv]; w = np.r_[np.ones(len(E)), np.full(len(Tg), cfg['tw'])]
m = fit(X, y, w, p, NIT)
# Each player's price comes from models that never saw his own current value: with it in the training rows the stats
# view was pulled toward Transfermarkt and every gap came out too small. Three random splits, averaged.
assert (Tg.id.values == F.id.values).all()
pred = np.zeros(len(F)); nE = len(E); REP = 3
for r in range(REP):
    h = np.random.default_rng(r).integers(0, 5, len(F))
    for k in range(5):
        keep = np.r_[np.ones(nE, bool), h != k]
        pred[h == k] += fit(X[keep], y[keep], w[keep], dict(p, seed=7 + r), NIT).predict(F[cs][h == k]) / REP
out = pd.DataFrame({'id': F.id.values, 'stats_lv': pred, 'w_min': F.w_min.values, 'n_hist': F.n_hist.values,
                    'age': F.age.values, 'pg': F.pg.astype(str).values, 'linked': F.linked.values})
out.to_csv(C + 'stats_today.csv', index=False)
g = pd.Series(m.feature_importance('gain'), index=cs); g = (g / g.sum()).sort_values(ascending=False)
json.dump([[k, round(float(v), 4)] for k, v in g.items()], open(C + 'stats_importance.json', 'w'))
print('stats view today: n %d, median |log(stats/TM)| %.3f' % (len(out), np.nanmedian(np.abs(out.stats_lv - F.lp.values))))
print('top features', [k for k in g.index[:10]])
