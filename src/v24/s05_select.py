"""Step 5: choose settings by INNER CV on training rows only. Uses outer fold 0's training set (targets of folds 1-4 +
all past events); inner 4-fold grouped by club over those targets. The outer-fold-0 targets are never looked at.
Compares a few configs and picks the number of trees. Writes src/v24/select.json (frozen; not part of the weekly run).
Note: the inner CV uses the original club-fold vintage scheme (not the strict per-round one); the four configs were
within noise of each other, and the smoothed choice is B_tw3 at 1,200 trees (the raw best single checkpoint, A_tw1 at
1,600, is what an older log printed)."""
import json, numpy as np, pandas as pd, lightgbm as lgb
from common import *
E, Tg, F = load()
Tg['fold'] = club_folds(Tg.club.astype(str).values)
tr_t = Tg[(Tg.fold != 0) & Tg.lp.notna()].copy()
inner = club_folds(tr_t.club.astype(str).values, k=4, seed=1)
Eh = E[E.lp.notna()]
cols = feats(Tg, 'main')
CFG = {'A_tw1': dict(tw=1, leaves=31, mcs=40, since='2019-07-01'),
       'B_tw3': dict(tw=3, leaves=31, mcs=40, since='2019-07-01'),
       'C_tw3_l63': dict(tw=3, leaves=63, mcs=80, since='2019-07-01'),
       'D_tw3_2022': dict(tw=3, leaves=31, mcs=40, since='2022-07-01')}
CK = list(range(200, 3001, 200))
res = {}
for name, c in CFG.items():
    preds = {n: np.full(len(tr_t), np.nan) for n in CK}
    ev = Eh[Eh.t >= c['since']]
    for k in range(4):
        a, b = tr_t[inner != k], tr_t[inner == k]
        X = pd.concat([ev[cols], a[cols]]); y = np.r_[ev.ychg, a.ychg]; w = np.r_[np.ones(len(ev)), np.full(len(a), c['tw'])]
        m = fit(X, y, w, params(c['leaves'], c['mcs']), max(CK))
        for n in CK: preds[n][inner == k] = m.predict(b[cols], num_iteration=n)
    yt = tr_t.ychg.values
    sc = {n: round(mdape(preds[n], yt), 3) for n in CK}
    res[name] = sc; print(name, sc, flush=True)
# smoothed choice (mean of neighbouring checkpoints), because single checkpoints move by +-0.1pp of noise
def smooth(d):
    ks = sorted(d); return {n: float(np.mean([d[m] for m in ks[max(0, j - 1):j + 2]])) for j, n in enumerate(ks)}
best = min(((s, n, k) for k, d in res.items() for n, s in smooth(d).items()))
print('best', best)
json.dump({'res': res, 'best_cfg': best[2], 'n_iter': best[1], 'cfg': CFG[best[2]]}, open(SEL_PATH, 'w'), indent=1)
