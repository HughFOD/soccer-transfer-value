"""Step 6: strict point-in-time out-of-sample predictions for the live players' latest TM values (main model and
stats view), as asked by the leakage audit (judges/leak/strict.py).

Rounds: the targets' valuation dates are grouped into rounds (common.round_bins: a round starts at every date with 10+
targets). Every target in round [a, b) is predicted by a model trained ONLY on rows dated strictly before a:
past TM updates (events, weight 1) plus other live players' latest points dated before a (weight tw). So no model ever
sees its own round, a later round, or the target row itself. This replaces the club-fold "vintage" scheme of the
original s06, which let summer targets learn from other clubs' rows in the same and later rounds.
Main: LightGBM L1 on the nominal log change since the previous TM value. Stats view: LightGBM L1 on the log level,
without the player's own TM-history columns. Players without a previous value get the stats-view prediction in main.
Writes cache/oof_detail.pkl and cache/oof.csv, cache/stats_oof.csv (eval.py format: log in Nov-2026 money)."""
import json, os, sys, time, numpy as np, pandas as pd
from common import *
SEL = json.load(open(SEL_PATH)); cfg, NIT = SEL['cfg'], SEL['n_iter']
E, Tg, F = load()
# --if-needed (weekly run): skip when the stored run is under 28 days old and covers exactly today's latest points
if '--if-needed' in sys.argv and os.path.exists(C + 'oof_detail.pkl'):
    O0 = pd.read_pickle(C + 'oof_detail.pkl')
    age = (time.time() - os.path.getmtime(C + 'oof_detail.pkl')) / 86400
    same = len(O0) == len(Tg) and (O0.id.values == Tg.id.values).all() and (pd.to_datetime(O0.t).values == Tg.t.values).all()
    # a change in the model's inputs also makes the stored run out of date
    fp = C + 'oof_feats.json'
    same = same and os.path.exists(fp) and json.load(open(fp)) == [feats(Tg, 'main'), feats(Tg, 'stats')]
    if same and age < 28:
        print('strict OOF up to date (%.0f days old, same %d latest points): skipped' % (age, len(Tg))); sys.exit(0)
    print('strict OOF stale (%.0f days old, same points and inputs: %s): rerunning' % (age, same))
E = E[E.t >= cfg['since']]
cm, cs = feats(Tg, 'main'), feats(Tg, 'stats')
p = params(cfg['leaves'], cfg['mcs'])
bins = round_bins(Tg.t)
edges = list(bins) + [pd.Timestamp('2200-01-01')]
print('as of', AS_OF.date(), '| season start', SEASON_START.date(), '| rounds', len(bins), [str(b.date()) for b in bins], flush=True)

out = pd.DataFrame({'id': Tg.id.values, 't': Tg.t.values, 'lp': Tg.lp.values, 'y': Tg.y_lv.values,
                    'round': pd.cut(Tg.t, edges, right=False, labels=False).values})
t0 = time.time()
for mode in ('stats', 'main'):
    cols = cm if mode == 'main' else cs
    yc = 'ychg' if mode == 'main' else 'y_lv'
    ev = E[E.lp.notna()] if mode == 'main' else E
    tt = Tg[Tg.lp.notna()] if mode == 'main' else Tg
    pr = np.full(len(Tg), np.nan)
    for a, b in zip(edges[:-1], edges[1:]):
        te = ((Tg.t >= a) & (Tg.t < b)).values
        if not te.any(): continue
        e_, s_ = ev[ev.t < a], tt[tt.t < a]
        X = pd.concat([e_[cols], s_[cols]]); y = np.r_[e_[yc], s_[yc]]
        w = np.r_[np.ones(len(e_)), np.full(len(s_), cfg['tw'])]
        pr[te] = fit(X, y, w, p, NIT).predict(Tg[te][cols])
        print(mode, a.date(), 'n_test', int(te.sum()), 'n_train', len(X), '%.0fs' % (time.time() - t0), flush=True)
    out[mode] = pr
out['stats_lv'] = out.stats
out['main_lv'] = np.where(out.lp.notna(), out.lp + out.main, out.stats)
rs = restate(out.t)
pd.DataFrame({'id': out.id, 'pred': out.main_lv + rs}).to_csv(C + 'oof.csv', index=False)
pd.DataFrame({'id': out.id, 'pred': out.stats_lv + rs}).to_csv(C + 'stats_oof.csv', index=False)
out.to_pickle(C + 'oof_detail.pkl')
json.dump([cm, cs], open(C + 'oof_feats.json', 'w'))
print('STRICT OOF median APE: main %.2f  stats %.2f  (n=%d)' % (mdape(out.main_lv, out.y), mdape(out.stats_lv, out.y), len(out)))
