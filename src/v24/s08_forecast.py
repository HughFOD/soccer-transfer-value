"""Step 8 (SHADOW): forecast of the next TM update as of AS_OF for all live players. Logged, not shown on the site.
Features as of AS_OF (matches before AS_OF, current club from the profiles: past information on that date), prev =
current TM value. Model = main config refit on all past updates + all live players' latest points. 'year' is dropped so
the trees don't extrapolate the latest round's regime past the training dates. No global or age-band shift (the
forecast panel showed out of time that a shift learned on one December hurts the other).
Upside cap (panel condition): players worth <= EUR 1m with thin or no minutes (under 900 league minutes in the last
365 days, or no linked match data) can rise at most +100%.
Backtests: the same calendar month one and two years before AS_OF, or the last month before it with 50 updates (train on updates before the month before it, score
that month's round), all players and big-5 players, with and without the cap, against repeat-last.
80% range: residual quantiles of the latest backtest by previous-value band x age band (in-round, so optimistic).
Writes cache/forecast.csv, cache/forecast_report.json and out/estimates_<AS_OF>_v24shadow.csv
(id, name, tm_value, forecast, lo80, hi80; EUR as TM would publish). Only the frozen tracking/estimates_2026-12-24_v24shadow.csv
is kept in git: a weekly run writes its shadow log to out/ (not tracked) and writes to tracking/ only with V24_FORCE=1
(to freeze a new shadow round on purpose; it overwrites a tracking/ log of the same date)."""
import json, os, numpy as np, pandas as pd
from common import *
SEL = json.load(open(SEL_PATH)); cfg, NIT = SEL['cfg'], SEL['n_iter']
E, Tg, F = load()
E = E[(E.t >= cfg['since']) & E.lp.notna()]
cols = [c for c in feats(Tg, 'main') if c != 'year']; p = params(cfg['leaves'], cfg['mcs'])
B5 = ['GB1', 'ES1', 'IT1', 'L1', 'FR1']
LOW, CAP, MINS = np.log(1e6), np.log(2.0), 900


def capped(df, chg):
    m = (df.lp.values <= LOW) & ~(df.w_min.values >= MINS)
    return np.where(m, np.minimum(chg, CAP), chg), m


def bands(df):
    return (pd.cut(np.exp(df.lp), [0, 2e6, 1e7, 4e7, 1e12], labels=['<2m', '2-10m', '10-40m', '40m+']).astype(str) + '|' +
            pd.cut(df.age, [0, 23, 30, 99], labels=['U23', '23-29', '30+']).astype(str))


M0 = AS_OF.replace(day=1)
rep = {'as_of': str(AS_OF.date()), 'backtests': []}
bt = None
for k in (2, 1):
    ts = M0 - pd.DateOffset(years=k)
    # almost nothing is revalued in January, February and a few other months: go back to the last month that had a round
    while ((E.t >= ts) & (E.t < ts + pd.DateOffset(months=1))).sum() < 50 and ts > M0 - pd.DateOffset(years=k, months=6):
        ts -= pd.DateOffset(months=1)
    te_end = ts + pd.DateOffset(months=1)
    tr = E[E.t < ts - pd.DateOffset(months=1)]; te = E[(E.t >= ts) & (E.t < te_end)].copy()
    if len(te) < 50:
        print('backtest', ts.date(), 'skipped: only', len(te), 'rows'); continue
    te['raw'] = fit(tr[cols], tr.ychg, None, p, NIT).predict(te[cols])
    te['pred'], te['capm'] = capped(te, te.raw.values)
    for nm, sub in (('all', te), ('big5', te[te.league.astype(str).isin(B5)])):
        r = {'round': ts.strftime('%Y-%m'), 'players': nm, 'n': len(sub), 'model': round(mdape(sub.pred, sub.ychg), 2),
             'model_uncapped': round(mdape(sub.raw, sub.ychg), 2), 'repeat_last': round(mdape(0 * sub.ychg, sub.ychg), 2),
             'n_capped': int(sub.capm.sum()), 'n_cap_binding': int((sub.capm & (sub.raw > CAP)).sum())}
        bd = sub[sub.capm & (sub.raw > CAP)]
        if len(bd): r.update(binding_mdape_capped=round(mdape(bd.pred, bd.ychg), 1), binding_mdape_uncapped=round(mdape(bd.raw, bd.ychg), 1))
        rep['backtests'].append(r); print('backtest', r, flush=True)
    bt = te
bt = bt[['id', 'lp', 'age', 'ychg', 'pred']].copy(); bt['res'] = bt.ychg - bt.pred; bt['cell'] = bands(bt)
Q = bt.groupby('cell').res.quantile([0.1, 0.9]).unstack()
qall = bt.res.quantile([0.1, 0.9]).values
h = bt.id.astype(int) % 2
cv = []
for s in (0, 1):
    q = bt[h != s].groupby('cell').res.quantile([0.1, 0.9]).unstack()
    b = bt[h == s]; ql = b.cell.map(q[0.1]); qh = b.cell.map(q[0.9])
    cv.append(((b.res >= ql) & (b.res <= qh)).mean())
rep['band_coverage_in_round_split_half'] = round(float(np.mean(cv)), 3)
print('latest backtest 80%% band coverage (in-round, split halves): %.3f' % np.mean(cv))
# final model
TT = Tg[Tg.lp.notna()]
X = pd.concat([E[cols], TT[cols]]); y = np.r_[E.ychg, TT.ychg]; w = np.r_[np.ones(len(E)), np.full(len(TT), cfg['tw'])]
mf = fit(X, y, w, p, NIT)
f = F[['id', 'lp', 'age', 'club', 'w_min']].copy()
raw = mf.predict(F[cols]); f['chg'], capm = capped(f, raw); f['cell'] = bands(f)
ql = f.cell.map(Q[0.1]).fillna(qall[0]); qh = f.cell.map(Q[0.9]).fillna(qall[1])
cur = pd.read_pickle(C + 'tm.pkl')['current'].set_index('id')
res = pd.DataFrame({'id': f.id, 'name': f.id.map(cur.name), 'tm_value': f.id.map(cur.mv).round(),
                    'forecast': np.exp(f.lp + f.chg).round(-3), 'lo80': np.exp(f.lp + f.chg + ql).round(-3),
                    'hi80': np.exp(f.lp + f.chg + qh).round(-3)})
res.assign(pct_change=(100 * (np.exp(f.chg) - 1)).round(1), capped=capm).to_csv(C + 'forecast.csv', index=False)
pc = 100 * (np.exp(f.chg) - 1)
rep.update(median_change_pct=round(float(np.median(pc)), 1), n_capped=int((capm & (raw > CAP)).sum()),
           share_flat2=round(float((np.abs(pc) < 2).mean()), 3))
print('median change %.1f%% | cap binding for %d players | share |chg|<2%%: %.2f' % (rep['median_change_pct'], rep['n_capped'], rep['share_flat2']))
json.dump(rep, open(C + 'forecast_report.json', 'w'), indent=1)
force = os.environ.get('V24_FORCE') == '1'
log = ROOT / ('tracking' if force else 'out') / f'estimates_{AS_OF.date()}_v24shadow.csv'
res.to_csv(log, index=False); print('wrote shadow log', log.relative_to(ROOT), len(res), '(frozen in tracking/)' if force else '(latest, not tracked)')
print(res[res.name.isin(['David Raya', 'William Saliba', 'Erling Haaland', 'Lamine Yamal'])].to_string(index=False))
