"""Step 7: calibrated 80% ranges for the strict out-of-sample rows (s06). Cross-fitted Mondrian split-conformal: for a
target in club-fold k, the 10th/90th percentiles of strict OOF residuals (y - pred) from the OTHER folds, in its cell
timing (summer / in-season) x previous-value band x age band x moved club since the previous value; fallback to
timing x band x moved, then timing x band, when a cell has < 40 rows. Quantiles use the (n+1) order-statistic
correction. Players with no previous value use the stats-view residuals of other folds' no-history players; their
range is far too wide to be useful and is reported as uninformative.
Widening (panel condition): every group (cell, timing x moved, timing x age, band, age, league, position) still under
78% coverage gets its offsets scaled by the smallest factor that brings it to 80% on the OTHER folds' rows of the same
group (cross-fitted again, so the factor never sees the rows it widens); repeated up to 3 passes.
Writes cache/ranges.csv (id, lo80, hi80 in nominal log), cache/ranges_detail.pkl and cache/ranges_report.json."""
import json, numpy as np, pandas as pd
from common import *
E, Tg, F = load()
O = pd.read_pickle(C + 'oof_detail.pkl')
assert (O.id.values == Tg.id.values).all()
d = Tg[['id', 't', 'lp', 'age', 'pg', 'league', 'club_chg']].copy().reset_index(drop=True)
d['fold'] = club_folds(Tg.club.astype(str).values)
d['y'] = O.y.values; d['pred'] = O.main_lv.values; d['spred'] = O.stats_lv.values
d['res'] = d.y - d.pred; d['sres'] = d.y - d.spred
d['timing'] = np.where(d.t >= SUMMER_END, 'season', 'summer')
d['band'] = pd.cut(np.exp(d.lp), [0, 2e6, 1e7, 4e7, 1e12], labels=['<2m', '2-10m', '10-40m', '40m+']).astype(str)
d['ageb'] = pd.cut(d.age, [0, 23, 30, 99], labels=['U23', '23-29', '30+']).astype(str)
d['moved'] = np.where(d.club_chg.fillna(0) == 1, 'moved', 'same')
d['pg'] = d.pg.astype(str); d['league'] = d.league.astype(str)
d['nohist'] = d.lp.isna()


def cq(r):  # split-conformal order statistics with the (n+1) finite-sample correction
    r = np.sort(np.asarray(r)); n = len(r)
    a = max(int(np.floor(0.1 * (n + 1))), 1); b = min(int(np.ceil(0.9 * (n + 1))), n)
    return r[a - 1], r[b - 1]


qlo, qhi, base = np.full(len(d), np.nan), np.full(len(d), np.nan), np.where(d.nohist, d.spred, d.pred)
LEVELS = [['timing', 'band', 'ageb', 'moved'], ['timing', 'band', 'moved'], ['timing', 'band']]
for k in range(5):
    oth = d[(d.fold != k) & ~d.nohist]
    grp = [oth.groupby(L).res.apply(np.array) for L in LEVELS]
    nh = d[(d.fold != k) & d.nohist].sres
    if len(nh) < 25: nh = d[(d.fold != k) & (d.nohist | (d.age < 22))].sres
    qn = cq(nh)
    for i in np.where((d.fold == k).values)[0]:
        r = d.iloc[i]
        if r.nohist:
            qlo[i], qhi[i] = qn; continue
        for L, g in zip(LEVELS, grp):
            key = tuple(r[c] for c in L)
            ref = g.get(key)
            if ref is not None and len(ref) >= 40: break
        qlo[i], qhi[i] = cq(ref if ref is not None and len(ref) >= 10 else oth.res)
d['qlo0'], d['qhi0'] = qlo, qhi
scale = np.ones(len(d))


def cover(sc):
    return (d.res >= d.qlo0 * sc) & (d.res <= d.qhi0 * sc)


GROUPS = [['timing', 'band', 'ageb', 'moved'], ['timing', 'moved'], ['timing', 'ageb'], ['band'], ['ageb'], ['league'], ['pg']]
widened = []
for it in range(3):
    cov = cover(scale)
    changed = False
    for G in GROUPS:
        h = d[~d.nohist].assign(c=cov[~d.nohist]).groupby(G).c.agg(['size', 'mean'])
        for key, row in h[(h['size'] >= 30) & (h['mean'] < 0.78)].iterrows():
            key = key if isinstance(key, tuple) else (key,)
            m = (~d.nohist) & np.logical_and.reduce([d[c] == v for c, v in zip(G, key)])
            for k in range(5):
                tr, ap = m & (d.fold != k), m & (d.fold == k)
                f = 1.0
                while f < 2.0 and ((d.res[tr] >= d.qlo0[tr] * scale[tr] * f) & (d.res[tr] <= d.qhi0[tr] * scale[tr] * f)).mean() < 0.80:
                    f += 0.02
                scale[ap.values] *= f
            widened.append(('|'.join(G), '|'.join(map(str, key)), int(row['size']), round(float(row['mean']), 3)))
            changed = True
    if not changed: break
d['lo'] = base + d.qlo0 * scale; d['hi'] = base + d.qhi0 * scale
d['cov'] = (d.y >= d.lo) & (d.y <= d.hi)
d['width'] = d.hi - d.lo
pd.DataFrame({'id': d.id, 'lo80': d.lo, 'hi80': d.hi}).to_csv(C + 'ranges.csv', index=False)
hd = d[~d.nohist]
rep = {'overall': round(float(d['cov'].mean()), 3), 'with_history': round(float(hd['cov'].mean()), 3),
       'median_width_log': round(float(hd.width.median()), 3), 'no_history_n': int(d.nohist.sum()),
       'no_history_coverage': round(float(d['cov'][d.nohist].mean()), 3), 'no_history_median_width_log': round(float(d.width[d.nohist].median()), 3),
       'widened_groups': widened}
print('overall coverage %.3f (with history %.3f)  median width %.3f log' % (rep['overall'], rep['with_history'], rep['median_width_log']))
print('groups first under 78%% and widened: %s' % widened)
for G in GROUPS[1:] + [['timing', 'band', 'ageb', 'moved']]:
    t_ = hd.groupby(G).agg(n=('cov', 'size'), coverage=('cov', 'mean'), width=('width', 'median')).round(3)
    rep['by_' + '_'.join(G)] = {'|'.join(map(str, k if isinstance(k, tuple) else (k,))): v for k, v in t_.coverage.items()}
    print(t_.to_string(), '\n')
cell = hd.groupby(['timing', 'band', 'ageb', 'moved'])['cov'].agg(['size', 'mean'])
big = cell[cell['size'] >= 30]
rep['min_cell_coverage_n30'] = round(float(big['mean'].min()), 3)
print('cells with n>=30: min coverage %.3f; no-history players: coverage %.3f, median width %.2f log (uninformative)' % (
    rep['min_cell_coverage_n30'], rep['no_history_coverage'], rep['no_history_median_width_log']))
json.dump(rep, open(C + 'ranges_report.json', 'w'), indent=1, default=str)
d.to_pickle(C + 'ranges_detail.pkl')
