"""Fixed test for round 28, written before any v26 candidate was scored; do not edit. Pass marks: round28_plan.md (panel).
A candidate is a column of predicted log values on the rows of table()."""
import pickle, sys
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parents[1] / 'v25'), str(Path(__file__).resolve().parents[1] / 'v24')]
import numpy as np, pandas as pd
from common import C, ROOT

DAYS = ['01-05', '03-01', '04-20', '07-20', '09-10', '11-20']
_all = [pd.Timestamp(f'{y}-{d}') for y in range(2019, 2027) for d in DAYS]
DEV = [t for t in _all if pd.Timestamp('2023-07-20') <= t <= pd.Timestamp('2025-04-20')]
CHECK = [t for t in _all if pd.Timestamp('2025-07-20') <= t <= pd.Timestamp('2026-04-20')]
STEP = np.log(1e6 * np.array([.025, .05, .075, .1, .125, .15, .175, .2, .25, .3, .35, .4, .5, .6, .7, .8, .9, 1, 1.2, 1.5, 1.8, 2, 2.5, 3, 3.5, 4, 5, 6, 7,
                              8, 9, 10, 12, 13, 14, 15, 16, 18, 20, 22, 25, 28, 30, 35, 40, 45, 50, 55, 60, 65, 70, 75, 80, 90, 100, 110, 120, 130, 140, 150,
                              160, 170, 180, 200, 220, 250]))


def table(which):
    """scored rows: id, t, nx, y, lp, age, club, moved (club at the next value differs; for scoring only, never a feature)"""
    d = pd.read_pickle(ROOT / 'data/v26/origins.pkl'); d = d[d.t.isin(which) & d.y_lv.notna() & d.lp.notna()]
    if which == DEV: d = d[d.nx < pd.Timestamp('2025-07-20')]
    m = pickle.load(open(C + 'tm.pkl', 'rb'))['mvh'].drop_duplicates(['id', 'date']).rename(columns={'date': 'nx', 'club': 'next_club'})
    d = d[['id', 't', 'nx', 'y_lv', 'lp', 'age', 'club']].rename(columns={'y_lv': 'y'}).merge(m[['id', 'nx', 'next_club']], on=['id', 'nx'], how='left')
    d['moved'] = d.next_club != d.club
    return d


def ape(p, y): return 100 * np.abs(np.exp(np.asarray(p) - np.asarray(y)) - 1)


def snap(x, lp):
    x, lp = np.asarray(x), np.asarray(lp); s = STEP[np.abs(x[:, None] - STEP).argmin(1)]
    return np.where(np.abs(x - lp) < np.abs(s - x), lp, s)


def boot(d, ea, eb, n=2000, seed=0):
    """median and mean gap a - b with 95% intervals, resampling the club at the last value"""
    rng = np.random.default_rng(seed); g = list(pd.Series(np.arange(len(d))).groupby(d.club.astype(str).values).indices.values()); o = []
    for _ in range(n):
        i = np.concatenate([g[k] for k in rng.integers(0, len(g), len(g))]); o.append((np.median(ea[i]) - np.median(eb[i]), ea[i].mean() - eb[i].mean()))
    q = np.percentile(o, [2.5, 97.5], axis=0)
    return {'median': (np.median(ea) - np.median(eb), *q[:, 0]), 'mean': (ea.mean() - eb.mean(), *q[:, 1])}


def groups(d):
    return {'all': np.ones(len(d), bool), 'moved': d.moved.values, 'under 21': (d.age < 21).values, 'over 30': (d.age > 30).values,
            '40m+': (d.lp > np.log(4e7)).values, 'changed': ~np.isclose(d.y, d.lp)}


def total_gap(d, c):
    """under 21: percent gap between summed forecasts and summed new values, sign ignored, averaged over origins"""
    u = d[d.age < 21]; return float(np.mean([abs(np.exp(g[c]).sum() / np.exp(g.y).sum() - 1) * 100 for _, g in u.groupby('t')]))


def judge(d, c, base='v25', check=False):
    """prints every pass mark; returns True if all are met"""
    need, wins, slack = (-.15, 4, .5) if check else (-.30, 9, .3); E = {k: ape(d[k], d.y) for k in (c, base, 'v24', 'lp')}; ok = []
    def line(n, good, txt): ok.append(bool(good)); print(('PASS ' if good else 'MISS ') + f'{n:<28}' + txt)
    b = boot(d, E[c], E[base])
    for m in ('median', 'mean'): line(f'{m} v {base}', b[m][0] <= need and b[m][2] < 0, '%.2f (%.2f to %.2f)' % b[m])
    s = boot(d, ape(snap(d[c], d.lp), d.y), ape(snap(d[base], d.lp), d.y)); line('rounded mean', s['mean'][0] < 0 if check else s['mean'][2] < 0, '%.2f (%.2f to %.2f); median %.2f' % (*s['mean'], s['median'][0]))
    for r in ('v24', 'lp'):
        x = boot(d, E[c], E[r], 1000)
        for m in ('median', 'mean'): line(f'{m} v {r}', x[m][0] < 0 if check else x[m][2] < 0, '%.2f (%.2f to %.2f)' % x[m])
    f = pd.DataFrame({'t': d.t.values, 'a': E[c], 'b': E[base]}).groupby('t').mean(); w = int((f.a < f.b).sum()); line('origins won on mean', w >= wins, f'{w} of {len(f)}')
    lim = {'moved': 0, 'under 21': .5, 'over 30': slack, '40m+': slack, 'changed': slack}
    for g, m in groups(d).items():
        if g == 'all': continue
        for nm, fn in (('median', np.median), ('mean', np.mean)):
            z = fn(E[c][m]) - fn(E[base][m]); line(f'{g} {nm}', z <= lim[g] + 1e-9, '%.2f v %.2f (%+.2f)' % (fn(E[c][m]), fn(E[base][m]), z))
    a, z = total_gap(d, c), total_gap(d, base); line('under 21 total', a <= z + 1e-9, '%.1f%% v %.1f%% off' % (a, z))
    print('ALL MET' if all(ok) else f'{ok.count(False)} missed'); return all(ok)


def summary(d, cols):
    r = []
    for c in cols:
        e = ape(d[c], d.y); q = {'model': c, 'median': np.median(e), 'mean': e.mean(), 'mean log': 100 * np.abs(d[c] - d.y).mean(), 'u21 total': total_gap(d, c)}
        for g, m in groups(d).items():
            if g != 'all': q[g + ' med'] = np.median(e[m]); q[g + ' mean'] = e[m].mean()
        r.append(q)
    return pd.DataFrame(r).round(2)
