"""DEV experiments for v26. Usage: variants.py. Every part is saved, so blends cost nothing. Counted in builder28.md."""
from multiprocessing import Pool
from score import *
import lightgbm as lgb
from model import L1, MC, EDGES, K, GRID, CAP, near
DROP = ['club_chg', 'res_prev', 'breakthrough']          # always 0 on origin rows

def dist(P, centre): return GRID[(P @ np.minimum(np.abs(np.exp(GRID[:, None] - centre[None]) - 1), CAP).T).argmin(1)]

def job(t):
    O = pd.read_pickle(ROOT / 'data/v26/origins25.pkl'); cols = [c for c in pd.read_pickle(ROOT / 'data/v26/cols25.pkl') if c not in DROP]
    O = O[O.lp.notna()]; A, B = O[O.y_lv.notna() & (O.nx < t)], O[(O.t == t) & O.y_lv.notna()]
    y = A.ychg.values; s = near(A.t, t.dayofyear); one = dict(num_threads=1); w = np.exp(-np.clip(y, -1.5, 1.5)); r = B[['id', 't']].copy()
    f = lambda m, w, n: lgb.train({**L1, **one}, lgb.Dataset(A[cols][m], y[m], weight=None if w is None else w[m]), n).predict(B[cols])
    al = np.ones(len(A), bool)
    r['l1'] = f(al, None, 300); r['rel'] = f(al, w, 300); r['spec'] = f(s, None, 300); r['srel'] = f(s, w, 250)
    c = np.clip(np.searchsorted(EDGES, y, side='right') - 1, 0, K - 1)
    for n, m in (('dist', al), ('sdist', s)):
        ce = np.array([y[m & (c == k)].mean() if (m & (c == k)).any() else (EDGES[max(k, 1)] + EDGES[min(k + 1, K - 1)]) / 2 for k in range(K)])
        r[n] = dist(lgb.train({**MC, **one}, lgb.Dataset(A[cols][m], c[m]), 60).predict(B[cols]), ce)
    # two steps: when (which month group the next value falls in), then the change given that round, from rows of the same season
    b = A.nx.dt.month.map(lambda m: 0 if m in (2, 3, 4) else 1 if m in (5, 6, 7) else 2 if m in (8, 9, 10) else 3).values
    q = np.unique(b[s]); X = A[cols][s]
    if len(q) > 1:
        W = lgb.train({**MC, **one, 'num_class': len(q)}, lgb.Dataset(X, np.searchsorted(q, b[s])), 60).predict(B[cols]); tot = 0
        for j, z in enumerate(q):
            m = s & (b == z)
            if m.sum() < 500: continue
            ce = np.array([y[m & (c == k)].mean() if (m & (c == k)).any() else (EDGES[max(k, 1)] + EDGES[min(k + 1, K - 1)]) / 2 for k in range(K)])
            Q = lgb.train({**MC, **one}, lgb.Dataset(A[cols][m], c[m]), 40).predict(B[cols]); loss = np.minimum(np.abs(np.exp(GRID[:, None] - ce[None]) - 1), CAP)
            tot = tot + W[:, [j]] * (Q @ loss.T)
        r['two'] = GRID[tot.argmin(1)]
    else: r['two'] = r['sdist']
    return r

if __name__ == '__main__':
    with Pool(4) as p: r = pd.concat(p.map(job, DEV[::-1], chunksize=1))
    d = pd.read_pickle(ROOT / 'data/v26/base_dev.pkl').merge(r, on=['id', 't'], validate='1:1'); parts = ['l1', 'rel', 'spec', 'srel', 'dist', 'sdist', 'two']
    for c in parts: d[c] += d.lp
    d['b1'] = d[['rel', 'spec', 'sdist']].mean(axis=1); d['b2'] = d[['rel', 'spec', 'two']].mean(axis=1); d['b3'] = d[['rel', 'srel', 'spec', 'sdist', 'two']].mean(axis=1)
    d.to_pickle(ROOT / 'data/v26/var_dev.pkl'); print(summary(d, ['lp', 'v24', 'v25'] + parts + ['b1', 'b2', 'b3']).to_string())
    c = ['lp', 'v25', 'rel', 'spec', 'sdist', 'two', 'b1', 'b2', 'b3']; print(d.groupby('t').apply(lambda g: pd.Series({x: ape(g[x], g.y).mean() for x in c})).round(1).to_string())
