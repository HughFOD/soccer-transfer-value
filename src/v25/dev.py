"""Scores v25 on the DEV rounds against v24. Writes data/v25/dev_v25.pkl (about a minute on 4 cores)."""
from multiprocessing import Pool
from rounds import *
from features import load25
from model import predict, blend

def job(a):
    n, A, B, cols = a; s, e = map(pd.Timestamp, DEV[n]); o = predict(A, B, cols, (s + (e - s) / 2).dayofyear, 1)
    d = B[['id', 't', 'lp', 'age', 'league', 'club', 'club_chg']].copy(); d['round'] = n; d['y'] = B.y_lv
    for k, v in o.items(): d[k] = B.lp + v
    d['v25'] = B.lp + blend(o); return d

if __name__ == '__main__':
    E, _, _, cols = load25(); J = [(n, E[a], E[b], cols) for n, a, b in dev_rounds(E)]
    with Pool(4) as p: d = pd.concat(p.map(job, J, chunksize=1))
    v = pd.read_pickle(ROOT / 'data/v25/dev_v24.pkl')
    d = d.merge(v[['id', 't', 'v24']], on=['id', 't'], validate='1:1'); d.to_pickle(ROOT / 'data/v25/dev_v25.pkl')
    for c in ('v24', 'v25'): print(c); print(score(d, c).to_string())
    print('v25 - v24, median error', boot(d, 'v25', 'v24'))
    print(d.groupby('round').apply(lambda g: pd.Series({c + m: f(ape(g[c], g.y)) for c in ('lp', 'v24', 'v25') for m, f in ((' median', np.median), (' mean', np.mean))})).round(2).to_string())
