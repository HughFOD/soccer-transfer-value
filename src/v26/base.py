"""v25 and v24 on the origin rows, as they run live: aimed at the origin's own date. Usage: base.py dev|check"""
from multiprocessing import Pool
from score import *
import json, common
from features import load25, extra, LEAK
from model import predict, blend

def prep():
    E, Tg, _, cols = load25(); P = pd.concat([E[E.lp.notna()], Tg[Tg.lp.notna()]], ignore_index=True)
    O = pd.read_pickle(ROOT / 'data/v26/origins.pkl').reset_index(drop=True); O['t'] = pd.to_datetime(O.t)
    O = pd.concat([O, extra(O)], axis=1)
    for c, k in common.CATS.items(): O[c] = pd.Categorical(O[c].where(O[c].isin(k), k[-1]), categories=k)
    for c in P: 
        if c not in O: O[c] = np.nan
    O['ychg'] = O.y_lv - O.lp
    P.to_pickle(ROOT / 'data/v26/events25.pkl'); O.to_pickle(ROOT / 'data/v26/origins25.pkl'); pd.to_pickle(cols, ROOT / 'data/v26/cols25.pkl')

def job(t):
    P = pd.read_pickle(ROOT / 'data/v26/events25.pkl'); O = pd.read_pickle(ROOT / 'data/v26/origins25.pkl'); cols = pd.read_pickle(ROOT / 'data/v26/cols25.pkl')
    A, B = P[P.t < t], O[(O.t == t) & O.lp.notna()]; S = json.load(open(common.SEL_PATH))
    r = B[['id', 't']].copy(); r['v25'] = B.lp + blend(predict(A, B, cols, t.dayofyear, 1))
    m = [c for c in common.feats(A, 'main') if c != 'year' and (c in cols or c in LEAK) and not c.startswith(('s_', 's2_', 'top_', 'yrs_top5', 'yrs_label', 'p_ga90', 'r_ga90', 'w_ga'))]
    p = common.params(S['cfg']['leaves'], S['cfg']['mcs']); p['num_threads'] = 1; p['learning_rate'] = .06; p['max_bin'] = 127
    r['v24'] = B.lp + common.fit(A[m], A.ychg, None, p, S['n_iter'] // 2).predict(B[m]); return r

if __name__ == '__main__':
    w = sys.argv[1]
    if w == 'dev': prep()
    with Pool(4) as p: r = pd.concat(p.map(job, DEV if w == 'dev' else CHECK, chunksize=1))
    d = table(DEV if w == 'dev' else CHECK).merge(r, on=['id', 't'], validate='1:1'); d.to_pickle(ROOT / f'data/v26/base_{w}.pkl')
    print(len(d)); print(summary(d, ['lp', 'v24', 'v25']).to_string())
    print(d.groupby('t').apply(lambda g: pd.Series({c + m: f(ape(g[c], g.y)) for c in ('lp', 'v24', 'v25') for m, f in ((' med', np.median), (' mean', np.mean))})).round(1).to_string())
