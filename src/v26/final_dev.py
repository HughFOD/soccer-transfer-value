"""Variants 11 (rel) and 12 (rel 2/3 + spec 1/3), both with the under-21 factor, on DEV; prints every pass mark.
Usage: final_dev.py            DEV
       final_dev.py check      the single look at CHECK, for the frozen choice only"""
from multiprocessing import Pool
from score import *
from score import _all
from model26 import *
CHOSEN = 'v26'

def job(t):
    O = pd.read_pickle(ROOT / 'data/v26/origins25.pkl'); cols = [c for c in pd.read_pickle(ROOT / 'data/v26/cols25.pkl') if c not in UNUSED]
    O = O[O.lp.notna()]; B = O[(O.t == t) & O.y_lv.notna()]; r = B[['id', 't', 'nx', 'age', 'lp']].copy(); r['y'] = B.y_lv
    o = parts(known(O, t), B, cols, t.dayofyear); r['v11'] = B.lp + o['rel']; r['v26'] = B.lp + sum(w * o[k] for k, w in MIX.items()); return r

def run(which):
    ts = [t for t in _all if which[0] - pd.DateOffset(years=YEARS) <= t <= which[-1] and t >= pd.Timestamp('2020-07-20')]
    with Pool(4) as p: r = pd.concat(p.map(job, ts[::-1], chunksize=1), ignore_index=True)
    out = []
    for t in which:
        past = r[(r.nx < t) & (r.t < t) & (r.t >= t - pd.DateOffset(years=YEARS))]; g = r[r.t == t].copy(); f = {}
        for c in ('v11', 'v26'): f[c] = youth_factor(past, c); g[c + 'raw'] = g[c]; g[c] = lift(g, c, f[c])
        print(t.date(), 'under-21 factor', {k: round(v, 3) for k, v in f.items()}); out.append(g)
    return pd.concat(out)[['id', 't', 'v11', 'v26', 'v11raw', 'v26raw']]

if __name__ == '__main__':
    chk = 'check' in sys.argv; n = 'check' if chk else 'dev'
    d = pd.read_pickle(ROOT / f'data/v26/base_{n}.pkl').merge(run(CHECK if chk else DEV), on=['id', 't'], validate='1:1'); d.to_pickle(ROOT / f'data/v26/final_{n}.pkl')
    print(summary(d, ['lp', 'v24', 'v25'] + ([CHOSEN] if chk else ['v11', 'v26', 'v26raw'])).to_string())
    for c in ([CHOSEN] if chk else ['v11', 'v26']): print('\n==', c); judge(d, c, check=chk)
