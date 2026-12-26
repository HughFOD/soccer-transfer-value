"""The one look at the holdout: live players' latest values, May-Nov 2026, in s06's strict rounds.
v24's side is its published strict run (oof_detail.pkl). Used on 26 December 2026, so it now refuses to run.
A later model needs new Transfermarkt values for its holdout."""
import os, sys
from multiprocessing import Pool
from rounds import *
from features import load25
from model import predict, blend
OUT = ROOT / 'data/v25/holdout.pkl'

def job(a):
    s, A, B, cols = a; o = predict(A, B, cols, s.dayofyear, 1)
    d = B[['id', 't', 'lp', 'age', 'league', 'club', 'club_chg', 'pg']].copy(); d['round'] = s; d['y'] = B.y_lv
    for k, v in o.items(): d[k] = B.lp + v
    d['v25'] = B.lp + blend(o); return d

if __name__ == '__main__':
    E, Tg, _, cols = load25(); O = pd.read_pickle(C + 'oof_detail.pkl'); assert (O.id.values == Tg.id.values).all()
    bins = list(round_bins(Tg.t)); edges = bins + [pd.Timestamp('2200-01-01')]; print(len(bins), 'rounds', bins[0].date(), bins[-1].date(), len(Tg))
    if '--plan' in sys.argv: sys.exit()
    sys.exit('holdout already used, on 26 December 2026')
    pool_ = pd.concat([E[E.lp.notna()], Tg[Tg.lp.notna()]]); J = []
    for a, b in zip(edges[:-1], edges[1:]):
        te = Tg[(Tg.t >= a) & (Tg.t < b) & Tg.lp.notna()]
        if len(te): J.append((a, pool_[pool_.t < a], te, cols))
    J.sort(key=lambda j: -len(j[1]))
    with Pool(4) as p: d = pd.concat(p.map(job, J, chunksize=1))
    d['v24'] = d.id.map(pd.Series(O.main_lv.values, O.id.values)); d.to_pickle(OUT)
    for c in ('lp', 'v24', 'v25'): print(c); print(score(d, c).to_string())
    print('v25 - v24, median error', boot(d, 'v25', 'v24'))
