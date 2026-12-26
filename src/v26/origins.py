"""Forecast-origin rows: every big-five player as he stood on a fixed date, with the next Transfermarkt value after it as the answer.
This is the job the live forecast has: the date of the next update is not known. Writes data/v26/origins.pkl.
Players are included by the club on their last value before the date, so nothing about who stayed later is used."""
import os, sys, time
from multiprocessing import Pool
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parents[1] / 'v25'), str(Path(__file__).resolve().parents[1] / 'v24')]
import numpy as np, pandas as pd

B5 = ['GB1', 'ES1', 'IT1', 'L1', 'FR1']
DAYS = ['01-05', '03-01', '04-20', '07-20', '09-10', '11-20']      # between and inside Transfermarkt's rounds
OUT = Path(__file__).resolve().parents[2] / 'data/v26/origins.pkl'


def rows(first=2019, last=2026):
    import pickle
    from common import C
    tm = pickle.load(open(C + 'tm.pkl', 'rb')); m = tm['mvh'].sort_values(['id', 'date']).copy(); g = m.groupby('id')
    m['lv'] = np.log(m.v); m['nx'] = g.date.shift(-1); m['ny'] = g.lv.shift(-1) if 'lv' in g.obj else m.groupby('id').lv.shift(-1)
    m = m[m.club.map(tm['club_league']).isin(B5) & m.id.isin(tm['players'].id)]; o = []
    for y in range(first, last + 1):
        for d in DAYS:
            t = pd.Timestamp(f'{y}-{d}')
            if t < pd.Timestamp('2019-07-01') or t > pd.Timestamp('2026-11-20'): continue
            a = m[(m.date < t) & (m.nx.isna() | (m.nx >= t)) & (m.date >= t - pd.Timedelta(days=400))]
            o.append(pd.DataFrame({'id': a.id, 't': t, 'own_club': a.club, 'y': a.ny, 'nx': a.nx, 'kind': 'origin'}))
    return pd.concat(o, ignore_index=True)


def part(r):
    import s04_features as s
    f = s.build(r.drop(columns='nx')); f['nx'] = r.nx.values; return f


if __name__ == '__main__':
    t0 = time.time(); r = rows(); print(len(r), 'rows', r.t.nunique(), 'dates', flush=True)
    if '--plan' in sys.argv: sys.exit()
    os.makedirs(OUT.parent, exist_ok=True)
    with Pool(4) as p: d = pd.concat(p.map(part, [r.iloc[i:i + 1500] for i in range(0, len(r), 1500)], chunksize=1), ignore_index=True)
    d.to_pickle(OUT); print(d.shape, '%.0fs' % (time.time() - t0))
