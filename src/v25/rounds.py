"""Fixed test for the v25 round. Written before any candidate was built; candidates must not edit it.

Every round is predicted by a model trained only on rows dated strictly before the round starts.
DEV rounds: past Transfermarkt updates, Dec 2023 to Mar 2026. Use them to choose anything.
HOLDOUT: the live players' latest values (May-Nov 2026), s06's strict rounds. Score a finished candidate once.
A candidate is a table (round, id, t, pred) with pred = log value. Rows without a previous value are not scored."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'v24'))
import numpy as np, pandas as pd
from common import *

DEV = {'2023-12': ('2023-12-01', '2024-01-15'), '2024-03': ('2024-03-01', '2024-04-15'), '2024-06': ('2024-05-15', '2024-07-15'),
       '2024-10': ('2024-09-15', '2024-11-15'), '2024-12': ('2024-12-01', '2025-01-15'), '2025-03': ('2025-03-01', '2025-04-15'),
       '2025-06': ('2025-05-15', '2025-07-15'), '2025-10': ('2025-09-15', '2025-11-15'), '2025-12': ('2025-12-01', '2026-01-15'),
       '2026-03': ('2026-03-01', '2026-04-15')}
B5 = ['GB1', 'ES1', 'IT1', 'L1', 'FR1']


def dev_rounds(E):
    """yield name, train mask, test mask (big-five clubs at the time, with a previous value)"""
    ok = E.lp.notna()
    for n, (a, b) in DEV.items():
        yield n, (ok & (E.t < a)).values, (ok & (E.t >= a) & (E.t < b) & E.league.astype(str).isin(B5)).values


def ape(pred, y): return 100 * np.abs(np.exp(np.asarray(pred) - np.asarray(y)) - 1)


def score(d, col='pred'):
    """d needs y, lp, age, league, club and the prediction column"""
    e = pd.Series(ape(d[col], d.y), d.index); v = np.exp(d.lp) / 1e6
    G = {'all': e.notna(), 'big5': d.league.astype(str).isin(B5), 'under 21': d.age < 21, 'over 30': d.age > 30, 'under 2m': v <= 2,
         '40m+': v > 40, '100m+': v > 100, 'moved': d.club_chg == 1}
    r = {k: (int(m.sum()), round(float(e[m].median()), 2), round(float(e[m].mean()), 2),
             round(float(100 * (np.exp((d[col] - d.y)[m].median()) - 1)), 2)) for k, m in G.items() if m.any()}
    return pd.DataFrame(r, index=['n', 'median_err', 'mean_err', 'lean']).T


def boot(d, a, b, n=2000, seed=0):
    """difference in median error a - b, 95% interval, resampling clubs (negative: a is better)"""
    rng = np.random.default_rng(seed); ea, eb = ape(d[a], d.y), ape(d[b], d.y)
    g = list(pd.Series(np.arange(len(d))).groupby(d.club.astype(str).values).indices.values()); o = []
    for _ in range(n):
        ix = np.concatenate([g[k] for k in rng.integers(0, len(g), len(g))]); o.append(np.median(ea[ix]) - np.median(eb[ix]))
    return round(float(np.median(ea) - np.median(eb)), 2), [round(float(x), 2) for x in np.percentile(o, [2.5, 97.5])]
