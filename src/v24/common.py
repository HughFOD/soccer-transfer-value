"""v24 shared helpers: paths, rolling dates derived from AS_OF, feature lists and LightGBM settings.

AS_OF = env AS_OF (YYYY-MM-DD) or today. Every rolling date is derived from it:
- SEASON_START: 1 May of the current valuation season (the summer round opens in May). Training "events" are the
  past TM updates dated before it; the players' latest points from then on are the weighted "target" rows.
- SUMMER_END: 1 Aug of that season (summer vs in-season timing for ranges).
Cache: <repo>/data/v24_cache/ (git-ignored). Model settings: src/v24/select.json (chosen once by s05, frozen)."""
import os
from pathlib import Path
import numpy as np, pandas as pd, lightgbm as lgb

ROOT = Path(__file__).resolve().parents[2]
R = str(ROOT / 'data/raw') + '/'
C = str(ROOT / 'data/v24_cache') + '/'
os.makedirs(C, exist_ok=True)
SEL_PATH = str(Path(__file__).resolve().parent / 'select.json')

AS_OF = pd.Timestamp(os.environ.get('AS_OF') or pd.Timestamp.today().normalize()).normalize()
SEASON_START = pd.Timestamp(AS_OF.year if AS_OF.month >= 5 else AS_OF.year - 1, 5, 1)
SUMMER_END = pd.Timestamp(SEASON_START.year, 8, 1)
EVENTS_FROM = pd.Timestamp('2019-07-01')   # start of the training history (fixed: data coverage)
# eval only: eval.py scores in Nov-2026 money; the restatement cancels in every error metric used by the pipeline
ANCHOR = pd.Timestamp(os.environ.get('V24_ANCHOR', '2026-11-16'))

CATS = {'pg': ['GK', 'CB', 'FB', 'DM', 'CM', 'AM', 'W', 'ST', 'UNK'], 'league': ['GB1', 'ES1', 'L1', 'IT1', 'FR1', 'OTH'],
        'foot': ['right', 'left', 'both', 'unk']}
DROP = ['id', 't', 'kind', 'y_lv', 'club', 'club_prev', 'fold', 'nat_caps_closed']  # caps: Nov snapshot, not used
# columns derived from the player's own TM value history (removed in mode="stats")
HIST = ['n_hist', 'lp', 'gap', 'gap_prev', 'd1', 'd2', 'd3', 'from_peak', 'yrs_peak', 'm12', 'm24', 'n_upd_12m', 'n_flat_3',
        'first_val', 'fee_vs_mv']


def restate(t):
    t = pd.to_datetime(t)
    return np.log(1.1) * ((ANCHOR - t).dt.days / 365.25).to_numpy()


def load():
    E = pd.read_pickle(C + 'feat_events.pkl'); Tg = pd.read_pickle(C + 'feat_targets.pkl'); F = pd.read_pickle(C + 'feat_forecast.pkl')
    cols = sorted(set(E.columns) | set(Tg.columns) | set(F.columns))
    E, Tg, F = [d.reindex(columns=cols) for d in (E, Tg, F)]
    for d in (E, Tg, F):
        for c, cats in CATS.items():
            d[c] = pd.Categorical(d[c].where(d[c].isin(cats), cats[-1]), categories=cats)
        d['ychg'] = d.y_lv - d.lp
        d['t'] = pd.to_datetime(d.t)
    return E, Tg, F


def feats(df, mode):
    cols = [c for c in df.columns if c not in DROP + ['ychg']]
    if mode == 'stats': cols = [c for c in cols if c not in HIST]
    return cols


def params(leaves=31, mcs=40, obj='l1', alpha=None):
    p = dict(objective=obj, learning_rate=0.03, num_leaves=leaves, min_child_samples=mcs, feature_fraction=0.8,
             bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, num_threads=2, verbose=-1, seed=7, deterministic=True,
             max_cat_to_onehot=16)
    if alpha is not None: p['alpha'] = alpha
    return p


def fit(X, y, w, p, n):
    return lgb.train(p, lgb.Dataset(X, y, weight=w, free_raw_data=False), num_boost_round=n)


def club_folds(clubs, k=5, seed=0):
    u = np.array(sorted(set(clubs))); rng = np.random.default_rng(seed); rng.shuffle(u)
    m = {c: i % k for i, c in enumerate(u)}
    return np.array([m[c] for c in clubs])


def mdape(pred, y):
    return 100 * np.median(np.abs(np.exp(pred - y) - 1))


def round_bins(t, min_n=10):
    """Strict per-round cutoffs: a new bin starts at the first target date and at every date with >= min_n targets;
    smaller dates join the bin before them. A target in bin [a, b) is predicted by a model trained only on rows dated
    strictly before a (so never on its own round or anything after it)."""
    vc = pd.Series(pd.to_datetime(t)).dt.normalize().value_counts().sort_index()
    starts = [vc.index[0]] + [d for d, n in vc.items() if n >= min_n and d != vc.index[0]]
    return pd.DatetimeIndex(sorted(set(starts)))
