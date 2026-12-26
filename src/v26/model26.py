"""v26: forecast the next Transfermarkt value without assuming when it comes.
v24 and v25 learn from rows dated on the day a value was published, then are asked on some other day. v26 learns from the
forecast's own situation: players as they stood on fixed dates (origins.py), with whatever value came next, whenever it came.
How likely an update is by each round, and whether it moves the value, is learned from that.
Two LightGBMs on log change: 'rel' on every earlier origin, weighted toward percent error, and 'spec' on origins from the same time of
year. Forecasts for under-21s are then raised by one factor, learned from earlier forecasts, so that the group's total comes out right:
a typical-value forecast misses the few who double. The factor fades out between 21 and 23."""
import sys
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parents[1] / 'v25'), str(Path(__file__).resolve().parents[1] / 'v24')]
import numpy as np, pandas as pd, lightgbm as lgb
from model import L1, near

UNUSED = ['club_chg', 'res_prev', 'breakthrough']          # always 0 on origin rows
MIX = {'rel': 2 / 3, 'spec': 1 / 3}
YEARS = 3                                                  # how far back the under-21 factor looks


def parts(train, test, cols, day, threads=1):
    """train: origin rows whose next value was published before the test date"""
    y = train.ychg.values; s = near(train.t, day); X = train[cols]; p = {**L1, 'num_threads': threads}
    return {'rel': lgb.train(p, lgb.Dataset(X, y, weight=np.exp(-np.clip(y, -1.5, 1.5))), 300).predict(test[cols]),
            'spec': lgb.train(p, lgb.Dataset(X[s], y[s]), 300).predict(test[cols])}


def known(rows, t): return rows[rows.y_lv.notna() & (rows.nx < t)]


def youth_factor(past, col):
    """past: earlier forecasts with age, y and col (log values) -> what under-21 forecasts must be multiplied by"""
    u = past[past.age < 21]; return float(np.exp(u.y).sum() / np.exp(u[col]).sum())


def lift(d, col, factor):
    """d: age and col -> col with the under-21 factor added, fading out by 23"""
    return d[col] + np.log(factor) * np.clip((23 - d.age.fillna(99)) / 2, 0, 1)
