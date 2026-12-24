"""v23 panel: history-only model of Transfermarkt's winter update (from the ML statistician's review).

Transfermarkt re-values almost every big-five player between 1 Dec and 31 Mar, and its moves keep going the way
the last one went. This learns the size of the winter move from each player's own valuation history in past
winters (2023-2025: last move, months since it, 12-month momentum, distance from peak, value, age, whether the
last valuation was in season), with an L1 loss, and writes the forecast for this winter to
data/interim/winter_fc.csv. export.py uses it to calibrate the main forecast's average lean per group
(valued in season or in summer x last move up or down) instead of one constant.
Backtest (train 2023-24, test 2025 winter): median abs % error 11.2% vs 12.5% for "no change".
"""
import json
import warnings
from datetime import datetime
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
RAW, INTERIM = ROOT / "data/raw", ROOT / "data/interim"
H, DOB = {}, {}
for r in json.load(open(RAW / "transfermarkt_2026.json")):
    H[str(r["id"])] = r["mvh"]; DOB[str(r["id"])] = (r.get("dob_age") or "")[:10]
for r in json.load(open(RAW / "transfermarkt_big5_2026.json")):
    DOB.setdefault(str(r["id"]), (r.get("dob_age") or "")[:10])
_ex = RAW / "transfermarkt_big5_extra_2026.json"
if _ex.exists():
    for k, v in json.load(open(_ex)).items():
        H.setdefault(str(k), v["mvh"])
p = lambda s: datetime.strptime(s, "%d/%m/%Y")


def dob(i):
    try:
        return p(DOB[i])
    except Exception:
        return None


def state(pts, cut):
    before = [x for x in pts if x[0] < cut]
    if len(before) < 2:
        return None
    d, v = before[-1]; d1, v1 = before[-2]
    old = [x for x in before if x[0] <= cut.replace(year=cut.year - 1)]
    return dict(insea=int(d.month in (7, 8, 9, 10, 11)), msl=(cut - d).days / 30.44, last=np.log(v / v1),
                lastgap=(d - d1).days / 30.44, m12=np.log(v / old[-1][1]) if old else np.nan, lv=np.log(v),
                pk=np.log(v / max(x[1] for x in before)), n=len(before), d=d)


now = datetime.now()
THIS = now.year if now.month >= 8 else now.year - 1          # the season's winter update starts 1 Dec THIS
rows = []
for yr in range(THIS - 4, THIS + 1):
    cut, end = datetime(yr, 12, 1), datetime(yr + 1, 3, 31)
    for pid, h in H.items():
        pts = sorted((p(d), v) for d, v, _ in h if v)
        s = state(pts, cut)
        if not s or s["d"] < datetime(yr, 5, 1):
            continue
        nxt = [x for x in pts if cut <= x[0] <= end]
        b = dob(pid)
        s.update(yr=yr, id=pid, age=(cut - b).days / 365.25 if b else np.nan,
                 y=np.log(nxt[0][1] / pts[[x[0] for x in pts].index(s["d"])][1]) if nxt else np.nan)
        rows.append(s)
D = pd.DataFrame(rows)
F = ["insea", "msl", "last", "lastgap", "m12", "lv", "pk", "n", "age"]
fit = lambda t: lgb.LGBMRegressor(objective="l1", n_estimators=400, learning_rate=0.03, num_leaves=15,
                                  min_child_samples=30, verbose=-1).fit(t[F], t.y)
tr, te = D[D.yr.isin([THIS - 3, THIS - 2]) & D.y.notna()], D[(D.yr == THIS - 1) & D.y.notna()]
if len(tr) and len(te):
    pr = fit(tr).predict(te[F])
    print(f"backtest winter {THIS - 1}: median abs % error {100 * np.median(np.abs(np.exp(pr - te.y) - 1)):.1f}% "
          f"vs 'no change' {100 * np.median(np.abs(np.exp(-te.y) - 1)):.1f}% (n {len(te)})")
m = fit(D[D.yr.isin(range(THIS - 3, THIS)) & D.y.notna()])
fc = D[D.yr == THIS].copy()
fc["winter_move"] = m.predict(fc[F])
fc["d"] = fc["d"].dt.strftime("%Y-%m-%d")
fc[["id", "insea", "last", "msl", "d", "winter_move"]].to_csv(INTERIM / "winter_fc.csv", index=False)
print("winter forecast rows", len(fc), "| median move by group:", fc.groupby("insea").winter_move.median().round(3).to_dict())
