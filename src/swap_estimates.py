"""v24 swap (runs after export.py, before validate.py): puts the v24 model's stats view and model-section numbers into
out/site_data.json and keeps everything else from v23 (headline forecast and its range, fee, asking price, contract,
roles, percentiles, similar players, scouting fields).

Replaced:
- players[].pred_stats: v24 stats view as of today (src/v24/s10_stats_today.py), "performance + club context".
- players[].sv_gap: stats view vs Transfermarkt in %, after removing the stats view's typical lean at that value level
  (median strict out-of-sample log residual by value band: cheap players are rated up, expensive ones down).
- players[].sv_ok: 1 if the player may be flagged under/overvalued: outfield, aged 35 or under, 900+ league minutes in
  the last 365 days, a Transfermarkt history (not just one valuation), and both his Transfermarkt value and stats view
  under EUR 100m (above that the v24 stats view is no better than v23's: the page says "check by hand").
- players[].sv_lowconf: 1 for players whose current value is their first Transfermarkt valuation (low confidence).
- models.stats_only.importance: v24 stats-view gain shares.
- meta.metrics, meta.metrics_stats, meta.by_pos, meta.by_league, meta.naive_*: v24 strict out-of-sample scores.
- meta.headline: v23's scores (metrics, naive baseline) kept before the swap, for the "headline forecast (current)"
  tiles, since the Model column and scouting-card forecast are still v23's.
- meta.v24: as-of date, ranges coverage, shadow-forecast backtests, band offsets and flag rules for the page copy.
Running it twice gives the same file."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
C = ROOT / "data/v24_cache"
SITE = ROOT / "out/site_data.json"
BANDS = [0, 2e6, 5e6, 15e6, 40e6, 1e13]
BLAB = ["<2m", "2-5m", "5-15m", "15-40m", "40m+"]

d = json.load(open(SITE))
P = d["players"]
st = pd.read_csv(C / "stats_today.csv", dtype={"id": str}).set_index("id")
O = pd.read_pickle(C / "oof_detail.pkl")
O["id"] = O["id"].astype(str)
missing = [p["id"] for p in P if str(p["id"]) not in st.index]
if missing:
    sys.exit(f"swap_estimates: {len(missing)} site players have no v24 stats view (e.g. {missing[:3]}); rerun src/v24")

# --- band offsets from strict out-of-sample stats-view residuals (prediction minus actual, log)
O["sres"] = O.stats_lv - O.y
band_of = lambda v: BLAB[int(np.searchsorted(BANDS, round(float(v)), side="right") - 1)]   # whole euros: €2m is "2-5m" here and below
O["band"] = np.exp(O.y).map(band_of)
off = O.groupby("band").sres.median().reindex(BLAB)
print("stats-view lean by value band (median log, removed from the gap):", off.round(3).to_dict())

n_ok = n_low = n_big = 0
BIG = 1e8  # EUR 100m+: no flag, "check by hand" on the page (scout's condition 4)
for p in P:
    r = st.loc[str(p["id"])]
    mv = p["market_value_eur"]
    p["pred_stats"] = float(np.exp(r.stats_lv))
    b = band_of(mv)
    p["sv_gap"] = float(100 * (np.exp(r.stats_lv - np.log(mv) - off[b]) - 1))
    low = not (r.n_hist >= 2)
    big = max(mv, p["pred_stats"]) >= BIG
    ok = (not low) and (not big) and r.pg != "GK" and p.get("pos_group") != "GK" and (r.w_min >= 900) and (p["age"] <= 35)
    p["sv_lowconf"] = int(low); p["sv_ok"] = int(bool(ok)); p["sv_big"] = int(big)
    n_ok += ok; n_low += low; n_big += big
print(f"flag-eligible players: {n_ok}; low confidence (no TM history): {n_low}; EUR 100m+ (check by hand): {n_big}")

imp = json.load(open(C / "stats_importance.json"))
d["models"]["stats_only"]["importance"] = imp[:30]

# --- model-section metrics from the strict out-of-sample predictions
site = pd.DataFrame([{"id": str(p["id"]), "pos_group": p.get("pos_group"), "league": p.get("league")} for p in P])
M = O.merge(site, on="id", how="inner")


def score(pred, y):
    e = np.abs(np.exp(pred - y) - 1)
    r2l = 1 - np.sum((y - pred) ** 2) / np.sum((y - y.mean()) ** 2)
    ye, pe = np.exp(y), np.exp(pred)
    r2e = 1 - np.sum((ye - pe) ** 2) / np.sum((ye - ye.mean()) ** 2)
    return {"r2_log": round(float(r2l), 3), "r2_eur": round(float(r2e), 3), "median_ape": round(float(100 * np.median(e)), 1),
            "mean_ape": round(float(100 * np.mean(e)), 1), "within_25pct": round(float(100 * np.mean(e <= 0.25)), 1)}


def naive(g):
    h = g[g.lp.notna()]
    return round(float(100 * np.median(np.abs(np.exp(h.lp - h.y) - 1))), 1)


meta = d["meta"]
if "headline" not in meta:  # first swap after export.py: keep v23's scores for the headline-forecast tiles
    meta["headline"] = {"model": "v23", "metrics": meta["metrics"], "naive_median_ape": meta.get("naive_median_ape"),
                        "naive_within25": meta.get("naive_within25"), "metrics_stats": meta.get("metrics_stats")}
meta["metrics"] = score(M.main_lv.values, M.y.values)
meta["metrics_stats"] = score(M.stats_lv.values, M.y.values)
h = M[M.lp.notna()]
eh = np.abs(np.exp(h.lp - h.y) - 1)
meta["naive_median_ape"] = round(float(100 * np.median(eh)), 1)
meta["naive_mean_ape"] = round(float(100 * np.mean(eh)), 1)
meta["naive_within25"] = round(float(100 * np.mean(eh <= 0.25)), 1)
labels = {r["group"]: r["label"] for r in meta.get("by_pos", [])}
bp = []
for g in ["FW", "MF", "DF", "GK"]:
    s = M[M.pos_group == g]
    if not len(s): continue
    bp.append({"group": g, "label": labels.get(g, g), "n": len(s), **score(s.main_lv.values, s.y.values),
               "stats": score(s.stats_lv.values, s.y.values), "naive_median_ape": naive(s)})
meta["by_pos"] = bp
bl = []
for lg in ["GB1", "ES1", "IT1", "L1", "FR1"]:
    s = M[M.league == lg]
    if not len(s): continue
    bl.append({"league": lg, "n": len(s), **score(s.main_lv.values, s.y.values), "naive_median_ape": naive(s),
               "stats_median_ape": score(s.stats_lv.values, s.y.values)["median_ape"]})
meta["by_league"] = bl
meta["n_players"] = int(len(M))

# yardstick: where the stats view sat 50%+ away from the previous value, did TM's update move toward it?
# (same definition as v23's stats_first.py: only updates that moved more than 0.05 log count)
far = h[(np.abs(h.stats_lv - h.lp) > np.log(1.5)) & (np.abs(h.y - h.lp) > 0.05)]
toward = float(np.mean(np.sign(far.y - far.lp) == np.sign(far.stats_lv - far.lp)))
rr = json.load(open(C / "ranges_report.json"))
fr = json.load(open(C / "forecast_report.json"))
gk = M[M.pos_group == "GK"]
meta["v24"] = {
    "as_of": fr.get("as_of"),
    "main_median_ape": meta["metrics"]["median_ape"], "stats_median_ape": meta["metrics_stats"]["median_ape"],
    "stats_pl_median_ape": next((r["stats_median_ape"] for r in bl if r["league"] == "GB1"), None),
    "stats_gk_median_ape": score(gk.stats_lv.values, gk.y.values)["median_ape"] if len(gk) else None,
    "range_coverage": rr.get("with_history"), "range_width_log": rr.get("median_width_log"),
    "range_min_cell": rr.get("min_cell_coverage_n30"),
    "yardstick_n": int(len(far)), "yardstick_toward": round(100 * toward, 1),
    "band_offsets_log": {k: round(float(v), 3) for k, v in off.items()},
    "flag_rules": "outfield, age <= 35, 900+ league minutes in the last 365 days, has a Transfermarkt history, "
                  "Transfermarkt value and stats view under EUR 100m",
    "n_flag_eligible": int(n_ok), "n_lowconf": int(n_low), "n_big": int(n_big),
    "shadow_forecast": fr,
}
json.dump(d, open(SITE, "w"))
print(f"swapped in v24: main {meta['metrics']['median_ape']}%, stats view {meta['metrics_stats']['median_ape']}% "
      f"(strict out of sample, n {len(M)}); yardstick {100 * toward:.0f}% toward (n {len(far)})")
