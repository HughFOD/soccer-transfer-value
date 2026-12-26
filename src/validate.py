"""v23 panel (data engineer): checks run before the page is rebuilt. Any failure stops refresh.sh with a message
saying what is wrong, so a broken week never reaches the site."""
import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
bad = []
m = json.load(open(ROOT / "data/raw/fotmob_matches.json"))
t = pd.DataFrame(m["teams"], columns=["match_id", "date", "season", "comp_id", "home", "away", "hg", "ag", "hxg", "axg"])
if t.match_id.duplicated().any():
    bad.append(f"{int(t.match_id.duplicated().sum())} duplicate match ids in fotmob_matches.json")
lg = t[t.comp_id.isin([47, 87, 55, 54, 53]) & (t.season == t.season.max())]
cnt = pd.concat([lg[["comp_id", "home"]].rename(columns={"home": "team"}), lg[["comp_id", "away"]].rename(columns={"away": "team"})])
cnt = cnt.groupby(["comp_id", "team"]).size()
off = cnt[(cnt - cnt.groupby(level=0).transform("median")).abs() > 2]
if len(off):
    bad.append(f"{len(off)} teams with a league match count more than 2 away from their league's median")
d = json.load(open(ROOT / "out/site_data.json"))
P = pd.DataFrame(d["players"])
if P.pred_full.isna().any():
    bad.append(f"{int(P.pred_full.isna().sum())} valued players without an estimate")
if not (P.market_value_eur > 0).all():
    bad.append("players without a Transfermarkt value in the export")
if (P.range_lo > P.pred_full * 1.0001).any() or (P.range_hi < P.pred_full * 0.9999).any():
    bad.append("estimates outside their own range")
gap = np.log(P.pred_full / P.market_value_eur)
if np.median(np.abs(gap)) > 0.25:
    bad.append(f"median gap to Transfermarkt is {np.median(np.abs(gap)):.2f} log (expected under 0.25)")
# shadow-forecast logs (v24, v25) have their own format and are not the site's estimates
logs = sorted(f for f in glob.glob(str(ROOT / "tracking/estimates_*.csv")) if "shadow" not in f)
if logs:
    L = pd.read_csv(logs[-1]); L["id"] = L["id"].astype(str)
    j = P.assign(id=P["id"].astype(str)).merge(L[["id", "estimate_next_tm"]], on="id")
    ch = np.median(np.abs(np.log(j.pred_full / j.estimate_next_tm)))
    if ch > 0.30:
        bad.append(f"estimates moved a median {ch:.2f} log since the frozen log {Path(logs[-1]).name}")
# v24 stats view (src/swap_estimates.py): bounds fitted to the v24 stats view, whose strict out-of-sample median error is
# about 27-28% (median |log(stats view / TM)| about 0.25); v23's was 30.8% and is no longer the reference
SV_GAP_MAX, SV_ERR_RANGE = 0.40, (18, 30.84)
if P.pred_stats.isna().any() or not (P.pred_stats > 0).all():
    bad.append(f"{int((~(P.pred_stats > 0)).sum())} players without a positive stats view")
sv = float(np.median(np.abs(np.log(P.pred_stats / P.market_value_eur))))
print(f"stats view: median |log(stats view / TM)| {sv:.3f} (bound {SV_GAP_MAX})")
if sv > SV_GAP_MAX:
    bad.append(f"stats view median gap to Transfermarkt is {sv:.2f} log (expected under {SV_GAP_MAX})")
ms = d["meta"].get("metrics_stats", {}).get("median_ape")
print(f"stats view median error {ms}% (bounds {SV_ERR_RANGE[0]}-{SV_ERR_RANGE[1]}%: must beat v23's 30.84%)")
if ms is None or not SV_ERR_RANGE[0] <= ms < SV_ERR_RANGE[1]:
    bad.append(f"stats view median error {ms}% outside {SV_ERR_RANGE[0]}-{SV_ERR_RANGE[1]}%")
if "sv_gap" in P and "sv_ok" in P:
    fl = P[P.sv_ok == 1]
    if (P.sv_ok[(P.pos_group == "GK") | (P.age > 35) | (P.sv_lowconf == 1)] == 1).any():
        bad.append("keepers, over-35s or players without TM history are eligible for under/overvalued flags")
    if "sv_big" in P and (P.sv_ok[P.sv_big == 1] == 1).any():
        bad.append("EUR 100m+ players are eligible for under/overvalued flags (they should say 'check by hand')")
    print(f"flag-eligible players {len(fl)}; stats-view gap (band-adjusted) median {fl.sv_gap.median():+.1f}%")
else:
    bad.append("site data has no v24 stats-view gap (did src/swap_estimates.py run?)")
if "headline" not in d["meta"]:
    bad.append("site data has no meta.headline (v23 scores for the headline-forecast tiles)")
mt = d["meta"]["metrics"]["median_ape"]
if not 8 <= mt <= 16:
    bad.append(f"main model median error {mt}% outside the expected 8-16%")
if bad:
    print("VALIDATION FAILED:\n- " + "\n- ".join(bad))
    sys.exit(1)
hl = d["meta"].get("headline", {}).get("metrics", {}).get("median_ape")
print("validation passed:", len(P), "players; headline forecast (v23) median error", hl, "%; v24 main (shadow)", mt,
      "%; stats view (v24)", ms, "%")
