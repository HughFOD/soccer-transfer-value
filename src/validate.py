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
logs = sorted(glob.glob(str(ROOT / "tracking/estimates_*.csv")))
if logs:
    L = pd.read_csv(logs[-1]); L["id"] = L["id"].astype(str)
    j = P.assign(id=P["id"].astype(str)).merge(L[["id", "estimate_next_tm"]], on="id")
    ch = np.median(np.abs(np.log(j.pred_full / j.estimate_next_tm)))
    if ch > 0.30:
        bad.append(f"estimates moved a median {ch:.2f} log since the frozen log {Path(logs[-1]).name}")
mt = d["meta"]["metrics"]["median_ape"]
if not 8 <= mt <= 16:
    bad.append(f"main model median error {mt}% outside the expected 8-16%")
if bad:
    print("VALIDATION FAILED:\n- " + "\n- ".join(bad))
    sys.exit(1)
print("validation passed:", len(P), "players, main median error", mt, "%")
