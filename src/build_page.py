"""Fill dashboard/template.html with out/site_data.json -> dashboard/scouting_report.html (preview) and docs/index.html
(the live site). docs/index.html is written only if src/checks.py passed on this exact site_data.json.
The page has no calculator any more (removed 2026-11-22), so the exported trees, ridge and Extra Trees weights and the
per-player feature vectors are dropped; only what the page shows is kept."""
import hashlib
import json
from pathlib import Path

from priceless import hide_prices

ROOT = Path(__file__).resolve().parents[1]
d = json.load(open(ROOT / "out/site_data.json"))
d["models"] = {k: {"importance": m["importance"]} for k, m in d["models"].items()}
for p in d["players"]:
    p.pop("fvec", None)
for k in ("median_fvec", "features_union", "priors", "medians"):
    d["meta"].pop(k, None)

# Shrink the page: drop player fields the page never reads, and round numbers (whole euros, 3 decimals otherwise).
UNUSED = ["actual_value_reported", "c_shots", "c_shots_on_target", "current_intl", "days_out_season", "def_contrib_p90", "english", "fm_rating", "foot", "ga_per90", "height_cm", "id", "injured_now", "international_caps", "intl_goals", "is_winger", "min_prev", "model_used", "months_since_prev", "mv_1y_ago", "mv_2y_ago", "mv_date", "mv_peak_1y_ago", "nat", "p_assists", "p_goals", "p_shots", "p_shots_on_target", "peak_before", "peak_nom", "prev_months_ago", "prev_season_league", "senior_intl", "sh_per90", "starts_cur", "starts_prev", "trend_xgxa90", "v12_nom", "val_12m_before", "xa_p90", "xg_p90", "years_at_club", "years_since_extension", "youth_caps"]
def _r(x):
    if isinstance(x, float):
        if x != x: return None
        return int(round(x)) if abs(x) >= 1000 else round(x, 3)
    if isinstance(x, list): return [_r(v) for v in x]
    if isinstance(x, dict): return {k: _r(v) for k, v in x.items()}
    return x
# the page's words about Transfermarkt's dates follow the data: when its next update is due, and whether many values are old
nx = ROOT / "data/interim/next_update.json"
next_when = json.load(open(nx))["when"] if nx.exists() else "December–March"
snap_y, snap_m = (int(x) for x in d["meta"]["snapshot"].split("-")[:2])
season = f"{snap_y if snap_m >= 8 else snap_y - 1}-08-01"
old = [str(p.get("mv_date") or "") < season for p in d["players"]]
tm_old = " Many date from before this season began." if sum(old) > 0.25 * len(old) else ""
for p in d["players"]:
    for k in UNUSED:
        p.pop(k, None)
d = _r(d)
# date of the newest league match in the stats, and matchdays played this season (for the page text)
m = json.load(open(ROOT / "data/raw/fotmob_matches.json"))
lg = [t for t in m["teams"] if t[3] in (47, 87, 54, 55, 53) and t[2] == "2026/2027" and t[1]]
last = max(t[1] for t in lg)
import datetime as _dt
stats_date = _dt.date.fromisoformat(last).strftime("%-d %b %Y")
pl = [t for t in lg if t[3] == 47]
matchdays = round(2 * len(pl) / 20)
# smaller page: 4 significant figures and one column list instead of repeating every key for every player
def rnd(x):
    if isinstance(x, float):
        return x if x != x or x in (float("inf"), float("-inf")) else float(f"{x:.4g}")
    if isinstance(x, list):
        return [rnd(v) for v in x]
    if isinstance(x, dict):
        return {k: rnd(v) for k, v in x.items()}
    return x
d = rnd(d)
hide_prices(d["players"])
cols = list(dict.fromkeys(k for p in d["players"] for k in p))
d["players"] = {"cols": cols, "rows": [[p.get(k) for k in cols] for p in d["players"]]}
html = (open(ROOT / "dashboard/template.html").read().replace("__DATA__", json.dumps(d, separators=(",", ":")))
        .replace("__STATS_DATE__", stats_date).replace("__NEXT_UPDATE__", next_when).replace("__TM_OLD__", tm_old).replace("__MATCHDAYS__", str(matchdays)))
(ROOT / "dashboard/scouting_report.html").write_text(html)
mark = ROOT / "out/checks_passed"
if mark.exists() and mark.read_text() == hashlib.sha256((ROOT / "out/site_data.json").read_bytes()).hexdigest():
    (ROOT / "docs/index.html").write_text(html)
else:
    print("PREVIEW ONLY: src/checks.py has not passed on this data, so docs/index.html was not touched")
print("page bytes", len(html.encode()))
