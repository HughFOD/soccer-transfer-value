"""Fill dashboard/template.html with out/site_data.json -> dashboard/scouting_report.html and docs/index.html.
The page has no calculator any more (removed 2026-11-22), so the exported trees, ridge and Extra Trees weights and the
per-player feature vectors are dropped; only what the page shows is kept."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
d = json.load(open(ROOT / "out/site_data.json"))
d["models"] = {k: {"importance": m["importance"]} for k, m in d["models"].items()}
for p in d["players"]:
    p.pop("fvec", None)
for k in ("median_fvec", "features_union", "priors", "medians"):
    d["meta"].pop(k, None)
# date of the newest league match in the stats, and matchdays played this season (for the page text)
m = json.load(open(ROOT / "data/raw/fotmob_matches.json"))
lg = [t for t in m["teams"] if t[3] in (47, 87, 54, 55, 53) and t[2] == "2026/2027" and t[1]]
last = max(t[1] for t in lg)
import datetime as _dt
stats_date = _dt.date.fromisoformat(last).strftime("%-d %b %Y")
pl = [t for t in lg if t[3] == 47]
matchdays = round(2 * len(pl) / 20)
html = (open(ROOT / "dashboard/template.html").read().replace("__DATA__", json.dumps(d, separators=(",", ":")))
        .replace("__STATS_DATE__", stats_date).replace("__MATCHDAYS__", str(matchdays)))
for out in (ROOT / "dashboard/scouting_report.html", ROOT / "docs/index.html"):
    out.write_text(html)
print("page bytes", len(html.encode()))
