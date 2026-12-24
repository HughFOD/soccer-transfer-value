"""Fold the weekly browser pulls into the stored raw files (run before refresh.sh rebuilds everything).

  data/raw/fotmob_weekly.json  (scrape/fotmob_weekly.js)  -> fotmob_2026.json, fotmob_deep.json, fotmob_matches.json
  data/raw/fbref_weekly.json   (scrape/fbref_weekly.js)   -> fbref_big5_2026.json (b527_* tables)

Only current-season (2026/2027) entries are replaced; past seasons and the 2026 World Cup are kept as they are.
Missing weekly files are skipped, so a run where the FBref download fails still refreshes FotMob.
"""
import json
from pathlib import Path

RAW = Path(__file__).resolve().parents[1] / "data/raw"
SEASON = "2026/2027"


def main():
    fw = RAW / "fotmob_weekly.json"
    if fw.exists():
        w = json.load(open(fw))
        for name, part in (("fotmob_2026.json", "season"), ("fotmob_deep.json", "deep")):
            d = json.load(open(RAW / name))
            n = 0
            for k, v in w[part].items():
                if (part == "season" and len(v.get("players", {})) > 100) or (part == "deep" and v.get("p")):
                    d[k] = v; n += 1
            json.dump(d, open(RAW / name, "w"))
            print(f"{name}: replaced {n} current-season entries")
        m = json.load(open(RAW / "fotmob_matches.json"))
        wm = w["matches"]
        assert wm["keys"] == m["keys"], "match stat keys changed"
        # replace match by match: a match the weekly pull got replaces the stored copy; matches it missed (FotMob
        # pages sometimes come back without player stats) keep last week's data
        got = {t[0] for t in wm["teams"]}
        keep = [r for r in m["rows"] if r[0] not in got]
        keept = [t for t in m["teams"] if t[0] not in got]
        new = len(got - {t[0] for t in m["teams"]})
        m["rows"], m["teams"] = keep + wm["rows"], keept + wm["teams"]
        # v23 panel: one fixture per (date, home, away); later duplicates (a page that served another match) dropped
        seen, bad = set(), set()
        for t in m["teams"]:
            k = (t[1], t[4], t[5])
            if k in seen:
                bad.add(t[0])
            seen.add(k)
        if bad:
            m["teams"] = [t for t in m["teams"] if t[0] not in bad]
            m["rows"] = [r for r in m["rows"] if r[0] not in bad]
            print(f"fotmob_matches.json: dropped {len(bad)} duplicate fixtures")
        json.dump(m, open(RAW / "fotmob_matches.json", "w"))
        print(f"fotmob_matches.json: {len(got)} matches refreshed ({new} new), total {len(m['teams'])} matches / {len(m['rows'])} player rows")
    else:
        print("no fotmob_weekly.json - FotMob not refreshed")
    fb = RAW / "fbref_weekly.json"
    if fb.exists():
        w = json.load(open(fb))
        d = json.load(open(RAW / "fbref_big5_2026.json"))
        n = 0
        for k, v in w.items():
            if isinstance(v, dict) and len(v.get("rows", [])) > 1000:
                d[k] = v; n += 1
        json.dump(d, open(RAW / "fbref_big5_2026.json", "w"))
        print(f"fbref_big5_2026.json: replaced {n} tables")
    else:
        print("no fbref_weekly.json - FBref not refreshed (minutes and goals keep last week's values)")


if __name__ == "__main__":
    main()
