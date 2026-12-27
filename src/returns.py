"""First league, European or World Cup match each player played after a date, from FotMob's match records.

Transfermarkt's injury pages are a November snapshot. An injury with no end date there would run for ever, so a player
who has since come back still counted as injured. An injury ends, at the latest, when he next plays."""
import json
from bisect import bisect_right
from datetime import date
from functools import lru_cache
from pathlib import Path

RAW = Path(__file__).resolve().parents[1] / "data/raw"


@lru_cache(None)
def _played():
    p = RAW / "fotmob_matches.json"
    if not p.exists():
        return {}
    d = json.load(open(p))
    c = d["cols"] + d["keys"]
    i, j, k = c.index("match_id"), c.index("player_id"), c.index("minutes_played")
    day = {t[0]: date.fromisoformat(t[1]) for t in d["teams"] if t[1]}
    out = {}
    for r in d["rows"]:
        mins = r[k][0] if isinstance(r[k], list) else r[k]
        if mins and r[i] in day:
            out.setdefault(str(r[j]), set()).add(day[r[i]])
    return {k: sorted(v) for k, v in out.items()}


def next_match(fm_id, start):
    """Date of his first match after `start`, or None."""
    d = _played().get(str(fm_id), [])
    n = bisect_right(d, start)
    return d[n] if n < len(d) else None
