"""Ten years of big-five transfers (2016-17 to 2025-26) from saved Transfermarkt pages.

`python3 src/tm_history.py PAGES.json` parses the saved pages once into data/v24_cache/tm_history.pkl (small enough to
travel in the data bundle); everything else reads that file with `load()`.

Pages:  {page path: [tables]}, each table {head, club, cols, rows} with every cell as
[text, [[link, title], ...]]. Result: three tables: moves (one row per player and move), squads (one row per
player, club and season) and clubs (which league each club was in, by season). Unlike data/v24_cache/tm.pkl these
include players who have since left the five leagues, so failed signings are not missing."""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data/v24_cache/tm_history.pkl"


def money(s):
    m = re.search(r"€([\d.,]+)\s*(m|k|bn)?", s, re.I)
    return float(m[1].replace(",", "")) * {"m": 1e6, "k": 1e3, "bn": 1e9, "": 1}[(m[2] or "").lower()] if m else np.nan


def _id(cell, kind):
    for href, title in cell[1]:
        m = re.search(rf"/{kind}/(\d+)", href)
        if m:
            return m[1], title
    return None, None


def parse(path):
    pages = json.load(open(path))
    moves, squads, clubs = [], [], []
    for p, tables in pages.items():
        y = int(re.search(r"saison_id[=/](\d{4})", p)[1])
        lg = re.search(r"wettbewerb/(\w+)/", p)
        if "/transfers/" in p:
            for t in tables:
                cid = re.search(r"/verein/(\d+)", t["club"] or "")
                if not cid or not t["cols"] or t["cols"][0] not in ("In", "Out"):
                    continue
                for r in t["rows"]:
                    if len(r) < 9:
                        continue   # "no arrivals"
                    pid, name = _id(r[0], "spieler")
                    oid, other = _id(r[7], "verein")
                    if not oid:
                        oid, other = _id(r[6], "verein")
                    fee = r[8][0]
                    low = fee.lower()
                    moves.append(dict(season=y, league=lg[1], club=cid[1], club_name=t["head"], way=t["cols"][0].lower(), id=pid,
                                      name=name, age=pd.to_numeric(r[1][0], errors="coerce"), pos=r[3][0], v=money(r[5][0]),
                                      other=oid, other_name=other or r[7][0], fee=0.0 if "free" in low else money(fee),
                                      loan="loan" in low and "end of" not in low, back="end of loan" in low, fee_text=fee))
        elif "/startseite/" in p:
            for t in tables:
                for r in t["rows"]:
                    for c in r:
                        i, n = _id(c, "startseite/verein")
                        if i:
                            clubs.append(dict(season=y, league=lg[1], club=i, club_name=n))
        elif "/kader/" in p:
            cid = re.search(r"/verein/(\d+)", p)[1]
            for t in tables:
                if "Player" not in t["cols"]:
                    continue
                for r in t["rows"]:
                    pid, name = _id(r[1], "spieler") if len(r) > 5 else (None, None)
                    if pid:
                        squads.append(dict(season=y, club=cid, id=pid, name=name, label=r[1][0].replace(name, "").strip(),
                                           dob=pd.to_datetime(r[2][0][:10], format="%d/%m/%Y", errors="coerce"),
                                           joined=r[7][0], v=money(r[-1][0])))
    clubs = pd.DataFrame(clubs).drop_duplicates(["season", "club"])
    return pd.DataFrame(moves).dropna(subset=["id"]).drop_duplicates(["season", "way", "club", "id", "other", "fee_text"]), \
        pd.DataFrame(squads).drop_duplicates(["season", "club", "id"]), clubs


def load():
    return pd.read_pickle(CACHE)


if __name__ == "__main__":
    m, s, c = parse(sys.argv[1])
    pd.to_pickle((m, s, c), CACHE)
    print(f"{len(m)} move rows, {m.id.nunique()} players; {len(s)} squad rows, {s.id.nunique()} players; "
          f"{c.groupby(['season', 'league']).size().unstack()}")
    a = m[(m.way == "in") & ~m.back]
    print(a.groupby("season").agg(n=("id", "size"), loan=("loan", "mean"), fee=("fee", lambda x: x.notna().mean()), v=("v", lambda x: x.notna().mean())))
