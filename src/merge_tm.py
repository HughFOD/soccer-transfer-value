"""Fold a Transfermarkt pull (scrape/tm_update.js) into the stored raw files. Run before refresh.sh.

  python3 src/merge_tm.py --need   after step 1 (data/raw/tm_update.json): prints the ids step 2 has to fetch
  python3 src/merge_tm.py          after step 2 (data/raw/tm_update2.json): writes the files and prints what changed

What is replaced: value, club, league, position, shirt facts, joined and contract dates for everyone in a big-five squad; the
whole value history; profile, transfers and injuries of the players fetched in step 2. What is kept: national team
careers, and the histories of players who left the five leagues (the models train on them; the site stops listing them).
A half-finished pull changes nothing: see the checks in `load`. The old files are copied to data/raw_before_tm/ first.
"""
import json
import re
import shutil
import sys
from datetime import date, datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from convert_big5 import player_row  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw"
rd = lambda f: json.load(open(RAW / f))
dmy = lambda s: datetime.strptime(s, "%d/%m/%Y").date()
valued = lambda s: "€" in str(s)
NEEDED = {"GB1": 20, "ES1": 20, "IT1": 20, "L1": 18, "FR1": 18}


def load():
    u = rd("tm_update.json")
    n = {lg: sum(c["league"] == lg and c.get("n", 0) >= 15 for c in u["clubs"]) for lg in NEEDED}
    assert n == NEEDED, f"some squads are missing: {n}, expected {NEEDED}. Run step 1 again."
    assert not u.get("stopped"), "the pull stopped early"
    sq = {}
    for p in u["squads"]:
        sq.setdefault(p["id"], p)
    want = [i for i, p in sq.items() if valued(p["mv"])]
    miss = [i for i in want if not u["mvh"].get(i)]
    assert len(miss) <= 0.01 * len(want), f"{len(miss)} of {len(want)} value histories are missing"
    return u, sq


def stored():
    """id -> his current row, for both file families."""
    return {str(p["id"]): dict(p, league=p.get("league") or "GB1") for p in rd("transfermarkt_big5_2026.json") + rd("transfermarkt_2026.json")}


def injuries():
    P = {k: v.get("inj", []) for k, v in rd("transfermarkt_big5_extra_2026.json").items()}
    P.update({k: v.get("inj", []) for k, v in rd("transfermarkt_extra_2026.json")["players"].items()})
    return P


def need(u, sq):
    old, inj = stored(), injuries()
    is_open = lambda i: any(len(r) >= 6 and not re.match(r"\d\d/\d\d/\d{4}", str(r[3])) for r in inj.get(i, []))
    prof = [i for i, p in sq.items() if valued(p["mv"]) and (
        i not in old or p["club"] != old[i]["club"] or p["contract"] != old[i]["contract"] or p["joined"] != old[i]["joined"]
        or p["injury"] or is_open(i))]
    gone = [i for i in old if i not in sq]
    lost = [i for i, p in sq.items() if valued(p["mv"]) and not u["mvh"].get(i)]
    return dict(graph=gone + lost, profile=prof)


def main():
    u, sq = load()
    if "--need" in sys.argv:
        print(json.dumps(need(u, sq), separators=(",", ":")))
        return
    u2 = rd("tm_update2.json")
    assert u2["step"] == 2 and not u2.get("stopped"), "step 2 is missing or stopped early"
    mvh, prof = {**u["mvh"], **u2["mvh"]}, u2["prof"]
    todo = need(u, sq)["profile"]
    short = [i for i in todo if not prof.get(i, {}).get("info")]
    assert len(short) <= 0.03 * max(len(todo), 30), f"{len(short)} of {len(todo)} profiles are missing"
    snap = datetime.fromisoformat(u["pulled"].replace("Z", "+00:00")).date()

    bak = ROOT / "data/raw_before_tm"
    bak.mkdir(exist_ok=True)
    for f in [*RAW.glob("transfermarkt_*.json"), RAW / "tm_big5_raw.json", RAW / "tm_snapshot.json"]:
        if f.exists():
            shutil.copy(f, bak / f.name)

    old, oldinj = stored(), injuries()
    PL, B5 = rd("transfermarkt_2026.json"), rd("transfermarkt_big5_2026.json")
    hdr = {**rd("transfermarkt_big5_headers_2026.json"), **rd("transfermarkt_headers_2026.json")}
    trf = {**rd("transfermarkt_big5_transfers_2026.json"), **rd("transfermarkt_transfers_2026.json")}
    exP, exB, raw5 = rd("transfermarkt_extra_2026.json"), rd("transfermarkt_big5_extra_2026.json"), rd("tm_big5_raw.json")
    R5 = raw5["P"]
    full = {str(p["id"]): p for p in B5 + PL}

    def history(i, before):
        """The new history, unless it is shorter than the stored one by more than a correction or two (a broken answer)."""
        h = [r for r in mvh.get(i, []) if r[1]]
        return h if len(h) >= len([r for r in before if r[1]]) - 2 and h else before

    rows, stats = [], dict(new=[], moved=[], left=[], contract=0, values=0, up=0, down=0)
    for i, p in sq.items():
        if not valued(p["mv"]):
            continue
        o, q = old.get(i), prof.get(i) or {}
        if o is None and not q.get("info"):
            continue                                                       # new, but his profile did not load: next time
        if q.get("info"):                                                  # fresh profile: build the row from scratch
            cells = [p["dob_age"], p["height"], p["foot"], p["joined"], p["contract"]]
            r = player_row(dict(sq=dict(p, cells=cells), info=q["info"], hdr=q.get("hdr", []), mvbox=q.get("mvbox", ""), mvh=[]))
            hdr[i] = [h for h in q.get("hdr", []) if h]
        else:
            r = {k: v for k, v in o.items()}
            r.update({k: p[k] for k in ("club", "league", "mv", "joined", "contract", "dob_age") if p[k]})
            if not p["contract"] or p["contract"] == "-":
                r["contract"] = ""
        r["mvh"] = history(i, (o or {}).get("mvh", []))
        pub = max((x for x in r["mvh"]), key=lambda x: dmy(x[0]), default=None)
        r["mv_updated"] = pub[0] if pub else r.get("mv_updated", "")
        if q.get("trf") is not None:
            trf[i] = q["trf"]
        rows.append(r)
        if o is None:
            stats["new"].append(f"{r['name']} ({r['club']})")
        else:
            if r["club"] != o["club"]:
                stats["moved"].append(f"{r['name']} ({o['club']} to {r['club']})")
            stats["contract"] += r["contract"] != o["contract"]
            n0 = {x[0] for x in o["mvh"]}
            if pub and pub[0] not in n0:
                stats["values"] += 1
                v0 = max(o["mvh"], key=lambda x: dmy(x[0]))[1] if o["mvh"] else None
                stats["up"] += bool(v0 and pub[1] > v0); stats["down"] += bool(v0 and pub[1] < v0)
    stats["left"] = [f"{o['name']} ({o['club']})" for i, o in old.items() if i not in {r["id"] for r in rows}]
    assert len(stats["left"]) < 250 and len(stats["new"]) < 400, f"too many changes to trust: {len(stats['left'])} left, {len(stats['new'])} new"

    def extra(i, r=None):
        was = exP["players"].get(i) or exB.get(i) or {}
        q = prof.get(i) or {}
        return dict(was, inj=q["inj"] if q.get("inj") is not None else oldinj.get(i, []), nat=was.get("nat", []),
                    mvh=r["mvh"] if r else history(i, was.get("mvh", [])))

    newPL = [{k: v for k, v in r.items() if k != "league"} for r in rows if r["league"] == "GB1"]
    newB5 = [r for r in rows if r["league"] != "GB1"]
    for r in rows:
        i, e = r["id"], extra(r["id"], r)
        if r["league"] == "GB1":
            exP["players"][i] = e; exB.pop(i, None); R5.pop(i, None)
        else:
            exB[i] = e; exP["players"].pop(i, None)
            q, was = prof.get(i) or {}, R5.get(i, {})
            R5[i] = dict(sq=dict(was.get("sq", {}), **{k: v for k, v in sq[i].items() if k not in ("injury", "club_id")}), hdr=q.get("hdr") or was.get("hdr") or hdr.get(i, []),
                         info=q.get("info") or was.get("info") or {}, mvbox=f"{r['mv']} Last update: {r['mv_updated']}", mvh=r["mvh"],
                         trf=trf.get(i, []), inj=e["inj"], nat=e["nat"])
    here = {r["id"] for r in rows}
    for i in full:                                                         # left: keep his history for training
        if i not in here:
            e = extra(i)
            (exP["players"] if i in exP["players"] else exB)[i] = e
            if i in R5:
                R5[i].update(mvh=e["mvh"], inj=e["inj"])
    pl = {r["id"] for r in newPL}
    wr = lambda f, o: json.dump(o, open(RAW / f, "w"))
    wr("transfermarkt_2026.json", newPL); wr("transfermarkt_big5_2026.json", newB5)
    # transfers and headers of players who left stay in the files they were in
    inPL = pl | (set(rd("transfermarkt_transfers_2026.json")) - here)
    wr("transfermarkt_transfers_2026.json", {k: v for k, v in trf.items() if k in inPL}); wr("transfermarkt_big5_transfers_2026.json", {k: v for k, v in trf.items() if k not in inPL})
    wr("transfermarkt_headers_2026.json", {k: v for k, v in hdr.items() if k in inPL}); wr("transfermarkt_big5_headers_2026.json", {k: v for k, v in hdr.items() if k not in inPL})
    wr("transfermarkt_extra_2026.json", exP); wr("transfermarkt_big5_extra_2026.json", exB); wr("tm_big5_raw.json", raw5)
    wr("tm_snapshot.json", {"date": snap.isoformat()})
    clubs0, clubs1 = {o["club"] for o in old.values()}, {r["club"] for r in rows}
    print(f"Transfermarkt as of {snap}: {len(rows)} players, {stats['values']} with a newer value ({stats['up']} up, {stats['down']} down), {stats['contract']} new contract dates")
    for k, label in (("moved", "changed club"), ("new", "new to the list"), ("left", "left the five leagues")):
        print(f"{len(stats[k])} {label}" + (": " + ", ".join(sorted(stats[k])[:25]) + (" ..." if len(stats[k]) > 25 else "") if stats[k] else ""))
    if clubs1 - clubs0:
        print("CLUB NAMES NOT SEEN BEFORE (check they aren't old clubs renamed):", sorted(clubs1 - clubs0))


if __name__ == "__main__":
    main()
