"""Transfermarkt price history for the page: every published price with its month, the clubs he was at and the fees paid
for him. Source: data/v24_cache/tm.pkl (src/v24/s01_load_tm.py). Packed small, because it is the page's biggest extra:
  v  the distinct prices (thousand euros), c  club names
  a  one word per player, in page order: start month and price, then two characters per update (months on, steps along v)
  b  his clubs: month he joined + number of the first price set there + club number, L = on loan (the price number matters:
     a price set on the 10th and a move on the 20th fall in the same month)
  f  fees: month + fee in 10,000 euros
  d  three characters per player: the day his latest price was set, counted from 1 Jan 2000
A player whose history doesn't end on the price shown for him gets no history ("-"), and the build stops if that is more
than 2% of players."""
import collections
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
B36 = "0123456789abcdefghijklmnopqrstuvwxyz"
B62 = B36 + "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
# short names the vote below gets wrong or leaves unclear
NAMES = {"Paris FC": "Paris FC", "RC Strasbourg Alsace": "Strasbourg", "FC Bayern Munich": "Bayern Munich", "FC Bayern Munich II": "Bayern II",
         "Racing Santander": "Racing Santander", "Sporting CP": "Sporting CP", "Deportivo de La Coruña": "Deportivo", "SC Paderborn 07": "Paderborn",
         "SV 07 Elversberg": "Elversberg", "FC Girondins Bordeaux": "Bordeaux", "GNK Dinamo Zagreb": "Dinamo Zagreb", "Karlsruher SC": "Karlsruhe",
         "Fortuna Düsseldorf": "Düsseldorf", "Borussia Dortmund II": "Dortmund II", "Stade Brestois 29": "Brest", "Celta de Vigo": "Celta Vigo",
         "AC Milan": "AC Milan", "Athletic Bilbao": "Athletic Bilbao", "Atlético de Madrid": "Atlético Madrid", "CA Osasuna": "Osasuna",
         "FC Schalke 04": "Schalke", "Paris Saint-Germain": "PSG"}


def b36(n, w=0):
    s = ""
    while n:
        n, r = divmod(n, 36)
        s = B36[r] + s
    return (s or "0").rjust(w, "0")


def month(d):
    return (d.year - 2000) * 12 + d.month - 1


YOUNG = re.compile(r"U\d\d|Youth|\bB\b|\bC\b|II\b|Reserv|Atl\.B|Castilla|Primavera|Madrileño|Promesas|Sevilla Atl")


def _tokens(s):
    return {w[:4].lower() for w in re.findall(r"\w{3,}", s)}


def _strip(s):
    s = re.sub(r"\s*\((?:\d{4})?-?(?:\d{4})?\)", "", s)   # Tianjin Tianhai (-2019)
    s = re.sub(r"\b(FC|CF|AC|SC|AFC|SSC|ACF|RCD|CD|UD|US|AS|RC|OGC|SV|TSG|VfL|VfB|KV|KAA|SK|FK|SL|BC|1\.|1899|1904|05|04|1846|1907|1909|1913|1919)\b\.?", "", s)
    return re.sub(r"\s+", " ", s).strip(" .&")


def short_names(hist, moves):
    """Transfermarkt's own short name for each club, by vote: what its transfer table calls the club he was then valued at."""
    vote = collections.defaultdict(collections.Counter)
    young = lambda s: bool(YOUNG.search(s))
    for i, x in hist.items():
        y = moves.get(i)
        last = None
        for d, club in zip(x.date, x.club):
            if y is not None and club != last:
                z = y[y.date <= d]
                if len(z) and _tokens(z.iloc[-1].to) & _tokens(club):
                    vote[club][z.iloc[-1].to] += 1
            last = club
    out = {}
    for club in sorted({c for x in hist.values() for c in x.club}):
        best = vote[club].most_common(1)[0][0] if vote.get(club) else None
        out[club] = best if best and young(best) == young(club) and len(best) <= len(_strip(club)) + 2 else (_strip(club) or club)
    out |= NAMES
    # two clubs, one short name (Independiente of Argentina and of Ecuador): the one seen less keeps its full name
    seen = collections.Counter(c for x in hist.values() for c in x.club)
    taken = set()
    for club in sorted(out, key=lambda c: -seen[c]):
        if out[club] in taken:
            out[club] = club
        taken.add(out[club])
    return out


def pack(ids, prices, clubs, snapshot):
    """ids, prices (euros) and clubs of the page's players, in page order; snapshot: the day the prices were collected."""
    t = pd.read_pickle(ROOT / "data/v24_cache/tm.pkl")
    want = {str(i) for i in ids}
    late = t["mvh"][t["mvh"].id.isin(want) & (t["mvh"].date > snapshot)].id.nunique()
    if late:
        raise SystemExit(f"price history: {late} players have a Transfermarkt price dated after {snapshot}. New prices were collected: "
                         'update the collection date ("snapshot" in src/export.py), or the page would call them old')
    m = t["mvh"][t["mvh"].id.isin(want)].sort_values(["id", "date"], kind="stable")
    m = m.assign(club=m.club.fillna("Unknown"))
    f = t["trf"][t["trf"].id.isin(want)].sort_values(["id", "date"], kind="stable")
    hist, moves = dict(list(m.groupby("id"))), dict(list(f.groupby("id")))
    short = short_names(hist, moves)
    known = set(short.values())
    vals = sorted(set(m.v.astype(int)))
    vi = {v: k for k, v in enumerate(vals)}
    rows, missing = [], []
    for i, price, club in zip(map(str, ids), prices, clubs):
        x, y = hist.get(i), moves.get(i)
        if x is None or abs(x.v.iloc[-1] - price) > max(1, 0.001 * price):   # the page keeps four figures
            rows.append(None)
            missing.append(i)
            continue
        code, pm, pk, pd0, spells = "", None, None, None, []
        for n, (d, v, cb) in enumerate(zip(x.date, x.v, x.club)):
            mm, k = month(d), vi[int(v)]
            if pm is None:
                code = b36(mm, 2) + b36(k, 2)
            elif mm - pm < 62 and 0 <= k - pk + 30 < 62:
                code += B62[mm - pm] + B62[k - pk + 30]
            else:
                code += "~" + b36(mm, 2) + b36(k, 2)
            z = y[y.date <= d] if y is not None else []
            key = (short[cb], len(z) > 0 and bool(z.iloc[-1].loan))
            between = z[z.date > pd0] if spells and len(z) else []   # moves since his last price
            for j in range(len(between) - 1):   # a club he joined and left again before the next price, if he was there 3 months or more
                at, left = between.iloc[j], between.iloc[j + 1]
                if month(left.date) - month(at.date) >= 3 and not YOUNG.search(at.to) and not _tokens(at.to) & (_tokens(spells[-1][2]) | _tokens(short[cb])):
                    spells.append((month(at.date), n, at.to, bool(at.loan)))
            if not spells or spells[-1][2:] != key:   # he moved: on the transfer's date if we have it
                spells.append((month(z.iloc[-1].date) if spells and len(z) and z.iloc[-1].date > pd0 else mm, n) + key)
            pm, pk, pd0 = mm, k, d
        # a move after his latest price
        if y is not None:
            z = y[(y.date > pd0) & (y.date <= snapshot)]
            if len(z):
                l = z.iloc[-1]
                to = l.to if l.to in known else short.get(club, _strip(club))
                if (to, bool(l.loan)) != spells[-1][2:]:
                    spells.append((month(l.date), len(x), to, bool(l.loan)))
        here = short.get(club, _strip(club))
        was = spells[-1]
        if was[2] != here:   # the card's club wins: another spelling, or a move the transfer table doesn't show
            if was[1] == len(x) or (_tokens(was[2]) & _tokens(here) and bool(YOUNG.search(was[2])) == bool(YOUNG.search(here))):
                spells[-1] = was[:2] + (here, was[3])
            else:
                spells.append((month(pd.Timestamp(snapshot)), len(x), here, False))
        fees = []
        if y is not None:
            z = y[~y.loan & ~y.eol & (y.date <= snapshot) & ((y.fee >= 1e6) | (y.fee >= 1e4) & (y.date >= x.date.iloc[0]))]   # before his first price: only fees of 1m or more
            fees = [(month(d), int(round(v / 1e4))) for d, v in zip(z.date, z.fee)]
        rows.append((code, spells, fees, (x.date.iloc[-1] - pd.Timestamp("2000-01-01")).days))
    if len(missing) > 0.02 * len(rows):
        raise SystemExit(f"price history: {len(missing)} of {len(rows)} players don't match the price on the page, e.g. {missing[:5]}")
    names = [n for n, _ in collections.Counter(s[2] for r in rows if r for s in r[1]).most_common()]
    ni = {n: k for k, n in enumerate(names)}
    return {"v": [v // 1000 for v in vals], "c": names,
            "a": " ".join(r[0] if r else "-" for r in rows),
            "b": " ".join(",".join(("" if j == 0 else b36(s[0], 2) + b36(s[1], 2)) + b36(ni[s[2]]) + "L" * s[3] for j, s in enumerate(r[1])) if r else "-" for r in rows),
            "f": " ".join(",".join(b36(a, 2) + b36(b) for a, b in r[2]) if r else "" for r in rows),
            "d": "".join(b36(r[3], 3) if r else "---" for r in rows)}
