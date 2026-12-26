"""Do players from the Bundesliga, above all wingers, struggle in the Premier League? `python3 src/league_study.py`

Every permanent transfer between big-five clubs from 2016-17 to 2024-25 (src/tm_history.py), including players who have
since left. Outcome: his Transfermarkt value about two years on against the day he moved, after allowing for age, value,
position, season and how much was paid over his value. Transfermarkt values are opinions that follow minutes and form;
there are no minutes in this data for players who have left, so minutes are not tested."""
import numpy as np
import pandas as pd

import signings as S
import tm_history as H

MIN_V, LAST = 3e6, 2024
GROUP = {**S.SLOT, "Left Midfield": "W", "Right Midfield": "W", "Left Winger": "W", "Right Winger": "W",
         "Left-Back": "FB", "Right-Back": "FB", "Goalkeeper": "GK"}
NAMES = dict(L1="Bundesliga", ES1="La Liga", IT1="Serie A", FR1="Ligue 1", GB1="Premier League")


def values(m, s, tm):
    """Every dated value we have per player: full histories, season-end squad values, and values at each move."""
    h = tm["mvh"][["id", "date", "v"]].assign(date=lambda x: pd.to_datetime(x.date), src="history")
    q = s[["id", "v"]].assign(date=pd.to_datetime((s.season + 1).astype(str) + "-06-15"), src="squad")
    t = m[["id", "v"]].assign(date=pd.to_datetime(m.season.astype(str) + "-08-01"), src="move")
    return pd.concat([h, q, t]).dropna(subset=["v"])


def panel():
    m, s, _ = H.load()
    tm = pd.read_pickle(S.ROOT / "data/v24_cache/tm.pkl")
    where = m.groupby(["season", "club"]).league.first()
    a = m[(m.way == "in") & ~m.loan & ~m.back & (m.v >= MIN_V) & (m.season <= LAST) & m.age.notna()].copy()
    # his old club's league the season before (a club just promoted or relegated counts where he played)
    prev = [where.get((y - 1 if y > 2016 else y, o)) for y, o in zip(a.season, a.other)]
    a = a.assign(origin=prev, pos=a.pos.map(GROUP), when=pd.to_datetime(a.season.astype(str) + "-08-01")).dropna(subset=["origin", "pos"])
    a = a.drop_duplicates(["id", "season", "club"]).reset_index(drop=True)
    v = values(m, s, tm)
    j = a.reset_index()[["index", "id", "when"]].merge(v, on="id")
    j["yrs"] = (j.date - j.when).dt.days / 365.25
    j = j[(j.yrs >= 1.4) & (j.yrs <= 2.6)]
    j["off"] = (j.yrs - 2).abs()
    j = j.sort_values(["off", "src"]).drop_duplicates("index").set_index("index")
    a["v2"], a["src"] = j.v, j.src
    # whether he left within two years (sold, loaned out or released)
    out = m[(m.way == "out") & ~m.back][["id", "club", "season"]].assign(o=lambda x: x.season)
    k = a.reset_index()[["index", "id", "club", "season"]].merge(out[["id", "club", "o"]], on=["id", "club"])
    a["left"] = a.index.isin(k[(k.o > k.season) & (k.o <= k.season + 2)]["index"])
    return a


def design(d, prem=True):
    x = pd.DataFrame({"c": 1.0, "lv": np.log(d.v), "lv2": np.log(d.v) ** 2, "age": d.age, "age2": d.age ** 2}, index=d.index)
    if prem:
        p = np.log((d.fee / d.v).where(d.fee > 0)).clip(-1.5, 1.5)
        x["prem"], x["nofee"] = p.fillna(0), p.isna().astype(float)
    return x.join(pd.get_dummies(d.pos, dtype=float).iloc[:, 1:]).join(pd.get_dummies(d.season, prefix="s", dtype=float).iloc[:, 1:])


def compare(d, flag, rng, n=2000):
    """Extra log change for rows with `flag`, all else equal, with a 95% range (resampling players)."""
    X = design(d).assign(flag=flag.astype(float)).to_numpy(float)
    y = d.y.to_numpy()
    est = np.linalg.lstsq(X, y, rcond=None)[0][-1]
    ids = pd.factorize(d.id)[0]
    rows = [np.flatnonzero(ids == i) for i in range(ids.max() + 1)]
    b = []
    for _ in range(n):
        i = np.concatenate([rows[k] for k in rng.integers(0, len(rows), len(rows))])
        b.append(np.linalg.lstsq(X[i], y[i], rcond=None)[0][-1])
    lo, hi = np.percentile(b, [2.5, 97.5])
    pc = lambda q: f"{100 * (np.exp(q) - 1):+.0f}%"
    return f"{pc(est)} ({pc(lo)} to {pc(hi)}), {int(flag.sum())} against {int((~flag).sum())} moves"


def main():
    rng = np.random.default_rng(0)
    a = panel()
    got = a.v2.notna()
    print(f"{len(a)} moves between big-five clubs; value two years on known for {100 * got.mean():.0f}%")
    pl = a[a.league == "GB1"]
    print(pl.groupby("origin").agg(n=("id", "size"), known=("v2", lambda v: v.notna().mean()), left=("left", "mean")).round(2))
    a["y"] = np.log(a.v2.clip(lower=1e5) / a.v)
    d = a[got & (a.origin != a.league)].copy()
    d["grew"] = d.y > 0
    p = d[d.league == "GB1"]
    show = lambda x, by: print(x.groupby(by).agg(n=("id", "size"), median=("y", lambda v: np.exp(v.median())), grew=("grew", "mean"),
                                                 halved=("y", lambda v: (v < np.log(.5)).mean()), left=("left", "mean"), age=("age", "mean"),
                                                 v=("v", "median"), paid=("fee", lambda f: (f / x.v.loc[f.index]).where(f > 0).median())).round(2).to_string())
    print("\ninto the Premier League, by league he came from"); show(p, "origin")
    print("\nsame, wingers only"); show(p[p.pos == "W"], "origin")
    print("\nsame, attacking players (wing, AM, CF)"); show(p[p.pos.isin(["W", "AM", "CF"])], "origin")
    print("\nBundesliga players by where they went"); show(d[d.origin == "L1"], "league")
    print("Bundesliga wingers by where they went"); show(d[(d.origin == "L1") & (d.pos == "W")], "league")
    print("\nBundesliga to Premier League by position"); show(p[p.origin == "L1"], "pos")
    print("\nvalue two years on, all else equal:")
    print("  Bundesliga vs other three leagues, into the Premier League:", compare(p, p.origin == "L1", rng))
    w = p[p.pos == "W"]
    print("  same, wingers only:", compare(w, w.origin == "L1", rng))
    f = p[p.pos.isin(["W", "AM", "CF"])]
    print("  same, attacking players:", compare(f, f.origin == "L1", rng))
    q = p[~p.pos.isin(["W", "AM", "CF"])]
    print("  same, everyone else:", compare(q, q.origin == "L1", rng))
    b = d[d.origin == "L1"]
    print("  Bundesliga players: Premier League vs the other three leagues:", compare(b, b.league == "GB1", rng))
    b = b[b.pos == "W"]
    print("  same, wingers only:", compare(b, b.league == "GB1", rng))
    big = p[(p.v >= 15e6)]
    print("  worth 15m+, Bundesliga vs others:", compare(big, big.origin == "L1", rng))
    for o in ("ES1", "IT1", "FR1"):
        print(f"  for scale, {NAMES[o]} vs the rest: {compare(p, p.origin == o, rng)}; wingers {compare(w, w.origin == o, rng)}")
    print("\nBundesliga wingers into the Premier League")
    t = w[w.origin == "L1"].sort_values("y")
    print(t.assign(x=np.exp(t.y).round(2), v=t.v / 1e6, fee=t.fee / 1e6, v2=t.v2 / 1e6)[["season", "name", "age", "other_name", "club_name", "fee", "v", "v2", "x", "src"]].to_string(index=False))
    miss = pl[(pl.origin == "L1") & pl.v2.isna()]
    print("\nno later value:", ", ".join(f"{n} {y}" for n, y in zip(miss.name, miss.season)))


if __name__ == "__main__":
    main()
