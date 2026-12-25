"""Player profiles and team style fit, from FotMob match events (2025-26 on). `python3 src/profiles.py` runs the tests.

A profile says HOW a player plays, not how well: each trait is a share of his touches, passes or duels, pooled over the
last 12 months, shrunk toward the average for his position and expressed as a z-score within it. A club's usage of a
position is the minutes-weighted average profile of the players it used there. Style fit is minus the distance between
the two. The tests (summer 2026, buyers in all five leagues) ask whether clubs bought players who fit how they already
used the position, over and above value, age and club level, and whether better-fitting signings have played more since.
So far neither shows a clear effect, so src/signings.py shows profiles as a description and does not rank by fit.
Rerun the tests when more transfers are in."""
import numpy as np
import pandas as pd

import signings as S

MIN_90S, PRIOR_90S, DAYS = 6, 6, 365
# trait: (numerator columns, denominator columns, high end, low end)
TRAITS = {
    "dribble": (["drib_a"], ["touches"], "dribbles a lot", "rarely dribbles"),
    "cross": (["cross_a"], ["touches"], "crosses a lot", "rarely crosses"),
    "box": (["boxt"], ["touches"], "gets into the box", "stays out of the box"),
    "shoot": (["shots"], ["touches"], "shoots often", "rarely shoots"),
    "create": (["chances"], ["touches"], "sets up shots", "rarely sets up shots"),
    "forward": (["lbp", "f3"], ["pass_a"], "passes forward", "plays it safe"),
    "long": (["lb_a"], ["pass_a"], "goes long", "plays short"),
    "involved": (["touches"], ["min"], "sees a lot of the ball", "sees little of the ball"),
    "aerial": (["aerial_a"], ["min"], "goes up for headers", "few headers"),
    "defend": (["defact"], ["min"], "does a lot of defending", "does little defending"),
}
# traits left out of the wording where they say little about the position (the tests use all of them)
MUTE = {"CB": ["cross", "box", "shoot", "create"], "LB": ["shoot", "aerial"], "RB": ["shoot", "aerial"], "CM": ["cross"],
        "LW": ["long", "aerial"], "RW": ["long", "aerial"], "AM": ["long", "aerial"], "CF": ["long", "cross"]}
COLS = sorted({c for n, d, *_ in TRAITS.values() for c in n + d})


def rows():
    r = pd.read_pickle(S.ROOT / "data/v24_cache/fm_rows.pkl")
    link = pd.read_csv(S.ROOT / "data/v24_cache/link.csv", dtype=str).set_index("fm_id").tm_id
    r = r[(r.is_gk == 0) & (r["min"] > 0)]
    return r.assign(id=r.fm_id.astype(str).map(link), date=pd.to_datetime(r.date)).dropna(subset=["id"])


def _style(t, slot):
    """Shrunk trait rates as z-scores within position. t: sums of COLS (index: id, or anything `slot` is aligned to)."""
    out = {}
    for k, (num, den, *_) in TRAITS.items():
        n, d = t[num].sum(axis=1), t[den].sum(axis=1)
        mean = n.groupby(slot).sum() / d.groupby(slot).sum()
        prior = PRIOR_90S * (d.groupby(slot).sum() / (t["min"].groupby(slot).sum() / 90))   # six typical matches
        rate = (n + slot.map(prior * mean)) / (d + slot.map(prior))
        out[k] = np.sqrt(rate.clip(lower=0))   # counts: square root evens out the spread
    z = pd.DataFrame(out)
    g = z.groupby(slot)
    return ((z - g.transform("mean")) / g.transform("std")).clip(-3, 3)


def profiles(r, day, slot):
    """(style by player, usage by (club team id, position)) from the 12 months before `day`."""
    w = r[(r.date < day) & (r.date >= day - pd.Timedelta(days=DAYS))]
    t = w.groupby("id")[COLS].sum()
    t = t[(t["min"] >= 90 * MIN_90S) & t.index.isin(slot.dropna().index)]
    z = _style(t, slot.reindex(t.index))
    m = w[w.id.isin(z.index)].groupby(["team", "id"])["min"].sum().reset_index()
    m["slot"] = m.id.map(slot)
    v = z.reindex(m.id).to_numpy() * m["min"].to_numpy()[:, None]
    u = pd.DataFrame(v, columns=z.columns).assign(team=m.team, slot=m.slot, w=m["min"]).groupby(["team", "slot"]).sum()
    u = u[u.w >= 90 * 10]
    return z, u[z.columns].div(u.w, axis=0)


def team_ids(r, a, day):
    """FotMob team id of each Transfermarkt club: the team most of its players' recent minutes came for."""
    w = r[(r.date < day) & (r.date >= day - pd.Timedelta(days=120))].assign(club=lambda x: x.id.map(a.club)).dropna(subset=["club"])
    m = w.groupby(["club", "team"])["min"].sum().reset_index().sort_values("min")
    return m.drop_duplicates("club", keep="last").set_index("club").team


def fit_score(z, u, ids, teams, slots):
    p = z.reindex(ids).to_numpy()
    q = u.reindex(pd.MultiIndex.from_arrays([teams, slots])).to_numpy()
    return -np.sqrt(((p - q) ** 2).mean(axis=1))


def describe(v, slot, least, n=2):
    """The most marked traits in words, e.g. "dribbles a lot, plays short"."""
    v = v.drop(MUTE[slot])
    v = v[v.abs() >= least].sort_values(key=abs, ascending=False).head(n)
    return ", ".join(TRAITS[k][2 if s > 0 else 3] for k, s in v.items())


def clogit(x, cols, hit, group, l2=1e-3, it=60):
    """Conditional logit: which candidate in each group was bought. Returns coefficients (per SD) and standard errors."""
    X = ((x[cols] - x[cols].mean()) / x[cols].std()).to_numpy(float)
    g = pd.factorize(x[group])[0]
    y, b = x[hit].to_numpy(float), np.zeros(len(cols))
    n = np.bincount(g, y)
    for _ in range(it):
        e = np.exp(X @ b - (X @ b).max())
        p = e / np.bincount(g, e)[g]
        w = p * n[g]
        mu = np.stack([np.bincount(g, p * X[:, j]) for j in range(X.shape[1])], 1)
        grad = X.T @ (y - w) - l2 * b
        H = (X * w[:, None]).T @ X - (mu * n[:, None]).T @ mu + l2 * np.eye(len(b))
        step = np.linalg.solve(H, grad)
        b = b + step
        if np.abs(step).max() < 1e-8:
            break
    return b, np.sqrt(np.diag(np.linalg.inv(H)))


def choices(tm, mvh, moves, r, start, end, day):
    """Every big-five club, position and candidate on `day`, who was bought in [start, end), and how well he fitted."""
    a = S.squads(tm, mvh, moves, day)
    z, u = profiles(r, day, a.slot)
    x, _ = S.pairs(a, set(a.club[a.club.isin(tm["club_league"])]))
    e = moves[(moves.date >= start) & (moves.date < end)]
    bought = set(zip(e.id, e.buyer))
    x["hit"] = [int(k in bought) for k in zip(x.id, x.buyer)]
    team = team_ids(r, a, day)
    x["fit"] = fit_score(z, u, x.id, x.buyer.map(team), x.slot)
    x["same"] = (x.league == x.buyer.map(tm["club_league"])).astype(int)
    x["group"] = x.buyer + "|" + x.slot
    x = x.dropna(subset=["fit"])
    return x[x.groupby("group").hit.transform("sum") > 0].reset_index(drop=True), z, u


def main():
    tm, mvh, moves = S.load_tm()
    r = rows()
    base = ["rel", "rel2", "up", "step", "age", "age2", "same", "ten", "stand"]
    out = []
    for name, start, end, day in (("summer 2026", "2026-06-10", "2026-09-20", "2026-07-01"),
                                  ("winter 2026", "2025-12-20", "2026-02-10", "2026-01-01")):
        x, z, u = choices(tm, mvh, moves, r, pd.Timestamp(start), pd.Timestamp(end), pd.Timestamp(day))
        out.append(x.assign(window=name, group=name + x.group))
        print(f"{name}: {x.hit.sum()} signings by {x.buyer[x.hit == 1].nunique()} clubs, {len(z)} players with a profile")
    rng = np.random.default_rng(0)
    for name, x in [(o.window.iloc[0], o) for o in out] + [("both", pd.concat(out, ignore_index=True))]:
        b0, _ = clogit(x, base, "hit", "group")
        b, se = clogit(x, base + ["fit"], "hit", "group")
        s = lambda c, k: ((x[c] - x[c].mean()) / x[c].std()).to_numpy() @ k
        rk = lambda v: pd.Series(v).groupby(x.group).rank(ascending=False)[x.hit == 1]
        r0, r1 = rk(s(base, b0)), rk(s(base + ["fit"], b))
        alone = x.groupby("group").fit.rank(pct=True)[x.hit == 1].mean()
        print(f"{name}: fit alone puts the real signing at the {100 * alone:.0f}th percentile (50 = no use); with value, "
              f"age and level its effect is {b[-1]:+.2f} per SD (t {b[-1] / se[-1]:.1f}); in the top 25: "
              f"{100 * (r0 <= 25).mean():.1f}% without fit, {100 * (r1 <= 25).mean():.1f}% with; top 10: "
              f"{100 * (r0 <= 10).mean():.1f}% -> {100 * (r1 <= 10).mean():.1f}%")
    # have better-fitting signings played more? share of the busiest team-mate's minutes since August
    x = out[0][out[0].hit == 1].copy()
    w = r[(r.date >= "2026-08-01")].groupby(["team", "id"])["min"].sum()
    team = team_ids(r, S.squads(tm, mvh, moves, pd.Timestamp("2026-12-20"), current=tm["current"]), pd.Timestamp("2026-12-20"))
    x["team"] = x.buyer.map(team)
    top = w.groupby(level=0).max()
    x["played"] = [w.get((t, i), 0) / top.get(t, np.nan) for t, i in zip(x.team, x.id)]
    x = x.dropna(subset=["played"])
    ctl = np.column_stack([np.ones(len(x)), x.up, x.rel, x.age])
    res = lambda v: v - ctl @ np.linalg.lstsq(ctl, v, rcond=None)[0]
    c = np.corrcoef(res(x.fit.to_numpy()), res(x.played.to_numpy()))[0, 1]
    perm = [np.corrcoef(rng.permutation(res(x.fit.to_numpy())), res(x.played.to_numpy()))[0, 1] for _ in range(2000)]
    hi = x.fit >= x.fit.median()
    print(f"minutes since signing ({len(x)} players): better-fitting half {100 * x.played[hi].mean():.0f}% of the busiest "
          f"team-mate's, worse half {100 * x.played[~hi].mean():.0f}%; correlation after quality and age {c:+.2f} "
          f"(p {np.mean(np.abs(perm) >= abs(c)):.2f})")


if __name__ == "__main__":
    main()
