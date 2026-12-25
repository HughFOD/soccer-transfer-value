"""Player profiles and team style fit, from FotMob match events (2025-26 on). `python3 src/profiles.py` runs the tests.

A profile says HOW a player plays, not how well: each trait is a share of his touches, passes or duels, pooled over the
last 12 months, shrunk toward the average for his position and expressed as a z-score within it. A club's usage of a
position is the minutes-weighted average profile of the players it used there. Style fit is minus the distance between
the two. The tests (summer 2026, buyers in all five leagues) ask whether clubs bought players who fit how they already
used the position, over and above value, age and club level, and whether better-fitting signings have played more since.
A second version asks whether a signing adds what the club is short of without losing a strength (`work`, `why`).
So far neither finds past signings better, so src/signings.py shows profiles as a description and does not rank by them.
Rerun the tests when more transfers are in."""
import numpy as np
import pandas as pd

import signings as S

MIN_90S, PRIOR_90S, DAYS = 6, 6, 365
# trait: (numerator columns, denominator columns); _p columns are possession-adjusted, see with_possession
TRAITS = {
    "dribble": (["drib_a"], ["touches"]),
    "cross": (["cross_a"], ["touches"]),
    "box": (["boxt"], ["touches"]),
    "shoot": (["shots"], ["touches"]),
    "create": (["chances"], ["touches"]),
    "forward": (["lbp", "f3"], ["pass_a"]),
    "long": (["lb_a"], ["pass_a"]),
    "involved": (["touches_p"], ["min"]),
    "aerial": (["aerial_p"], ["min"]),
    "defend": (["defend_p"], ["min"]),
}
COLS = sorted({c for n, d in TRAITS.values() for c in n + d})

# plain-language types: the average of these style traits, the highest wins; nobody above TYPE_MIN is an all-rounder
WIDE = {"Dribbler": ["dribble"], "Crosser": ["cross"], "Goal threat": ["box", "shoot"], "Creator": ["create"],
        "Hard worker": ["defend"], "Passer": ["forward", "involved"]}
BACK = {"Attacking full-back": ["cross", "box", "create"], "Defensive full-back": ["defend"],
        "Passing full-back": ["forward", "involved"], "Dribbling full-back": ["dribble"]}
TYPES = {"LW": WIDE, "RW": WIDE, "AM": WIDE, "LB": BACK, "RB": BACK,
         "CF": {"Goal threat": ["box", "shoot"], "Target man": ["aerial"], "Link-up forward": ["create", "involved"],
                "Dribbling forward": ["dribble"], "Hard-working forward": ["defend"]},
         "CM": {"Ball-winner": ["defend"], "Passer": ["forward", "involved"], "Creator": ["create"],
                "Goal threat": ["box", "shoot"], "Dribbler": ["dribble"]},
         "CB": {"Passing centre-back": ["forward", "involved"], "Aerial centre-back": ["aerial"], "Ball-winner": ["defend"],
                "Long passer": ["long"]}}
TYPE_MIN = 0.5
# what a signing can add, per game: (name, columns, unit, positions it matters for, smallest gap worth a mention)
WORK = {
    "dribble": ("dribbling", ["drib_a"], "take-ons", "LB RB CM AM LW RW CF", 1),
    "cross": ("crossing", ["cross_a"], "crosses", "LB RB LW RW", 1),
    "box": ("presence in the box", ["boxt"], "touches in the box", "AM LW RW CF", 1.5),
    "shoot": ("shooting", ["shots"], "shots", "CM AM LW RW CF", 0.7),
    "create": ("creativity", ["chances"], "chances made", "LB RB CM AM LW RW CF", 0.5),
    "forward": ("forward passing", ["lbp", "f3"], "forward passes", "CB LB RB CM", 3),
    "aerial": ("aerial duels", ["aerial_a"], "aerial duels", "CB CF", 1.5),
    "defend": ("defending", ["defact"], "defensive actions", "CB LB RB CM AM LW RW", 2),
}
N_LOW = 7        # a club is short of something in the bottom 7 of its league at the position, and strong in the top 7
HIGH_Z = 0.4     # a player has a lot of something (or little of it) from here, about the top (bottom) third


def rows():
    r = pd.read_pickle(S.ROOT / "data/v24_cache/fm_rows.pkl")
    link = pd.read_csv(S.ROOT / "data/v24_cache/link.csv", dtype=str).set_index("fm_id").tm_id
    r = r[(r.is_gk == 0) & (r["min"] > 0)]
    r = with_possession(r.assign(id=r.fm_id.astype(str).map(link), date=pd.to_datetime(r.date)))
    return r.dropna(subset=["id"])


def _style(t, slot):
    """Shrunk trait rates as z-scores within position. t: sums of COLS (index: id, or anything `slot` is aligned to)."""
    out = {}
    for k, (num, den) in TRAITS.items():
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


def with_possession(r):
    """Rows plus possession-adjusted counts (suffix _p): work on the ball as if his team had half of it, defending as if
    the opponent did. Otherwise strong teams' defenders look idle and weak teams' wingers look passive."""
    t = r.groupby(["match_id", "team"]).pass_a.sum()
    share = (t / t.groupby(level=0).transform("sum")).clip(0.25, 0.75)
    own = share.reindex(pd.MultiIndex.from_frame(r[["match_id", "team"]])).fillna(0.5).to_numpy()
    out = {f"{k}_p": r[c].sum(axis=1) * 0.5 / (1 - own if k in ("defend", "aerial") else own)
           for k, (_, c, *_) in WORK.items()}
    return r.assign(touches_p=r.touches * 0.5 / own, **out)


def work(r, day, slot, start=None):
    """What players and clubs do per game, possession-adjusted, as z-scores within position: (by player over the last 12
    months, by (team, position) since `start`), and the plain per-game numbers behind both."""
    w = r[(r.date < day) & (r.date >= day - pd.Timedelta(days=DAYS))]
    cp, raw = [f"{k}_p" for k in WORK], sorted({c for _, cs, *_ in WORK.values() for c in cs})
    t = w.groupby("id")[cp + raw + ["min"]].sum()
    t = t[(t["min"] >= 90 * MIN_90S) & t.index.isin(slot.dropna().index)]
    sl = slot.reindex(t.index)
    mean = t[cp].groupby(sl).sum().div(t["min"].groupby(sl).sum(), axis=0)
    rate = lambda n, m, by: np.sqrt((n + 90 * PRIOR_90S * mean.reindex(by).to_numpy()).div(m + 90 * PRIOR_90S, axis=0).clip(lower=0))
    z = rate(t[cp], t["min"], sl)
    mu, sd = z.groupby(sl).mean(), z.groupby(sl).std()
    z = ((z - mu.reindex(sl).to_numpy()) / sd.reindex(sl).to_numpy()).clip(-3, 3)
    c = (w if start is None else w[w.date >= start]).assign(slot=lambda x: x.id.map(slot)).dropna(subset=["slot"])
    c = c.groupby(["team", "slot"])[cp + raw + ["min"]].sum()
    c = c[c["min"] >= 90 * 5]
    by = c.index.get_level_values("slot")
    u = (rate(c[cp], c["min"], by) - mu.reindex(by).to_numpy()) / sd.reindex(by).to_numpy()
    z.columns = u.columns = list(WORK)
    game = lambda q: pd.DataFrame({k: 90 * q[cs].sum(axis=1) / q["min"] for k, (_, cs, *_) in WORK.items()})
    return z, u, game(t), game(c)


def player_type(v, slot):
    s = {n: v[ks].mean() * len(ks) ** 0.5 for n, ks in TYPES[slot].items()}   # an average of two traits varies less
    best = max(s, key=s.get)
    return best if s[best] >= TYPE_MIN else "All-rounder"


def club_needs(u, slot, team, teams):
    """(what the club is short of at the position, what it gets a lot of) against the clubs in its league."""
    ks = [k for k, w in WORK.items() if slot in w[3].split()]
    q = u.xs(slot, level="slot")
    q = q[q.index.isin(teams)][ks]
    if team not in q.index or len(q) < 2 * N_LOW:
        return [], []
    low, high = q.rank().loc[team], q.rank(ascending=False).loc[team]
    return list(low[low <= N_LOW].sort_values().index), list(high[high <= N_LOW].sort_values().index)


def why(v, his, club, short, strong, slot):
    """What a player would add that the club is short of, what it would lose, and otherwise his main plus.
    Returns [[kind, trait, his number, the club's number]], kinds "adds", "less", "more"."""
    gap = {k: his[k] - club[k] for k in WORK}
    up = [k for k, w in WORK.items() if slot in w[3].split() and v[k] >= HIGH_Z and gap[k] >= w[4]]
    adds = [k for k in up if k in short]
    less = [k for k in strong if v[k] <= -HIGH_Z and gap[k] <= -WORK[k][4]]
    out = [("adds", max(adds, key=lambda k: v[k]))] if adds else []
    out += [("less", min(less, key=lambda k: v[k]))] if less else []
    if up and not adds:
        out = [("more", max(up, key=lambda k: v[k]))] + out
    return [[kind, k, round(float(his[k]), 1), round(float(club[k]), 1)] for kind, k in out]


def fit_score(z, u, ids, teams, slots):
    p = z.reindex(ids).to_numpy()
    q = u.reindex(pd.MultiIndex.from_arrays([teams, slots])).to_numpy()
    return -np.sqrt(((p - q) ** 2).mean(axis=1))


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
    vz, vu, *_ = work(r, day, a.slot)
    p = vz.reindex(x.id).to_numpy()
    q = vu.reindex(pd.MultiIndex.from_arrays([x.buyer.map(team), x.slot])).to_numpy()
    on = np.array([[s in w[3].split() for w in WORK.values()] for s in S.START])
    on = on[[list(S.START).index(s) for s in x.slot]]
    x["adds"] = (np.maximum(p, 0) * np.maximum(-q, 0) * on).sum(axis=1)    # strong where the club is short
    x["loses"] = (np.maximum(-p, 0) * np.maximum(q, 0) * on).sum(axis=1)   # weak where the club is strong
    x["same"] = (x.league == x.buyer.map(tm["club_league"])).astype(int)
    x["group"] = x.buyer + "|" + x.slot
    x = x.dropna(subset=["fit", "adds", "loses"])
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
        # the second idea: does he add what the club is short of, without losing what it is strong at?
        b, se = clogit(x, base + ["adds", "loses"], "hit", "group")
        r2 = rk(s(base + ["adds", "loses"], b))
        print(f"   adds what is missing {b[-2]:+.2f} per SD (t {b[-2] / se[-2]:.1f}), loses a strength {b[-1]:+.2f} "
              f"(t {b[-1] / se[-1]:.1f}); top 25: {100 * (r2 <= 25).mean():.1f}%, top 10: {100 * (r2 <= 10).mean():.1f}%")
    # is a player's type a lasting trait? the same player six months apart
    now = pd.Timestamp("2026-12-20")
    slot = S.squads(tm, mvh, moves, now, current=tm["current"]).slot
    half = now - pd.Timedelta(days=DAYS // 2)
    z1, z2 = (_style(t, slot.reindex(t.index)) for t in (
        (lambda t: t[(t["min"] >= 90 * MIN_90S) & t.index.isin(slot.dropna().index)])(w.groupby("id")[COLS].sum())
        for w in (r[(r.date >= now - pd.Timedelta(days=DAYS)) & (r.date < half)], r[(r.date >= half) & (r.date < now)])))
    both = z1.index.intersection(z2.index)
    t1, t2 = (pd.Series([player_type(z.loc[i], slot[i]) for i in both]) for z in (z1, z2))
    chance = np.mean([(t1 == rng.permutation(t2.to_numpy())).mean() for _ in range(50)])
    print(f"type six months apart ({len(both)} players): the same for {100 * (t1 == t2).mean():.0f}% (by chance "
          f"{100 * chance:.0f}%); traits correlate {np.mean([z1.loc[both, k].corr(z2.loc[both, k]) for k in z1]):.2f}")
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
