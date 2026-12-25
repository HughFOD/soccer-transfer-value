"""Signing suggestions: for each Premier League club, its weakest position and up to three players who would fix it.

Runs after src/swap_estimates.py. Reads data/v24_cache/tm.pkl (Transfermarkt values and transfers) and
out/site_data.json; writes out/signings.json, which src/build_page.py puts on the page.

1. Weakest position. The Transfermarkt value of the club's last starter in each position (its second-best centre-back,
   its best right-back...) against the club's own level, compared with what is normal for that position in the league.
2. Realistic targets. A LightGBM classifier learns from every permanent move into the Premier League from a big-five
   club since summer 2022 which players clubs actually buy (value and age against the club's level and its starter,
   the size of the step up, time at his club...). Only the SHORTLIST most likely players per club and position go on.
3. Worth it. On the stats view (lean removed, as in sv_gap) he must rate higher than the starter he would replace and
   be worth more than his likely fee. The fee must be within STRETCH x the club's biggest known fee and his wage within
   its current top wage. What is left is ranked by stats-view value minus likely fee, in euros.

Steps 1 and 2 are tested walk-forward on past summers on every run (trained only on earlier summers); the scores go to
the page. Step 3 cannot be replayed: the stats view does not exist for past summers. Goalkeepers are left out because
the stats view is too unreliable for them."""
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
LEAGUE = "GB1"
FIRST, SHORTLIST, N_SHOW, STRETCH = 2022, 25, 3, 1.25
MIN_VALUE, MAX_AGE = 2e6, 33
# position groups and how many start; central and defensive midfielders share one group because clubs label them loosely
START = {"CB": 2, "LB": 1, "RB": 1, "CM": 2, "AM": 1, "W": 2, "CF": 1}
SLOT = {"Centre-Back": "CB", "Left-Back": "LB", "Right-Back": "RB", "Defensive Midfield": "CM", "Central Midfield": "CM",
        "Left Midfield": "CM", "Right Midfield": "CM", "Attacking Midfield": "AM", "Second Striker": "AM",
        "Left Winger": "W", "Right Winger": "W", "Centre-Forward": "CF"}
CORE = {"Arsenal FC", "Aston Villa", "AFC Bournemouth", "Brentford FC", "Brighton & Hove Albion", "Chelsea FC",
        "Crystal Palace", "Everton FC", "Fulham FC", "Liverpool FC", "Manchester City", "Manchester United",
        "Newcastle United", "Nottingham Forest", "Tottenham Hotspur"}
# Premier League clubs by season start; the current season comes from the data
SEASONS = {2022: CORE | {"West Ham United", "Wolverhampton Wanderers", "Leeds United", "Leicester City", "Southampton FC"},
           2023: CORE | {"West Ham United", "Wolverhampton Wanderers", "Burnley FC", "Luton Town", "Sheffield United"},
           2024: CORE | {"West Ham United", "Wolverhampton Wanderers", "Leicester City", "Ipswich Town", "Southampton FC"},
           2025: CORE | {"West Ham United", "Wolverhampton Wanderers", "Burnley FC", "Leeds United", "Sunderland AFC"}}
FEATS = ["rel", "rel2", "up", "step", "age", "age2", "same", "need", "depth", "ten", "mom", "lv"]


def load_tm():
    tm = pd.read_pickle(ROOT / "data/v24_cache/tm.pkl")
    mvh, trf = tm["mvh"].copy(), tm["trf"].copy()
    mvh["date"], trf["date"] = pd.to_datetime(mvh.date), pd.to_datetime(trf.date)
    mvh, trf = mvh.sort_values("date"), trf.sort_values("date")
    # transfer lists use short club names ("Man City"); learn each one's full name from the player's next valuation
    j = pd.merge_asof(trf[~trf.eol], mvh.rename(columns={"date": "next"})[["id", "next", "club"]],
                      left_on="date", right_on="next", by="id", direction="forward")
    g = j[(j.next - j.date).dt.days < 300].groupby("to").club
    full = g.agg(lambda s: s.value_counts().index[0])
    full = full[(g.agg(lambda s: s.value_counts(normalize=True).iloc[0]) >= 0.6) & (g.size() >= 3)]
    moves = trf[~trf.loan & ~trf.eol].assign(buyer=lambda x: x.to.map(full))
    return tm, mvh, moves


def season_of(ts):
    return ts.year if ts.month >= 7 else ts.year - 1


def squads(tm, mvh, moves, day, current=None):
    """Every big-five player as known the day before `day`: value, club, position, age, time at his club."""
    h = mvh[mvh.date < day]
    a = h.groupby("id").last()
    a = a[(a.date > day - pd.Timedelta(days=400)) & (a.v > 0)]
    if current is not None:   # today: the squad pages know the club better than the last valuation does
        a = a[a.index.isin(current.id)]
        a["club"] = a.index.map(current.set_index("id").club)
    a = a[a.club.isin(tm["club_league"])]
    before = h[h.date < day - pd.Timedelta(days=300)].groupby("id").last().v
    a["mom"] = np.log(a.v / before.reindex(a.index)).clip(-1.5, 1.5).fillna(0)
    a = a.join(tm["players"].set_index("id")[["name", "dob", "pos"]])
    a["slot"] = a.pos.map(SLOT)
    a["age"] = (day - pd.to_datetime(a.dob)).dt.days / 365.25
    a["league"] = a.club.map(tm["club_league"])
    a["last_move"] = moves[moves.date < day].groupby("id").date.last().reindex(a.index)
    a["ten"] = ((day - a.last_move).dt.days / 365.25).fillna(5).clip(0, 8)
    return a


def pairs(a, clubs):
    """One row per buying club and candidate, plus the club-by-position table of starters."""
    level = a.groupby("club").v.apply(lambda s: np.exp(np.log(s.nlargest(11)).mean()))
    c = a[a.slot.notna() & (a.v >= MIN_VALUE) & (a.age <= MAX_AGE)].reset_index()
    rows, starters = [], []
    for b in sorted(clubs):
        squad = a[a.club == b]
        if len(squad) < 8:
            continue
        for slot, k in START.items():
            s = squad[squad.slot == slot].sort_values("v", ascending=False)
            if not len(s):
                continue   # nobody with this label: the club does not play with one
            last = s.iloc[min(k, len(s)) - 1]
            value = last.v if len(s) >= k else last.v / 2   # not even enough bodies to fill the position
            starters.append(dict(buyer=b, slot=slot, start_id=last.name, start=value, level=level[b]))
            x = c[(c.slot == slot) & (c.club != b)].copy()
            x["buyer"], x["start"], x["level"] = b, value, level[b]
            x["depth"] = (s.v > 0.25 * level[b]).sum() / k
            rows.append(x)
    x, s = pd.concat(rows, ignore_index=True), pd.DataFrame(starters)
    x["lv"] = np.log(x.v)
    x["rel"] = np.log(x.v / x.level); x["rel2"] = (x.rel + 0.1) ** 2
    x["up"] = np.log(x.v / x.start).clip(-3, 3)
    x["step"] = np.log(x.level / x.club.map(level))
    x["age2"] = (x.age - 24) ** 2
    x["same"] = (x.league == LEAGUE).astype(int)
    s["need"] = np.log(s.level / s.start)
    s["need_adj"] = s.need - s.groupby("slot").need.transform("median")
    return x.merge(s[["buyer", "slot", "need"]], on=["buyer", "slot"]), s


def fit(x):
    return lgb.LGBMClassifier(n_estimators=150, learning_rate=0.03, num_leaves=8, min_child_samples=300, subsample=0.8,
                              subsample_freq=1, colsample_bytree=0.6, random_state=0, deterministic=True,
                              force_row_wise=True, verbose=-1).fit(x[FEATS], x.hit)


def history(tm, mvh, moves, last):
    X, S = [], []
    now = {c for c in tm["current"].club.unique() if tm["club_league"].get(c) == LEAGUE}
    for y in range(FIRST, last + 1):
        x, s = pairs(squads(tm, mvh, moves, pd.Timestamp(y, 7, 1)), SEASONS.get(y, now))
        e = moves[(moves.date >= pd.Timestamp(y, 6, 10)) & (moves.date < pd.Timestamp(y, 9, 20))]
        bought = set(zip(e.id, e.buyer))
        x["hit"] = [int(k in bought) for k in zip(x.id, x.buyer)]
        s = s.merge(x.groupby(["buyer", "slot"]).hit.max().reset_index(), on=["buyer", "slot"])
        X.append(x.assign(y=y)); S.append(s.assign(y=y))
    return pd.concat(X, ignore_index=True), pd.concat(S, ignore_index=True)


def backtest(X, S, last):
    """Where did real signings rank on the list the model would have made before that summer?"""
    out = []
    for y in range(FIRST + 2, last + 1):
        te = X[X.y == y].copy()
        te["model"] = fit(X[X.y < y]).predict_proba(te[FEATS])[:, 1]
        te["naive"] = -te.rel.abs()   # simply the players closest to the club's own level
        g = te.groupby(["buyer", "slot"])
        te["pool"] = g.id.transform("size")
        for k in ("model", "naive"):
            te["rank_" + k] = g[k].rank(ascending=False)
        out.append(te[te.hit == 1])
    h = pd.concat(out)
    rank = S.groupby(["y", "buyer"]).need_adj.rank(ascending=False, method="first")
    rep = dict(first=FIRST + 2, last=last, n=len(h), pool=int(h["pool"].median()), shortlist=SHORTLIST,
               model=round(100 * float((h.rank_model <= SHORTLIST).mean()), 1),
               naive=round(100 * float((h.rank_naive <= SHORTLIST).mean()), 1),
               random=round(100 * float((SHORTLIST / h["pool"]).clip(upper=1).mean()), 1),
               need_top=round(100 * float(S.hit[rank == 1].mean()), 1), need_all=round(100 * float(S.hit.mean()), 1))
    by = h.groupby("y").apply(lambda g: pd.Series({"n": len(g), "model": 100 * (g.rank_model <= SHORTLIST).mean(),
                                                   "naive": 100 * (g.rank_naive <= SHORTLIST).mean()})).round(1)
    print(by.to_string())
    print("backtest:", rep)
    return rep


def main():
    tm, mvh, moves = load_tm()
    site = json.load(open(ROOT / "out/site_data.json"))["players"]
    P = pd.DataFrame(site)
    P["id"], P["ix"] = P["id"].astype(str), range(len(P))
    today = pd.Timestamp.now().normalize()
    last = season_of(today) if today.month != 7 else today.year - 1   # a summer counts once its window is under way
    X, S = history(tm, mvh, moves, last)
    rep = backtest(X, S, last)
    model = fit(X)

    a = squads(tm, mvh, moves, today + pd.Timedelta(days=1), current=tm["current"])
    # roles from match positions where the site has them (a full-back needs a known side)
    role = P.set_index("id").role.reindex(a.index)
    a["slot"] = np.where(role.isin(["CB", "W", "CF", "AM"]), role, np.where(role.isin(["DM", "CM"]), "CM", a.slot))
    a.loc[(role == "FB") & ~a.slot.isin(["LB", "RB"]), "slot"] = np.nan
    a.loc[role == "GK", "slot"] = np.nan
    # "attacking midfield" depends on the formation: skip it where nobody plays there much this season
    mins = P.assign(slot=P["id"].map(a.slot)).pivot_table(index="club", columns="slot", values="min_cur", aggfunc="sum")
    unused = set(mins.index[~(mins["AM"] >= 0.5 * P.groupby("club").min_cur.max().reindex(mins.index))])
    x, s = pairs(a, {c for c in P.club[P.league == LEAGUE]})
    s = s[~((s.slot == "AM") & s.buyer.isin(unused))]
    x["p"] = model.predict_proba(x[FEATS])[:, 1]

    x = x.merge(P[["id", "ix", "sv_gap", "sv_ok", "fee_mid", "on_loan", "annual_wage_eur"]], on="id")
    x["priceless"] = x.ix.map(P.get("priceless", pd.Series(index=P.index, dtype=float))).notna()
    window = pd.Timestamp(last, 6, 10)
    x = x[~x.on_loan.astype(bool) & ~(x.last_move >= window) & ~x.priceless]   # on loan, or only just moved
    x = x[x.p.groupby([x.buyer, x.slot]).rank(ascending=False) <= SHORTLIST]
    stats = P.set_index("id").eval("market_value_eur * (1 + sv_gap / 100)")
    x["stats"] = x.id.map(stats)
    record = moves[moves.fee > 0].groupby("buyer").fee.max()
    top_wage = P.groupby("club").annual_wage_eur.max()
    x["surplus"] = x.stats - x.fee_mid
    top = s.sort_values("need_adj", ascending=False).drop_duplicates("buyer")
    clubs = {}
    for r in top.sort_values("buyer").itertuples():
        c = x[(x.buyer == r.buyer) & (x.slot == r.slot)]
        best = c[(c.sv_ok == 1) & (c.surplus > 0) & (c.stats > stats.get(r.start_id, np.inf))
                 & (c.fee_mid <= STRETCH * record.get(r.buyer, 0))
                 & ~(c.annual_wage_eur > top_wage[r.buyer])].sort_values("surplus", ascending=False).head(N_SHOW)
        clubs[r.buyer] = dict(slot=r.slot, need=round(float(np.exp(r.need_adj)), 2),
                              starter=int(P.ix[P.id == r.start_id].iloc[0]), record=float(record.get(r.buyer, 0)),
                              picks=[int(i) for i in best.ix], considered=len(c))
        print(f"{r.buyer:24s}{r.slot:3s} need x{np.exp(r.need_adj):.1f}  now {P.name[P.id == r.start_id].iloc[0]:22s}-> "
              + ", ".join(f"{b.name_} ({b.club}, {b.age:.0f}, fee {b.fee_mid / 1e6:.0f}m, sv {b.sv_gap:+.0f}%)"
                          for b in best.rename(columns={"name": "name_"}).itertuples()))
    json.dump(dict(test=rep, clubs=clubs), open(ROOT / "out/signings.json", "w"))
    print("clubs", len(clubs), "without a pick", sum(not c["picks"] for c in clubs.values()))


if __name__ == "__main__":
    main()
