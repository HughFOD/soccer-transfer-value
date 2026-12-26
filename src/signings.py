"""Signing suggestions: each Premier League club's positions of need and up to three players who would fix each one.

Runs after src/swap_estimates.py. Reads data/v24_cache/tm.pkl (Transfermarkt values and transfers), tm_history.pkl
(ten years of big-five transfers and squads, src/tm_history.py) and
out/site_data.json; writes out/signings.json, which src/build_page.py puts on the page.

1. Positions of need. The Transfermarkt value of the club's last starter in each position (its second-best centre-back,
   its best right-back...) against the club's own level, compared with what is normal for that position in the league.
   Up to N_NEEDS positions at least NEED_MIN times weaker than normal; the weakest one is always listed.
2. Realistic targets. A LightGBM classifier learns from every permanent move into the Premier League from a big-five
   club since summer 2017 which players clubs actually buy (value and age against the club's level and its starter,
   the size of the step up, time at his club, how important he is there...). Only the SHORTLIST most likely players per
   club and position go on. Key players at a club of the buyer's level or bigger are then dropped: such moves almost
   never happen (the page gives the numbers). Key means first choice in his position by value, one of its KEY_RANK most
   valuable players, a regular, or one of its main sources of goals and assists. Stars (TOP+ in value) aged STAR_AGE or more
   are dropped too: they rarely move to the Premier League (the page gives the numbers).
3. Upgrades. On the stats view (lean removed, as in sv_gap) he should rate higher than the starter he would replace,
   and beat him on role score too (not for centre-backs, whose counting stats say little about how good they are);
   where no realistic target does, the best ones are listed as cover. The fee must be within STRETCH x the club's
   biggest known fee and his wage within its current top wage. Ranked by stats-view value minus likely fee, where
   the fee counts less for better players: in full up to EUR 40m on the stats view, half from EUR 80m.
   A player older than the club usually signs (usual_age) loses AGE_COST of his value per year over: clubs' age habits
   carry over from one window to the next, weakly, though they do not sharpen step 2, so this is only a nudge.
   Price is a label, not a cut-off: good value or pricey when the stats view and the fee differ by more than FAIR
   (well inside the stats view's typical error of about 28%), fair price in between.
   A top-end player (TOP+ on the stats view) up to STRETCHED over is "worth the stretch" instead of pricey. How much to
   favour top-end players is Hugh's judgement (25 Dec 2026), not fitted: past fees only hint at it.

Steps 1 and 2 are tested walk-forward on past summers on every run (trained only on earlier summers); the scores go to
the page. Step 3 cannot be replayed: the stats view does not exist for past summers. Goalkeepers are left out because
the stats view is too unreliable for them."""
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

import tm_history as H

ROOT = Path(__file__).resolve().parents[1]
LEAGUE = "GB1"
FIRST, TEST_FROM, SHORTLIST, N_SHOW, STRETCH = 2017, 2020, 25, 3, 1.25
N_NEEDS, NEED_MIN = 3, 1.1
FAIR, TOP, STRETCHED, AGE_COST = 0.15, 60e6, 0.30, 0.03
MIN_VALUE, MAX_AGE = 2e6, 33
# position groups and how many start; central and defensive midfielders share one group because clubs label them loosely
START = {"CB": 2, "LB": 1, "RB": 1, "CM": 2, "AM": 1, "LW": 1, "RW": 1, "CF": 1}
SLOT = {"Centre-Back": "CB", "Left-Back": "LB", "Right-Back": "RB", "Defensive Midfield": "CM", "Central Midfield": "CM",
        "Left Midfield": "CM", "Right Midfield": "CM", "Attacking Midfield": "AM", "Second Striker": "AM",
        "Left Winger": "LW", "Right Winger": "RW", "Centre-Forward": "CF"}
CORE = {"Arsenal FC", "Aston Villa", "AFC Bournemouth", "Brentford FC", "Brighton & Hove Albion", "Chelsea FC",
        "Crystal Palace", "Everton FC", "Fulham FC", "Liverpool FC", "Manchester City", "Manchester United",
        "Newcastle United", "Nottingham Forest", "Tottenham Hotspur"}
# Premier League clubs by season start; earlier seasons come from tm_history, the current one from the data
SEASONS = {2022: CORE | {"West Ham United", "Wolverhampton Wanderers", "Leeds United", "Leicester City", "Southampton FC"},
           2023: CORE | {"West Ham United", "Wolverhampton Wanderers", "Burnley FC", "Luton Town", "Sheffield United"},
           2024: CORE | {"West Ham United", "Wolverhampton Wanderers", "Leicester City", "Ipswich Town", "Southampton FC"},
           2025: CORE | {"West Ham United", "Wolverhampton Wanderers", "Burnley FC", "Leeds United", "Sunderland AFC"}}
FEATS = ["rel", "rel2", "up", "step", "age", "age2", "same", "need", "depth", "ten", "mom", "lv", "stand", "srank", "mshare", "gashare"]
BIGGER, KEY_RANK, KEY_MIN, KEY_GA, STAR_AGE = 0.1, 3, 0.7, 0.6, 27


def inferred_moves(tm, mvh):
    """Moves of players without a transfer list (those who have since left the five leagues), read off a change of club
    between two valuations. Without them the tests would count real signings as "nobody bought him". Likely loans (back
    at the old club within 15 months, or there before) are skipped. On players with a list this finds 80% of summer
    moves, and 72% of what it finds is right."""
    m = mvh[~mvh.id.isin(tm["trf"].id)].sort_values(["id", "date"])
    g = m.groupby("id")
    c = m.assign(frm=g.club.shift(), before=g.date.shift(), mv_at=g.v.shift())
    c = c[c.frm.notna() & (c.club != c.frm) & c.club.isin(tm["club_league"])]
    hist, keep = dict(list(m[m.id.isin(c.id)].groupby("id"))), []
    for r in c.itertuples():
        h = hist[r.id]
        back = (h.club == r.frm) & (h.date > r.date) & (h.date <= r.date + pd.Timedelta(days=450))
        was = (h.club == r.club) & (h.date <= r.before) & (h.date >= r.before - pd.Timedelta(days=800))
        keep.append(not (back.any() or was.any()))
    c = c[keep]
    aug = pd.to_datetime(c.date.dt.year.astype(str) + "-08-01")   # a summer move if a summer lies in between
    aug = aug.where(aug < c.date, aug - pd.DateOffset(years=1))
    when = aug.where(aug > c.before, c.before + (c.date - c.before) / 2)
    return pd.DataFrame(dict(id=c.id, date=when, buyer=c.club, mv_at=c.mv_at, fee=np.nan))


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
    moves = pd.concat([moves, inferred_moves(tm, mvh)], ignore_index=True).sort_values("date")
    return with_history(tm, mvh, moves, set(trf.id))


def with_history(tm, mvh, moves, listed):
    """Add players and moves the current lists lack, from ten years of transfer and squad pages. Transfer lists stay the
    source for players who have one; the pages replace the inferred moves up to summer 2025, their last season."""
    m, s, _ = H.load()
    g = m.groupby("club")
    full, league = (g[c].agg(lambda x: x.value_counts().index[0]) for c in ("club_name", "league"))
    for y in range(FIRST, min(SEASONS)):
        SEASONS[y] = set(full[m[(m.season == y) & (m.league == LEAGUE)].club.unique()])
    tm = {**tm, "club_league": {**dict(zip(full, league)), **tm["club_league"]}}
    new = s[~s.id.isin(mvh.id) & s.v.notna() & s.club.isin(full.index)]   # a squad page gives the value at the season's end
    v = pd.DataFrame(dict(id=new.id, date=pd.to_datetime((new.season + 1).astype(str) + "-06-15"), v=new.v, club=new.club.map(full)))
    who = new.drop_duplicates("id", keep="last").assign(pos=lambda x: x.label)[["id", "name", "dob", "pos"]]
    tm["players"] = pd.concat([tm["players"], who], ignore_index=True).drop_duplicates("id")
    b = m[(m.way == "in") & ~m.loan & ~m.back & ~m.id.isin(listed)]
    b = pd.DataFrame(dict(id=b.id, date=pd.to_datetime(b.season.astype(str) + "-08-01"), buyer=b.club.map(full), mv_at=b.v, fee=b.fee))
    later = moves.id.isin(listed) | (moves.date >= pd.Timestamp(m.season.max() + 1, 6, 1))
    return tm, pd.concat([mvh, v]).sort_values("date"), pd.concat([moves[later], b], ignore_index=True).sort_values("date")


def season_output():
    """Minutes and goals + assists per player and season (keyed by the year the season ends)."""
    f = pd.read_pickle(ROOT / "data/v24_cache/fm_seasons.pkl")
    link = pd.read_csv(ROOT / "data/v24_cache/link.csv", dtype=str).set_index("fm_id").tm_id
    f = f[f.season.astype(str).str.contains("/")].assign(id=lambda x: x.fm_id.astype(str).map(link)).dropna(subset=["id"])
    f["ga"] = f.g.fillna(0) + f.a.fillna(0)
    return f.assign(y=f.season.astype(str).str[-4:].astype(int)).groupby(["y", "id"])[["min", "ga"]].sum()


def importance(a, out):
    """How much a player matters to his club: value rank, share of the busiest man's minutes, of the top man's G+A."""
    a["srank"] = a.groupby("club").v.rank(ascending=False, method="first")
    a = a.join(out[["min", "ga"]])
    a["mshare"] = a["min"] / a.groupby("club")["min"].transform("max")
    a["gashare"] = a.ga / a.groupby("club").ga.transform("max").clip(lower=1)
    a["key"] = (a.srank <= KEY_RANK) | (a.mshare >= KEY_MIN) | (a.gashare >= KEY_GA)
    a["key"] |= a.groupby(["club", "slot"]).v.rank(ascending=False, method="first") <= a.slot.map(START)
    return a


def usual_age(tm, moves, day):
    """Average age of the players each club bought in the last three years, pulled toward the overall average."""
    dob = pd.to_datetime(tm["players"].set_index("id").dob)
    b = moves[(moves.date < day) & (moves.date >= day - pd.DateOffset(years=3)) & moves.buyer.notna()]
    b = b[(b.mv_at >= MIN_VALUE) | (b.fee >= MIN_VALUE)]
    age = (b.date - b.id.map(dob)).dt.days / 365.25
    g = age.groupby(b.buyer)
    return (g.sum() + 5 * age.mean()) / (g.count() + 5)


def season_of(ts):
    return ts.year if ts.month >= 7 else ts.year - 1


def wing_side():
    """Which wing each player has played most (this season with 450+ minutes there, else both seasons), from FotMob's
    match positions: the last digit of the code runs from 1 on the right to 9 on the left (Saka 83). Wingers swap
    sides more often than Transfermarkt's label says."""
    d = json.load(open(ROOT / "data/raw/fotmob_matches.json"))
    m = pd.DataFrame([(str(r[3]), r[2], r[7], r[8][0] if isinstance(r[8], list) else r[8]) for r in d["rows"]],
                     columns=["fm_id", "season", "pos", "min"]).dropna()
    line, lane = m.pos.astype(int) // 10, m.pos.astype(int) % 10
    m["side"] = np.where(lane >= 7, "LW", "RW")
    m = m[(line >= 7) & lane.isin([2, 3, 7, 8])].copy()
    m["min"] = pd.to_numeric(m["min"], errors="coerce").fillna(0)
    both = m.pivot_table(index="fm_id", columns="side", values="min", aggfunc="sum", fill_value=0)
    now = m[m.season == m.season.max()].pivot_table(index="fm_id", columns="side", values="min", aggfunc="sum", fill_value=0)
    w = both[both.sum(axis=1) >= 450].copy()
    now = now[now.sum(axis=1) >= 450]
    w.loc[now.index] = now
    link = pd.read_csv(ROOT / "data/v24_cache/link.csv", dtype=str).set_index("tm_id").fm_id
    return link.map(w.idxmax(axis=1)).dropna()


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
    x["stand"] = np.log(x.v / x.club.map(level))
    x["age2"] = (x.age - 24) ** 2
    x["same"] = (x.league == LEAGUE).astype(int)
    s["need"] = np.log(s.level / s.start)
    s["need_adj"] = s.need - s.groupby("slot").need.transform("median")
    return x.merge(s[["buyer", "slot", "need"]], on=["buyer", "slot"]), s


def needs(s, by):
    """Which club-position rows count as a position of need."""
    rank = s.groupby(by).need_adj.rank(ascending=False, method="first")
    return (rank == 1) | ((rank <= N_NEEDS) & (s.need_adj >= np.log(NEED_MIN)))


def fit(x):
    return lgb.LGBMClassifier(n_estimators=150, learning_rate=0.03, num_leaves=8, min_child_samples=300, subsample=0.8,
                              subsample_freq=1, colsample_bytree=0.6, random_state=0, deterministic=True,
                              force_row_wise=True, verbose=-1).fit(x[FEATS], x.hit)


def history(tm, mvh, moves, last):
    X, S = [], []
    now = {c for c in tm["current"].club.unique() if tm["club_league"].get(c) == LEAGUE}
    out = season_output()
    for y in range(FIRST, last + 1):
        o = out.loc[y] if y in out.index.get_level_values(0) else pd.DataFrame(columns=["min", "ga"], dtype=float)
        x, s = pairs(importance(squads(tm, mvh, moves, pd.Timestamp(y, 7, 1)), o), SEASONS.get(y, now))
        e = moves[(moves.date >= pd.Timestamp(y, 6, 10)) & (moves.date < pd.Timestamp(y, 9, 20))]
        bought = set(zip(e.id, e.buyer))
        x["hit"] = [int(k in bought) for k in zip(x.id, x.buyer)]
        s = s.merge(x.groupby(["buyer", "slot"]).hit.max().reset_index(), on=["buyer", "slot"])
        X.append(x.assign(y=y)); S.append(s.assign(y=y))
    return pd.concat(X, ignore_index=True), pd.concat(S, ignore_index=True)


def backtest(X, S, last):
    """Where did real signings rank on the list the model would have made before that summer?"""
    out = []
    for y in range(TEST_FROM, last + 1):
        te = X[X.y == y].copy()
        te["model"] = fit(X[X.y < y]).predict_proba(te[FEATS])[:, 1]
        te["naive"] = -te.rel.abs()   # simply the players closest to the club's own level
        g = te.groupby(["buyer", "slot"])
        te["pool"] = g.id.transform("size")
        for k in ("model", "naive"):
            te["rank_" + k] = g[k].rank(ascending=False)
        out.append(te[te.hit == 1])
    h = pd.concat(out)
    need = needs(S, ["y", "buyer"])
    rep = dict(first=TEST_FROM, last=last, n=len(h), pool=int(h["pool"].median()), shortlist=SHORTLIST,
               model=round(100 * float((h.rank_model <= SHORTLIST).mean()), 1),
               naive=round(100 * float((h.rank_naive <= SHORTLIST).mean()), 1),
               random=round(100 * float((SHORTLIST / h["pool"]).clip(upper=1).mean()), 1),
               need_top=round(100 * float(S.hit[need].mean()), 1), need_rest=round(100 * float(S.hit[~need].mean()), 1))
    # how often a serious upgrade (EUR 30m+, worth more than the starter) moves, by size of his club and his role there
    big = X[(X.v >= 30e6) & (X.up > 0)]
    held = (big.step <= BIGGER) & big.key
    star = X[X.v >= TOP].groupby(["y", "id"]).agg(age=("age", "first"), moved=("hit", "max"))
    old = star.age >= STAR_AGE
    rep.update(star_n=int(old.sum()), star_moves=int(star.moved[old].sum()),
               young_n=int((~old).sum()), young_moves=int(star.moved[~old].sum()))
    rep.update(key_n=int(held.sum()), key_moves=int(big.hit[held].sum()),
               small_n=int((big.step > BIGGER).sum()), small_moves=int(big.hit[big.step > BIGGER].sum()))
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
    a["slot"] = np.where(role.isin(["CB", "CF", "AM"]), role, np.where(role.isin(["DM", "CM"]), "CM", a.slot))
    a.loc[(role == "FB") & ~a.slot.isin(["LB", "RB"]), "slot"] = np.nan
    a.loc[role == "GK", "slot"] = np.nan
    label = a.slot.where(a.slot.isin(["LW", "RW"]))
    a.loc[role == "W", "slot"] = wing_side().reindex(a.index).fillna(label)[role == "W"]
    # attacking midfield and the wings depend on the formation: skip them where the club's own players barely play there
    mins = P.assign(slot=P["id"].map(a.slot)).pivot_table(index="club", columns="slot", values="min_cur", aggfunc="sum")
    most = P.groupby("club").min_cur.max()
    unused = {(c, k) for k in ("AM", "LW", "RW") for c in most.index if not mins[k].get(c, 0) >= 0.5 * most[c]}
    a = importance(a, P.set_index("id").assign(min=lambda q: q.min_cur, ga=lambda q: q.c_goals.fillna(0) + q.c_assists.fillna(0)))
    x, s = pairs(a, {c for c in P.club[P.league == LEAGUE]})
    s = s[[k not in unused for k in zip(s.buyer, s.slot)]]
    x["p"] = model.predict_proba(x[FEATS])[:, 1]

    x = x.merge(P[["id", "ix", "sv_gap", "sv_ok", "fee_mid", "on_loan", "annual_wage_eur"]], on="id")
    x["priceless"] = x.ix.map(P.get("priceless", pd.Series(index=P.index, dtype=float))).notna()
    window = pd.Timestamp(last, 6, 10)
    x = x[~x.on_loan.astype(bool) & ~(x.last_move >= window) & ~x.priceless]   # on loan, or only just moved
    x = x[~(x.key & (x.step <= BIGGER)) & ~((x.v >= TOP) & (x.age >= STAR_AGE))]   # his club would not sell
    x = x[x.p.groupby([x.buyer, x.slot]).rank(ascending=False) <= SHORTLIST]
    stats = P.set_index("id").eval("market_value_eur * (1 + sv_gap / 100)")
    x["stats"] = x.id.map(stats)
    perf = P.set_index("id").role_score
    record = moves[moves.fee > 0].groupby("buyer").fee.max()
    top_wage = P.groupby("club").annual_wage_eur.max()
    usual = usual_age(tm, moves, today)
    over = (x.age - x.buyer.map(usual)).clip(lower=0).fillna(0)
    x["score"] = x.stats * (1 - AGE_COST * over) - x.fee_mid * np.interp(x.stats, [40e6, 80e6], [1, 0.5])
    # player profiles: shown, not used to rank (src/profiles.py: style did not help find past signings)
    import profiles as F
    r_, now_ = F.rows(), today + pd.Timedelta(days=1)
    style, _ = F.profiles(r_, now_, a.slot)
    # what each club gets from the position this season, from the players it has now
    season = pd.Timestamp(season_of(today), 8, 1)
    season = season if (today - season).days >= 90 else None   # too early: use the last 12 months
    team = F.team_ids(r_, a, now_)
    here = r_[r_.team == r_.id.map(a.club).map(team)]
    vz, _, his, _ = F.work(r_, now_, a.slot)
    _, cz, _, gets = F.work(here, now_, a.slot, season)
    rivals = [team[c] for c in s.buyer.unique() if c in team.index]
    name = P.set_index("id").name
    clubs = {b: [] for b in sorted(s.buyer.unique())}
    for r in s[needs(s, "buyer")].sort_values("need_adj", ascending=False).itertuples():
        c = x[(x.buyer == r.buyer) & (x.slot == r.slot)]
        c = c[(c.sv_ok == 1) & (c.fee_mid <= STRETCH * record.get(r.buyer, 0))
              & ~(c.annual_wage_eur > top_wage[r.buyer])]
        beats = c.stats > stats.get(r.start_id, np.inf)
        if r.slot != "CB":
            beats &= ~(c.id.map(perf) < perf.get(r.start_id, np.nan))
        up = c[beats].sort_values("score", ascending=False)
        best = (up if len(up) else c.sort_values("stats", ascending=False)).head(N_SHOW)
        ratio = best.stats / best.fee_mid
        price = np.select([ratio >= 1 + FAIR, ratio >= 1 - FAIR, bool(len(up)) & (best.stats >= TOP) & (ratio >= 1 - STRETCHED)],
                          ["good", "fair", "stretch"], "pricey")
        key = (team.get(r.buyer), r.slot)
        short, strong = F.club_needs(cz, r.slot, key[0], rivals)
        kind = [F.player_type(style.loc[i], r.slot) if i in style.index else "" for i in best.id]
        why = [F.why(vz.loc[i], his.loc[i], gets.loc[key], short, strong, r.slot) if i in vz.index and key in gets.index else None
               for i in best.id]
        clubs[r.buyer].append(dict(slot=r.slot, starter=int(P.ix[P.id == r.start_id].iloc[0]), short=short[:2], cover=int(not len(up)),
                                   picks=[[int(i), str(k), t, w] for i, k, t, w in zip(best.ix, price, kind, why)]))
        print(f"{r.buyer:24s}{r.slot:3s} need x{np.exp(r.need_adj):.1f}  now {name[r.start_id]:22s} short of {', '.join(short) or '-'}; "
              f"strong in {', '.join(strong) or '-'} -> " + ("" if len(up) else "cover: ")
              + "; ".join(f"{name[i]} ({k}, {t}, {w})" for i, k, t, w in zip(best.id, price, kind, why)))
    json.dump(dict(test=rep, clubs=clubs, traits={k: [w[0], w[2]] for k, w in F.WORK.items()}, usual_age={b: round(float(usual[b]), 1) for b in clubs if b in usual.index}), open(ROOT / "out/signings.json", "w"))
    print("clubs", len(clubs), "positions", sum(map(len, clubs.values())),
          "without a pick", sum(not n["picks"] for c in clubs.values() for n in c))


if __name__ == "__main__":
    main()
