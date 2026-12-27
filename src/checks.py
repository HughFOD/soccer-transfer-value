"""Checks that stop a wrong number reaching the site, run by refresh.sh.

Three hand checks on 27 Dec 2026 each found more scoring mistakes. They came in a few kinds, and every check here looks
for a kind, not for the players it hit that night:

  python3 src/checks.py inputs    after underlying.py, before the models train (about a minute)
    double     a match event scored more than once for a role: which FotMob stats are sums of others is worked out from
               the data each week, so a total that quietly contains another scored stat is found
    leagues    a FotMob total built from different parts in different leagues
    blanks     stats FotMob did not publish counted as zero
    links      regulars with no FBref or FotMob record, and links whose minutes disagree between the two sites
    roles      players scored in a role they do not play
  python3 src/checks.py outputs   after swap_estimates.py, before the page is built (about three minutes)
    links24    the stats view and the page using different FotMob records for the same player
    blanks24, leagues24   the same checks on the stats view's match table
    peek       does the stats view react to a player's own current value? Values are shaken and it is refitted
    injured    players counted as injured who have played since
    bands      the correction by value band fitted and applied with different band edges
    moves      scores and prices that jumped since the page now live

A STOP means a broken rule or several broken players: the refresh fails and build_page.py leaves docs/index.html alone.
A LOOK is one or a few players: it is listed at the end of the run for a person to read and stops nothing. All lines are
in out/checks_inputs.txt and out/checks_outputs.txt. Reviewed exceptions live in src/checks_reviewed.json, each with its
reason. MOVES_OK=1 lets big moves through, for a change Hugh has approved.
--root DIR checks another copy of the project (used to test the checks on old versions)."""
import hashlib
import json
import os
import pickle
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from unidecode import unidecode

HERE = Path(__file__).resolve().parent
ROOT = Path(sys.argv[sys.argv.index("--root") + 1]).resolve() if "--root" in sys.argv else HERE.parent
RAW, INTERIM, CACHE, OUT = ROOT / "data/raw", ROOT / "data/interim", ROOT / "data/v24_cache", ROOT / "out"
if ROOT != HERE.parent:
    sys.path = [p for p in sys.path if Path(p or ".").resolve() != HERE]
sys.path.insert(0, str(ROOT / "src"))
REVIEWED = json.load(open(HERE / "checks_reviewed.json"))
LEAGUES = {47: "GB1", 87: "ES1", 54: "L1", 55: "IT1", 53: "FR1"}
TACKLES, DUELS = "matchstats.headers.tackles", "duel_won"
# FotMob stats behind each scored stat. A scored stat missing here is a STOP, so the list cannot fall behind the scores.
PARTS = {
    "npxg": ["expected_goals_non_penalty"], "xa": ["expected_assists"], "npg": ["goals"], "shots": ["total_shots"],
    "xgxa": ["expected_goals_non_penalty", "expected_assists"], "xg_per_shot": ["expected_goals_non_penalty", "total_shots"],
    "sot": ["ShotsOnTarget"], "chances": ["chances_created"], "bcc": ["big_chance_created_team_title"],
    "dribbles": ["dribbles_succeeded"], "tackles": [TACKLES], "interceptions": ["interceptions"],
    "recoveries": ["recoveries"], "clearances": ["clearances"], "blocks": ["shot_blocks"], "rating": ["rating_title"],
    "def_contrib": [TACKLES, "interceptions", "clearances", "shot_blocks"], "m_touches_box": ["touches_opp_box"],
    "m_final_third": ["passes_into_final_third"], "m_line_breaking": ["line_breaking_passes"],
    "m_lb_per100": ["line_breaking_passes"], "m_pass_pct": ["accurate_passes"], "m_pass_rel": ["accurate_passes"],
    "m_pass_share": ["accurate_passes"], "m_disp_per100": ["dispossessed"], "m_duel_share": [DUELS],
    "m_duels_other": ["aerials_won", "dribbles_succeeded", "was_fouled"],
    "m_aerial_pct": ["aerials_won"], "m_aerials_won": ["aerials_won"], "m_ground_duel_pct": ["ground_duels_won"],
    "m_gk_prevent_rate": ["goals_prevented"], "m_gk_claims90": ["keeper_high_claim"], "m_gk_sweeps90": ["keeper_sweeper"],
    "m_long_ball_pct": ["long_balls_accurate"],
}
found = []


def report(level, check, text):
    found.append((level, check, text))
    print(f"{level:4s} {check}: {text}", flush=True)


def limit(check, n, stop, text, look=1):
    """STOP at `stop` or more, LOOK at `look` or more, otherwise ok."""
    report("STOP" if n >= stop else "LOOK" if n >= look else "ok", check, text)


def names(d, n=8):
    x = [str(v) for v in d]
    return ", ".join(x[:n]) + (f" and {len(x) - n} more" if len(x) > n else "")


def fm_id(s):
    return s.astype("string").str.replace(r"\.0$", "", regex=True)


def players():
    P = pd.read_csv(INTERIM / "players_b5.csv", low_memory=False, dtype={"id": str})
    return P[P.actual_value_reported.notna()].assign(fm=lambda d: fm_id(d.fm_id)).reset_index(drop=True)


def matches():
    """Every player's league, European and World Cup matches: numbers only (the 'won' half of [won, tried] pairs)."""
    d = json.load(open(RAW / "fotmob_matches.json"))
    m = pd.DataFrame(d["rows"], columns=d["cols"] + d["keys"])
    t = pd.DataFrame([r[:2] for r in d["teams"]], columns=["match_id", "date"]).drop_duplicates("match_id")
    for k in d["keys"]:
        m[k] = pd.to_numeric(m[k].map(lambda v: v[0] if isinstance(v, list) else v), errors="coerce").astype(float)
    m = m.drop_duplicates(["match_id", "player_id"]).merge(t, on="match_id")
    m["fm"] = m.player_id.astype(str)
    return m[m.minutes_played > 0].reset_index(drop=True), d["keys"]


def sums(X):
    """Stats that are exactly the sum of two or more others: {total: [parts]}. X holds whole-number counts."""
    A, out = X.to_numpy(float), {}
    G = A.T @ A + 1e-6 * np.eye(A.shape[1])
    for j, k in enumerate(X):
        o = [i for i in range(A.shape[1]) if i != j and (A[:, i] <= A[:, j]).mean() > 0.98]   # a part never exceeds its total
        if len(o) < 2:
            continue
        b = np.linalg.solve(G[np.ix_(o, o)], G[o, j])
        r = np.where(np.abs(b) > 0.5, np.round(b), 0)
        parts = [X.columns[o[i]] for i in np.flatnonzero(r)]
        busy = A[:, j] > 0
        if len(parts) > 1 and (r >= 0).all() and busy.sum() > 100 and (A[:, o] @ r == A[:, j])[busy].mean() > 0.95:
            out[k] = sorted(parts)
    return out


def totals(m, keys):
    """FotMob stats that are sums of others: {total: parts in any league}, and those made up differently by league."""
    lg = m[m.comp_id.isin(LEAGUES)]
    counts = [k for k in keys if k != "minutes_played" and not (lg[k].dropna() % 1 != 0).any()]
    by_league = {name: sums(lg.loc[lg.comp_id == c, counts].fillna(0)) for c, name in LEAGUES.items()}
    whole = {}
    for s in by_league.values():
        for k, v in s.items():
            whole.setdefault(k, set()).update(v)

    # a total whose parts differ between leagues must not be used as FotMob gives it
    uneven = {}
    for k in sorted(whole):
        makeup = {n: json.dumps(s.get(k)) for n, s in by_league.items()}
        usual = max(makeup.values(), key=list(makeup.values()).count)
        odd = [n for n, v in makeup.items() if v != usual]
        if odd:
            uneven[k] = {"odd": odd, "usual": json.loads(usual) or []}
    return whole, uneven


def check_double(m, keys):
    import underlying as U
    try:
        import page_role
        role_keys = page_role.ROLE_KEYS
    except ImportError:          # versions before 27 Dec 2026
        role_keys = U.ROLE_KEYS
    whole, uneven = totals(m, keys)

    def events(k, seen=()):
        return {k} if k not in whole or k in seen else set().union(*(events(p, (*seen, k)) for p in whole[k]))

    new, known = [], [(a["role"], a["event"], sorted(a["stats"])) for a in REVIEWED["double"]]
    for role, ks in role_keys.items():
        ks = list(ks) + [k for k in U.DEF_KEYS if role in U.DEF_SHARE]
        unknown = [k for k in ks if k not in PARTS]
        if unknown:
            report("STOP", "double", f"{role} is scored on {names(unknown)}, which checks.py cannot trace to FotMob stats (add to PARTS)")
        used = {}
        for k in ks:
            for e in set().union(*(events(p) for p in PARTS.get(k, []))):
                used.setdefault(e, []).append(k)
        new += [f"{role}: {e} counts in {' + '.join(k)}" for e, k in used.items() if len(k) > 1 and (role, e, sorted(k)) not in known]
    limit("double", len(new), 1, "; ".join(sorted(new)) if new else "no match event is scored twice for any role, apart from the reviewed ones")
    return whole, uneven


def nearer_wrong(site, role, league, right, wrong):
    """Does the site's rate follow the right recount or the faulty one? right and wrong are (total, matches) per player.
    The site shrinks rates toward the role's average and converts between leagues, so both recounts are first put on the
    site's scale, fitted on the players for whom they agree. Returns the share of affected players nearer the wrong one,
    and how many are affected (the two differ by 20% or more)."""
    d = pd.DataFrame({"site": site, "role": role, "league": league, "rt": right[0], "rn": right[1], "wt": wrong[0], "wn": wrong[1]})
    d = d[(d.site > 0) & (d.rn >= 2) & (d.role != "GK")]
    rate = lambda t, n, k: (t + k * (t / n).groupby(d.role).transform("median")) / (n + k)
    same = (d.rt / d.rn / (d.wt / d.wn) - 1).abs() < 0.03
    if same.sum() < 50:
        return 0.0, 0
    best = None
    for k in (0, 1, 2, 3, 4, 6, 8, 10, 15, 20, 25):
        e = np.log(d.site / rate(d.rt, d.rn, k).clip(lower=1e-9))
        c = e[same].groupby(d.league).median()
        miss = (e - d.league.map(c).fillna(e[same].median()))[same].abs().median()
        if best is None or miss < best[0]:
            best = (miss, k, d.league.map(c).fillna(e[same].median()))
    _, k, c = best
    r, w = [np.log(rate(d[t], d[n], k).clip(lower=1e-9)) + c for t, n in (("rt", "rn"), ("wt", "wn"))]
    hit = (r - w).abs() > np.log(1.2)
    s = np.log(d.site)
    return float(((s - w).abs() < (s - r).abs())[hit].mean()) if hit.any() else 0.0, int(hit.sum())


def patchy(m, cols, minutes="minutes_played"):
    """Match stats FotMob did not record in every match: whole teams have none, though recorded teams always have plenty."""
    team = m.groupby(["match_id", "team_id"])[cols].sum(min_count=1)
    return [c for c in cols if team[c].notna().any() and team[c].isna().mean() > 0.01 and (team[c].dropna() > 0).mean() > 0.99
            and team[c].median() >= 5]


def check_blanks_and_leagues(m, keys, P, uneven, whole):
    import matchstats as ms
    import underlying as U
    F = pd.read_csv(INTERIM / "underlying_b5.csv", low_memory=False, dtype={"id": str}).set_index("id")
    who = P[P.fm.notna()].drop_duplicates("fm").set_index("fm")
    role = pd.read_csv(INTERIM / "roles.csv", dtype={"id": str}).set_index("id").role
    lg = m[m.comp_id.isin(LEAGUES) & m.fm.isin(who.index)].copy()
    lg["id"], lg["n90"] = lg.fm.map(who.id), lg.minutes_played / 90
    main = lg.groupby(["id", "comp_id"]).n90.sum().reset_index().sort_values("n90").groupby("id").comp_id.last().map(LEAGUES)
    now = lg.season.max()
    lg["w"] = np.where(lg.season == now, 1.0, 0.6)       # the weights matchstats.py uses
    faults, zero = [], []

    def judge(kind, col, right, wrong):
        share, n = nearer_wrong(F[col], role, main, right, wrong)
        kind.append((share, n, col))

    # 1. match-by-match stats: matches FotMob did not record must be left out, not counted as zero
    holes = patchy(lg, [k for k in keys if k in set(ms.PER90.values())])
    by = lambda x: x.groupby(lg.id).sum()
    for name, key in ms.PER90.items():
        if key in holes and "u_m_" + name in F:
            seen = lg[key].notna().groupby([lg.match_id, lg.team_id]).transform("any")
            tot = by(lg.w * lg[key].fillna(0))
            judge(zero, "u_m_" + name, (tot, by(lg.w * lg.n90 * seen)), (tot, by(lg.w * lg.n90)))
            if key == "line_breaking_passes" and "u_m_lb_per100" in F:
                hundred = lg.w * lg.accurate_passes.fillna(0) / 100
                judge(zero, "u_m_lb_per100", (tot, by(hundred * seen)), (tot, by(hundred)))

    # 2. season lists: which stats are left blank for players who did have them (by last season's match records)
    lists = {}
    for f in ("fotmob_hist.json", "fotmob_2026.json"):
        lists.update({k: v["players"] for k, v in json.load(open(RAW / f)).items() if k.split("|")[0] in U.FM_LEAGUE and "/" in k})
    rows = [(i, k.split("|")[1], p.get("min") or 0, *(p.get(s) for s in U.FM_BASE)) for k, v in lists.items() for i, p in v.items() if i in who.index]
    S = pd.DataFrame(rows, columns=["fm", "season", "min", *U.FM_BASE]).query("min > 0")
    S["id"], S["w"], S["n90"] = S.fm.map(who.id), S.season.str[-2:].map(U.W_SEASON), S["min"] / 90
    same = {"expected_goals": "expected_goals", "expected_assists": "expected_assists", "total_scoring_att": "total_shots",
            "ontarget_scoring_att": "ShotsOnTarget", "total_att_assist": "chances_created", "won_contest": "dribbles_succeeded",
            "accurate_pass": "accurate_passes", "total_tackle": TACKLES, "interception": "interceptions",
            "effective_clearance": "clearances", "outfielder_block": "shot_blocks", "ball_recovery": "recoveries"}
    held = [k for k in same if k in U.PER90]
    published = S[held].notna().any(axis=1)              # a blank next to published ones is a real zero
    done = lg[lg.season != now].groupby(["id", "season"])[list(same.values())].sum()
    cur = lg[lg.season == now]
    for key, mkey in same.items():
        col = "u_" + U.FM_BASE[key]
        blank = S[key].isna()
        truth = pd.Series([done[mkey].get(k, np.nan) for k in zip(S.id, S.season)], index=S.index)
        had = (truth[blank & ~published & truth.notna()] > (0.05 if mkey.startswith("expected") else 0)).mean()
        if col not in F or not had > 0.3:                # blank mostly means none: a real zero
            continue
        past = S[S.season != now]
        v = past[key].fillna(0) * (past.n90 if key in U.PER90 else 1)
        c = lambda x: x.groupby(past.id).sum()
        t27, n27 = cur.groupby("id")[mkey].sum(), cur.groupby("id").n90.sum()
        tot = c(past.w * v).add(t27, fill_value=0)
        judge(zero, col, (tot, c(past.w * past.n90 * (past[key].notna() | published[past.index])).add(n27, fill_value=0)), (tot, c(past.w * past.n90).add(n27, fill_value=0)))
    bad = [f"{c} ({n} players)" for s, n, c in zero if n >= 15 and s >= 0.5]
    limit("blanks", len(bad), 1, "counted as zero where FotMob published nothing: " + "; ".join(bad) if bad else
          f"{len(zero)} stats with unpublished numbers, none counted as zero")

    # 3. totals FotMob builds differently by league: whatever the site makes from one must follow the plain parts
    rates = F[[c for c in F if c.startswith("u_") and F[c].notna().sum() > 500]]
    for total, how in uneven.items():
        tot, n = by(lg.w * lg[total].fillna(0)), by(lg.w * lg.n90)
        plain = by(lg.w * lg[how["usual"]].fillna(0).sum(axis=1)) if how["usual"] else tot * np.nan
        like = rates[n.reindex(rates.index) >= 5].corrwith((tot / n).reindex(rates.index), method="spearman")
        for col in like.index[like > 0.9]:
            judge(faults, col, (plain, n), (tot, n))
    bad = [f"{c} ({k} players affected)" for s, k, c in faults if k >= 15 and s >= 0.5 and c not in REVIEWED["leagues"]]
    odd = "; ".join(f"{t} differs in {names(h['odd'])}" for t, h in uneven.items()) or "no FotMob total differs between leagues"
    limit("leagues", len(bad), 1, f"{odd}. " + ("Used as it is in " + "; ".join(bad) if bad else "The site does not use it as it is"))



def second_ids(P):
    """FBref ids nobody is linked to that carry a linked player's exact name (either site's spelling), one of his clubs and no different birth year."""
    from fbref_ids import SAME
    rows = []
    for f in ("fbref_2026.json", "fbref_big5_2026.json", "fbref_deep.json", "fbref_other_2026.json"):
        if not (RAW / f).exists():
            continue
        for t in json.load(open(RAW / f)).values():
            if isinstance(t, dict) and "rows" in t and "player" in t.get("cols", []):
                d = pd.DataFrame([r[:len(t["cols"])] for r in t["rows"]], columns=t["cols"][:len(t["rows"][0])])
                rows.append(pd.DataFrame({"p": d.player, "team": d.team, "born": d.birth_year if "birth_year" in d else None}))
    A = pd.concat(rows).drop_duplicates()
    A[["fb_name", "fbref_id"]] = A.p.str.split("|", n=1, expand=True)
    A["key"] = A.fb_name.map(lambda s: unidecode(str(s)).lower().strip())
    A["born"] = pd.to_numeric(A.born, errors="coerce")
    A = A[A.fbref_id.fillna("") != ""]
    A["fbref_id"] = A.fbref_id.replace(SAME)
    mine = A.merge(P[["name", "fbref_id"]].dropna(), on="fbref_id")
    mine = pd.concat([mine, mine.assign(key=mine.name.map(lambda s: unidecode(s).lower().strip()))])   # and Transfermarkt's spelling
    other = A[~A.fbref_id.isin(P.fbref_id)].rename(columns={"fbref_id": "other", "born": "born2"})[["key", "team", "other", "born2"]]
    J = mine.merge(other, on=["key", "team"])
    clash = J.groupby(["fbref_id", "other"]).apply(lambda g: g.born.notna().any() and g.born2.notna().any() and g.born.max() != g.born2.max())
    J = J.drop_duplicates(["fbref_id", "other"]).set_index(["fbref_id", "other"])
    return J[~clash.reindex(J.index).astype(bool)].reset_index() if len(J) else J.reset_index()


def check_links(m, P):
    import underlying as U
    fb = U.fb_tables()
    fb["season"] = "20" + (fb.season.astype(int) - 1).astype(str) + "/20" + fb.season.astype(str)
    fb = fb.set_index(["fbref_id", "season"])
    lg = m[m.comp_id.isin(LEAGUES)]
    mins = lg.groupby(["fm", "season"]).minutes_played.sum()
    seasons = sorted(lg.season.unique())
    rows = []
    for r in P.itertuples():
        for s in seasons:
            rows.append((r.id, r.name, r.club, s, r.fbref_id, r.fm, fb.minutes.get((r.fbref_id, s), 0), mins.get((r.fm, s), 0)))
    J = pd.DataFrame(rows, columns=["id", "name", "club", "season", "fbref_id", "fm", "fb_min", "fm_min"]).fillna({"fb_min": 0, "fm_min": 0})
    tot = J.groupby("id").agg(name=("name", "first"), club=("club", "first"), fbref_id=("fbref_id", "first"), fm=("fm", "first"), fb_min=("fb_min", "sum"), fm_min=("fm_min", "sum"))
    known = REVIEWED["links"]
    tot = tot[~tot.index.isin(known)]
    who = lambda d: names(d.name + " (" + d.club.astype(str) + ")")
    a = tot[tot.fbref_id.isna() & (tot.fm_min >= 450)].sort_values("fm_min", ascending=False)
    limit("links", len(a), 6, f"{len(a)} regulars have no FBref record, so the forecast thinks they have not played" + (": " + who(a) if len(a) else ""))
    a = tot[tot.fm.isna() & (tot.fb_min >= 450)].sort_values("fb_min", ascending=False)
    limit("links", len(a), 6, f"{len(a)} regulars have no FotMob record, so they have no role score" + (": " + who(a) if len(a) else ""))
    # linked to somebody else: both sites count the same league matches, so minutes in a season must agree
    J = J[J.fbref_id.notna() & J.fm.notna() & ~J.id.isin(known)]
    off = J[(J[["fb_min", "fm_min"]].max(axis=1) >= 450) & (J[["fb_min", "fm_min"]].min(axis=1) < 0.7 * J[["fb_min", "fm_min"]].max(axis=1))]
    limit("links", off.id.nunique(), 6, f"{off.id.nunique()} players whose FBref and FotMob minutes disagree by 30% or more, so one link may be the wrong man"
          + (": " + names(f"{r.name} {r.season[2:4]}-{r.season[-2:]} ({r.fb_min:.0f} against {r.fm_min:.0f})" for r in off.drop(columns='name').assign(name=off.name).itertuples(index=False)) if len(off) else ""))
    for c, site in (("fm", "FotMob"), ("fbref_id", "FBref")):
        d = P[P[c].notna() & P[c].duplicated(keep=False)]
        limit("links", len(d), 6, f"{len(d)} players share a {site} record with someone else" + (": " + names(d.name) if len(d) else ""))
    twins = second_ids(P)
    limit("links", len(twins), 6, f"{len(twins)} players have a second FBref id that src/fbref_ids.json doesn't join, so part of their record is missing"
          + (": " + names(f"{r.name} ({r.fbref_id}, also {r.other})" for r in twins.itertuples()) if len(twins) else ""))
    # regulars at these clubs nobody is linked to, where the club also has a player without a record
    last = lg.sort_values("date").groupby("fm").team_id.last()
    team_of = P.fm.map(last).groupby(P.club).agg(lambda s: s.mode().iloc[0] if s.notna().any() else np.nan)
    free = mins.xs(seasons[-1], level="season").loc[lambda s: s >= 450]
    free = free[~free.index.isin(P.fm)]
    lonely = P[P.fm.isna() & ~P.id.isin(known)]
    pairs = [(r.name, r.club, i) for r in lonely.itertuples() for i in free.index if last[i] == team_of.get(r.club)]
    n = len({x[0] for x in pairs})
    report("LOOK" if n else "ok", "links", f"{n} unlinked players at a club where FotMob has a regular nobody is linked to" + (": " + names(f"{a} ({b}, FotMob {c})" for a, b, c in pairs) if n else ""))


def check_roles(m, P):
    """A player with 900+ league minutes should have spent a fair part of them where the role he is scored in plays."""
    import roles as R
    lg = m[m.comp_id.isin(LEAGUES)].copy()
    lg["slot"] = lg.position_id.map(R.slot)
    g = lg[lg.slot.notna()].groupby(["fm", "slot"]).minutes_played.sum().unstack(fill_value=0)
    g = g[g.sum(axis=1) >= 900]
    role = pd.read_csv(INTERIM / "roles.csv", dtype={"id": str}).set_index("id").role
    d = P[P.fm.isin(g.index) & ~P.id.isin(REVIEWED["roles"])]
    d = d.assign(role=d.id.map(role), plays=d.fm.map(g.idxmax(axis=1)))
    fits = {"GK": ["GK"], "CB": ["CB", "FB"], "FB": ["FB", "W", "CB"], "DM": ["MID"], "CM": ["MID", "AM"],
            "AM": ["AM", "MID", "W", "CF"], "W": ["W", "FB", "AM", "CF"], "CF": ["CF", "AM", "W"]}
    share = g.div(g.sum(axis=1), axis=0)
    d["there"] = [share.loc[f, [x for x in fits[r] if x in share]].sum() for f, r in zip(d.fm, d.role)]
    bad = d[d.there < 0.4].sort_values("there")
    limit("roles", len(bad), 10, f"{len(bad)} players are scored in a role they play less than 40% of the time"
          + (": " + names(f"{r.name} (scored {r.role}, mostly plays {r.plays})" for r in bad.itertuples()) if len(bad) else ""))



def check_stats_view_tables(m, keys, P):
    link = pd.read_csv(CACHE / "link.csv", dtype=str).drop_duplicates("tm_id").set_index("tm_id").fm_id
    d = P[P.fm.notna()].assign(sv=lambda x: x.id.map(link))
    d = d[d.sv.isna() | (d.sv != d.fm)]
    limit("links24", len(d), 6, f"{len(d)} players have a FotMob record on the page that the stats view misses or swaps for another"
          + (": " + names(d.sort_values("actual_value_reported", ascending=False).name) if len(d) else ""))
    # every column of the stats view's match table that FotMob did not record everywhere must say where it is missing
    T = pd.read_pickle(CACHE / "fm_rows.pkl")
    size = {k: float(m[k].sum()) for k in patchy(m, [k for k in keys if k != "minutes_played"])}
    cols = {c: k for c in T.select_dtypes("number") for k, v in size.items() if v > 0 and abs(T[c].sum() / v - 1) < 0.005}
    bad = [f"{c} ({k})" for c, k in cols.items() if c + "_min" not in T]
    limit("blanks24", len(bad), 1, "the stats view counts as zero where FotMob recorded nothing: " + "; ".join(bad) if bad else
          "the stats view leaves out matches FotMob did not record")
    return T


def check_uneven_tables(T, m, uneven):
    """The stats view must not use a total that FotMob builds differently by league."""
    bad = []
    for total, how in uneven.items():
        raw, plain = m[total].sum(), m[how["usual"]].sum().sum()
        bad += [f"{c} ({total})" for c in T.select_dtypes("number") if abs(T[c].sum() / raw - 1) < 0.002 < abs(raw / plain - 1)]
    limit("leagues24", len(bad), 1, "the stats view uses a total that differs between leagues: " + "; ".join(bad) if bad else
          "the stats view uses no total that differs between leagues")


def check_peek():
    """Shake every player's own current value up or down by a half, rebuild today's stats view in a scratch folder and
    see whether prices follow the shake. They should not: the stats view is meant to be blind to it. Any route counts,
    whether through the training rows or through a feature."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        shutil.copytree(ROOT / "src", tmp / "src")
        (tmp / "data").mkdir()
        (tmp / "data/raw").symlink_to(RAW)
        (tmp / "data/interim").symlink_to(INTERIM)
        shutil.copytree(CACHE, tmp / "data/v24_cache")
        tm = pickle.load(open(CACHE / "tm.pkl", "rb"))
        mvh = tm["mvh"].sort_values(["id", "date"]).copy()
        last = mvh.groupby("id").tail(1).index
        last = last[mvh.loc[last, "id"].isin(tm["current"].id)]
        # its own seed: s10 splits players with seeds 0-2, and the same seed would tie the shake to the split
        shake = pd.Series(np.random.default_rng(20261227).choice([-1.0, 1.0], len(last)) * np.log(1.5), index=mvh.loc[last, "id"].to_numpy())
        mvh["v"] = mvh.v.astype(float)
        mvh.loc[last, "v"] *= np.exp(shake.to_numpy())
        tm["mvh"] = mvh
        pickle.dump(tm, open(tmp / "data/v24_cache/tm.pkl", "wb"))
        as_of = json.load(open(CACHE / "forecast_report.json"))["as_of"]
        env = {**os.environ, "AS_OF": as_of}
        for step in (["s04_features.py", "targets", "forecast"], ["s10_stats_today.py"]):
            r = subprocess.run([sys.executable, *step], cwd=tmp / "src/v24", env=env, capture_output=True, text=True)
            if r.returncode:
                return report("STOP", "peek", f"could not run the test ({step[0]}): {r.stderr.strip().splitlines()[-1:]}")
        new = pd.read_csv(tmp / "data/v24_cache/stats_today.csv", dtype={"id": str}).set_index("id").stats_lv
    old = pd.read_csv(CACHE / "stats_today.csv", dtype={"id": str}).set_index("id").stats_lv
    d = pd.DataFrame({"move": new - old, "shake": shake}).dropna()
    follow = d.move.cov(d["shake"]) / d["shake"].var()
    noise = d.move.std() / d["shake"].std() / len(d) ** 0.5
    limit("peek", int(follow > max(0.02, 4 * noise)), 1,
          f"when a player's Transfermarkt value moves, his stats view price follows {100 * follow:.1f}% of the way (should be 0, give or take {200 * noise:.1f})")


def check_headline_table():
    """The headline model learns the change since the previous value. One input that nearly gives that change away is
    the answer in disguise."""
    D = pd.read_csv(INTERIM / "players_b5_pit.csv", low_memory=False)
    y = np.log(D.market_value_eur / D.prev_val)
    X = D.select_dtypes("number")
    X = X.drop(columns=[c for c in X if c.startswith("fc_") or c in ("market_value_eur", "log_mv", "actual_value_reported")])   # the answer itself
    c = X.corrwith(y, method="spearman").abs().dropna().sort_values()
    bad = c[c > 0.7]
    limit("peek", len(bad), 1, "inputs that give the answer away: " + names(f"{k} ({v:.2f})" for k, v in bad.items()) if len(bad) else
          f"no single input gives the headline model the answer (closest: {c.index[-1]}, {c.iloc[-1]:.2f} on a scale to 1)")


def check_injured(m, P):
    import extras
    last = pd.to_datetime(m.groupby("fm").date.max()).dt.date
    D = pd.read_csv(INTERIM / "players_b5_fc.csv", low_memory=False, dtype={"id": str}, usecols=["id", "injured_now"])
    D = D.drop_duplicates("id").set_index("id").injured_now       # today's rows, which the forecast uses
    bad = []
    for r in P[P.id.map(D).fillna(0) > 0].itertuples():
        starts = [extras._d(i[2]) for i in extras.extra()["players"].get(r.id, {}).get("inj", []) if len(i) >= 6 and extras._d(i[3]) is None]
        starts = [d for d in starts if d]
        if starts and r.fm in last.index and last[r.fm] > max(starts):
            bad.append(r.name)
    limit("injured", len(bad), 10, f"{len(bad)} players count as injured although they have played since" + (": " + names(bad) if bad else ""))


def check_bands(site):
    """The correction by value band, worked out again here with one rule for both halves: whole euros, lower edge included."""
    edges, labels = [0, 2e6, 5e6, 15e6, 40e6, 1e13], ["<2m", "2-5m", "5-15m", "15-40m", "40m+"]
    band = lambda v: labels[int(np.searchsorted(edges, round(float(v)), side="right") - 1)]
    O = pd.read_pickle(CACHE / "oof_detail.pkl")
    off = (O.stats_lv - O.y).groupby(np.exp(O.y).map(band)).median()
    st = pd.read_csv(CACHE / "stats_today.csv", dtype={"id": str}).set_index("id").stats_lv
    bad = []
    for p in site["players"]:
        want = 100 * (np.exp(st[str(p["id"])] - np.log(p["market_value_eur"]) - off[band(p["market_value_eur"])]) - 1)
        if p["sv_gap"] is not None and abs(p["sv_gap"] - want) > 3:
            bad.append((abs(p["sv_gap"] - want), p["name"]))
    limit("bands", len(bad), 1, f"{len(bad)} players' gaps to Transfermarkt use another value band's correction"
          + (": " + names(n for _, n in sorted(bad, reverse=True)) if bad else ""))


def page_players(page):
    h = page.read_text()
    d, _ = json.JSONDecoder().raw_decode(h[h.index('"players":{"cols":') + 10:])
    return pd.DataFrame(d["rows"], columns=d["cols"])


def check_moves(site):
    """Compare with the page now live. A normal week moves prices by a few percent; a broken link or stat shows as a few
    players jumping, a broken rule as many."""
    new, old = pd.DataFrame(site["players"]), page_players(ROOT / "docs/index.html")
    key = ["name", "position"]
    J = old.drop_duplicates(key, keep=False).merge(new.drop_duplicates(key, keep=False), on=key, suffixes=("_old", "_new"))
    num = lambda c: pd.to_numeric(J[c], errors="coerce")
    same = num("market_value_eur_old") == num("market_value_eur_new")
    n = len(J)
    for what, c, big, stop in (("role scores", "role_score", 0.10, 0.05), ("headline forecasts", "pred_full", 0.15, 0.05),
                               ("stats view prices", "pred_stats", 0.35, 0.05), ("likely fees", "fee_mid", 0.15, 0.05)):
        a, b = num(c + "_old"), num(c + "_new")
        move = (b - a) if c == "role_score" else np.log(b / a)
        hit = J.assign(move=move)[(move.abs() >= big) & same]
        hit = hit.reindex(hit.move.abs().sort_values(ascending=False).index)
        show = (lambda r: f"{r.name_} {100 * r.old:.0f} to {100 * r.new:.0f}") if c == "role_score" else (lambda r: f"{r.name_} €{r.old / 1e6:.1f}m to €{r.new / 1e6:.1f}m")
        text = names(show(r) for r in hit.assign(name_=hit.name, old=a[hit.index], new=b[hit.index]).itertuples())
        unit = f"{100 * big:.0f} points" if c == "role_score" else f"{100 * big:.0f}%"
        limit("moves", len(hit), n + 1 if os.environ.get("MOVES_OK") == "1" else int(stop * n), f"{len(hit)} of {n} {what} moved about {unit} or more since the live page" + (f": {text}" if text else ""))
        lost = J[a.notna() & b.isna()]
        limit("moves", len(lost), 10, f"{len(lost)} {what} went blank" + (": " + names(lost.name) if len(lost) else ""))



def finish(stage):
    stops = [f for f in found if f[0] == "STOP"]
    lines = [f"{lv} {c}: {t}" for lv, c, t in found]
    OUT.mkdir(exist_ok=True)
    (OUT / f"checks_{stage}.txt").write_text("\n".join(lines) + "\n")
    looks = sum(f[0] == "LOOK" for f in found)
    print(f"{stage} checks: {len(stops)} stop, {looks} to look at, {len(found) - len(stops) - looks} ok")
    if stops:
        print(f"CHECKS FAILED ({stage}). Do not publish. Tell Hugh what the STOP lines say.")
        sys.exit(1)


def passed_mark():
    """What build_page.py looks for: the checks passed on exactly this site_data.json."""
    return hashlib.sha256((OUT / "site_data.json").read_bytes()).hexdigest()


def main(stage):
    m, keys = matches()
    P = players()
    if stage == "inputs":
        whole, uneven = check_double(m, keys)
        check_blanks_and_leagues(m, keys, P, uneven, whole)
        check_links(m, P)
        check_roles(m, P)
        return finish(stage)
    mark = OUT / "checks_passed"
    mark.unlink(missing_ok=True)
    whole, uneven = totals(m, keys)
    site = json.load(open(OUT / "site_data.json"))
    T = check_stats_view_tables(m, keys, P)
    check_uneven_tables(T, m, uneven)
    check_headline_table()
    check_injured(m, P)
    check_bands(site)
    check_moves(site)
    check_peek()
    finish(stage)
    mark.write_text(passed_mark())


if __name__ == "__main__":
    main(sys.argv[1])
