"""Deep underlying-metric features (v20) for every player in data/interim/players_b5.csv.

Sources (all free):
  FotMob, 5 leagues, 2022-23 .. 2026-27 (the main source): xG, xA, xG on target, shots, chances created, big
  chances, dribbles, passes, long balls, tackles, interceptions, clearances, blocks, recoveries, high
  turnovers, penalties won, ratings, goalkeepers' goals prevented, team xG for/against and possession.
  FBref Big-5, 2023-24 .. 2026-27: minutes, goals, non-penalty goals, penalties taken. (FBref's passing, GCA,
  possession and defense tables were scraped too, but their advanced columns are now blank - FBref lost that
  data - so they are not used.)

Features (one row per Transfermarkt id), written to data/interim/underlying_b5.csv:
  u_<metric>      multi-season per-90 rate (weights: this season 1.0, then 0.75, 0.5, 0.3 by minutes), attacking
                  output converted to Premier League terms with league factors learned from players who moved,
                  shrunk toward the role average with a 6-match pseudo-sample
  p_<metric>      percentile of that rate within the player's role (GK, CB, FB, DM, CM, AM, W, CF)
  role_score      mean percentile of the metrics that matter for the role
  trend_*         slope of the role's key output per season (minutes-weighted) and this season vs the pooled past
  age_curve       expected change in that output next season at his age, learned from consecutive seasons
  team_xg/xga     team xG for/against per match (this season + last), involvement = player's xG+xA share
  proj_xgxa90     two-step model: next season's xG+xA per 90 predicted from everything above
"""
import json, os
import re
from pathlib import Path

import numpy as np
import pandas as pd

from fbref_ids import one_id

ROOT = Path(__file__).resolve().parents[1]
RAW, INTERIM = ROOT / "data/raw", ROOT / "data/interim"
SEASONS = ["24", "25", "26", "27"]                       # FBref season keys (2023-24 .. 2026-27)
FM_SEASON = {"23": "2022/2023", "24": "2023/2024", "25": "2024/2025", "26": "2025/2026", "27": "2026/2027"}
W_SEASON = {"27": 1.0, "26": 0.75, "25": 0.5, "24": 0.3, "23": 0.2}
K = 6.0
ROLE = {"Goalkeeper": "GK", "Centre-Back": "CB", "Left-Back": "FB", "Right-Back": "FB", "Defensive Midfield": "DM",
        "Central Midfield": "CM", "Left Midfield": "CM", "Right Midfield": "CM", "Midfielder": "CM",
        "Attacking Midfield": "AM", "Second Striker": "AM", "Left Winger": "W", "Right Winger": "W", "Centre-Forward": "CF"}
FB_LEAGUE = {"eng Premier League": "GB1", "es La Liga": "ES1", "de Bundesliga": "L1", "it Serie A": "IT1", "fr Ligue 1": "FR1"}
FM_LEAGUE = {"premier_league": "GB1", "la_liga": "ES1", "bundesliga": "L1", "serie_a": "IT1", "ligue_1": "FR1"}

# metric -> (source table, column); all season totals
FB_METRICS = {"minutes": ("standard", "minutes"), "goals": ("standard", "goals"), "npg": ("standard", "goals_pens"),
              "pens_att": ("standard", "pens_att")}
# FotMob player keys (season files) -> our names; PER90 ones are published as per-90 and turned into totals
FM_BASE = {"expected_goals": "xg", "expected_assists": "xa", "total_scoring_att": "shots", "ontarget_scoring_att": "sot",
           "big_chance_created": "bcc", "total_att_assist": "chances", "won_contest": "dribbles", "accurate_pass": "passes",
           "accurate_long_balls": "long_balls", "big_chance_missed": "bcm", "total_tackle": "tackles", "interception": "interceptions",
           "effective_clearance": "clearances", "outfielder_block": "blocks", "ball_recovery": "recoveries",
           "defensive_contributions": "def_contrib", "poss_won_att_3rd": "press_wins"}
PER90 = {"total_scoring_att", "ontarget_scoring_att", "won_contest", "accurate_pass", "accurate_long_balls", "total_tackle",
         "interception", "effective_clearance", "outfielder_block", "ball_recovery", "defensive_contributions", "poss_won_att_3rd"}
FM_DEEP = {"xgot": "expected_goalsontarget", "pen_won": "penalty_won", "fm_goals_prevented": "_goals_prevented"}
FM_METRICS = list(FM_BASE.values()) + list(FM_DEEP)
# per-90 rates the model sees, and which are "attacking output" (converted between leagues)
RATES = ["npxg", "xa", "xgot_minus_xg", "npg", "shots", "sot", "chances", "bcc", "dribbles", "pen_won", "passes", "long_balls",
         "tackles", "interceptions", "clearances", "blocks", "recoveries", "def_contrib", "press_wins"]
ATTACK = {"npxg", "xa", "npg", "shots", "sot", "chances", "bcc"}
RATIOS = {"xg_per_shot": ("npxg", "np_shots", 0.10, 8)}   # v23 panel: non-penalty (penalties inflated it)   # numerator, denominator, prior, pseudo-count
ROLE_KEYS = {   # what each role is judged on (percentiles averaged into role_score); m_ = match-by-match FotMob data
    "CF": ["npxg", "xg_per_shot", "xa", "m_touches_box", "shots", "npg"],
    "W": ["npxg", "xa", "chances", "dribbles", "m_touches_box", "bcc", "rating"],
    "AM": ["xa", "bcc", "npxg", "dribbles", "m_line_breaking", "m_final_third", "chances", "m_touches_box", "sot"],
    "CM": ["m_line_breaking", "m_final_third", "xa", "npxg", "m_touches_box", "recoveries", "def_contrib", "m_pass_pct"],
    "DM": ["tackles", "interceptions", "recoveries", "m_line_breaking", "m_lb_per100", "m_pass_rel", "m_pass_share", "m_disp_per100", "m_duel_share", "rating"],
    "FB": ["xgxa", "chances", "m_touches_box", "m_final_third", "recoveries", "tackles", "interceptions", "m_pass_pct"],
    "CB": ["m_aerial_pct", "m_aerials_won", "m_duel_share", "recoveries", "clearances", "m_pass_pct", "m_pass_share", "m_line_breaking"],
    "GK": ["m_gk_prevent_rate", "m_gk_claims90", "m_gk_sweeps90", "m_long_ball_pct"],
}
# v23 panel: weights per role key (default 1). Strikers: npxG double, goals and shot volume half; finishing
# (xGOT - xG, split-half r ~0) and aerial % (no value signal) dropped. Wingers: match rating added at weight 2.
ROLE_W = {"CF": {"npxg": 2, "npg": 0.5, "shots": 0.5}, "W": {"rating": 2},
          "GK": {"m_gk_prevent_rate": 25, "m_gk_claims90": 20, "m_gk_sweeps90": 20, "m_long_ball_pct": 35}}
# Attacking midfielders: core (xA, big chances, npxG, dribbles) plus the better of a playmaker part (line-breaking,
# final third, chances) or a box part (touches in box, shots on target), weight 4 : 2 (AM expert, +0.055 value tracking)
AM_CORE, AM_PLAY, AM_BOX = ["xa", "bcc", "npxg", "dribbles"], ["m_line_breaking", "m_final_third", "chances"], ["m_touches_box", "sot"]
# Winning the ball back in the page's role score. CM, DM, FB and CB keys already hold defending (25% to about 60%);
# these three roles had none. Display only: kept out of underlying_b5.csv, because every column there is a model input.
# Left out: press_wins (published for 2026-27 only) and m_duel_share (for attackers, mostly dribbles and fouls won).
DEF_KEYS = ["tackles", "interceptions", "recoveries"]
DEF_SHARE = {"CF": 0.10, "W": 0.15, "AM": 0.20}
LOWER_IS_BETTER = {"m_dribbled_past", "m_dispossessed", "m_errors", "m_disp_per100"}
OUTPUT = "xgxa90"   # the composite used for trends, ageing curves and the projection (npxG + xA per 90)


def page_role_score(role_score, roles, defending):
    """Role score shown on the page: DEF_SHARE of the defending percentile, the rest the usual score."""
    share = roles.map(DEF_SHARE)
    return ((1 - share) * role_score + share * defending).fillna(role_score)


def page_defending(long, role_of, k_m):
    """For DEF_SHARE roles: per-90 rates (u_) and role percentiles (p_) of DEF_KEYS, and p_defending, their mean. FotMob leaves these stats out for players with
    few minutes in a season; those minutes are left out here instead of counting as zero tackles."""
    n = long.w * long.n90 * long["def_cov"].fillna(0)
    total_n = n.groupby(long.id).sum()
    roles = pd.Series(role_of).reindex(total_n.index)
    out = {}
    for m in DEF_KEYS:
        tot = (long.w * long[m].fillna(0)).groupby(long.id).sum()
        prior = roles.map((tot / total_n.replace(0, np.nan)).groupby(roles).median())
        rate = ((tot + k_m[m] * prior) / (total_n + k_m[m])).where(total_n >= 5)
        out["u_" + m], out["p_" + m] = rate, rate.groupby(roles).rank(pct=True)
    out = pd.DataFrame(out)
    out["p_defending"] = out[["p_" + m for m in DEF_KEYS]].mean(axis=1, skipna=False)
    return out[roles.isin(list(DEF_SHARE))]


def num(x):
    try:
        return float(str(x).replace(",", ""))
    except Exception:
        return np.nan


def fb_tables():
    """Per FBref id and season: summed totals of FB_METRICS, team, league."""
    srcs = {}
    for f in ["fbref_2026.json", "fbref_big5_2026.json", "fbref_deep.json"]:
        p = RAW / f
        if p.exists():
            srcs.update({k: v for k, v in json.load(open(p)).items() if isinstance(v, dict) and "rows" in v})
    srcs.setdefault("b526_standard", srcs.get("b5_standard")); srcs.setdefault("b526_shooting", srcs.get("b5_shooting"))
    out = []
    for s in SEASONS:
        merged = None
        for kind in sorted({t for t, _ in FB_METRICS.values()}):
            t = srcs.get(f"b5{s}_{kind}")
            if t is None:
                continue
            df = pd.DataFrame([r[:len(t["cols"])] for r in t["rows"]], columns=t["cols"][:len(t["rows"][0])])
            df["fbref_id"] = one_id(df["player"].str.split("|").str[1])
            cols = {m: c for m, (tk, c) in FB_METRICS.items() if tk == kind and c in df}
            keep = df[["fbref_id"] + list(cols.values())].copy()
            for c in cols.values():
                keep[c] = keep[c].map(num)
            keep = keep.rename(columns={v: k for k, v in cols.items()})
            if kind == "standard":
                keep["team"] = df["team"]; keep["league"] = df["comp_level"].map(FB_LEAGUE)
            agg = {c: "sum" for c in keep.columns if c not in ("fbref_id", "team", "league")}
            agg.update({c: "last" for c in ("team", "league") if c in keep})
            keep = keep.groupby("fbref_id").agg(agg).reset_index()
            merged = keep if merged is None else merged.merge(keep, on="fbref_id", how="outer")
        merged["season"] = s
        out.append(merged)
    return pd.concat(out, ignore_index=True)


def fm_tables():
    """Per FotMob id and season: totals of FM_METRICS, minutes, rating, team, league; team xG/xGA/possession per match."""
    seasons = {}
    for f in ("fotmob_hist.json", "fotmob_2026.json"):
        for key, e in json.load(open(RAW / f)).items():
            lg, season = key.split("|")
            if lg in FM_LEAGUE and "/" in season:
                seasons[key] = e
    deep = json.load(open(RAW / "fotmob_deep.json"))
    rows, teams = [], []
    for key, e in seasons.items():
        lg, season = key.split("|"); s = season[-2:]
        dp = deep.get(key, {"p": {}, "t": {}})
        dstat = {m: {str(r[0]): r[3] for r in dp["p"].get(k, [])} for m, k in FM_DEEP.items()}
        for pid, p in e["players"].items():
            mn = p.get("min") or 0
            if mn <= 0:
                continue
            r = {"fm_id": str(pid), "season": s, "fm_min": mn, "fm_team": p.get("t"), "league": FM_LEAGUE[lg], "fm_rating_s": p.get("rating")}
            for k, m in FM_BASE.items():
                v = p.get(k, 0) or 0
                r[m] = v * mn / 90 if k in PER90 else v
            r["def_min"] = mn if p.get("ball_recovery") is not None else 0   # minutes that carry defensive stats
            for m in FM_DEEP:
                r[m] = dstat[m].get(str(pid), 0.0) or 0.0
            rows.append(r)
        t = {k: {r[1]: (r[2], r[4]) for r in dp["t"].get(k, [])} for k in dp["t"]}
        for team, (xg, mp) in t.get("expected_goals_team", {}).items():
            teams.append({"season": s, "fm_team": team, "team_xg_pm": xg / max(mp, 1),
                          "team_xga_pm": t.get("expected_goals_conceded_team", {}).get(team, (np.nan, 1))[0] / max(mp, 1),
                          "team_poss": t.get("possession_percentage_team", {}).get(team, (np.nan, 1))[0]})
    rows, teams = pd.DataFrame(rows), pd.DataFrame(teams)
    # v23 panel fix: player lists and team lists spell clubs differently ("Internazionale" / "Inter", "Brighton and
    # Hove Albion" / "Brighton & Hove Albion", "Bayer 04 Leverkusen" / "Bayer Leverkusen"), and unmatched teams
    # silently became 0 xG / 0% possession. Map each player-list name to the closest team-list name in that season.
    from rapidfuzz import fuzz, process
    from unidecode import unidecode
    ALIAS = {"internazionale": "inter"}
    def nm(t):
        t = unidecode(str(t)).lower().replace("&", " and ")
        t = re.sub(r"\b(fc|afc|cf|ac|sc|as|ssc|us|ss|sv|vfb|vfl|tsg|rc|rcd|ogc|losc|sport-club|club|calcio|de|of|1\.)\b", " ", t)
        t = re.sub(r"\b\d+\b", " ", t)
        t = " ".join(t.replace("-", " ").split())
        return ALIAS.get(t, t)
    fix = {}
    for sn, g in teams.groupby("season"):
        cand = {nm(t): t for t in g.fm_team}
        for t in rows.loc[rows.season == sn, "fm_team"].dropna().unique():
            if t in set(g.fm_team):
                continue
            hit = process.extractOne(nm(t), list(cand), scorer=fuzz.token_set_ratio)
            if hit and hit[1] >= 80:
                fix[(sn, t)] = cand[hit[0]]
    rows["fm_team"] = [fix.get((sn, t), t) for sn, t in zip(rows.season, rows.fm_team)]
    print("team names mapped to the team tables:", len(fix))
    return rows, teams


def league_factors(fm):
    """Attacking output conversion between leagues, learned from players who changed league between consecutive
    seasons (>=900 minutes in both). log(xG+xA per 90 after / before) = f[to] - f[from] + age effect."""
    fm = fm.copy()
    fm["o90"] = (fm.xg + fm.xa) / (fm.fm_min / 90).clip(lower=1e-9)
    fm["sn"] = fm.season.astype(int)
    a = fm[fm.fm_min >= 900][["fm_id", "sn", "league", "o90"]]
    b = a.copy(); b["sn"] -= 1
    pairs = a.merge(b, on=["fm_id", "sn"], suffixes=("_0", "_1"))
    pairs = pairs[(pairs.o90_0 > 0.05) & (pairs.o90_1 > 0.05)]
    movers = pairs[pairs.league_0 != pairs.league_1]
    leagues = ["ES1", "L1", "IT1", "FR1"]                     # Premier League = 0
    X = np.array([[int(r.league_1 == l) - int(r.league_0 == l) for l in leagues] for r in movers.itertuples()], float)
    y = np.log(movers.o90_1 / movers.o90_0).to_numpy() - np.log(pairs.o90_1 / pairs.o90_0).median()   # net of the typical drift
    lam = 5.0                                                  # ridge toward 0 (few movers per pair)
    f = np.linalg.solve(X.T @ X + lam * np.eye(len(leagues)), X.T @ y)
    return {"GB1": 0.0, **dict(zip(leagues, f))}, len(movers)


def build():
    PIT = os.environ.get("PIT") == "1"   # v23: features as of each player's valuation date (pit.py)
    cur = pd.read_csv(INTERIM / ("players_b5_pit.csv" if PIT else "players_b5.csv"), low_memory=False)
    cur["id"] = cur["id"].astype(str)
    cur["role"] = cur["position"].map(ROLE).fillna("CM")
    _rf = INTERIM / "roles.csv"   # v23 panel: roles from FotMob match positions where TM's label is wrong (src/roles.py)
    if _rf.exists():
        _r = pd.read_csv(_rf); cur["role"] = cur["id"].map(dict(zip(_r["id"].astype(str), _r["role"]))).fillna(cur["role"])
    fb = fb_tables()
    fm, teams = fm_tables()
    lf, n_movers = league_factors(fm)
    print("league factors (log, attacking output in that league vs PL; >0 = easier to produce):",
          {k: round(v, 3) for k, v in lf.items()}, "from", n_movers, "moves")
    fm = fm.merge(teams, on=["season", "fm_team"], how="left")

    # long table: one row per (TM player, season) with FBref + FotMob totals
    link_fb = cur[["id", "fbref_id"]].dropna()
    link_fm = cur[["id", "fm_id"]].dropna(); link_fm["fm_id"] = link_fm["fm_id"].astype(str).str.replace(r"\.0$", "", regex=True)
    L = link_fb.merge(fb, on="fbref_id").drop_duplicates(["id", "season"])
    F = link_fm.merge(fm, on="fm_id").rename(columns={"league": "fm_league"})
    # a player at two clubs in one season: sum totals, minutes-weight rating/team context, keep the main club
    F = F.sort_values("fm_min", ascending=False)
    for c in ("fm_rating_s", "team_xg_pm", "team_xga_pm", "team_poss"):
        F[c + "_x"] = F[c] * F["fm_min"]
    for c in ("team_xg_pm", "team_xga_pm", "team_poss"):   # minutes that carry team context (no silent zeros)
        F[c + "_m"] = F["fm_min"].where(F[c].notna(), 0)
    agg = {c: "sum" for c in list(FM_METRICS) + ["fm_min", "def_min"] + [c + "_x" for c in ("fm_rating_s", "team_xg_pm", "team_xga_pm", "team_poss")]
           + [c + "_m" for c in ("team_xg_pm", "team_xga_pm", "team_poss")]}
    agg.update({"fm_team": "first", "fm_league": "first", "fm_id": "first"})
    F["rated_min"] = F["fm_min"].where(F["fm_rating_s"].notna(), 0); agg["rated_min"] = "sum"
    F = F.groupby(["id", "season"]).agg(agg).reset_index()
    F["def_cov"] = F.pop("def_min") / F["fm_min"].replace(0, np.nan)
    F["fm_rating_s"] = F.pop("fm_rating_s_x") / F["rated_min"].replace(0, np.nan)
    for c in ("team_xg_pm", "team_xga_pm", "team_poss"):
        F[c] = F.pop(c + "_x") / F.pop(c + "_m").replace(0, np.nan)
    long = L.merge(F, on=["id", "season"], how="outer")
    # v23 panel: this season's numbers from the match-by-match data where it has them, so a point-in-time row only
    # counts matches before its valuation date (scaling season totals kept the full-season rates: a leak), and
    # live and training rows are built the same way
    try:
        import matchstats as _ms
        _m, _t = _ms.load()
        _m = _m[(_m.season == "2026/2027") & _m.comp_id.isin([47, 87, 55, 54, 53])].merge(_t[["match_id", "date"]], on="match_id")
        _link = cur[["id", "fm_id"]].dropna().copy(); _link["fm_id"] = _link["fm_id"].astype(str).str.replace(r"\.0$", "", regex=True)
        _m = _m.assign(player_id=_m.player_id.astype(str)).merge(_link.rename(columns={"fm_id": "player_id"}), on="player_id")
        if PIT and "as_of" in cur:
            _m = _m[_m["date"].astype(str) < _m["id"].map(dict(zip(cur["id"], cur["as_of"].astype(str))))]
        MK = {"xg": "expected_goals", "xa": "expected_assists", "shots": "total_shots", "sot": "ShotsOnTarget",
              "chances": "chances_created", "bcc": "big_chance_created_team_title", "dribbles": "dribbles_succeeded",
              "tackles": "matchstats.headers.tackles", "interceptions": "interceptions", "clearances": "clearances",
              "blocks": "shot_blocks", "recoveries": "recoveries", "xgot": "expected_goals_on_target_variant",
              "passes": "accurate_passes", "long_balls": "long_balls_accurate"}
        for k, c in list(MK.items()) + [("_min", "minutes_played"), ("_goals", "goals")]:
            _m[k] = pd.to_numeric(_m[c].map(_ms.first), errors="coerce").fillna(0)
        _m["_rt"] = pd.to_numeric(_m["rating_title"].map(_ms.first), errors="coerce")
        _m["_rtm"] = (_m["_rt"] * _m["_min"]).where(_m["_rt"].notna(), 0); _m["_rmin"] = _m["_min"].where(_m["_rt"].notna(), 0)
        agg = _m.groupby("id")[list(MK) + ["_min", "_goals", "_rtm", "_rmin"]].sum()
        is27 = long["season"].astype(str) == "27"
        ids27 = long.loc[is27, "id"]
        have = ids27.isin(agg.index)
        _r = long.loc[is27, "fm_min"].fillna(0) / ids27.map(agg["_min"]).replace(0, np.nan)
        for k in MK:
            if k in long:
                long.loc[is27 & long["id"].isin(agg.index), k] = ids27[have].map(agg[k]).to_numpy()
        long.loc[is27 & long["id"].isin(agg.index), "def_cov"] = 1.0   # match data has every stat
        _mm = ids27[have].map(agg["_min"]).to_numpy()
        long.loc[is27 & long["id"].isin(agg.index), "fm_min"] = _mm
        # match rating from the same matches (it was the season-list rating: a full-season figure)
        _sel = is27 & long["id"].isin(agg.index)
        long.loc[_sel, "fm_rating_s"] = (ids27[have].map(agg["_rtm"]) / ids27[have].map(agg["_rmin"]).replace(0, np.nan)).to_numpy()
        long.loc[_sel, "rated_min"] = ids27[have].map(agg["_rmin"]).to_numpy()
        if PIT:   # the rest (passes, long balls, FBref goals/minutes, etc.) scaled by the share played before the date
            r27 = long["id"].map(dict(zip(cur["id"], cur["r27"]))).fillna(0)
            rest = [c for c in list(FM_METRICS) + list(FB_METRICS) + ["rated_min"] if c in long and c not in MK and c not in ("fm_rating_s",)]
            for c in rest:
                long.loc[is27, c] = long.loc[is27, c] * r27[is27]
            nolink = is27 & ~long["id"].isin(agg.index)
            for c in list(MK) + ["fm_min"]:
                if c in long:
                    long.loc[nolink, c] = long.loc[nolink, c] * r27[nolink]
        print("this season from match data for", int(have.sum()), "player-seasons")
        _done27 = True
    except FileNotFoundError:
        _done27 = False
    if PIT and not _done27:   # count only the part of 2026-27 played before his valuation date
        r27 = long["id"].map(dict(zip(cur["id"], cur["r27"]))).fillna(0)
        is27 = long["season"].astype(str) == "27"
        cnt = [c for c in list(FM_METRICS) + list(FB_METRICS) + ["fm_min", "rated_min"] if c in long and c not in ("fm_rating_s",)]
        for c in cnt:
            long.loc[is27, c] = long.loc[is27, c] * r27[is27]
    long["minutes"] = long["minutes"].fillna(long["fm_min"])
    long = long[long.minutes.fillna(0) > 0].copy()
    for c in FB_METRICS:
        if c not in long:
            long[c] = np.nan
    long["league"] = long["league"].fillna(long["fm_league"])
    long["npxg"] = (long["xg"] - 0.79 * long["pens_att"].fillna(0)).clip(lower=0)
    # no FBref row, so no penalty count: use the non-penalty share of his xG in the match records
    try:
        import matchstats as _ms
        _q, _ = _ms.load()
        _q = _q[_q.comp_id.isin(_ms.DOMESTIC)].assign(fm_id=lambda d: d.player_id.astype(str), season=lambda d: d.season.str[-2:])
        for k, c in (("_x", "expected_goals"), ("_n", "expected_goals_non_penalty")):
            _q[k] = pd.to_numeric(_q[c].map(_ms.first), errors="coerce").fillna(0)
        _q = _q.groupby(["fm_id", "season"])[["_x", "_n"]].sum()
        _s = pd.Series([_q["_n"].get(k, np.nan) / max(_q["_x"].get(k, np.nan), 1e-9) for k in zip(long["fm_id"], long["season"].astype(str))], index=long.index)
        long["npxg"] = long["npxg"].where(long["pens_att"].notna() | _s.isna(), long["xg"] * _s.clip(0, 1))
    except FileNotFoundError:
        pass
    long["np_shots"] = (long["shots"] - long["pens_att"].fillna(0)).clip(lower=0)
    long["xgot_minus_xg"] = long["xgot"] - long["xg"]
    # FotMob's own "defensive actions" adds recoveries for midfielders and forwards in the Premier League only, so it
    # can't be compared across leagues and counts recoveries twice next to them: add up the four parts instead
    long["def_contrib"] = long[["tackles", "interceptions", "clearances", "blocks"]].sum(axis=1, min_count=4)
    # possession-adjusted defending: a defender on a team that has the ball 65% of the time faces 35% opposition
    # possession, so his raw tackles/interceptions/clearances undercount; scale to a 50/50 game (PAdj)
    padj = (50 / (100 - long["team_poss"])).clip(0.7, 1.5).fillna(1.0)
    # v23 panel: on ~500 players who changed team, defending counts barely move with opponent possession, so the
    # full one-for-one scaling made them worse predictors; partial exponents per metric
    for m, ex in (("tackles", 0.15), ("interceptions", 0.3), ("clearances", 0.35), ("blocks", 0.3), ("recoveries", 0.0), ("def_contrib", 0.1)):
        long[m] = long[m] * padj ** ex
    long["w"] = long["season"].map(W_SEASON)
    conv = np.exp(-long["league"].map(lf).fillna(0))           # PL-equivalent attacking output
    for m in ATTACK:
        if m in long:
            long[m + "_pl"] = long[m] * conv
    long["n90"] = long["minutes"] / 90

    # ---------- pooled, shrunk per-90 rates (toward role average)
    role_of = dict(zip(cur.id, cur.role))
    long["role"] = long["id"].map(role_of)
    # FotMob's season lists leave these stats out for players with few minutes. That is "not published", not zero, so
    # those minutes are left out of the rates (def_cov = share of a season's minutes that carry them). Blank xG, xA,
    # chances, big chances, goals and assists are real zeros (checked against the match records, Dec 2026).
    WITHHELD = {FM_BASE[k] for k in PER90}
    cov = long["def_cov"].fillna(0)
    g = long.assign(wn90=long.w * long.n90)
    g["cov90"] = g.wn90 * cov
    g.loc[cov == 0, [c for c in g if c in WITHHELD or c in ("np_shots", "shots_pl", "sot_pl")]] = np.nan
    feats = pd.DataFrame({"id": cur["id"]}).set_index("id")
    pooled_n90 = g.groupby("id").wn90.sum()
    feats["u_pooled_90s"] = pooled_n90
    # v23 panel: shrinkage per metric from split-half reliability (in weighted 90s; was 6 for all)
    K_M = {"npxg": 10, "xa": 6, "npg": 20, "shots": 8, "sot": 17, "chances": 8, "bcc": 25, "dribbles": 3,
           "passes": 2, "long_balls": 3, "tackles": 8, "interceptions": 15, "clearances": 6, "blocks": 10,
           "recoveries": 4, "def_contrib": 5, "xgot_minus_xg": 30, "pen_won": 20, "press_wins": 8}
    for m in RATES:
        col = m + "_pl" if m in ATTACK else m
        if col not in g:
            continue
        tot = (g.w * g[col].fillna(0)).groupby(g.id).sum()
        has = g[col].notna().groupby(g.id).any()
        n = (g["cov90" if m in WITHHELD else "wn90"].where(g[col].notna(), 0)).groupby(g.id).sum()
        if m == "press_wins":   # published for 2026-27 only
            n = (g["cov90"].where(g[col].notna() & (g.season.astype(str) == "27"), 0)).groupby(g.id).sum()
            has = n > 0
        role_prior = (tot / n.replace(0, np.nan)).groupby(pd.Series(role_of)).median()
        prior = pd.Series(role_of).map(role_prior).reindex(tot.index)
        k_ = K_M.get(m, K)
        feats["u_" + m] = ((tot + k_ * prior) / (n + k_)).where(has)
    for r, (a, b, pr0, k0) in RATIOS.items():
        na = (g.w * g[a].where(g[b].notna()).fillna(0)).groupby(g.id).sum(); nb = (g.w * g[b].fillna(0)).groupby(g.id).sum()
        feats["u_" + r] = ((na + pr0 * k0) / (nb + k0)).where(nb > 0)
    feats["u_xgxa"] = feats["u_npxg"] + feats["u_xa"]
    if not PIT:
        _page_def = page_defending(g, role_of, K_M).rename_axis("id")
        _page_def.to_csv(INTERIM / "page_defending.csv")
    fmr = g.dropna(subset=["fm_rating_s"])
    feats["u_rating"] = ((fmr.fm_rating_s * fmr.w * fmr.n90).groupby(fmr.id).sum() + 6.7 * K) / ((fmr.w * fmr.n90).groupby(fmr.id).sum() + K)
    # keepers' standing (GK expert): seasons with 2,000+ league minutes
    _fin = long.season.astype(str) != "27"                                  # finished seasons only ...
    if PIT and "as_of" in cur:                                               # ... and finished before the valuation date
        _end = pd.to_datetime("20" + long.season.astype(str) + "-06-01", errors="coerce")
        _fin = _fin & (_end <= pd.to_datetime(long["id"].map(dict(zip(cur["id"], cur["as_of"].astype(str))))))
    feats["gk_no1_seasons"] = ((long.minutes >= 2000) & _fin).groupby(long.id).sum().reindex(feats.index)
    feats["u_goals_prevented90"] = (g.w * g.fm_goals_prevented.fillna(0)).groupby(g.id).sum() / (g.wn90.groupby(g.id).sum() + K)

    # ---------- match-by-match FotMob features (duels, line-breaking passes, opponent strength, Europe, World Cup)
    try:
        import matchstats
        cur_r = cur.copy()
        feats = feats.join(matchstats.features(cur_r), how="left")
    except FileNotFoundError:
        pass

    # ---------- percentiles within role, role score
    feats = feats.join(cur.set_index("id")[["role", "age", "pos_group"]] if "pos_group" in cur else cur.set_index("id")[["role", "age"]])
    pct_cols = [c for c in feats.columns if c.startswith("u_") and c not in ("u_pooled_90s",)]
    enough = feats["u_pooled_90s"] >= 5
    for c in pct_cols:
        feats["p_" + c[2:]] = feats[c].where(enough).groupby(feats["role"]).rank(pct=True)
    _gkr = feats["role"] == "GK"     # keepers: outfield percentiles mean nothing
    _pc = [c for c in feats.columns if c.startswith("p_") and "gk" not in c and c not in ("p_m_long_ball_pct", "p_rating", "p_m_pass_pct")]
    feats.loc[_gkr, _pc] = np.nan
    for k in LOWER_IS_BETTER:
        if "p_" + k in feats:
            feats["p_" + k] = 1 - feats["p_" + k]
    def _rs(i, r):
        if r == "AM":
            pv = lambda ks: np.nanmean([feats.at[i, "p_" + k] for k in ks if "p_" + k in feats] or [np.nan])
            core, alt = pv(AM_CORE), np.nanmax([pv(AM_PLAY), pv(AM_BOX)])
            return (4 * core + 2 * alt) / 6 if core == core and alt == alt else core
        v = [(feats.at[i, "p_" + k], ROLE_W.get(r, {}).get(k, 1.0)) for k in ROLE_KEYS[r] if "p_" + k in feats]
        v = [(x, w) for x, w in v if x == x]
        return sum(x * w for x, w in v) / sum(w for _, w in v) if v else np.nan
    feats["role_score"] = [_rs(i, r) if enough[i] else np.nan for i, r in zip(feats.index, feats.role)]
    if not PIT:   # the page's own version (league strength, centre-backs); never a model input
        import page_role
        page_role.page_scores(feats, g, _page_def).to_csv(INTERIM / "page_role.csv")

    # ---------- trends and ageing curve (composite: PL-equivalent npxG + xA per 90; role score proxy for defenders)
    long["o90"] = (long["npxg_pl"].fillna(0) + long["xa_pl"].fillna(0)) / long.n90.clip(lower=1e-9)
    ok = long[long.minutes >= 450]
    sn = ok.season.astype(int)
    def slope(df):
        if len(df) < 2:
            return np.nan
        x = df.season.astype(int).to_numpy(float); y = df.o90.to_numpy(); w = df.minutes.to_numpy()
        xm = np.average(x, weights=w); return float(np.sum(w * (x - xm) * (y - np.average(y, weights=w))) / max(np.sum(w * (x - xm) ** 2), 1e-9))
    feats["trend_xgxa90"] = ok.groupby("id").apply(slope)
    curr = ok[ok.season == "27"].set_index("id").o90
    past = ok[ok.season != "27"].groupby("id").apply(lambda d: np.average(d.o90, weights=d.minutes))
    feats["form_vs_past"] = curr - past
    # ageing curve: change in composite between consecutive full seasons by age band and role
    dob_age = dict(zip(cur.id, cur.age))
    a = long[(long.minutes >= 900) & (long.season != "27")][["id", "season", "o90"]].copy(); a["sn"] = a.season.astype(int)
    b = a.copy(); b["sn"] -= 1
    pr = a.merge(b, on=["id", "sn"], suffixes=("_0", "_1"))
    pr["age_then"] = pr["id"].map(dob_age) - (27 - pr["sn"])                       # approx age in season sn
    pr["role"] = pr["id"].map(role_of)
    pr["d"] = pr.o90_1 - pr.o90_0
    pr["ab"] = pr.age_then.clip(17, 35).round()
    curve = pr.groupby("ab").d.median().rolling(3, center=True, min_periods=1).mean()
    feats["age_curve"] = feats["age"].clip(17, 35).round().map(curve)
    print("ageing curve (median change in npxG+xA per 90 next season):", curve.round(3).to_dict())

    # ---------- team context (FotMob, this season + last)
    tm = long[long.season.isin(["27", "26"])].dropna(subset=["team_xg_pm"])
    tw = tm.w * tm.n90
    feats["team_xg_pm"] = (tm.team_xg_pm * tw).groupby(tm.id).sum() / tw.groupby(tm.id).sum()
    feats["team_xga_pm"] = (tm.team_xga_pm * tw).groupby(tm.id).sum() / tw.groupby(tm.id).sum()
    feats["team_poss"] = (tm.team_poss * tw).groupby(tm.id).sum() / tw.groupby(tm.id).sum()
    # his share of team xG: same seasons and same league terms on both sides (u_xgxa is in Premier League terms)
    _own = ((tm.npxg.fillna(0) + tm.xa.fillna(0)) * tm.w).groupby(tm.id).sum() / tw.groupby(tm.id).sum()
    feats["involvement"] = (_own / feats["team_xg_pm"]).where(tw.groupby(tm.id).sum() >= 5)

    # season-by-season numbers for the site's scouting card (actual, not league-converted)
    ser = {}
    for r in long.sort_values("season").itertuples():
        if r.minutes and r.minutes >= 90:
            ser.setdefault(r.id, []).append([int(r.season), int(r.minutes), round(float(r.npxg / r.n90), 3) if r.npxg == r.npxg else None,
                                             round(float(r.xa / r.n90), 3) if r.xa == r.xa else None, r.league if isinstance(r.league, str) else None])
    if not PIT:
        json.dump(ser, open(INTERIM / "underlying_series.json", "w"), separators=(",", ":"))

    # ---------- two-step: project next season's npxG+xA per 90 (trained on 23-24->24-25 and 24-25->25-26 pairs)
    proj = projection(long, dob_age, role_of)
    feats["proj_xgxa90"] = proj
    feats = feats.drop(columns=[c for c in ("role", "age", "pos_group") if c in feats] + [c for c in feats if c.startswith("page_")])   # page_: not a model input
    feats = feats.replace([np.inf, -np.inf], np.nan)
    feats.reset_index().to_csv(INTERIM / ("underlying_b5_pit.csv" if PIT else "underlying_b5.csv"), index=False)
    print("players", len(feats), "with pooled minutes", int(feats.u_pooled_90s.notna().sum()),
          "| with xG", int(feats.u_npxg.notna().sum()), "| with defensive actions", int(feats.u_def_contrib.notna().sum()))
    return feats


def projection(long, dob_age, role_of):
    """LightGBM: next season's npxG+xA per 90 (>=900 min) from the previous seasons' per-90 profile, age, role."""
    import lightgbm as lgb
    long = long.copy(); long["sn"] = long.season.astype(int)
    prof = ["o90", "npxg_pl", "xa_pl", "chances_pl", "bcc_pl", "shots_pl", "sot_pl", "dribbles", "passes", "recoveries"]
    for c in prof[1:]:
        if c in long:
            long[c + "_90"] = long[c] / long.n90.clip(lower=1e-9)
    cols = ["o90"] + [c + "_90" for c in prof[1:] if c + "_90" in long]

    def snapshot(upto):
        h = long[long.sn <= upto]
        w = h.sn.map(lambda s: {0: 1.0, 1: 0.75, 2: 0.5}.get(upto - s, 0.3)) * h.n90
        X = pd.DataFrame({c: (h[c] * w).groupby(h.id).sum() / w.groupby(h.id).sum() for c in cols})
        X["n90"] = h[h.sn == upto].groupby("id").n90.sum().reindex(X.index).fillna(0)
        X["n90_all"] = h.groupby("id").n90.sum()
        X["age"] = X.index.map(dob_age) - (27 - upto)
        for r in ["CF", "W", "AM", "CM", "DM", "FB", "CB"]:
            X["r_" + r] = (X.index.map(role_of) == r).astype(int)
        return X
    Xs, ys = [], []
    for upto in (24, 25):
        X = snapshot(upto)
        nxt = long[(long.sn == upto + 1) & (long.minutes >= 900)].set_index("id").o90
        X = X.join(nxt.rename("y"), how="inner")
        Xs.append(X.drop(columns="y")); ys.append(X["y"])
    X, y = pd.concat(Xs), pd.concat(ys)
    m = lgb.LGBMRegressor(n_estimators=400, learning_rate=0.03, num_leaves=8, min_child_samples=20, subsample=0.8,
                          subsample_freq=1, colsample_bytree=0.8, verbose=-1).fit(X, y)
    from sklearn.model_selection import cross_val_score
    cv = cross_val_score(lgb.LGBMRegressor(n_estimators=400, learning_rate=0.03, num_leaves=8, min_child_samples=20, verbose=-1), X, y, cv=5, scoring="r2")
    naive = 1 - np.mean((y - X["o90"]) ** 2) / np.var(y)
    print(f"projection: {len(X)} season pairs, CV R2 {cv.mean():.3f} (repeat-last-season R2 {naive:.3f})")
    now = snapshot(27)
    return pd.Series(m.predict(now[X.columns]), index=now.index)


if __name__ == "__main__":
    build()
