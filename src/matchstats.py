"""v21: features from FotMob match-by-match player stats (data/raw/fotmob_matches.json).

Domestic league matches 2025-26 and 2026-27 (five leagues), Champions League / Europa League / Conference League
2025-26 and 2026-27, and the 2026 World Cup. One row per player per match.

features(cur) -> DataFrame indexed by Transfermarkt id:
  u_m_<metric>   pooled per-90 (2026-27 weight 1.0, 2025-26 0.6), shrunk to the role average (6 matches)
  u_m_<ratio>    success rates (aerial duels, ground duels, crosses, long balls, passes), shrunk to the role average
  m_opp_xgxa90   npxG + xA per 90 adjusted for opponents: output / what those opponents usually concede
  m_rating_sd, m_big_games  consistency: spread of match ratings, share of matches rated 7.5+
  m_start_share  share of his team's league matches he started (60+ minutes)
  m_form5        mean rating of his last five league matches
  eu_*           European club competitions: minutes, npxG + xA per 90, rating, Champions League flag
  wc_*           2026 World Cup: minutes, goals + assists, npxG + xA per 90, rating
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw"
DOMESTIC = {47, 87, 54, 55, 53}
EURO = {42: 1.0, 73: 0.7, 10216: 0.5}            # competition weight for European output
WC = 77
K = 6.0
PER90 = {   # our name -> FotMob key ([value] or [won, attempted] pairs take the first element)
    "npxg_m": "expected_goals_non_penalty", "xa_m": "expected_assists", "xgot_m": "expected_goals_on_target_variant",
    "touches_box": "touches_opp_box", "final_third": "passes_into_final_third", "line_breaking": "line_breaking_passes",
    "crosses": "accurate_crosses", "aerials_won": "aerials_won", "ground_duels_won": "ground_duels_won",
    "dribbled_past": "dribbled_past", "dispossessed": "dispossessed", "fouled": "was_fouled", "def_actions": "defensive_actions",
    "headed_clear": "headed_clearance", "errors": "errors_led_to_goal", "sprints": "physical_metrics_number_of_sprints",
    "distance": "physical_metrics_distance_covered",
}
ZERO_IS_NULL = ["npxg_m", "xa_m", "final_third", "line_breaking", "crosses", "touches_box", "aerials_won",
                "ground_duels_won", "dribbled_past", "dispossessed", "fouled", "def_actions", "headed_clear", "errors"]
RATIOS = {  # success rate = won / attempted (FotMob gives [won, attempted])
    "aerial_pct": "aerials_won", "ground_duel_pct": "ground_duels_won", "cross_pct": "accurate_crosses",
    "long_ball_pct": "long_balls_accurate", "pass_pct": "accurate_passes",
}


def load():
    d = json.load(open(RAW / "fotmob_matches.json"))
    cols = d["cols"] + d["keys"]
    m = pd.DataFrame(d["rows"], columns=cols)
    teams = pd.DataFrame(d["teams"], columns=["match_id", "date", "season", "comp_id", "home", "away", "hg", "ag", "hxg", "axg"])
    return m, teams


def first(v):
    return v[0] if isinstance(v, list) else v


def second(v):
    return v[1] if isinstance(v, list) else np.nan


def features(cur):
    m, teams = load()
    m["player_id"] = m["player_id"].astype(str)
    m["mins"] = m["minutes_played"].map(first).astype(float)
    m = m[m.mins > 0].copy()
    m["n90"] = m.mins / 90
    m["rating"] = m["rating_title"].map(first).astype(float)
    m = m.merge(teams[["match_id", "date"]], on="match_id", how="left")
    # ratios first: PER90 below reuses some FotMob key names and would overwrite the [won, attempted] pairs
    for k, f in RATIOS.items():
        m[k + "_won"] = m[f].map(first).astype(float)
        m[k + "_att"] = m[f].map(second).astype(float)
    for k, f in PER90.items():
        m[k] = m[f].map(first).astype(float) if f in m else np.nan
    # FotMob leaves a stat out when it is zero. Where the player's team has the stat for that match,
    # a missing value is a real zero; where the whole team lacks it, the data is missing.
    for k in ZERO_IS_NULL:
        has = m[k].notna().groupby([m.match_id, m.team_id]).transform("any")
        m.loc[has & m[k].isna(), k] = 0.0
    m["xgxa"] = m["npxg_m"].fillna(0) + m["xa_m"].fillna(0)
    # goalkeepers: goals prevented = xG on target faced - goals conceded
    m["gk_prevented"] = m["goals_prevented"].map(first).astype(float)
    m["gk_xgot_faced"] = m["expected_goals_on_target_faced"].map(first).astype(float)

    # ---- link FotMob ids to Transfermarkt ids
    link = cur[["id", "fm_id"]].dropna().copy()
    link["fm_id"] = link["fm_id"].astype(str).str.replace(r"\.0$", "", regex=True)
    link["id"] = link["id"].astype(str)
    m = m.merge(link.rename(columns={"fm_id": "player_id"}), on="player_id", how="inner")
    if "as_of" in cur:   # pit.py: only matches before each player's valuation date
        asof = dict(zip(cur["id"].astype(str), cur["as_of"].astype(str)))
        m = m[m["date"].astype(str) < m["id"].map(asof)].copy()
    role = dict(zip(cur["id"].astype(str), cur["role"]))
    m["role"] = m["id"].map(role)

    dom = m[m.comp_id.isin(DOMESTIC)].copy()
    dom["w"] = np.where(dom.season == "2026/2027", 1.0, 0.6)

    # ---- opponent strength: how much xG each team concedes per match in league play (same season)
    t = teams[teams.comp_id.isin(DOMESTIC)]
    conc = pd.concat([t[["season", "home", "axg"]].rename(columns={"home": "team", "axg": "xga"}),
                      t[["season", "away", "hxg"]].rename(columns={"away": "team", "hxg": "xga"})])
    conc_pm = conc.groupby(["season", "team"]).xga.mean()
    lg_avg = conc.groupby("season").xga.mean()
    dom["opp_xga"] = [conc_pm.get((s, o), np.nan) / lg_avg.get(s, np.nan) for s, o in zip(dom.season, dom.opp_id)]
    dom["opp_xga"] = dom["opp_xga"].fillna(1.0).clip(0.5, 2.0)

    out = pd.DataFrame(index=cur["id"].astype(str).unique())
    wn = dom.w * dom.n90
    n = wn.groupby(dom.id).sum()
    out["m_pooled_90s"] = n
    for k in PER90:
        tot = (dom.w * dom[k]).groupby(dom.id).sum(min_count=1)
        has_n = (wn.where(dom[k].notna(), 0)).groupby(dom.id).sum()
        rate = tot / has_n.replace(0, np.nan)
        prior = rate.groupby(pd.Series(role)).median().reindex(pd.Series(role).values)
        prior.index = list(role.keys())
        pr = prior.reindex(tot.index)
        out["u_m_" + k] = ((tot + K * pr) / (has_n + K)).where(has_n > 0)
    for k in RATIOS:
        won = (dom.w * dom[k + "_won"]).groupby(dom.id).sum(); att = (dom.w * dom[k + "_att"]).groupby(dom.id).sum()
        raw = won / att.replace(0, np.nan)
        prior = raw.groupby(pd.Series(role)).median()
        p0 = pd.Series(role).map(prior).reindex(won.index)
        out["u_m_" + k] = ((won + 10 * p0) / (att + 10)).where(att > 0)
    # opponent-adjusted output: output per unit of the opponent's usual generosity
    adj_den = (dom.w * dom.n90 * dom.opp_xga).groupby(dom.id).sum()
    out["m_opp_xgxa90"] = (dom.w * dom.xgxa).groupby(dom.id).sum() / (adj_den + 2)
    # goalkeepers: goals prevented per 90 and per xG on target faced (shrunk)
    gk = dom[dom.is_gk == 1]
    out["u_m_gk_prevented90"] = (gk.w * gk.gk_prevented).groupby(gk.id).sum() / ((gk.w * gk.n90).groupby(gk.id).sum() + K)
    out["m_gk_prevented_rate"] = (gk.w * gk.gk_prevented).groupby(gk.id).sum() / ((gk.w * gk.gk_xgot_faced).groupby(gk.id).sum() + 5)
    # v22 goalkeepers: shot-stopping against shot difficulty, save rate, workload, claiming, sweeping, punching
    gk = gk.copy()
    for k, f in {"saves": "saves", "conceded": "goals_conceded", "sweeps": "keeper_sweeper", "claims": "keeper_high_claim",
                 "punches": "punches", "passes_acc": "accurate_passes"}.items():
        gk[k] = gk[f].map(first).astype(float)
    gw, gn = gk.w, gk.w * gk.n90
    n90 = gn.groupby(gk.id).sum()
    xgot = (gw * gk.gk_xgot_faced).groupby(gk.id).sum()
    out["u_m_gk_prevent_rate"] = (gw * gk.gk_prevented).groupby(gk.id).sum() / (xgot + 10)      # per xG on target faced, shrunk to 0
    sv = (gw * gk.saves).groupby(gk.id).sum(); cc = (gw * gk.conceded).groupby(gk.id).sum()
    out["u_m_gk_save_pct"] = (sv + 0.70 * 15) / (sv + cc + 15)
    out["m_gk_xgot_faced90"] = xgot / (n90 + 1)                                                  # workload (team defence)
    for k in ("sweeps", "claims", "punches", "passes_acc"):
        out["u_m_gk_" + k + "90"] = (gw * gk[k]).groupby(gk.id).sum() / (n90 + 3)

    # consistency, starts, form
    full = dom[dom.mins >= 45].dropna(subset=["rating"])
    out["m_rating_sd"] = full.groupby("id").rating.std()
    out["m_big_games"] = (full.rating >= 7.5).groupby(full.id).mean()
    cur_lg = dom[dom.season == "2026/2027"]
    team_matches = teams[teams.comp_id.isin(DOMESTIC) & (teams.season == "2026/2027")]
    tm_count = pd.concat([team_matches.home, team_matches.away]).value_counts()
    main_team = cur_lg.groupby("id").team_id.agg(lambda s: s.value_counts().index[0])
    starts = (cur_lg.mins >= 60).groupby(cur_lg.id).sum()
    out["m_start_share"] = starts / main_team.map(tm_count).reindex(starts.index)
    last5 = full.sort_values("date").groupby("id").tail(5)
    out["m_form5"] = last5.groupby("id").rating.mean()

    # ---- Europe (both seasons, competition-weighted) and the 2026 World Cup
    eu = m[m.comp_id.isin(EURO)].copy()
    eu["cw"] = eu.comp_id.map(EURO) * np.where(eu.season == "2026/2027", 1.0, 0.6)
    out["eu_minutes"] = eu.groupby("id").mins.sum()
    out["eu_xgxa90"] = (eu.cw * eu.xgxa).groupby(eu.id).sum() / ((eu.cw * eu.n90).groupby(eu.id).sum() + 3)
    out["eu_rating"] = (eu.rating * eu.mins).groupby(eu.id).sum() / eu.dropna(subset=["rating"]).groupby("id").mins.sum()
    out["eu_ucl"] = (eu[eu.comp_id == 42].groupby("id").mins.sum() > 0).astype(float)
    out["eu_ucl_cur"] = eu[(eu.comp_id == 42) & (eu.season == "2026/2027")].groupby("id").mins.sum()
    w = m[m.comp_id == WC]
    out["wc_minutes"] = w.groupby("id").mins.sum()
    out["wc_ga"] = w.groupby("id").apply(lambda d: d["goals"].map(first).fillna(0).sum() + d["assists"].map(first).fillna(0).sum())
    out["wc_xgxa90"] = w.groupby("id").xgxa.sum() / (w.groupby("id").n90.sum() + 2)
    out["wc_rating"] = (w.rating * w.mins).groupby(w.id).sum() / w.dropna(subset=["rating"]).groupby("id").mins.sum()
    for c in ["eu_minutes", "eu_ucl", "eu_ucl_cur", "wc_minutes", "wc_ga"]:
        out[c] = out[c].fillna(0)
    out = out.replace([np.inf, -np.inf], np.nan)
    print(f"match features: {int(out.m_pooled_90s.notna().sum())} players with league matches, "
          f"{int((out.eu_minutes > 0).sum())} in Europe, {int((out.wc_minutes > 0).sum())} at the World Cup")
    return out
