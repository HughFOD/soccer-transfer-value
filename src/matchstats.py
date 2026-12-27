"""v21: features from FotMob match-by-match player stats (data/raw/fotmob_matches.json).

Domestic league matches 2025-26 and 2026-27 (five leagues), Champions League / Europa League / Conference League
2025-26 and 2026-27, and the 2026 World Cup. One row per player per match.

features(cur) -> DataFrame indexed by Transfermarkt id:
  u_m_<metric>   pooled per-90 (2026-27 weight 1.0, 2025-26 0.6), shrunk to the role average (6 matches)
  u_m_<ratio>    success rates (aerial duels, ground duels, crosses, long balls, passes), shrunk to the role average
  m_opp_xgxa90   npxG + xA per 90 adjusted for opponents: output / what those opponents usually concede
  m_rating_sd, m_big_games  consistency: spread of match ratings, share of matches rated 7.5+
  m_start_share  share of his teams' league matches he started, last 12 months
  m_form5        mean rating of his last five league matches, if all five are from the last 120 days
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
# v23 panel: shrinkage per metric from split-half reliability (90s for rates, attempts for ratios; was 6 and 10)
KM = {"touches_box": 3, "final_third": 3, "line_breaking": 2, "crosses": 6, "aerials_won": 4, "ground_duels_won": 8,
      "dribbled_past": 13, "dispossessed": 6, "def_actions": 4, "errors": 40}
KR = {"aerial_pct": 100, "ground_duel_pct": 120, "pass_pct": 90, "long_ball_pct": 60, "cross_pct": 80}
RATIOS = {  # success rate = won / attempted (FotMob gives [won, attempted])
    "aerial_pct": "aerials_won", "ground_duel_pct": "ground_duels_won", "cross_pct": "accurate_crosses",
    "long_ball_pct": "long_balls_accurate", "pass_pct": "accurate_passes",
}


def load():
    d = json.load(open(RAW / "fotmob_matches.json"))
    cols = d["cols"] + d["keys"]
    m = pd.DataFrame(d["rows"], columns=cols)
    teams = pd.DataFrame(d["teams"], columns=["match_id", "date", "season", "comp_id", "home", "away", "hg", "ag", "hxg", "axg"])
    # v23 panel: the weekly scrape could store a different match under an id (page URL cut at "#"): drop repeats of
    # the same (date, home, away) and their player rows
    dup = teams.duplicated(["date", "home", "away"], keep="first")
    if dup.any():
        bad = set(teams.loc[dup, "match_id"].astype(str))
        teams = teams[~dup].reset_index(drop=True)
        m = m[~m["match_id"].astype(str).isin(bad)].reset_index(drop=True)
        print("matchstats: dropped", len(bad), "duplicate matches")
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

    # team passes from every player who was on the pitch, before players missing from today's list are dropped
    m["_pw"] = m["accurate_passes"].map(first).astype(float); m["_pa"] = m["accurate_passes"].map(second).astype(float)
    m[["_team_pw", "_team_pa"]] = m.groupby(["match_id", "team_id"])[["_pw", "_pa"]].transform("sum")

    # ---- link FotMob ids to Transfermarkt ids
    link = cur[["id", "fm_id"]].dropna().copy()
    link["fm_id"] = link["fm_id"].astype(str).str.replace(r"\.0$", "", regex=True)
    link["id"] = link["id"].astype(str)
    m = m.merge(link.rename(columns={"fm_id": "player_id"}), on="player_id", how="inner")
    asof = {}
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
        k_ = KM.get(k, K)
        out["u_m_" + k] = ((tot + k_ * pr) / (has_n + k_)).where(has_n > 0)
    for k in RATIOS:
        won = (dom.w * dom[k + "_won"]).groupby(dom.id).sum(); att = (dom.w * dom[k + "_att"]).groupby(dom.id).sum()
        raw = won / att.replace(0, np.nan)
        prior = raw.groupby(pd.Series(role)).median()
        p0 = pd.Series(role).map(prior).reindex(won.index)
        kr = KR.get(k, 10)
        out["u_m_" + k] = ((won + kr * p0) / (att + kr)).where(att > 0)
    # v23 panel (DM / CB experts): context-free passing and duel measures
    dom["_dw"] = pd.to_numeric(dom["duel_won"].map(first), errors="coerce"); dom["_dl"] = pd.to_numeric(dom["duel_lost"].map(first), errors="coerce")
    dom["_touch"] = pd.to_numeric(dom["touches"].map(first), errors="coerce")
    team_rate = (dom["_team_pw"] - dom["_pw"].fillna(0)) / (dom["_team_pa"] - dom["_pa"].fillna(0)).replace(0, np.nan)   # teammates
    dom["_exp_w"] = dom["_pa"] * team_rate
    ok = dom["_pa"].notna() & dom["_exp_w"].notna()
    pw, pe, pa = [(dom.w * dom[c]).where(ok).groupby(dom.id).sum() for c in ("_pw", "_exp_w", "_pa")]
    out["u_m_pass_rel"] = ((pw - pe) / (pa + 60)).where(pa > 0)                 # completion above teammates, shrunk to 0
    team_pa = (dom["_team_pa"] * dom.n90).where(ok)                                    # team passes in the minutes he played
    out["u_m_pass_share"] = (dom.w * dom["_pa"]).where(ok).groupby(dom.id).sum() / ((dom.w * team_pa).groupby(dom.id).sum() + 50)
    lb = (dom.w * dom["line_breaking"]).groupby(dom.id).sum()
    pa_lb = (dom.w * dom["_pa"]).where(ok & dom["line_breaking"].notna()).groupby(dom.id).sum()   # only matches that record them
    out["u_m_lb_per100"] = (100 * (lb + 0.12 * 100) / (pa_lb + 100)).where(pa_lb > 0)
    dw, dl = (dom.w * dom["_dw"]).groupby(dom.id).sum(), (dom.w * dom["_dl"]).groupby(dom.id).sum()
    dprior = (dw / (dw + dl).replace(0, np.nan)).groupby(pd.Series(role)).median()
    d0 = pd.Series(role).map(dprior).reindex(dw.index)
    out["u_m_duel_share"] = ((dw + 20 * d0) / (dw + dl + 20)).where((dw + dl) > 0)
    # the same without tackles (each tackle won is also a ground duel won): for the page only, underlying.py drops it
    tk = (dom.w * pd.to_numeric(dom["matchstats.headers.tackles"].map(first), errors="coerce").fillna(0)).groupby(dom.id).sum()
    ow, oa = dw - tk, dw + dl - tk
    o0 = pd.Series(role).map((ow / oa.replace(0, np.nan)).groupby(pd.Series(role)).median()).reindex(ow.index)
    out["page_m_duels_other"] = ((ow + 20 * o0) / (oa + 20)).where(oa > 0)
    tch = (dom.w * dom["_touch"]).groupby(dom.id).sum()
    out["u_m_disp_per100"] = 100 * ((dom.w * dom["dispossessed"]).groupby(dom.id).sum() + 1.5) / (tch + 100)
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
    out["u_m_gk_prevent_rate"] = (gw * gk.gk_prevented).groupby(gk.id).sum() / (xgot + 150)     # per xG on target faced, shrunk to 0 (v23 panel: k 150, it barely repeats)
    sv = (gw * gk.saves).groupby(gk.id).sum(); cc = (gw * gk.conceded).groupby(gk.id).sum()
    out["u_m_gk_save_pct"] = (sv + 0.70 * 15) / (sv + cc + 15)
    out["m_gk_xgot_faced90"] = xgot / (n90 + 1)                                                  # workload (team defence)
    for k in ("sweeps", "claims", "punches", "passes_acc"):
        out["u_m_gk_" + k + "90"] = (gw * gk[k]).groupby(gk.id).sum() / (n90 + 3)

    # consistency, starts, form
    full = dom[dom.mins >= 45].dropna(subset=["rating"])
    out["m_rating_sd"] = full.groupby("id").rating.std()
    out["m_big_games"] = (full.rating >= 7.5).groupby(full.id).mean()
    # v23 panel: start share over the 12 months before his reference date (valuation date for point-in-time rows,
    # last match otherwise); it was this season only, so summer training rows had none
    ref = pd.Series(asof if "as_of" in cur else {}, dtype=object)
    last_d = str(dom["date"].max())
    dom["_ref"] = dom["id"].map(ref).fillna(last_d) if len(ref) else last_d
    dom["_from"] = (pd.to_datetime(dom["_ref"]) - pd.Timedelta(days=365)).dt.strftime("%Y-%m-%d")
    win = dom[(dom["date"].astype(str) >= dom["_from"]) & (dom["date"].astype(str) < dom["_ref"].astype(str))]
    tml = teams[teams.comp_id.isin(DOMESTIC)]
    tml = pd.concat([tml[["date", "home"]].rename(columns={"home": "team"}), tml[["date", "away"]].rename(columns={"away": "team"})])
    tml["team"] = tml["team"].astype(str); tml["date"] = tml["date"].astype(str)
    starts = win["position_id"].notna().groupby(win.id).sum()                 # FotMob gives a position to starters only
    lo = win.groupby("id")["_from"].first(); hi = win.groupby("id")["_ref"].first().astype(str)
    # each club's matches count from his first appearance there (the window's start for the first) to his next club's
    dates = {k: np.sort(v.to_numpy(str)) for k, v in tml.groupby("team").date}
    stints = win.assign(team=win.team_id.astype(str), date=win["date"].astype(str)).groupby(["id", "team"]).date.min().reset_index().sort_values("date")
    avail = {}
    for i, g in stints.groupby("id"):
        edges = [lo[i]] + list(g.date[1:]) + [hi[i]]
        avail[i] = sum(int(((dates[t] >= a) & (dates[t] < b)).sum()) for t, a, b in zip(g.team, edges, edges[1:]) if t in dates)
    avail = pd.Series(avail)
    out["m_start_share"] = (starts / avail.replace(0, np.nan)).clip(upper=1)
    full = full.assign(_ref=dom["_ref"].reindex(full.index))
    recent = full[full["date"].astype(str) >= (pd.to_datetime(full["_ref"]) - pd.Timedelta(days=120)).dt.strftime("%Y-%m-%d")]
    last5 = recent.sort_values("date").groupby("id").tail(5)
    out["m_form5"] = last5.groupby("id").rating.agg(lambda s: s.mean() if len(s) == 5 else np.nan)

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
