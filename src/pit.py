"""v23: point-in-time training rows and live forecast rows.

The target is each player's Transfermarkt value on the date Transfermarkt set it (mv_date). Up to v22 the
features were measured in November, so a value set in June was "explained" by minutes, form, contracts and
Wikipedia pages from after June (the ML review's CRITICAL 1). This script writes:

  players_b5_pit.csv  one training row per player with features as of his mv_date:
                      - this season's counts (FBref c_ columns) cut to the share he played before mv_date,
                        measured from FotMob's match-by-match data (goals, assists, shots by their own share)
                      - age, contract, years at club, extension measured at mv_date; a contract or club he
                        only got after mv_date is unknown (blank), and a summer mover is placed in last season's
                        league with no squad-strength figure
                      - injuries as of mv_date; months_since_valuation = 0 (the value is fresh by definition)
                      - r27 = share of his 2026-27 league minutes played before mv_date (for underlying.py PIT=1)
  players_b5_fc.csv   one forecast row per player: today's features, with his CURRENT value as the previous
                      valuation and "now" as the valuation date. A model trained on the PIT rows applied here
                      says where Transfermarkt's next update should put him.
"""
import json
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from derive import derive_season  # noqa: E402
from extras import injury_youth_features  # noqa: E402
from snapshot import SNAPSHOT as TODAY  # noqa: E402  (same anchor as build_dataset.py)

ROOT = Path(__file__).resolve().parents[1]
RAW, INTERIM = ROOT / "data/raw", ROOT / "data/interim"
LEAGUE_FM = {"GB1": 47, "ES1": 87, "IT1": 55, "L1": 54, "FR1": 53}
FM_LEAGUE_TM = {v: k for k, v in LEAGUE_FM.items()}
CUR = "2026/2027"

df = pd.read_csv(INTERIM / "players_b5.csv", low_memory=False)
df["id"] = df["id"].astype(str)
D = lambda s: pd.to_datetime(s, errors="coerce")
mv_date = D(df["mv_date"]).fillna(pd.Timestamp(TODAY))   # unvalued players: as of today
live = D(df["live_date"]).iloc[0]

# ---------------------------------------------------------------- match-by-match this season (league only)
mj = json.load(open(RAW / "fotmob_matches.json"))
cols = mj["cols"] + mj["keys"]
first = lambda v: v[0] if isinstance(v, list) else v
need = ["match_id", "comp_id", "season", "player_id", "team_id", "minutes_played", "goals", "assists",
        "total_shots", "ShotsOnTarget", "expected_goals"]
ix = [cols.index(c) for c in need]
m = pd.DataFrame([[r[i] for i in ix] for r in mj["rows"]], columns=need)
m = m[(m.season == CUR) & m.comp_id.isin(FM_LEAGUE_TM)]
for c in need[5:]:
    m[c] = pd.to_numeric(m[c].map(first), errors="coerce").fillna(0)
teams = pd.DataFrame(mj["teams"], columns=["match_id", "date", "season", "comp_id", "home", "away", "hg", "ag", "hxg", "axg"])
teams["date"] = D(teams["date"])
_dup = teams.duplicated(["date", "home", "away"], keep="first")      # same fixture stored twice (see matchstats.load)
m = m[~m.match_id.astype(str).isin(set(teams.loc[_dup, "match_id"].astype(str)))]
teams = teams[~_dup].reset_index(drop=True)
m = m.merge(teams[["match_id", "date"]], on="match_id")
# all league matches (both seasons) for the rolling 12-month window in per_game()
mall = pd.DataFrame([[r[i] for i in ix] for r in mj["rows"]], columns=need)
mall = mall[mall.comp_id.isin(FM_LEAGUE_TM) & ~mall.match_id.astype(str).isin(set(teams.loc[_dup, "match_id"].astype(str)) if False else set())]
for c in ("minutes_played", "goals", "assists"):
    mall[c] = pd.to_numeric(mall[c].map(first), errors="coerce").fillna(0)
mall = mall.merge(teams[["match_id", "date"]], on="match_id")
mall = mall[mall.minutes_played > 0].assign(player_id=lambda d: d.player_id.astype(str), team_id=lambda d: d.team_id.astype(str))
by_player_all = {k: g for k, g in mall.groupby("player_id")}
tl_all = teams[teams.comp_id.isin(FM_LEAGUE_TM)]
tl_all = pd.concat([tl_all[["date", "home"]].rename(columns={"home": "team"}), tl_all[["date", "away"]].rename(columns={"away": "team"})])
tl_all["team"] = tl_all["team"].astype(str)
m["player_id"] = m["player_id"].astype(str)
m = m[m.minutes_played > 0]
lgm = teams[(teams.season == CUR) & teams.comp_id.isin(FM_LEAGUE_TM)]

fm_of = df["fm_id"].astype(str).str.replace(r"\.0$", "", regex=True).where(df["fm_id"].notna())
by_player = {k: g for k, g in m.groupby("player_id")}
team_of = m.sort_values("date").groupby("player_id").team_id.last().astype(str).to_dict()

# team points per game in league matches (for ppg_cur)
tp = pd.concat([lgm.assign(team=lgm.home.astype(str), pts=np.select([lgm.hg > lgm.ag, lgm.hg == lgm.ag], [3, 1], 0)),
                lgm.assign(team=lgm.away.astype(str), pts=np.select([lgm.ag > lgm.hg, lgm.hg == lgm.ag], [3, 1], 0))])
tp = tp[tp.hg.notna()]


def team_ppg(team, upto):
    t = tp[(tp.team == team) & (tp.date < upto)] if upto is not None else tp[tp.team == team]
    return t.pts.mean() if len(t) else np.nan


N_GAMES = {"GB1": 38, "ES1": 38, "IT1": 38, "L1": 34, "FR1": 34}


def team_games(fid, lg, upto):
    """League matches his team had played before `upto` (FotMob results; league schedule share if unlinked)."""
    tm_ = team_of.get(fid) if isinstance(fid, str) else None
    if tm_:
        return int(((tp.team == tm_) & (tp.date < upto)).sum())
    g = lgm[lgm.comp_id == LEAGUE_FM.get(lg, -1)]
    return 2 * float((g.date < upto).sum()) / (N_GAMES.get(lg, 38) / 2 + 1)   # matches so far x 2 / teams


def per_game(X, as_of):
    """v23: this season's minutes, starts and goals+assists per team match played so far, so a row from October
    and a row from December are on the same scale (raw season totals grow through the season, and the forecast
    rows have twice the minutes any training row has)."""
    n = np.array([team_games(f_, lg, d) for f_, lg, d in zip(fm_of, X["league"], as_of)], float)
    k = np.where(n > 0, 1 / np.maximum(n, 1), 0.0)
    X["team_games_cur"] = n
    X["min_cur"] = (X["min_cur"] * k).clip(upper=90)
    X["starts_cur"] = (X["starts_cur"] * k).clip(upper=1)
    X["ga_cur"] = X["ga_cur"] * k
    # v23 panel (keeper expert): "this season so far" is empty for the 2/3 of training rows valued in May-June but
    # full for every forecast row, so the model extrapolated. For linked players use the 12 months before the
    # reference date instead (minutes, starts and goals+assists per team league match), the same for both.
    for i, (f_, d) in enumerate(zip(fm_of, as_of)):
        g = by_player_all.get(f_) if isinstance(f_, str) else None
        if g is None:
            continue
        w = g[(g.date < d) & (g.date >= d - pd.Timedelta(days=365))]
        if not len(w):
            X.iat[i, X.columns.get_loc("min_cur")] = 0.0; X.iat[i, X.columns.get_loc("starts_cur")] = 0.0; X.iat[i, X.columns.get_loc("ga_cur")] = 0.0
            continue
        team = w.team_id.value_counts().index[0]
        tg = int(((tl_all.team == team) & (tl_all.date < d) & (tl_all.date >= d - pd.Timedelta(days=365))).sum())
        if tg <= 0:
            continue
        X.iat[i, X.columns.get_loc("min_cur")] = min(90.0, w.minutes_played.sum() / tg)
        X.iat[i, X.columns.get_loc("starts_cur")] = min(1.0, (w.minutes_played >= 60).sum() / tg)
        X.iat[i, X.columns.get_loc("ga_cur")] = (w.goals.sum() + w.assists.sum()) / tg
    X["minutes_share_cur"] = (X["min_cur"] / 90).clip(upper=1)
    X["experience_score"] = np.log1p(X["min_cur"] * 38 + X["min_prev"]) * (1 + X["international_caps"] / 50)
    return X


def league_share(lg, upto):
    g = lgm[lgm.comp_id == LEAGUE_FM.get(lg, -1)]
    return float((g.date < upto).mean()) if len(g) else 0.0


share = {}
for k in ("min", "goals", "assists", "shots", "sot"):
    share[k] = np.zeros(len(df))
ppg_shift = np.full(len(df), np.nan)
for i, (fid, d0, lg) in enumerate(zip(fm_of, mv_date, df["league"])):
    g = by_player.get(fid) if isinstance(fid, str) else None
    if g is None or not len(g):
        s = league_share(lg, d0)
        for k in share:
            share[k][i] = s
        continue
    b = g[g.date < d0]
    tot_min = g.minutes_played.sum()
    share["min"][i] = b.minutes_played.sum() / tot_min if tot_min else 0.0
    for k, c in (("goals", "goals"), ("assists", "assists"), ("shots", "total_shots"), ("sot", "ShotsOnTarget")):
        t = g[c].sum()
        share[k][i] = b[c].sum() / t if t else share["min"][i]
    tm_ = team_of.get(fid)
    if tm_:
        ppg_shift[i] = team_ppg(tm_, d0) - team_ppg(tm_, None)

# ---------------------------------------------------------------- point-in-time rows
P = df.copy()
r = share["min"]
P["r27"] = r
by_stat = {"c_goals": "goals", "c_assists": "assists", "c_shots": "shots", "c_shots_on_target": "sot",
           "c_goals_pens": "goals", "c_pens_made": "goals"}
skip = {"c_player", "c_birth_year", "c_position", "c_team", "c_comp_level", "c_points_per_game", "c_n_stints", "c_ppg_x_min"}
for c in [c for c in P.columns if c.startswith("c_") and c not in skip]:
    if pd.api.types.is_numeric_dtype(P[c]):
        P[c] = P[c] * share[by_stat[c]] if c in by_stat else P[c] * r
P["c_goals_assists"] = P["c_goals"].fillna(0) + P["c_assists"].fillna(0)
P["c_points_per_game"] = np.where(r > 0, P["c_points_per_game"] + np.nan_to_num(ppg_shift), np.nan)

# profile at the valuation date
dt_years_today = (pd.Timestamp(TODAY) - mv_date).dt.days / 365.25  # build_dataset measured these at TODAY
P["age"] = P["age"] - dt_years_today
P["age_sq"] = P["age"] ** 2
P["age_from_peak"] = (P["age"] - 26).abs()
P["caps_per_age"] = P["international_caps"] / (P["age"] - 16).clip(lower=1)
joined, ext, cend = D(P["joined_date"]), D(P["ext_date"]), D(P["contract_end"])
mover = joined > mv_date                     # joined his current club after Transfermarkt set this value
late_ext = ext > mv_date                     # contract extended after it
P["contract_years_left"] = ((cend - mv_date).dt.days / 365.25).where(~(mover | late_ext))
P["years_at_club"] = ((mv_date - joined).dt.days / 365.25).where(~mover)
P["new_signing"] = ((P["years_at_club"] < 0.5) & ~mover).astype(int)
P["years_since_extension"] = ((mv_date - ext).dt.days / 365.25).where(~late_ext)
P.loc[mover, "club_loo_log_mv"] = np.nan
for _c in ("log_wage", "annual_wage_eur"):      # his wage at the new club wasn't known at the valuation date
    if _c in P:
        P.loc[mover, _c] = np.nan

P["months_since_valuation"] = 0.0
P = derive_season(P)
P = per_game(P, mv_date)
prev_lg = P["p_comp_level"].fillna("")
prev_tm = np.select([prev_lg.str.contains("Premier League"), prev_lg.str.contains("La Liga"),
                     prev_lg.str.contains("Serie A"), prev_lg.str.contains("Bundesliga"), prev_lg.str.contains("Ligue 1")],
                    ["GB1", "ES1", "IT1", "L1", "FR1"], default="")
for lg in LEAGUE_FM:
    P.loc[mover, "lg_" + lg] = (prev_tm[mover] == lg).astype(int)
P.loc[mover, "league_gap"] = pd.Series(prev_tm, index=P.index)[mover].map(
    {"GB1": 0.0, "ES1": 5.6, "IT1": 5.6, "L1": 6.3, "FR1": 7.1}).fillna(10.0)

# injuries / youth as of the valuation date (season start: 1 Aug before it)
iy = []
dob = D(P["dob"])
for pid, b, caps, d0, fid in zip(P["id"], dob, P["international_caps"], mv_date, fm_of):
    d0 = d0.date()
    ss = date(d0.year if d0.month >= 8 else d0.year - 1, 8, 1)
    iy.append(injury_youth_features([pid], [b.date() if pd.notna(b) else None], [caps], d0, ss, [fid]).iloc[0])
iy = pd.DataFrame(iy, index=P.index)
for c in iy.columns:
    P[c] = iy[c]

# FotMob season numbers (xG, chances, defending; the stats view's XG/DEF groups): count only the part before mv_date
from fotmob import fotmob_features  # noqa: E402
_fm = fotmob_features(P, cur_key=[f"{k}|{CUR}" for k in ("premier_league", "la_liga", "bundesliga", "serie_a", "ligue_1")],
                      cur_scale=pd.Series(r, index=P.index))
for c in _fm.columns:
    if c in P and c not in ("fm_id",):
        P[c] = _fm[c]
P["as_of"] = mv_date.dt.strftime("%Y-%m-%d")
P["pit_mover"] = mover.astype(int)
P.to_csv(INTERIM / "players_b5_pit.csv", index=False)

# ---------------------------------------------------------------- forecast rows (today's features)
F = df.copy()
F["prev_val"] = F["fc_prev_val"]
F["months_since_prev"] = F["fc_months_since_prev"]
F["val_12m_before"] = F["fc_val_12m_before"]
F["peak_before"] = F["fc_peak_before"]
F["momentum_12m"] = F["fc_momentum_12m"]
F["n_valuations"] = F["fc_n_valuations"]
F["log_prev_val"] = np.log(F["prev_val"])
F["log_val_12m_before"] = np.log(F["val_12m_before"])
F["log_peak_before"] = np.log(F["peak_before"])
F["months_since_valuation"] = 0.0
F["mv_date"] = live.strftime("%Y-%m-%d")
F["is_fc"] = 1
# v23 panel: build_dataset measured age, contract and tenure at TODAY (16 Nov); forecast rows are as of `live`
_dt = (live - pd.Timestamp(TODAY)).days / 365.25
F["age"] = F["age"] + _dt
F["age_sq"] = F["age"] ** 2
F["age_from_peak"] = (F["age"] - 26).abs()
F["contract_years_left"] = F["contract_years_left"] - _dt
F["years_at_club"] = F["years_at_club"] + _dt
F["years_since_extension"] = F["years_since_extension"] + _dt
_iyf = []
for pid, b, caps, fid in zip(F["id"], D(F["dob"]), F["international_caps"], fm_of):
    _iyf.append(injury_youth_features([pid], [b.date() if pd.notna(b) else None], [caps], live.date(),
                                      date(live.year if live.month >= 8 else live.year - 1, 8, 1), [fid]).iloc[0])
_iyf = pd.DataFrame(_iyf, index=F.index)
for c in _iyf.columns:
    F[c] = _iyf[c]
F = per_game(F, pd.Series(live, index=F.index))
F.to_csv(INTERIM / "players_b5_fc.csv", index=False)

print(f"pit rows {len(P)}: movers {int(mover.sum())}, late extensions {int(late_ext.sum())}, "
      f"no 2026-27 minutes before valuation {int((r == 0).sum())}, partial {int(((r > 0) & (r < 1)).sum())}")
print("median this-season minutes: live", int(df.c_minutes.median()), "| at valuation", int(P.c_minutes.median()))
print("forecast rows", len(F), "as of", live.date())
