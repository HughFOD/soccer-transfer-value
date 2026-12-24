"""Season-dependent features built from the c_ (this season so far) and p_ (last season) columns.
Shared by build_dataset.py (live, as of today) and pit.py (as of each player's valuation date), so both
use exactly the same definitions."""
import numpy as np
import pandas as pd

FORWARD_POSITIONS = {"Centre-Forward", "Left Winger", "Right Winger", "Second Striker"}


def derive_season(df):
    fwd_mask = df["position"].isin(FORWARD_POSITIONS)
    df["min_cur"] = df["c_minutes"].fillna(0)
    df["min_prev"] = df["p_minutes"].fillna(0)
    df["starts_cur"] = df["c_games_starts"].fillna(0)
    df["starts_prev"] = df["p_games_starts"].fillna(0)
    # share of the most minutes anyone in his league has played so far (leagues are at different matchdays)
    df["minutes_share_cur"] = df["min_cur"] / df.groupby("league")["min_cur"].transform("max").clip(lower=1)
    for lg in ["GB1", "ES1", "L1", "IT1", "FR1"]:
        df["lg_" + lg] = (df["league"] == lg).astype(int)
    # Opta Power Rankings gap to the Premier League (same table as LEAGUE_GAP below)
    df["league_gap"] = df["league"].map({"GB1": 0.0, "ES1": 5.6, "IT1": 5.6, "L1": 6.3, "FR1": 7.1})
    df["ppg_cur"] = df["c_points_per_game"]

    # Two-season pooled, shrunk per-90 rates. Current season weighted 1.0, last season 0.75
    # (recency), and every rate shrunk toward the cohort mean with a 6x90 pseudo-sample so
    # a forward with 120 minutes can't post an extreme rate (plan.md next step #1).
    W_PREV, K = 0.75, 6.0
    nineties = df["c_minutes_90s"].fillna(0) + W_PREV * df["p_minutes_90s"].fillna(0)
    df["pooled_90s"] = nineties
    fwd_mask = df["position"].isin(FORWARD_POSITIONS)
    rate_defs = {
        "gls_per90": "goals", "ast_per90": "assists", "npg_per90": "goals_pens", "sh_per90": "shots",
        "sot_per90": "shots_on_target", "fouled_per90": "fouled", "crs_per90": "crosses",
        "int_per90": "interceptions", "tklw_per90": "tackles_won", "fls_per90": "fouls",
        "offsides_per90": "offsides", "penwon_per90": "pens_won",
    }
    for feat, col in rate_defs.items():
        tot = df["c_" + col].fillna(0) + W_PREV * df["p_" + col].fillna(0)
        # v23 panel: shrink toward his own position group's rate (was the forwards' rate for everyone, so keepers with
        # no minutes showed 2.5 shots per 90); keepers' outfield rates are left blank
        grp = df["position"].map(lambda x: "GK" if x == "Goalkeeper" else ("DF" if x in ("Centre-Back", "Left-Back", "Right-Back")
                                 else ("FW" if x in FORWARD_POSITIONS else "MF")))
        prior = pd.Series({g: tot[grp == g].sum() / max(nineties[grp == g].sum(), 1e-9) for g in grp.unique()})
        df[feat] = ((tot + K * grp.map(prior)) / (nineties + K)).where(grp != "GK")
    df["ga_per90"] = df["gls_per90"] + df["ast_per90"]
    df["npga_per90"] = df["npg_per90"] + df["ast_per90"]
    df["g_per_sh"] = (df["c_goals"].fillna(0) + W_PREV * df["p_goals"].fillna(0) + 0.5) / (
        df["c_shots"].fillna(0) + W_PREV * df["p_shots"].fillna(0) + 5)
    df["cards_per90"] = (df["c_cards_yellow"].fillna(0) + 3 * df["c_cards_red"].fillna(0)
                         + W_PREV * (df["p_cards_yellow"].fillna(0) + 3 * df["p_cards_red"].fillna(0))) / (nineties + K)
    # this-season-only signals (form)
    df["ga_cur"] = df["c_goals"].fillna(0) + df["c_assists"].fillna(0)
    df["ga_prev"] = df["p_goals"].fillna(0) + df["p_assists"].fillna(0)
    df["team_gd_per90"] = ((df["c_on_goals_for"].fillna(0) - df["c_on_goals_against"].fillna(0)
                            + W_PREV * (df["pl26_on_gf"].fillna(0) - df["pl26_on_ga"].fillna(0)))
                           / (df["c_minutes"].fillna(0) / 90 + W_PREV * df["pl26_pt_min"].fillna(0) / 90 + K))
    # breakout form: this season's G+A per 90 vs last season's (both shrunk), and fresh extensions
    _n_c = df["c_minutes_90s"].fillna(0); _n_p = df["p_minutes_90s"].fillna(0)
    _pr = df.loc[fwd_mask, "ga_per90"].median()
    df["ga90_cur_shrunk"] = (df["c_goals"].fillna(0) + df["c_assists"].fillna(0) + K * _pr) / (_n_c + K)
    df["ga90_prev_shrunk"] = (df["p_goals"].fillna(0) + df["p_assists"].fillna(0) + K * _pr) / (_n_p + K)
    df["form_jump"] = df["ga90_cur_shrunk"] - df["ga90_prev_shrunk"]
    df["recent_extension"] = (df["years_since_extension"] < 0.75).astype(int)
    df["experience_score"] = np.log1p(df["min_cur"] + df["min_prev"]) * (1 + df["international_caps"] / 50)
    return df
