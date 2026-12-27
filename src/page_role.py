"""Role scores shown on the page. Display only: nothing here reaches underlying_b5.csv, whose columns are model inputs.

Three differences from the role_score the models read (both from the Dec 2026 fairness check):
  1. League strength. Match ratings, dribbles, passing accuracy and similar come easier outside the Premier League.
     LEAGUE_SHIFT is how much, measured on the same players before and after changing league. Goals, shots, chances
     and assists are already converted in underlying.py. Goalkeepers are left alone: they were not tested.
  2. Centre-backs. Clearances and recoveries mostly show how much defending a team has to do, so they are dropped,
     and the match rating is added at double weight, as for wingers. FotMob's duels won is headers plus ground
     duels, so using it next to two header stats counted headers three times: ground duels are used instead, and
     the two header stats share one weight.
  3. Defensive midfielders. Duels won also counts every tackle, which is scored on its own, so tackles are taken out of
     the duels (m_duels_other: headers, dribbles and fouls won).
"""
import numpy as np
import pandas as pd

import underlying as U

ROLE_KEYS = {**U.ROLE_KEYS, "CB": ["m_aerial_pct", "m_aerials_won", "m_ground_duel_pct", "m_pass_pct", "m_pass_share",
                                   "m_line_breaking", "rating"],
             "DM": ["m_duels_other" if k == "m_duel_share" else k for k in U.ROLE_KEYS["DM"]]}
ROLE_W = {**U.ROLE_W, "CB": {"rating": 2, "m_aerial_pct": 0.5, "m_aerials_won": 0.5}}
# difference from the Premier League, pulled toward zero where few players moved. Counts: log scale. Ratios: share.
# Rating: points. Counts from season lists rest on 164 movers, rating on 151, the match-only stats (m_) on 42.
LEAGUE_SHIFT = {
    "rating": {"ES1": 0.1511, "L1": 0.2531, "IT1": 0.1720, "FR1": 0.2830},
    "dribbles": {"ES1": 0.2394, "L1": 0.2719, "IT1": 0.0341, "FR1": 0.0013},
    "tackles": {"ES1": -0.0173, "L1": -0.1236, "IT1": -0.0596, "FR1": -0.1087},
    "interceptions": {"ES1": -0.0052, "L1": 0.0545, "IT1": -0.0212, "FR1": 0.0881},
    "recoveries": {"ES1": 0.0163, "L1": 0.1102, "IT1": 0.0026, "FR1": 0.0470},
    "clearances": {"ES1": -0.0002, "L1": 0.0255, "IT1": -0.1388, "FR1": -0.0930},
    "m_touches_box": {"ES1": 0.1150, "L1": 0.2453, "IT1": 0.1791, "FR1": 0.1993},
    "m_final_third": {"ES1": 0.0073, "L1": 0.0886, "IT1": 0.0789, "FR1": 0.0788},
    "m_aerials_won": {"ES1": -0.0179, "L1": -0.0068, "IT1": -0.0775, "FR1": -0.1832},
    "m_aerial_pct": {"ES1": 0.0761, "L1": -0.0000, "IT1": 0.0183, "FR1": 0.0527},
    "m_duel_share": {"ES1": 0.0392, "L1": 0.0041, "IT1": 0.0015, "FR1": 0.0108},
    "m_pass_pct": {"ES1": 0.0283, "L1": 0.0079, "IT1": 0.0268, "FR1": 0.0514},
}
LEAGUE_SHIFT["m_duels_other"] = LEAGUE_SHIFT["m_duel_share"]     # not measured on its own: nearly the same stat
RATIO = {"rating", "m_duels_other", "m_aerial_pct", "m_duel_share", "m_pass_pct"}


def league_mix(long):
    """Share of each player's weighted minutes by league: over all seasons, and (m_) over the two with match data."""
    n = long["w"] * long["n90"]
    recent = long["season"].astype(str).isin(["26", "27"])
    out = {}
    for name, use in (("", n), ("m_", n * recent)):
        total = use.groupby(long["id"]).sum().replace(0, np.nan)
        for lg in ("ES1", "L1", "IT1", "FR1"):
            out[name + lg] = use.where(long["league"] == lg, 0).groupby(long["id"]).sum() / total
    return pd.DataFrame(out).fillna(0)


def _fair(values, metric, mix):
    pre = "m_" if metric.startswith("m_") else ""
    shift = sum(mix[pre + lg] * s for lg, s in LEAGUE_SHIFT[metric].items())
    return values - shift if metric in RATIO else values * np.exp(-shift)


def page_scores(feats, long, defending):
    """feats: underlying.py's table indexed by id. Returns role_score and the p_ percentiles the page shows."""
    mix = league_mix(long).reindex(feats.index).fillna(0)
    feats = feats.assign(u_m_duels_other=feats["page_m_duels_other"], p_m_duels_other=np.nan)
    role, keeper = feats["role"], feats["role"] == "GK"
    enough = feats["u_pooled_90s"] >= 5
    out = feats[[c for c in feats if c.startswith("p_")]].copy()
    for m in LEAGUE_SHIFT:
        fair = _fair(feats["u_" + m], m, mix).where(enough & ~keeper)
        out["p_" + m] = fair.groupby(role).rank(pct=True).where(~keeper, out["p_" + m])
    d = defending.reindex(feats.index)
    ranks = {k: _fair(d["u_" + k], k, mix).groupby(role).rank(pct=True) for k in U.DEF_KEYS}
    attacker = role.isin(list(U.DEF_SHARE))
    for k, r in ranks.items():
        out["p_" + k] = out["p_" + k].where(~attacker, r)
    out["p_defending"] = pd.DataFrame(ranks).mean(axis=1, skipna=False).where(enough)

    def score(row, r):
        mean = lambda ks: row[["p_" + k for k in ks]].mean()
        if r == "AM":
            core, alt = mean(U.AM_CORE), np.fmax(mean(U.AM_PLAY), mean(U.AM_BOX))
            return (4 * core + 2 * alt) / 6 if core == core and alt == alt else core
        p = row[["p_" + k for k in ROLE_KEYS[r]]].astype(float).to_numpy()
        w = np.array([ROLE_W.get(r, {}).get(k, 1.0) for k in ROLE_KEYS[r]])
        have = ~np.isnan(p)
        return (p[have] * w[have]).sum() / w[have].sum() if have.any() else np.nan

    base = pd.Series([score(out.loc[i], r) if ok else np.nan for i, r, ok in zip(out.index, role, enough)], index=out.index)
    out["u_m_duels_other"] = feats["u_m_duels_other"]
    out.insert(0, "role_score", U.page_role_score(base, role, out["p_defending"]))
    return out
