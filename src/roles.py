"""v23 panel: roles from where players actually play (FotMob match position codes), not only Transfermarkt's label.

FotMob's position_id is a formation grid: tens = line (1 keeper, 3 back line, 5-7 midfield lines, 8 attacking
midfield line, 10-11 forwards), units = lane (1-9 across the pitch). Checked on known players: Dimarco 79 (left
wing-back), Hakimi 32, van Dijk 36, Saka 83, Haaland 115, Raya 11. A player is re-roled only when at least 60% of
900+ league minutes (both seasons) are in another role's slots, and only into FB, W or CB, where the Transfermarkt
label is most often wrong (wing-backs listed as midfielders, centre-backs used at full-back, wide midfielders who
are wingers). Writes data/interim/roles.csv (id, role, fm_role, share).
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ROLE = {"Goalkeeper": "GK", "Centre-Back": "CB", "Left-Back": "FB", "Right-Back": "FB", "Defensive Midfield": "DM",
        "Central Midfield": "CM", "Left Midfield": "CM", "Right Midfield": "CM", "Attacking Midfield": "AM",
        "Second Striker": "AM", "Left Winger": "W", "Right Winger": "W", "Centre-Forward": "CF"}


def slot(code):
    if code != code:
        return None
    c = int(code)
    line, lane = c // 10, c % 10
    if c == 11:
        return "GK"
    if line == 3:
        return "FB" if lane in (1, 2, 8, 9) else "CB"
    if line in (5, 6, 7):
        if lane in (1, 9) or (line in (5, 6) and lane in (2, 8)):
            return "FB"                       # wing-back slots
        if line == 7 and lane in (2, 8):
            return "W"                        # 4-4-2 wide midfielders
        return "MID"
    if line == 8:
        return "W" if lane in (2, 3, 7, 8) else "AM"
    if line >= 10:
        return "W" if lane in (2, 3, 7, 8) else "CF"
    return None


def main():
    d = json.load(open(ROOT / "data/raw/fotmob_matches.json"))
    c = d["cols"] + d["keys"]
    m = pd.DataFrame(d["rows"], columns=c)
    m = m[m.comp_id.isin([47, 87, 55, 54, 53])]
    m["mins"] = pd.to_numeric(m.minutes_played.map(lambda v: v[0] if isinstance(v, list) else v), errors="coerce").fillna(0)
    m["slot"] = m.position_id.map(slot)
    m = m[m.slot.notna()]
    p = pd.read_csv(ROOT / "data/interim/players_b5.csv", low_memory=False, usecols=["id", "position", "fm_id"])
    p["fm_id"] = p.fm_id.astype(str).str.replace(r"\.0$", "", regex=True)
    p["tm_role"] = p.position.map(ROLE).fillna("CM")
    m["player_id"] = m.player_id.astype(str)
    g = m.groupby(["player_id", "slot"]).mins.sum().unstack(fill_value=0)
    tot = g.sum(axis=1)
    top = g.idxmax(axis=1); share = g.max(axis=1) / tot.replace(0, np.nan)
    p["fm_role"] = p.fm_id.map(top); p["share"] = p.fm_id.map(share); p["fm_min"] = p.fm_id.map(tot)
    ok = (p.fm_min >= 900) & (p.share >= 0.6) & p.fm_role.isin(["FB", "W", "CB"]) & (p.fm_role != p.tm_role) & (p.tm_role != "GK")
    ok &= ~(((p.tm_role == "FB") & (p.fm_role == "W")) | ((p.tm_role == "W") & (p.fm_role == "FB")))   # wing-back slots are ambiguous
    p["role"] = np.where(ok, p.fm_role, p.tm_role)
    # Transfermarkt's "Left/Right Midfield" are wide players, not central midfielders: wing-back or winger, whichever
    # he plays more, and winger without match positions
    wide = p.position.isin(["Left Midfield", "Right Midfield"])
    fb, w_ = (p.fm_id.map(g[k] if k in g else {}).fillna(0) for k in ("FB", "W"))
    p.loc[wide, "role"] = np.where(fb[wide] > w_[wide], "FB", "W")
    # central or defensive midfielders who mostly play as a number 10
    ten = p.tm_role.isin(["CM", "DM"]) & (p.fm_role == "AM") & (p.fm_min >= 900) & (p.share >= 0.6)
    p.loc[ten, "role"] = "AM"
    ok = p.role != p.tm_role
    p[["id", "role", "tm_role", "fm_role", "share"]].to_csv(ROOT / "data/interim/roles.csv", index=False)
    ch = p[ok]
    print("re-roled", len(ch), "players:", ch.groupby(["tm_role", "role"]).size().to_dict())


if __name__ == "__main__":
    main()
