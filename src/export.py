"""Fit final models on all data and export everything the site needs.

out/site_data.json : every player (all positions) with OOF predictions, per-position metrics, importances,
                     model comparison, club context, calculator priors + both models (trees + ridge).
v14 (2026-11-20): all positions; OOF from src/allpos.py (folds over all players); stats-only model = stats_xg.
"""
import json, sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import train as T  # noqa: E402
import aug_eval as A  # noqa: E402   (v17 youth model: past-season rows + AUG features)

ROOT = Path(__file__).resolve().parents[1]
INTERIM, OUT = ROOT / "data/interim", ROOT / "out"
CUR, HIST = A.load()
df = CUR                                         # T.df plus the AUG columns (same rows, same order)
import os
# v19: env-driven so the five-league build (INPUT=players_b5.csv HIST=hist_rows_b5.csv) shares this script
FULL_FS = os.environ.get("FULL_FS", "full_iy")       # v17: + injury and youth-international features
STATS_FS = os.environ.get("STATS_FS", "stats_xg")
TAGS = "_" + os.environ["TAG"] if os.environ.get("TAG") else ""
oof = pd.read_pickle(INTERIM / f"oof_allpos_{FULL_FS}_change_et{os.environ.get('FULL_TAG', TAGS)}.pkl")
# v17: players aged 21 or under use the youth model (today + past summers weighted 0.3); OOF from src/aug_eval.py
V19 = os.environ.get("V19") == "1"
for k in ("lgbm", "ridge", "et", "blend"):
    oof[k] = oof[k].copy()
FORECAST = os.environ.get("FORECAST") == "1" and T.PIT
INFL = float(os.environ.get("INFLATION", "0.10"))                                     # same as build_dataset.py
from snapshot import SNAPSHOT  # noqa: E402
_nx = INTERIM / "next_update.json"                                                     # the usual day of the next update, from src/winter.py
NEXT_UPDATE = pd.Timestamp(os.environ.get("NEXT_UPDATE") or (json.load(open(_nx))["date"] if _nx.exists() else "2026-12-15"))
if FORECAST:
    # Accuracy, ranges and drivers come from the point-in-time model (features as of each valuation date). The
    # estimate shown for each player is that model's forecast from today's numbers, with his current value as
    # the previous valuation: where Transfermarkt's next update should put him. The v17 Premier League average and
    # the young-player average estimated the current value rather than the next one, so they are not used.
    YOUTH_AGE = -1
    df["model_used"] = np.where(df.prev_val.notna(), "full", "level")
    _fc = pd.read_pickle(INTERIM / os.environ["FC_FULL"]); _fcd = dict(zip(_fc["ids"], _fc["fc"]))
    _fs = pd.read_pickle(INTERIM / os.environ["FC_STATS"]); _fsd = dict(zip(_fs["ids"], _fs["fc"]))
elif V19:
    # v19: one model trained on all five leagues (past seasons and the youth model no longer helped: src/aug_eval.py).
    # Premier League players: 50/50 average with the v17 Premier League-only estimate (out-of-fold, same players):
    # PL median error 9.1% (v17) / 9.4% (five leagues) -> 8.5% averaged; mean 13.7 / 13.8 -> 13.4.
    YOUTH_AGE = -1
    v17 = pd.read_csv(INTERIM / "players_all.csv", low_memory=False)
    v17 = v17[v17.market_value_eur.notna()].reset_index(drop=True)
    o17 = pd.read_pickle(INTERIM / "oof_allpos_full_iy_change_et.pkl")["blend"].copy()
    _c, _y, _res = pd.read_pickle(INTERIM / "aug_eval.pkl")
    _yd = dict(zip(_c["id"].astype(str), _res["E1w0.3"]))
    _m = ((v17.age <= 21) & v17["id"].astype(str).isin(_yd)).to_numpy()
    o17[_m] = [_yd[i] for i in v17["id"].astype(str)[_m]]
    pl17 = dict(zip(v17["id"].astype(str), o17))
    _pl = (df.league == "GB1").to_numpy() & df["id"].astype(str).isin(pl17).to_numpy()
    oof["blend"][_pl] = 0.5 * oof["blend"][_pl] + 0.5 * np.array([pl17[i] for i in df["id"].astype(str)[_pl]])
    df["model_used"] = np.where(_pl, "full+pl", np.where(df.prev_val.notna(), "full", "level"))
    if os.environ.get("YOUNG_OOF"):
        # v21: under-21s outside the Premier League: average with a model trained only on players aged 23 and under
        # (median error for that group 29.4% -> 28.2%; it hurt everyone else, so it is used for this group only)
        _yo = df[df.age <= 23]
        _yd = dict(zip(_yo["id"].astype(str), pd.read_pickle(INTERIM / os.environ["YOUNG_OOF"])["blend"]))
        _ym = ((df.age <= 21) & (df.league != "GB1")).to_numpy() & df["id"].astype(str).isin(_yd).to_numpy()
        oof["blend"][_ym] = 0.5 * oof["blend"][_ym] + 0.5 * np.array([_yd[i] for i in df["id"].astype(str)[_ym]])
        df.loc[_ym, "model_used"] = "full+young"
else:
    _c, _y, _res = pd.read_pickle(INTERIM / f"aug_eval{TAGS}.pkl")
    _youth_oof = dict(zip(_c["id"].astype(str), _res["E1w0.3"]))
    YOUTH_AGE = 21
    _ym = ((df.age <= YOUTH_AGE) & df["id"].astype(str).isin(_youth_oof)).to_numpy()
    oof["blend"][_ym] = [_youth_oof[i] for i in df["id"].astype(str)[_ym]]
    df["model_used"] = np.where(_ym, "youth", np.where(df.prev_val.notna(), "full", "level"))
YOUTH_W = 0.3
if os.environ.get("SF_OOF"):   # v20: stats view = deep-metric stats-first model (src/stats_first.py OOF)
    _sf = pd.read_pickle(INTERIM / os.environ["SF_OOF"])
    _sfd = dict(zip(_sf["ids"], _sf["oof"]))
    oof_stats = {"blend": np.array([_sfd[i] for i in df["id"].astype(str)])}
else:
    oof_stats = pd.read_pickle(INTERIM / f"oof_allpos_{STATS_FS}{TAGS}.pkl")
fwd = np.arange(len(df))                      # every player is scored now
y = np.log(df.market_value_eur.to_numpy())
CHOSEN = "blend"   # 50/50 LightGBM + ridge on log value

POS3 = ["pos_DF", "pos_MF", "pos_GK"]
models = {}
_specs = [("full", T.FEATURE_SETS[FULL_FS] + POS3), ("youth", A.AUG), ("stats_only", T.FEATURE_SETS[STATS_FS] + POS3)]
if V19:
    _specs = [x for x in _specs if x[0] != "youth"]
for name, feats in _specs:
    X, yy = df[feats], np.log(df.market_value_eur.to_numpy())
    W = None
    if name in ("full", "youth"):   # learn log(value / previous valuation) on players that have one
        has = df.prev_val.notna().to_numpy()
        X, yy = X[has], yy[has] - np.log(df.prev_val.to_numpy()[has])
    if name == "youth":             # plus the past-season snapshots, weighted 0.3
        X = pd.concat([X, HIST[feats]])
        yy = np.concatenate([yy, np.log(HIST.market_value_eur.to_numpy()) - np.log(HIST.prev_val.to_numpy())])
        W = np.concatenate([np.ones(int(has.sum())), np.full(len(HIST), YOUTH_W)])
    p = T.tune(X.reset_index(drop=True), yy, seed=7)
    m = T.lgbm(p).fit(X, yy, **({} if W is None else {"sample_weight": W}))
    imp = pd.Series(m.booster_.feature_importance("gain"), index=feats)
    imp = (imp / imp.sum()).sort_values(ascending=False)
    dump = m.booster_.dump_model()

    def slim(node):
        if "leaf_value" in node:
            return {"v": node["leaf_value"]}
        return {"f": node["split_feature"], "t": node["threshold"], "dl": node["default_left"], "iv": node.get("internal_value", 0.0),
                "mt": node["missing_type"], "l": slim(node["left_child"]), "r": slim(node["right_child"])}
    rp = T.ridge().fit(X, yy, **({} if W is None else {"ridgecv__sample_weight": W}))
    imp_, sc_, rg_ = rp.steps[0][1], rp.steps[1][1], rp.steps[2][1]
    ridge_exp = {"impute": [float(v) for v in imp_.statistics_], "ind": [int(i) for i in imp_.indicator_.features_],
                 "mean": sc_.mean_.tolist(), "scale": sc_.scale_.tolist(), "coef": rg_.coef_.tolist(),
                 "intercept": float(rg_.intercept_), "alpha": float(rg_.alpha_)}
    et_exp = None
    if name in ("full", "youth"):   # v16: third model, Extra Trees (same settings as src/allpos.py), exported as flat arrays
        from sklearn.ensemble import ExtraTreesRegressor
        from sklearn.impute import SimpleImputer
        from sklearn.pipeline import make_pipeline
        ep = make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
                           ExtraTreesRegressor(n_estimators=150, min_samples_leaf=4, max_features=0.5, n_jobs=2, random_state=0)).fit(X, yy, **({} if W is None else {"extratreesregressor__sample_weight": W}))
        ei, ef = ep.steps[0][1], ep.steps[1][1]
        trees = []
        for est in ef.estimators_:
            t = est.tree_
            trees.append({"f": t.feature.tolist(), "t": [round(float(v), 4) for v in t.threshold],
                          "l": t.children_left.tolist(), "r": t.children_right.tolist(),
                          "v": [round(float(v), 4) for v in t.value[:, 0, 0]]})
        et_exp = {"impute": [float(v) for v in ei.statistics_], "ind": [int(i) for i in ei.indicator_.features_], "trees": trees,
                  "check": ep.predict(X.iloc[:5]).tolist()}
    models[name] = {"et": et_exp, "target": "change" if name in ("full", "youth") else "level", "features": feats, "params": p, "trees": [slim(t["tree_structure"]) for t in dump["tree_info"]], "ridge": ridge_exp,
                    "importance": [[k, round(float(v), 4)] for k, v in imp.items()],
                    "check": {"x": X.iloc[:5].to_numpy().tolist(), "pred": m.predict(X.iloc[:5]).tolist(),
                              "ridge": rp.predict(X.iloc[:5]).tolist()}}
    print(name, p, "top:", imp.head(8).round(3).to_dict())

import ranges as R
if FORECAST:
    # display rows: today's features (T.FC), in the training rows' order, with the real valuation history restored
    _ids = df["id"].astype(str)
    f = T.FC.assign(id=T.FC["id"].astype(str)).drop_duplicates("id").set_index("id").loc[_ids].reset_index()
    f.index = df.index
    _live = pd.read_csv(INTERIM / "players_b5.csv", low_memory=False).assign(id=lambda d: d["id"].astype(str)).set_index("id").loc[_ids]
    for c in ("prev_val", "months_since_prev", "val_12m_before", "peak_before", "mv_date", "months_since_valuation"):
        f[c] = _live[c].to_numpy()
    f["model_used"] = "forecast"
    _c_full = np.array([_fcd[i] for i in _ids]); _c_stats = np.array([_fsd[i] for i in _ids])
    # v23 panel calibration of the forecast's level (statistician, red team, recruitment director):
    # 1. Transfermarkt chose to revalue rising players in season, so the point-in-time model learned "fresh
    #    in-season update = rise". The lean depends on direction, so it is set per cell - valued in season or in
    #    summer x last move up or down x under/over EUR 5m - to the median winter move that src/winter.py learned
    #    from past winters for the same cell (a nominal move; minus _restate it is in Nov 2026 money), instead of one constant.
    # 2. Out-of-fold, forecast changes for EUR 30m+ players overshoot (slope 0.78): scaled by 0.75.
    # 3. Under 10 pooled matches of data the change is capped at +-75%.
    _cur = np.log(f["market_value_eur"].to_numpy())
    _move = _c_full - _cur
    _wf = pd.read_csv(INTERIM / "winter_fc.csv").assign(id=lambda d: d["id"].astype(str)).drop_duplicates("id").set_index("id")
    _mvd = pd.to_datetime(f["mv_date"])
    _ins0 = ((_mvd.dt.month >= 7) & (_mvd.dt.month <= 11)).astype(int).to_numpy()
    _ins = np.where(_wf["insea"].reindex(_ids).notna().to_numpy(), _wf["insea"].reindex(_ids).to_numpy(), _ins0).astype(int)
    _last = np.log(f["market_value_eur"].to_numpy() / f["prev_val"].to_numpy())
    _up = np.where(np.isfinite(_last), _last > 0, True)
    _cheap = f["market_value_eur"].to_numpy() < 5e6
    _restate = np.log(1 + INFL) * ((NEXT_UPDATE - _mvd).dt.days.to_numpy() / 365.25)
    _wmove = _wf["winter_move"].reindex(_ids).to_numpy() - _restate
    DRIFT = {}
    for a in (0, 1):
        for b in (False, True):
            for c in (False, True):
                gm = (_ins == a) & (_up == b) & (_cheap == c) & np.isfinite(_move)
                if gm.sum() < 15:
                    continue
                tgt = np.nanmedian(_wmove[gm]) if np.isfinite(_wmove[gm]).sum() >= 15 else 0.0
                sh = float(np.median(_move[gm]) - tgt)
                DRIFT[f"{'in_season' if a else 'summer'}|{'up' if b else 'down'}|{'under5m' if c else '5m+'}"] = [round(sh, 4), int(gm.sum()), round(float(tgt), 4)]
                _move[gm] -= sh
    # young players by value band (owner and owner's owner reviews): shift every one of them, fitted on those with history
    _age, _v = f["age"].to_numpy(), f["market_value_eur"].to_numpy()
    for lo, hi in ((0, 5e6), (5e6, 20e6)):
        _yc = (_age <= 21) & (_v >= lo) & (_v < hi)
        for a in (0, 1):
            fit = _yc & (_ins == a) & np.isfinite(_move) & np.isfinite(_wmove)
            app = _yc & (_ins == a) & np.isfinite(_move)
            if fit.sum() >= 15:
                _move[app] -= np.median(_move[fit]) - np.median(_wmove[fit])
    # no usable value history -> nothing to calibrate against: keep the forecast within +-25% of "no change"
    _nw = ~np.isfinite(_wmove) & np.isfinite(_move)
    _move[_nw] = np.clip(_move[_nw] + _restate[_nw], -np.log(1.25), np.log(1.25)) - _restate[_nw]
    _star = f["market_value_eur"].to_numpy() >= 30e6
    _move[_star] = (_move[_star] + _restate[_star]) * 0.75 - _restate[_star]
    _thin = f["u_pooled_90s"].fillna(0).to_numpy() < 10 if "u_pooled_90s" in f else np.zeros(len(f), bool)
    _move[_thin] = np.clip(_move[_thin] + _restate[_thin], -np.log(1.75), np.log(1.75)) - _restate[_thin]
    _zero = _thin & (_live["min_cur"].fillna(0).to_numpy() == 0)      # no minutes at all this season: within +-25%
    _move[_zero] = np.clip(_move[_zero] + _restate[_zero], -np.log(1.25), np.log(1.25)) - _restate[_zero]
    _c_full = _cur + _move
    print("forecast lean removed per cell (shift, n, winter target):", DRIFT)
    f["pred_full"] = np.exp(_c_full)
    f["pred_stats"] = np.exp(_c_stats)
    _lo, _hi, RANGE_REPORT = R.fit(df, oof[CHOSEN], y, apply_df=T.FC.assign(id=T.FC["id"].astype(str)).drop_duplicates("id").set_index("id").loc[_ids].reset_index(), center=_c_full)
else:
    f = df.loc[fwd].copy()
    f["pred_full"] = np.exp(oof[CHOSEN])
    f["pred_stats"] = np.exp(oof_stats[CHOSEN])
    # v21: likely range for each estimate (src/ranges.py, 80% target coverage, checked by league and age)
    _lo, _hi, RANGE_REPORT = R.fit(f, oof[CHOSEN], y)
print("range coverage:", RANGE_REPORT)
f["range_lo"], f["range_hi"] = np.exp(_lo), np.exp(_hi)
if FORECAST:
    # v23 panel (economist, statistician): show Transfermarkt's own published number, not one restated to Nov 2026
    # money. TM doesn't inflate its values: in past winters summer-valued players' median move was exactly 0, so the
    # restated figure made every estimate look ~4% low. The forecast is converted to money of TM's next update
    # (mid-December) the same way, so a "no change" forecast equals the published value.
    _k = (1 + INFL) ** ((NEXT_UPDATE - pd.Timestamp(SNAPSHOT)).days / 365.25)
    f["tm_restated"] = f["market_value_eur"]
    f["market_value_eur"] = f["actual_value_reported"].astype(float)
    for c in ("pred_full", "pred_stats", "range_lo", "range_hi"):
        f[c] = f[c] * _k
f["gap_pct"] = 100 * (f.pred_full - f.market_value_eur) / f.market_value_eur
cols = ["name", "club", "position", "age", "market_value_eur", "pred_full", "pred_stats", "gap_pct",
        "mv_1y_ago", "mv_peak_1y_ago", "annual_wage_eur", "contract_years_left", "international_caps",
        "min_cur", "min_prev", "prev_season_league", "c_goals", "c_assists", "p_goals", "p_assists",
        "ga_per90", "sh_per90", "height_cm", "foot", "id", "nat",
        "starts_cur", "starts_prev", "c_shots", "p_shots", "c_shots_on_target", "p_shots_on_target",
        "years_at_club", "years_since_extension", "senior_intl", "current_intl", "english", "intl_goals",
        "mv_2y_ago", "is_winger", "actual_value_reported", "prev_val", "months_since_prev", "val_12m_before",
        "peak_before", "mv_date", "model_used", "injured_now", "days_out_season", "youth_caps", "pos_group", "xg_p90", "xa_p90", "def_contrib_p90", "fm_rating", "league", "range_lo", "range_hi"]
players = f[cols].astype(object).where(f[cols].notna(), None)
players["age"] = players["age"].map(lambda a: round(a, 1))
if FORECAST:   # the models use minutes per team match over 12 months; the table shows this season's minutes
    _mc = _live["min_cur"].fillna(0).to_numpy()
    _fmc = _live["fm_min_cur"].to_numpy() if "fm_min_cur" in _live else np.zeros(len(_mc))
    players["min_cur"] = np.where((_mc == 0) & (np.nan_to_num(_fmc) > 0), _fmc, _mc)   # FotMob minutes if FBref has no link
    # the same players' goals and assists this season (blank without an FBref link, so the page showed 0)
    _g27 = {}
    for _k, _e in json.load(open(ROOT / "data/raw/fotmob_2026.json")).items():
        if _k.endswith("|2026/2027"):
            for _i, _p in _e["players"].items():
                _a = _g27.setdefault(str(_i), [0, 0]); _a[0] += _p.get("goals") or 0; _a[1] += _p.get("goal_assist") or 0
    _fid = _live["fm_id"].astype(str).str.replace(r"\.0$", "", regex=True).to_numpy()
    for _j, _c in enumerate(("c_goals", "c_assists")):
        _blank = (_live["c_minutes"].isna() & _live["fm_id"].notna()).to_numpy()
        players[_c] = [_g27.get(i, [0, 0])[_j] if b else v for i, b, v in zip(_fid, _blank, players[_c])]
# v23 panel (red team): the stats view is meaningless on a handful of matches (Tuterov EUR 7.8m on 1.7 matches)
if "u_pooled_90s" in f:
    players.loc[(f["u_pooled_90s"].fillna(0) < 5).to_numpy(), "pred_stats"] = None
full_feats = list(dict.fromkeys(sum((m["features"] for m in models.values()), [])))   # union for the calculator
# nominal (as-published) history for the calculator inputs
from datetime import date as _date
raw = {str(k): v["mvh"] for k, v in json.load(open(ROOT / "data/raw/transfermarkt_big5_extra_2026.json")).items()}
for r in json.load(open(ROOT / "data/raw/transfermarkt_2026.json")):
    raw.setdefault(str(r["id"]), r["mvh"])
def nominal(pid):
    pts = sorted((datetime.strptime(d, "%d/%m/%Y").date(), v) for d, v, _ in raw.get(str(pid), []) if v)
    if len(pts) < 2:
        return None, None, None, None
    cur_d = pts[-1][0]; before = [(d, v) for d, v in pts[:-1] if d < cur_d]
    if not before:
        return None, None, None, None
    pd_, pv = before[-1]
    months = round((SNAPSHOT - pd_).days / 30.44, 1)
    anchor = _date(cur_d.year - 1, cur_d.month, min(cur_d.day, 28))
    old = [v for d, v in before if d <= anchor]
    return pv / 1e6, months, (old[-1] / 1e6 if old else None), max(v for _, v in before) / 1e6
nom = [nominal(i) for i in f["id"]]
players["prev_nom"], players["prev_months_ago"], players["v12_nom"], players["peak_nom"] = zip(*nom)
# v18: likely transfer fee = current TM value (today's money) x learned fee/value ratio
# (ratios were learned against the TM value at the time of each move, so the published value is the like-for-like base) (src/fee.py, 610 real transfers)
import pickle
FEE_YEAR = round(SNAPSHOT.year + SNAPSHOT.timetuple().tm_yday / 366, 1)
FEE = pickle.load(open(ROOT / "data/interim/fee_model.pkl", "rb"))
def fee_ratio(val, age, tenure, seller_pl):
    x = np.c_[np.log(np.minimum(val, FEE["cap"])), age, (age - 25) ** 2, np.clip(tenure, 0, 8),
              np.ones(len(val)), seller_pl, np.full(len(val), FEE_YEAR)]   # PL buyer, seller's league, today
    return (x - FEE["mu"]) / FEE["sd"] @ FEE["coef"] + FEE["b"]
_ten = f["years_at_club"].fillna(2.5).to_numpy(copy=True)
_seller_pl = (f.league == "GB1").astype(float).to_numpy(copy=True)
# On loan, the club that would sell him is the one that owns him: use his time there and its league, as the fee model
# was trained, not the months since the loan began and the league he is borrowed in.
import fee as _feemod
_own = json.load(open(ROOT / "data/raw/transfermarkt_transfers_2026.json"))
_own.update(json.load(open(ROOT / "data/raw/transfermarkt_big5_transfers_2026.json")))
_pls, _asof = _feemod.pl_clubs(_own), pd.Timestamp(_live["live_date"].iloc[0])
for _j, _i in enumerate(f["id"].astype(str)):
    _h = sorted((r for r in _own.get(_i, []) if not r[5] and str(r[0]) <= str(_asof.date())), key=lambda r: r[0])
    if not _h or "loan" not in str(_h[-1][3]).lower() or "end of loan" in str(_h[-1][3]).lower():
        continue
    _arr = [r[0] for r in _h[:-1] if r[2] == _h[-1][1] and "loan" not in str(r[3]).lower()]
    _ten[_j] = (_asof - pd.Timestamp(_arr[-1])).days / 365.25 if _arr else 2.5
    _seller_pl[_j] = float(_h[-1][1] in _pls)
_base = f.market_value_eur.to_numpy()
_lr = fee_ratio(np.maximum(_base, 2e6), f.age.to_numpy(), _ten, _seller_pl)   # v23 panel: no extrapolation below EUR 2m
_lr = np.minimum(_lr, np.log(2.0))
_b = np.where(_base >= 20e6, 1, 0)
_q = np.array([FEE["bands"]["small"][:2], FEE["bands"]["big"][:2]])[_b]
if "flat30" in FEE:   # v23: stars (€30m+) get the flat Premier League-buyer multiple, blended in from €25m to €35m
    _w = np.clip((_base - 25e6) / 10e6, 0, 1)
    _lr = (1 - _w) * _lr + _w * FEE["flat30"][1]
    _bb = np.array(FEE["flat30_band"][:2])
    _q = (1 - _w)[:, None] * _q + _w[:, None] * _bb[None, :]
# v23 panel (economist): contract left changes what a club can demand (Guehi went for EUR 23m on a EUR 55m value)
_ti = json.load(open(ROOT / "data/raw/tm_big5_raw.json"))["P"]
_loan = {k for k, r in _ti.items() if isinstance(r.get("info"), dict) and "On loan from:" in r["info"]}
_trf = json.load(open(ROOT / "data/raw/transfermarkt_transfers_2026.json"))
_loan |= {k for k, rows in _trf.items() if any(len(r) > 3 and r[3] == "End of loan" and str(r[0]) > max(SNAPSHOT.isoformat(), "2026-12-21") for r in rows)}
_onloan = f["id"].astype(str).isin(_loan).to_numpy()     # a loan's end is not his contract's end
# buy-back clauses (TM "Contract option", plus ones TM misses, e.g. Real Madrid's on Nico Paz): no asking price
BUYBACK_EXTRA = {"Nico Paz"}
_bb_ids = {k for k, r in _ti.items() if isinstance(r.get("info"), dict) and "buy-back" in str(r["info"].get("Contract option:", "")).lower()}
_buyback = (f["id"].astype(str).isin(_bb_ids) | f["name"].isin(BUYBACK_EXTRA)).to_numpy()
players["on_loan"] = _onloan
_cy = f["contract_years_left"].to_numpy()
_cf = np.where(_cy < 0.75, np.log(0.65), np.where(_cy < 2, np.log(0.92), 0.0))
_cf = np.where(np.isfinite(_cy) & ~_onloan, _cf, 0.0)
# keepers 26+ have sold at about 0.75x their value; no premium for them
_lr = np.where((f.position == "Goalkeeper").to_numpy() & (f.age.to_numpy() >= 26), np.minimum(_lr, 0.0), _lr)
_lr = _lr + _cf
players["fee_mid"] = _base * np.exp(_lr)
# Asking price: what a Premier League or other elite club could hold out for when selling a EUR 20m+ player -
# the upper quartile of 78 rich-seller-to-rich-buyer deals (1.35x; Caicedo 1.55, Rogers 1.53, Enzo 1.45, Rice 1.30),
# 1.15x above EUR 150m (no comparable deals), times the contract factor. A ceiling, not a forecast.
_cl = df.groupby("club")["club_loo_log_mv"].median() if "club_loo_log_mv" in df else pd.Series(dtype=float)
_elite = set(_cl[[c for c in _cl.index if c not in set(df.loc[df.league == "GB1", "club"])]].sort_values(ascending=False).head(15).index)
_rich = ((f.league == "GB1") | f.club.isin(_elite)).to_numpy() & (_base >= 20e6) & ~_onloan & ~_buyback & ~((f.position == "Goalkeeper").to_numpy() & (f.age.to_numpy() >= 26))
_nom = f["actual_value_reported"].to_numpy() if "actual_value_reported" in f else _base
players["ask"] = np.where(_rich, _nom * np.where(_nom > 150e6, 1.15, 1.35) * np.exp(_cf), np.nan)
players["ask"] = np.where(_rich, np.maximum(players["ask"].astype(float), players["fee_mid"].astype(float)), np.nan)   # never below the likely fee
players.loc[players["ask"].astype(float) <= players["fee_mid"].astype(float) * 1.01, "ask"] = None   # no second figure equal to the fee
# ---- v20 scouting card: role percentiles, underlying rates, season series, projection, similar players
UND = INTERIM / "underlying_b5.csv"
if os.environ.get("DEEP") == "1" and UND.exists():
    import underlying as U
    from sklearn.neighbors import NearestNeighbors
    ROLE_OF = f["position"].map(U.ROLE).fillna("CM")
    if (INTERIM / "roles.csv").exists():   # v23 panel: roles from FotMob match positions (src/roles.py)
        _r = pd.read_csv(INTERIM / "roles.csv")
        ROLE_OF = f["id"].astype(str).map(dict(zip(_r["id"].astype(str), _r["role"]))).fillna(ROLE_OF)
        players["plays_as"] = [None if r == t else r for r, t in zip(ROLE_OF, f["position"].map(U.ROLE).fillna("CM"))]
    ROLE_OF = ROLE_OF.to_numpy()
    players["role"] = ROLE_OF
    _po = pd.read_csv(INTERIM / "page_role.csv", dtype={"id": str}).set_index("id")["u_m_duels_other"]
    f["u_m_duels_other"] = f["id"].astype(str).map(_po)
    show_u = ["u_npxg", "u_xa", "u_xgot_minus_xg", "u_npg", "u_shots", "u_sot", "u_xg_per_shot", "u_chances", "u_bcc", "u_dribbles",
              "u_passes", "u_long_balls", "u_tackles", "u_interceptions", "u_clearances", "u_blocks", "u_recoveries", "u_def_contrib",
              "u_press_wins", "u_goals_prevented90", "u_rating",
              "u_m_touches_box", "u_m_final_third", "u_m_line_breaking", "u_m_crosses", "u_m_aerials_won", "u_m_aerial_pct",
              "u_m_ground_duel_pct", "u_m_dribbled_past", "u_m_pass_pct", "u_m_long_ball_pct", "u_m_gk_prevented90",
              "u_m_gk_prevent_rate", "u_m_gk_save_pct", "u_m_gk_claims90", "u_m_gk_sweeps90", "u_m_pass_rel", "u_m_pass_share", "u_m_lb_per100", "u_m_duel_share", "u_m_duels_other", "u_m_disp_per100", "gk_no1_seasons",
              "m_form5", "m_start_share", "eu_minutes", "eu_xgxa90", "wc_minutes", "wc_ga", "wiki_langs"]
    for c in show_u + ["role_score", "proj_xgxa90", "trend_xgxa90", "team_xg_pm", "team_xga_pm", "involvement", "u_pooled_90s"]:
        players[c] = [None if pd.isna(v) else round(float(v), 4) for v in f[c]]
    pcols = sorted({"p_" + k for ks in U.ROLE_KEYS.values() for k in ks} | {"p_npxg", "p_xa", "p_chances", "p_dribbles", "p_passes", "p_tackles", "p_recoveries", "p_press_wins"})
    pcols = [c for c in pcols if c in f]
    # the page's own role scores and percentiles (src/page_role.py); the models use f's own columns
    import page_role
    _ids = f["id"].astype(str)
    _p = pd.read_csv(INTERIM / "page_role.csv", dtype={"id": str}).set_index("id").reindex(_ids).set_index(f.index)
    players["role_score"] = [None if pd.isna(v) else round(float(v), 4) for v in _p["role_score"]]
    pcols = sorted(set(pcols) | {"p_" + k for ks in page_role.ROLE_KEYS.values() for k in ks})
    pct = _p[pcols + ["p_defending"]]
    # attackers' ball-winning rates leave out seasons with no defensive stats instead of counting them as zero
    _d = pd.read_csv(INTERIM / "page_defending.csv", dtype={"id": str}).set_index("id").reindex(_ids).set_index(f.index)
    _d = _d.where(f["role_score"].notna())
    _att = np.isin(ROLE_OF, list(U.DEF_SHARE))
    for k in U.DEF_KEYS:
        players["u_" + k] = [None if pd.isna(v) else round(float(v), 4) for v in f["u_" + k].where(~_att, _d["u_" + k])]
    pcols = list(pct.columns)
    players["pct"] = [[None if pd.isna(v) else round(float(v), 3) for v in row] for row in pct.to_numpy()]
    ser = json.load(open(INTERIM / "underlying_series.json"))
    players["series"] = [ser.get(str(i), []) for i in f["id"]]
    # similar players: same role, closest role-percentile profile + age (display only; not a model input)
    # similarity on the metrics that matter for the role (role keys), using the underlying per-90 rates (standardised
    # within role) so elite outliers match other elite players, plus age
    sim = [None] * len(f)
    for r in np.unique(ROLE_OF):
        ix = np.where(ROLE_OF == r)[0]
        cols = ["u_" + k for k in page_role.ROLE_KEYS[r] if "u_" + k in f]
        Z = f.iloc[ix][cols].astype(float)
        _have = Z.notna().mean(axis=1).to_numpy() >= 0.5
        Z = ((Z - Z.mean()) / Z.std().replace(0, 1)).fillna(0.0).to_numpy()
        Z = np.c_[Z, (f["age"].to_numpy()[ix] - 26) / 4]
        nn = NearestNeighbors(n_neighbors=min(40, len(ix))).fit(Z)
        _, nb = nn.kneighbors(Z)
        _v = f["market_value_eur"].to_numpy()
        for a, row in zip(ix, nb):
            cand = [int(ix[j]) for j in row if ix[j] != a and _have[j]]
            # v23: look-alikes at a similar level (a third to three times his value) first, then the rest
            near = [j for j in cand if _v[a] / 3 <= _v[j] <= _v[a] * 3]
            sim[a] = (near + [j for j in cand if j not in near])[:5]
    players["similar"] = sim
    DEEP_META = {"pct_cols": pcols, "role_keys": {r: ks + ["defending"] * (r in U.DEF_SHARE) for r, ks in page_role.ROLE_KEYS.items()}}
else:
    DEEP_META = None
players["fee_lo"] = _base * np.exp(_lr + _q[:, 0])
players["fee_hi"] = _base * np.exp(_lr + _q[:, 1])
players["years_at_club"] = f["years_at_club"].round(2).to_numpy()
players["fvec"] = [[None if pd.isna(v) else float(f"{float(v):.5g}") for v in row] for row in f[full_feats].to_numpy()]

# club context for the calculator (from every player at the club)
club = df.groupby("club").agg(league=("league", "first"), club_log_mv=("log_mv", "mean"), team_gd_per90=("team_gd_per90", "median"),
                              ppg_cur=("ppg_cur", "median"), n=("name", "size")).reset_index()
fw = df[df.is_forward == 1]
nine = fw.c_minutes_90s.fillna(0) + T_W if (T_W := 0.75) else None
priors = {}
for feat, col in {"fouled_per90": "fouled", "crs_per90": "crosses", "int_per90": "interceptions",
                  "tklw_per90": "tackles_won", "fls_per90": "fouls", "offsides_per90": "offsides",
                  "penwon_per90": "pens_won", "gls_per90": "goals", "ast_per90": "assists",
                  "npg_per90": "goals_pens", "sh_per90": "shots", "sot_per90": "shots_on_target"}.items():
    tot = fw["c_" + col].fillna(0) + 0.75 * fw["p_" + col].fillna(0)
    n90 = fw.c_minutes_90s.fillna(0) + 0.75 * fw.p_minutes_90s.fillna(0)
    priors[col] = float(tot.sum() / n90.sum())
med = {c: float(fw[c].median()) for c in ["years_since_extension", "height_cm", "ppg_cur", "team_gd_per90",
                                          "minutes_share_cur", "intl_goals", "cards_per90"]}
med_vec = {g: [None if pd.isna(v) else float(v) for v in df[df.pos_group == g][full_feats].median().to_numpy()]
           for g in ["FW", "MF", "DF", "GK"]}

comp = pd.read_csv(ROOT / "tracking/cmp_r11.csv")   # frozen forwards feature-set comparison, round 11
y_eur = np.exp(y)
ape_naive = ((df.prev_val - df.market_value_eur).abs() / df.market_value_eur).dropna()
ape_naive1y = ((df.mv_1y_ago - df.market_value_eur).abs() / df.market_value_eur).dropna()
by_pos = []
for g, label in [("FW", "Forwards"), ("MF", "Midfielders"), ("DF", "Defenders"), ("GK", "Goalkeepers")]:
    m = (df.pos_group == g).to_numpy()
    nv = ((df.prev_val - df.market_value_eur).abs() / df.market_value_eur)[m].dropna()
    by_pos.append(dict(group=g, label=label, n=int(m.sum()), **T.metrics(y[m], oof[CHOSEN][m]),
                       stats=T.metrics(y[m], oof_stats[CHOSEN][m]), naive_median_ape=round(100 * nv.median(), 1)))
site = {
    "deep": DEEP_META,
    "range_report": RANGE_REPORT,
    "forecast_drift": DRIFT if FORECAST else None,
    "meta": {"snapshot": SNAPSHOT.isoformat(), "n_players": int(len(f)), "n_training": int(len(df)), "by_pos": by_pos,
             "features_union": full_feats, "logged": "2026-11-20", "youth_age": YOUTH_AGE,
             # walk-forward test (src/aug_eval.py): trained only on earlier summers, predicting a later summer
             "walk_forward": [
                 {"train": "summer 2024", "test": "summer 2025", "n": 695, "model": {"median": 10.5, "mean": 14.6, "within25": 83.2}, "naive": {"median": 14.8, "mean": 18.7, "within25": 71.1}},
                 {"train": "summers 2024-25", "test": "summer 2026", "n": 679, "model": {"median": 9.4, "mean": 13.5, "within25": 83.9}, "naive": {"median": 16.3, "mean": 20.4, "within25": 66.9}}],
             "metrics": T.metrics(y, oof[CHOSEN]), "metrics_stats": T.metrics(y, oof_stats[CHOSEN]),
             "inflation": 0.10, "naive1y_median_ape": round(100 * ape_naive1y.median(), 1), "naive1y_mean_ape": round(100 * ape_naive1y.mean(), 1),
             "naive_within25": round(100 * (ape_naive <= 0.25).mean(), 1),
             "naive_median_ape": round(100 * ape_naive.median(), 1), "naive_mean_ape": round(100 * ape_naive.mean(), 1),
             "max_cur_minutes": float(df.c_minutes.max()),
             "max_min_by_league": {k: float(v) for k, v in df.groupby("league").min_cur.max().items()},
             "league_gap": {"GB1": 0.0, "ES1": 5.6, "IT1": 5.6, "L1": 6.3, "FR1": 7.1},
             "by_league": [dict(league=lg, n=int((df.league == lg).sum()), **T.metrics(y[(df.league == lg).to_numpy()], oof[CHOSEN][(df.league == lg).to_numpy()]),
                                naive_median_ape=round(100 * ((df.prev_val - df.market_value_eur).abs() / df.market_value_eur)[df.league == lg].median(), 1))
                           for lg in ["GB1", "ES1", "L1", "IT1", "FR1"] if (df.league == lg).any()], "priors": priors, "medians": med,
             "max_minutes_cur": float(T.df.min_cur.max()), "median_fvec": med_vec,
             "fee": {"mu": FEE["mu"].tolist(), "sd": FEE["sd"].tolist(), "coef": FEE["coef"].tolist(), "b": float(FEE["b"]),
                     "cap": FEE["cap"], "bands": FEE["bands"], "n": FEE["n"], "year": FEE_YEAR}},
    "comparison": comp.to_dict("records"),
    "players": players.to_dict("records"),
    "clubs": club.round(4).to_dict("records"),
    "models": models,
}
OUT.mkdir(exist_ok=True)
def clean(o):
    if isinstance(o, float):
        return None if (o != o or o in (float("inf"), float("-inf"))) else o
    if isinstance(o, dict):
        return {k: clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (np.floating,)):
        return clean(float(o))
    if isinstance(o, (np.integer,)):
        return int(o)
    return o
json.dump(clean(site), open(OUT / "site_data.json", "w"), separators=(",", ":"), allow_nan=False)
print("players", len(players), "bytes", (OUT / "site_data.json").stat().st_size)
print(f.sort_values("market_value_eur", ascending=False)[["name", "market_value_eur", "pred_full", "pred_stats", "gap_pct"]].head(25).round(0).to_string())
