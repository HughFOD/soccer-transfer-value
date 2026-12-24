"""v23 panel (goalkeeper expert): a keeper-only correction to the stats view, built on standing.

For keepers the stats view's error is the largest (about 41% median), and keeping stats barely repeat. What tracks a
keeper's Transfermarkt value is standing: seasons as a No. 1, club level, European minutes, being his country's
current international. This fits a small ridge on the stats view's out-of-fold errors for keepers, with features as
of each valuation date (point-in-time rows), scored out of fold (5 folds x 10 repeats), and applies it only if it
beats the uncorrected stats view. It reads the raw stats-view OOF and forecast pickles and writes corrected copies
(*_gk.pkl; keepers only), so reruns never stack. Figures are in Nov 2026 money.
Run after stats_first.py (PIT=1), before export.py.
"""
import os
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import RepeatedKFold
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

os.environ.setdefault("PIT", "1"); os.environ.setdefault("DEEP", "1"); os.environ.setdefault("INPUT", "players_b5_pit.csv")
sys.argv = ["x"]
sys.path.insert(0, os.path.dirname(__file__))
import train as T  # noqa: E402

# reads stats_first's raw output and writes separate *_gk files (reruns never stack a second correction)
OOF, FC = T.INTERIM / "oof_sf_stats_deep_pit.pkl", T.INTERIM / "fc_sf_stats_deep_pit.pkl"
OOF_OUT, FC_OUT = T.INTERIM / "oof_sf_stats_deep_pit_gk.pkl", T.INTERIM / "fc_sf_stats_deep_pit_gk.pkl"


def feats(d):
    X = pd.DataFrame(index=d.index)
    X["age"] = d["age"]; X["age2"] = (d["age"] - 28) ** 2
    no1 = d["gk_no1_seasons"].fillna(0) if "gk_no1_seasons" in d else 0   # no season data = no seasons as No. 1
    X["no1"] = no1
    X["no1_club"] = no1 * d["club_loo_log_mv"].fillna(d["club_loo_log_mv"].median())
    X["club"] = d["club_loo_log_mv"]
    X["eu"] = np.log1p(d.get("eu_minutes", 0))
    X["intl"] = d.get("current_intl", 0)
    X["start"] = d.get("m_start_share", np.nan)
    X["n90"] = np.log1p(d.get("u_pooled_90s", 0).fillna(0))
    return X


def main():
    df = T.df
    o = pd.read_pickle(OOF); od = dict(zip(o["ids"], o["oof"]))
    oof = np.array([od[str(i)] for i in df["id"].astype(str)])
    y = np.log(df.market_value_eur.to_numpy())
    gk = (df.position == "Goalkeeper").to_numpy()
    X, r = feats(df[gk]), (y - oof)[gk]
    model = lambda: make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), RidgeCV(alphas=np.logspace(-1, 4, 26)))
    adj = np.zeros(gk.sum()); reps = 10
    for tr, te in RepeatedKFold(n_splits=5, n_repeats=reps, random_state=1).split(X):
        adj[te] += model().fit(X.iloc[tr], r[tr]).predict(X.iloc[te]) / reps
    ape = lambda p: 100 * np.median(np.abs(np.exp(p - y[gk]) - 1))
    before, after = ape(oof[gk]), ape(oof[gk] + adj)
    print(f"keepers (n {gk.sum()}): stats view median error {before:.1f}% -> {after:.1f}% with the standing correction")
    F = T.FC; f = pd.read_pickle(FC); fd = dict(zip(f["ids"], f["fc"]))
    fc = np.array([fd[str(i)] for i in F["id"].astype(str)])
    if after >= before:
        print("no gain: correction not applied")
        pd.to_pickle({"oof": oof, "ids": df["id"].astype(str).to_numpy()}, OOF_OUT)
        pd.to_pickle({"fc": fc, "ids": F["id"].astype(str).to_numpy()}, FC_OUT); return
    oof[gk] = oof[gk] + adj
    pd.to_pickle({"oof": oof, "ids": df["id"].astype(str).to_numpy()}, OOF_OUT)
    m = model().fit(X, r)
    fg = (F.position == "Goalkeeper").to_numpy()
    fc[fg] = fc[fg] + m.predict(feats(F[fg]))
    pd.to_pickle({"fc": fc, "ids": F["id"].astype(str).to_numpy()}, FC_OUT)
    for n in ("David Raya", "Gianluigi Donnarumma", "Jordan Pickford", "Gregor Kobel"):
        i = np.where(F.name.values == n)[0]
        if len(i):
            print(n, "stats view", round(np.exp(fc[i[0]]) / 1e6, 1))


if __name__ == "__main__":
    main()
