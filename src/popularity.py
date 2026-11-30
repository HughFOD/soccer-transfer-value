"""v21: popularity signal from Wikipedia (data/raw/wiki_pageviews.json, pulled 2026-11-30).

Transfermarkt ids map to Wikipedia through Wikidata (property P2446). For every player:
  wiki_langs         number of Wikipedia language editions with an article on him (fame across countries)
  wiki_has_en        has an English article
  wiki_views_12m     log mean monthly English page views over the 12 months before his current valuation
  wiki_views_3m      same over the 3 months before it
  wiki_trend         log(3-month mean / 12-month mean): is attention rising into the valuation?
  wiki_growth_prev   log(views in the 3 months before this valuation / the 3 months before the previous one)

All windows end the month before the valuation date, so nothing after Transfermarkt's decision leaks in.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

RAW = Path(__file__).resolve().parents[1] / "data/raw"
POP = ["wiki_langs", "wiki_has_en", "wiki_views_12m", "wiki_views_3m", "wiki_trend", "wiki_growth_prev"]


def _months_before(series, end, n):
    """Mean views over the n complete months before month `end` (a Timestamp)."""
    if series is None or pd.isna(end):
        return np.nan
    stop = end.to_period("M")
    vals = [v for p, v in series.items() if stop - n <= p < stop]
    return np.mean(vals) if vals else np.nan


def features(df):
    d = json.load(open(RAW / "wiki_pageviews.json"))
    pv = {k: {pd.Period(m[:4] + "-" + m[4:], "M"): v for m, v in rows} for k, rows in d["pv"].items()}
    ids = df["id"].astype(str)
    mv_date = pd.to_datetime(df["mv_date"], errors="coerce")
    prev_date = mv_date - pd.to_timedelta(df.get("months_since_prev", pd.Series(np.nan, index=df.index)) * 30.44, unit="D")
    out = pd.DataFrame(index=df.index)
    out["wiki_langs"] = [d["map"].get(i, {}).get("links", 0) for i in ids]
    out["wiki_has_en"] = [int(bool(d["map"].get(i, {}).get("title"))) for i in ids]
    v12, v3, vp = [], [], []
    for i, t, tp in zip(ids, mv_date, prev_date):
        s = pv.get(i)
        v12.append(_months_before(s, t, 12)); v3.append(_months_before(s, t, 3)); vp.append(_months_before(s, tp, 3))
    v12, v3, vp = np.array(v12, float), np.array(v3, float), np.array(vp, float)
    out["wiki_views_12m"] = np.log1p(v12)
    out["wiki_views_3m"] = np.log1p(v3)
    out["wiki_trend"] = np.log1p(v3) - np.log1p(v12)
    out["wiki_growth_prev"] = np.log1p(v3) - np.log1p(vp)
    return out
