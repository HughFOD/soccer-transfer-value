"""v25 extra features on top of v24's feature tables, all point-in-time, for any rows with id, t, club, gap.

Season block (s_*): the player's last finished club season, usable from three days after that league's real last day.
v24 treats most seasons as unknown until 8 June, so its June rows miss the season that has just ended.
Top flight (top_*): was the club really in a big-five league that season. v24 labels a club by the league it was last seen in.
yrs_label: years since the club in the player's value history last changed.
*_ga: goals and assists since the previous value, over 120 days and over a year (match data starts Aug 2025).

v24 columns dropped here (LEAK): Transfermarkt profile fields and page views were only collected for players at big-five
clubs in November 2026. In past rows they are blank exactly for the players who later left, so a blank gives the future away."""
import collections, json, pickle, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'v24'))
import numpy as np, pandas as pd
from common import C, R, load, feats

LEAK = ['height', 'last_fee', 'max_fee', 'yrs_fee', 'fee_vs_mv', 'n_moves_3y', 'on_loan', 'yrs_move', 'wiki3', 'wiki12', 'wiki_tr']
# last match days of finished seasons (2022/23, 2023/24, 2024/25); later seasons come from the season file
SEASON_END = {'premier_league': ('2023-05-28', '2024-05-19', '2025-05-25'), 'la_liga': ('2023-06-04', '2024-05-26', '2025-05-25'),
              'bundesliga': ('2023-05-27', '2024-05-18', '2025-05-17'), 'serie_a': ('2023-06-04', '2024-06-02', '2025-05-25'),
              'ligue_1': ('2023-06-03', '2024-05-19', '2025-05-17'), 'championship': ('2023-05-08', '2024-05-04', '2025-05-03')}
LAG = pd.Timedelta(days=3)


def _ns(s): return pd.to_datetime(s).astype('datetime64[ns]')


def top_flight():
    """season start year -> names of that season's big-five clubs"""
    top = collections.defaultdict(set)
    for s, clubs in json.load(open(Path(__file__).with_name('top_flight_2016_2022.json'))).items(): top[int(s)] |= set(clubs)
    for f, k in (('tm_big5_past_raw.json', 'squads'), ('transfermarkt_extra_2026.json', 'squads')):
        for y, rows in json.load(open(R + f))[k].items(): top[int(y)] |= {r[2] for r in rows}
    for f in ('transfermarkt_2026.json', 'transfermarkt_big5_2026.json'):
        top[2026] |= {p['club'] for p in json.load(open(R + f)) if p.get('club')}
    return top


def season_table():
    S = pd.read_pickle(C + 'fm_seasons.pkl')
    for lg, ends in SEASON_END.items():
        for s, d in zip(('2022/2023', '2023/2024', '2024/2025'), ends):
            S.loc[(S.lg == lg) & (S.season == s), 'avail'] = pd.Timestamp(d) + LAG
    S.loc[(S.lg == 'championship') & (S.season == '2025/2026'), 'avail'] = pd.Timestamp('2026-05-02') + LAG
    S = S[~((S.lg == 'allsvenskan') & (S.season == '2024/2025'))]   # mislabelled: these are 2026 totals
    S = S.assign(ga=S.g.fillna(0) + S.a.fillna(0))
    A = S.groupby(['fm_id', 'season']).agg(avail=('avail', 'max'), mn=('min', 'sum'), ga=('ga', 'sum'), g=('g', 'sum'),
                                           tier=('tier', 'min')).reset_index().sort_values('avail')
    A['prev_min'] = A.groupby('fm_id').mn.shift(); A['prev_ga'] = A.groupby('fm_id').ga.shift()
    A['avail'] = _ns(A.avail)
    return A


def extra(rows):
    """rows: id, t, club, gap -> DataFrame of the new columns, same index"""
    E = pd.DataFrame({'id': rows.id.astype(str).values, 't': _ns(rows.t).values, 'club': rows.club.astype(object).values, 'gap': rows.gap.values})
    E['ix'] = np.arange(len(E)); N = pd.DataFrame(index=E.index)
    top = top_flight(); sy = (E.t.dt.year - (E.t.dt.month < 7)).values
    bad = [int(y) for y in set(sy) if not 90 <= len(top.get(y, ())) <= 100]
    if bad: raise SystemExit(f'v25: club list missing or mixed for seasons {bad}; update top_flight()')
    f = lambda k: np.array([float(c in top[y + k]) if (y + k) in top else np.nan for c, y in zip(E.club, sy)])
    N['top_now'] = f(0); N['top_last'] = f(-1); N['yrs_top5'] = np.nansum([f(-k) for k in range(5)], 0)
    E['fm'] = E.id.map(pd.read_csv(C + 'link.csv', dtype=str).set_index('tm_id').fm_id)
    j = pd.merge_asof(E.dropna(subset=['fm']).sort_values('t'), season_table(), left_on='t', right_on='avail', left_by='fm',
                      right_by='fm_id', allow_exact_matches=False).set_index('ix')
    for c, n in (('mn', 's_min'), ('g', 's_g'), ('ga', 's_ga'), ('tier', 's_tier'), ('prev_min', 's2_min'), ('prev_ga', 's2_ga')): N[n] = j[c]
    N['s_ga90'] = (j.ga + 5 * .25) / (j.mn / 90 + 5); N['s_age'] = (j.t - j.avail).dt.days / 365.25; N['s_dmin'] = j.mn - j.prev_min
    mv = pickle.load(open(C + 'tm.pkl', 'rb'))['mvh'].sort_values(['id', 'date'])
    b = mv[mv.club != mv.groupby('id').club.shift()][['id', 'date']].rename(columns={'date': 'since'}); b['since'] = _ns(b.since)
    j = pd.merge_asof(E[['id', 't', 'ix']].sort_values('t'), b.sort_values('since'), left_on='t', right_on='since', by='id',
                      allow_exact_matches=False).set_index('ix')
    N['yrs_label'] = (j.t - j.since).dt.days / 365.25
    r = pd.read_pickle(C + 'fm_rows.pkl')[['fm_id', 'date', 'min', 'goals', 'ast']]; r = r[r['min'] > 0].sort_values('date')
    start = r.date.min() + pd.Timedelta(days=5)
    G = {i: (g.date.values, g[['min', 'goals', 'ast']].values) for i, g in r.groupby('fm_id')}
    out = {n: np.full(len(E), np.nan) for n in ('p_ga90', 'r_ga90', 'w_ga')}
    late = E[(E.t >= start) & E.fm.notna()]
    for ix, t, fm, gap in zip(late.ix, late.t, late.fm, late.gap):
        if fm not in G: continue
        d, v = G[fm]; before = d < np.datetime64(t)
        if not before.any(): continue          # blank, not zero: that he appears in the match data later is not known yet
        for n, days in (('p_ga90', gap), ('r_ga90', 120), ('w_ga', 365)):
            if not np.isfinite(days): continue
            q = v[before & (d >= np.datetime64(t - pd.Timedelta(days=int(days))))]; ga = q[:, 1:].sum()
            out[n][ix] = ga if n == 'w_ga' else (ga + 1.25) / (q[:, 0].sum() / 90 + 5)
    for n, x in out.items(): N[n] = x
    return N.astype('float32').set_axis(rows.index)


def load25():
    """v24's three tables with the new columns, and v25's feature list"""
    E, Tg, F = [d.reset_index(drop=True) for d in load()]
    X = [extra(d) for d in (E, Tg, F)]
    cols = [c for c in feats(Tg, 'main') if c not in LEAK] + list(X[0].columns)
    return tuple(pd.concat([d, x], axis=1) for d, x in zip((E, Tg, F), X)) + (cols,)
