"""Step 4: point-in-time feature store. One builder, features(rows) where each row is (tm_id, as_of, own point or None).
Everything is cut strictly before as_of: mvh points, teammates' points (club level), transfers, injuries, national-team
debuts, Wikipedia months, FotMob matches and season lists (only seasons whose end + 3 days < as_of).
NOT used anywhere: targets.csv club/league, profile contract/joined/last_ext (Nov snapshot), caps totals of active
internationals, wages, wiki language counts, 2026-27 season lists. Contract is dropped (not imputed).
Builds three tables: events (past TM updates from Jul 2019 to SEASON_START, all players incl. past big-5 players),
targets (the live players' latest points), forecast (as of AS_OF, prev = current TM value, club = current club from
the profiles). Output data/v24_cache/feat_*.pkl"""
import pickle, re, json
import numpy as np, pandas as pd
from common import R, C, AS_OF, SEASON_START, EVENTS_FROM
tm = pickle.load(open(C + 'tm.pkl', 'rb'))
mvh, pl, trf, inj, nat, CL = tm['mvh'], tm['players'].set_index('id'), tm['trf'], tm['inj'], tm['nat'], tm['club_league']
T = tm['current']
FC_ASOF = AS_OF
_xv = json.load(open(C + 'xr_vintages.json'))
FM_START = pd.Timestamp(_xv['fm_start'])
XR_V = [pd.Timestamp(v) for v in _xv['vintages']]
FM_OK = FM_START + pd.Timedelta(days=5)          # player match features need a few days of data (2025-08-20)
TEAM_OK = FM_START + pd.Timedelta(days=17)       # team form needs 3+ matches (2025-09-01)
P_FLOOR = FM_START.replace(day=1)                # "since previous value" window can't start before the data (2025-08-01)
def xr_col(t):
    v = [x for x in XR_V if x <= t]
    return 'xr_' + v[-1].strftime('%Y%m%d') if v else None
RES = re.compile(r'(\bII\b|\bB\b|U\d\d|Primavera|Next Gen|Youth|Reserves|Juvenil|Jong |Academy|\bC\b)', re.I)
D = lambda x: np.datetime64(x, 'D')

# ---------- per-player arrays ----------
mvh = mvh.sort_values(['id', 'date'])
mvh['lv'] = np.log(mvh.v)
PH = {i: (g.date.values.astype('datetime64[D]'), g.lv.values, g.club.values) for i, g in mvh.groupby('id')}

# club rosters: points with validity [date, next_date)
mvh['nxt'] = mvh.groupby('id').date.shift(-1).fillna(pd.Timestamp('2100-01-01'))
mv2 = mvh[mvh.nxt >= '2017-01-01']
ROST = {c: (g.date.values.astype('datetime64[D]'), g.nxt.values.astype('datetime64[D]'), g.lv.values, g.id.values)
        for c, g in mv2.groupby('club')}

TRF = {i: g.sort_values('date') for i, g in trf.groupby('id')}
INJ = {i: (g.start.values.astype('datetime64[D]'), g.end.fillna(pd.Timestamp('2100-01-01')).values.astype('datetime64[D]'))
       for i, g in inj.groupby('id')}
NAT = {i: g for i, g in nat.groupby('id')}
# an injury with no end date in the November snapshot ends when he next plays
_lk = pd.read_csv(C + 'link.csv', dtype=str).set_index('tm_id').fm_id.to_dict()
_pl = pd.read_pickle(C + 'fm_rows.pkl'); _pl = _pl[_pl['min'] > 0].groupby('fm_id').date.apply(lambda x: np.sort(x.values.astype('datetime64[D]'))).to_dict()
for i, (s, e) in INJ.items():
    d = _pl.get(_lk.get(i))
    if d is not None:
        k = np.searchsorted(d, s, side='right')
        nxt = np.array([d[j] if j < len(d) else np.datetime64('2100-01-01') for j in k])
        INJ[i] = (s, np.minimum(e, nxt))
wiki = json.load(open(R + 'wiki_pageviews.json'))['pv']

def hist_feats(i, t, own_club):
    d, lv, cl = PH[i]; k = np.searchsorted(d, D(t))  # points strictly before t
    f = {'n_hist': k}
    if k == 0:
        f.update(club_prev=None); return f
    f['lp'] = lv[k - 1]; f['gap'] = float((D(t) - d[k - 1]).astype(int))
    f['gap_prev'] = float((d[k - 1] - d[k - 2]).astype(int)) if k >= 2 else np.nan
    for j in (1, 2, 3):
        f[f'd{j}'] = lv[k - j] - lv[k - j - 1] if k - j - 1 >= 0 else np.nan
    pk = np.argmax(lv[:k]); f['from_peak'] = lv[k - 1] - lv[pk]; f['yrs_peak'] = float((D(t) - d[pk]).astype(int)) / 365.25
    for nm, days in (('m12', 365), ('m24', 730)):
        kk = np.searchsorted(d, D(t) - np.timedelta64(days, 'D'), side='right')
        f[nm] = lv[k - 1] - lv[kk - 1] if kk >= 1 else np.nan
    f['n_upd_12m'] = int(k - np.searchsorted(d, D(t) - np.timedelta64(365, 'D')))
    f['n_flat_3'] = int(np.sum(np.diff(lv[max(0, k - 4):k]) == 0))
    f['first_val'] = float((D(t) - d[0]).astype(int)) / 365.25
    f['club_prev'] = cl[k - 1]
    return f

def club_level(club, t, self_id):
    if club not in ROST: return {'club_n': 0}
    a, b, lv, ids = ROST[club]; tt = D(t)
    m = (a < tt) & (b >= tt) & (a >= tt - np.timedelta64(548, 'D')) & (ids != self_id)
    x = np.sort(lv[m])[::-1]
    if len(x) == 0: return {'club_n': 0}
    return {'club_n': len(x), 'club_med': np.median(x), 'club_top11': x[:11].mean(), 'club_p75': np.percentile(x, 75)}

def trf_feats(i, t):
    f = {}
    g = TRF.get(i)
    if g is None: return f
    g = g[g.date < t]
    if len(g) == 0: return f
    last = g.iloc[-1]
    f['yrs_move'] = (t - last.date).days / 365.25
    f['on_loan'] = int(bool(last.loan))
    f['n_moves_3y'] = int((g.date >= t - pd.Timedelta(days=1096)).sum())
    paid = g[g.fee > 0]
    if len(paid):
        p = paid.iloc[-1]; f['last_fee'] = np.log(p.fee); f['yrs_fee'] = (t - p.date).days / 365.25
        f['fee_vs_mv'] = np.log(p.fee / p.mv_at) if p.mv_at > 0 else np.nan  # TM-history column
        f['max_fee'] = np.log(paid.fee.max())
    return f

def inj_feats(i, t):
    if i not in INJ: return {'inj_365': 0, 'inj_now': 0, 'inj_n2y': 0}
    s, e = INJ[i]; tt = D(t); m = s < tt
    s, e = s[m], np.minimum(e[m], tt)
    lo = tt - np.timedelta64(365, 'D')
    days = np.clip((e - np.maximum(s, lo)).astype(int), 0, None).sum()
    return {'inj_365': int(days), 'inj_now': int(np.any(INJ[i][1][m] >= tt)),
            'inj_n2y': int(np.sum(s >= tt - np.timedelta64(730, 'D')))}

def nat_feats(i, t):
    g = NAT.get(i)
    if g is None: return {'nat_n': 0}
    g = g[g.debut < t]
    if len(g) == 0: return {'nat_n': 0}
    return {'nat_n': len(g), 'nat_first': (t - g.debut.min()).days / 365.25, 'nat_last_debut': (t - g.debut.max()).days / 365.25}

def wiki_feats(i, t):
    pv = wiki.get(i)
    if not pv: return {}
    cur = t.year * 100 + t.month  # months strictly before the month of t are complete
    x = [(int(m), v) for m, v in pv if int(m) < cur]
    if len(x) < 3: return {}
    v = np.array([b for _, b in x], float)
    return {'wiki3': np.log1p(v[-3:].mean()), 'wiki12': np.log1p(v[-12:].mean()), 'wiki_tr': np.log1p(v[-3:].mean()) - np.log1p(v[-12:].mean())}

# ---------- FotMob ----------
link = pd.read_csv(C + 'link.csv', dtype={'tm_id': str, 'fm_id': str}).set_index('tm_id').fm_id.to_dict()
fm = pd.read_pickle(C + 'fm_rows.pkl'); team = pd.read_pickle(C + 'fm_team.pkl'); S = pd.read_pickle(C + 'fm_seasons.pkl')
LEAGUE = {47, 87, 54, 55, 53}; EUW = {42: 1.0, 73: 0.5, 10216: 0.25}
fm['eu_w'] = fm.comp.map(EUW).fillna(0.0)
fm['lg'] = fm.comp.isin(LEAGUE)
FM = {i: g.sort_values('date') for i, g in fm.groupby('fm_id')}
TL = team[team.comp.isin(LEAGUE)].sort_values('date')
TEAMG = {k: g for k, g in TL.groupby('team')}
SEAS = {i: g.sort_values('avail') for i, g in S.groupby('fm_id')}
# club label -> FotMob team id (vote of linked players' last league team vs their current club label)
lastlab = mvh.groupby('id').club.last()
vote = {}
for tid, fid in link.items():
    g = FM.get(fid)
    if g is None: continue
    gl = g[g.lg]
    if len(gl): vote.setdefault(lastlab.get(tid), []).append(gl.team.iloc[-1])
CLUBTEAM = {c: pd.Series(v).mode().iloc[0] for c, v in vote.items() if len(v) >= 3}
_XL = 'xr_' + XR_V[-1].strftime('%Y%m%d')
POSMU = fm[fm.lg & (fm['min'] >= 20)].groupby('pg').apply(lambda g: np.average(g[_XL].fillna(g.rating), weights=g['min']), include_groups=False).to_dict()

def shr(num, mins, prior, k):  # shrunk per-90 or mean
    return (num + k * prior) / (mins / 90 + k) if np.isfinite(prior) else np.nan

def team_feats(tid, t):
    g = TEAMG.get(tid)
    if g is None: return {}
    g = g[(g.date < t) & (g.date >= t - pd.Timedelta(days=365))]
    if len(g) < 3: return {}
    return {'team_ppg': g.pts.mean(), 'team_xgd': (g.xgf - g.xga).mean(), 'team_n': len(g)}

def window(g, t, start, pref, pg, xrcol):
    w = g[(g.date < t) & (g.date >= start)]
    tm_ = TL[(TL.date < t) & (TL.date >= start)]
    lgw = w[w.lg]
    f = {}
    # team league matches available: each team he played for covers [first app (window start for the first), next team's first app)
    denom = 0
    if len(lgw):
        firsts = lgw.groupby('team').date.min().sort_values()
        tids = list(firsts.index)
        for j, tid in enumerate(tids):
            a = start if j == 0 else firsts.iloc[j]
            b = firsts.iloc[j + 1] if j + 1 < len(tids) else t
            gt = TEAMG.get(tid)
            if gt is not None: denom += int(((gt.date >= a) & (gt.date < b)).sum())
    mins = lgw['min'].sum()
    f[pref + 'min'] = mins
    f[pref + 'share'] = mins / (90 * denom) if denom else (0.0 if mins == 0 else np.nan)
    f[pref + 'starts'] = (lgw['min'] >= 60).sum() / denom if denom else (0.0 if mins == 0 else np.nan)
    f[pref + 'eu'] = (w['min'] * w.eu_w).sum()
    allm = w[w['min'] > 0]; M = allm['min'].sum()
    if M > 0:
        rt = allm[allm.rating.notna()]
        f[pref + 'rating'] = (np.sum(rt.rating * rt['min']) + 300 * 6.7) / (rt['min'].sum() + 300)
        if xrcol is not None:
            xr = allm[allm[xrcol].notna()]
            mu = POSMU.get(pg, 6.7)
            f[pref + 'xr'] = (np.sum(xr[xrcol] * xr['min']) + 300 * mu) / (xr['min'].sum() + 300)
            f[pref + 'xr_rel'] = xr['min'].sum() / (xr['min'].sum() + 300)
        f[pref + 'npxgxa90'] = (allm.npxg.sum() + allm.xa.sum() + 5 * 0.25) / (M / 90 + 5)
        if pref == 'w_':
            f['w_def90'] = (allm.defact.sum() + 5 * 8) / (M / 90 + 5)
            f['w_f390'] = (allm.f3.sum() + 5 * 4) / (M / 90 + 5)
            L = allm.lbp_min.sum()
            f['w_lbp90'] = (allm.lbp.sum() + 5 * 4) / (L / 90 + 5) if L > 0 else np.nan
            f['w_pass'] = (allm.pass_w.sum() + 50 * 0.8) / (allm.pass_a.sum() + 50)
            f['w_aer'] = (allm.aerial_w.sum() + 10 * 0.5) / (allm.aerial_a.sum() + 10)
            if pg == 'GK':
                f['w_gp90'] = allm.gp.sum() / (M / 90 + 20)
    return f

def fm_feats(i, t, prev_date, pg, club):
    fid = link.get(i)
    f = {'linked': int(fid is not None)}
    tid = CLUBTEAM.get(club)
    if fid is None or t < FM_OK:
        if tid is not None and t >= TEAM_OK: f.update(team_feats(tid, t))
        return f
    g = FM.get(fid, fm.iloc[:0])
    xrcol = xr_col(t)
    f.update(window(g, t, t - pd.Timedelta(days=365), 'w_', pg, xrcol))
    f.update(window(g, t, t - pd.Timedelta(days=120), 'r_', pg, xrcol))
    ps = max(prev_date, P_FLOOR) if pd.notna(prev_date) else P_FLOOR
    f.update(window(g, t, ps, 'p_', pg, xrcol))
    f['p_cov'] = (t - ps).days
    f['wc_min'] = g[(g.comp == 77) & (g.date < t)]['min'].sum()
    if tid is None:
        gl = g[g.lg & (g.date < t)]
        tid = gl.team.iloc[-1] if len(gl) else None
    if tid is not None: f.update(team_feats(tid, t))
    if pd.notna(f.get('w_xr')) and pd.notna(f.get('r_xr')): f['xr_form'] = f['r_xr'] - f['w_xr']
    return f

def season_feats(i, t):
    fid = link.get(i)
    if fid is None or fid not in SEAS: return {}
    g = SEAS[fid]; g = g[g.avail < t]
    if len(g) == 0: return {}
    agg = g.groupby('season').agg(avail=('avail', 'max'), min=('min', 'sum'), tier=('tier', 'min'),
                                  xg=('xg', 'sum'), xa=('xa', 'sum')).sort_values('avail')
    rt = g[g.rating.notna() & (g['min'] > 0)]
    f = {}
    s1 = agg.iloc[-1]; f['ls_min'] = s1['min']; f['ls_tier'] = s1.tier; f['ls_age'] = (t - s1.avail).days / 365.25
    f['ls_xgxa90'] = (np.nansum([s1.xg, s1.xa]) + 5 * 0.25) / (s1['min'] / 90 + 5)
    r1 = rt[rt.season == agg.index[-1]]
    if len(r1): f['ls_rating'] = (np.sum(r1.rating * r1['min']) + 300 * 6.7) / (r1['min'].sum() + 300)
    if len(agg) >= 2: f['ls2_min'] = agg.iloc[-2]['min']; f['ls2_tier'] = agg.iloc[-2].tier
    return f

def build(rows):
    """rows: DataFrame with id, t (as_of), own_club (club label at t or None), y (log value at t or NaN), kind"""
    out = []
    for r in rows.itertuples(index=False):
        i, t = r.id, r.t; p = pl.loc[i]
        f = {'id': i, 't': t, 'kind': r.kind, 'y_lv': r.y}
        f.update(hist_feats(i, t, r.own_club))
        club = r.own_club if isinstance(r.own_club, str) else f.get('club_prev')
        f['club'] = club
        f['club_chg'] = int(isinstance(f.get('club_prev'), str) and club != f['club_prev'])
        f['res_prev'] = int(bool(isinstance(f.get('club_prev'), str) and RES.search(f['club_prev'])))
        f['res_now'] = int(bool(isinstance(club, str) and RES.search(club)))
        f['breakthrough'] = int(f['res_prev'] and not f['res_now'])
        f['league'] = CL.get(club, 'OTH')
        f['age'] = (t - p.dob).days / 365.25 if pd.notna(p.dob) else np.nan
        f['pg'] = p.pg; f['height'] = p.height; f['foot'] = p.foot
        f['month'] = t.month; f['doy'] = t.dayofyear; f['year'] = t.year + t.dayofyear / 366
        f.update(club_level(club, t, i))
        f.update(trf_feats(i, t)); f.update(inj_feats(i, t)); f.update(nat_feats(i, t)); f.update(wiki_feats(i, t))
        pd_ = pd.Timestamp(t - pd.Timedelta(days=f['gap'])) if 'gap' in f else pd.NaT
        f.update(fm_feats(i, t, pd_, p.pg, club)); f.update(season_feats(i, t))
        out.append(f)
    return pd.DataFrame(out)

if __name__ == '__main__':
    import time; t0 = time.time()
    tid = set(T.id)
    last_idx = mvh.groupby('id').tail(1).index
    ev = mvh[(mvh.date >= EVENTS_FROM) & (mvh.date < SEASON_START)].copy()
    ev = ev[~(ev.index.isin(last_idx) & ev.id.isin(tid))]
    ev = ev[ev.groupby('id').cumcount() >= 0]
    ev = ev[ev.id.isin(pl.index)]
    ev_rows = pd.DataFrame({'id': ev.id, 't': ev.date, 'own_club': ev.club, 'y': ev.lv, 'kind': 'event'})
    tg = mvh.loc[last_idx]; tg = tg[tg.id.isin(tid)]
    tg_rows = pd.DataFrame({'id': tg.id, 't': tg.date, 'own_club': tg.club, 'y': tg.lv, 'kind': 'target'})
    # forecast rows: as of AS_OF the current club in the profiles is past information, so it is allowed here only
    fc_rows = pd.DataFrame({'id': tg.id, 't': FC_ASOF, 'own_club': tg.id.map(T.set_index('id').club), 'y': np.nan, 'kind': 'forecast'})
    import sys
    todo = [('targets', tg_rows), ('forecast', fc_rows), ('events', ev_rows)]
    if len(sys.argv) > 1: todo = [x for x in todo if x[0] in sys.argv[1:]]
    for nm, rr in todo:
        F = build(rr); F.to_pickle(C + f'feat_{nm}.pkl')
        print(nm, F.shape, 'secs %.0f' % (time.time() - t0))
