"""Step 3: tidy FotMob match rows + team matches + season lists, and fit the xRating index.
xRating = per-position ridge of the FotMob match rating on per-90 event rates (no goals/assists/goals conceded, no
result). Rolling vintages: one fit on league matches before each 1 Nov and 1 Mar (from the first such date at least
60 days after the match data starts, up to AS_OF), stored as xr_YYYYMMDD; a row as of t uses the latest vintage
with cutoff <= t, NaN before the first (2025-11-01 / 2026-03-01 reproduce the original xr_a / xr_b).
Season lists: a season's end is its last league fixture when the fixture table holds the complete season for that
competition, else 5 June of its second year (5 Jun / 15 Dec for calendar-year leagues); lists become usable 3 days
after the end, so a season in progress is never used. No season key is hard-coded.
Outputs: cache/fm_rows.pkl, cache/fm_team.pkl, cache/fm_seasons.pkl, cache/xr_vintages.json."""
import json, pickle
import numpy as np, pandas as pd
from sklearn.linear_model import Ridge
from common import R, C, AS_OF
m = json.load(open(R + 'fotmob_matches.json'))
cols = m['cols'] + m['keys']
df = pd.DataFrame(m['rows'], columns=cols)
tm = pd.DataFrame(m['teams'], columns=['match_id', 'date', 'season', 'comp', 'home', 'away', 'hg', 'ag', 'hxg', 'axg'])
tm['date'] = pd.to_datetime(tm.date)
tm['key'] = tm.apply(lambda r: (r.date, tuple(sorted((r.home, r.away))), r.comp), axis=1)
tm = tm.drop_duplicates('key').drop_duplicates('match_id').drop(columns='key')
df = df.drop_duplicates(['match_id', 'player_id'])
df = df.merge(tm[['match_id', 'date']], on='match_id', how='inner')
print('rows', len(df), 'fixtures', len(tm))

def pair(c, k):
    v = df[c].apply(lambda x: x[k] if isinstance(x, list) and len(x) == 2 else (0 if x is None else np.nan))
    return v.astype(float)
out = pd.DataFrame({'fm_id': df.player_id.astype(str), 'match_id': df.match_id, 'date': df.date, 'comp': df.comp_id,
                    'team': df.team_id, 'opp': df.opp_id, 'is_gk': df.is_gk.fillna(0).astype(int),
                    'min': df.minutes_played.fillna(0).astype(float), 'rating': df.rating_title.astype(float)})
cnt = {'goals': 'goals', 'ast': 'assists', 'npxg': 'expected_goals_non_penalty', 'xa': 'expected_assists', 'shots': 'total_shots',
       'chances': 'chances_created', 'bigch': 'big_chance_created_team_title', 'touches': 'touches', 'boxt': 'touches_opp_box',
       'f3': 'passes_into_final_third', 'lbp': 'line_breaking_passes', 'disp': 'dispossessed', 'fouled': 'was_fouled',
       'defact': 'defensive_actions', 'tkl': 'matchstats.headers.tackles', 'intc': 'interceptions', 'clr': 'clearances',
       'blk': 'shot_blocks', 'rec': 'recoveries', 'dpast': 'dribbled_past', 'fouls': 'fouls', 'err': 'errors_led_to_goal',
       'saves': 'saves', 'gc': 'goals_conceded', 'xgotf': 'expected_goals_on_target_faced', 'gp': 'goals_prevented',
       'sweep': 'keeper_sweeper', 'claim': 'keeper_high_claim', 'punch': 'punches'}
for k, c in cnt.items():
    out[k] = pd.to_numeric(df[c], errors='coerce').fillna(0.0)
for k, c in {'pass': 'accurate_passes', 'cross': 'accurate_crosses', 'lb': 'long_balls_accurate', 'drib': 'dribbles_succeeded',
             'gduel': 'ground_duels_won', 'aerial': 'aerials_won'}.items():
    out[k + '_w'] = pair(c, 0).fillna(0); out[k + '_a'] = pair(c, 1).fillna(0)

# FotMob doesn't record line-breaking passes in every match: blank where nobody on his team has one, not zero
seen = pd.to_numeric(df['line_breaking_passes'], errors='coerce').notna().groupby([df.match_id, df.team_id]).transform('any')
out['lbp_min'] = np.where(seen, out['min'], 0.0)
# FotMob's own 'defensive actions' adds recoveries for Premier League midfielders and forwards only: add up the parts
out['defact'] = out.tkl + out.intc + out.clr + out.blk

# team match table (both sides), points and xG
a = tm.assign(team=tm.home, opp=tm.away, gf=tm.hg, ga=tm.ag, xgf=tm.hxg, xga=tm.axg)
b = tm.assign(team=tm.away, opp=tm.home, gf=tm.ag, ga=tm.hg, xgf=tm.axg, xga=tm.hxg)
team = pd.concat([a, b])[['match_id', 'date', 'comp', 'team', 'opp', 'gf', 'ga', 'xgf', 'xga']]
team['pts'] = np.where(team.gf > team.ga, 3, np.where(team.gf == team.ga, 1, 0))

# position group for the index: TM position via link, else FotMob keeper flag
link = pd.read_csv(C + 'link.csv', dtype={'tm_id': str, 'fm_id': str})
tmd = pickle.load(open(C + 'tm.pkl', 'rb'))
pg = link.merge(tmd['players'][['id', 'pg']], left_on='tm_id', right_on='id').set_index('fm_id').pg
out['pg'] = out.fm_id.map(pg)
out.loc[out.pg.isna(), 'pg'] = np.where(out.loc[out.pg.isna(), 'is_gk'] == 1, 'GK', 'OUT')

# xRating ridge
EV = ['npxg', 'xa', 'shots', 'chances', 'bigch', 'touches', 'boxt', 'f3', 'lbp', 'disp', 'fouled', 'defact', 'tkl', 'intc', 'clr',
      'blk', 'rec', 'dpast', 'fouls', 'err', 'pass_w', 'pass_a', 'cross_w', 'lb_w', 'drib_w', 'gduel_w', 'gduel_a', 'aerial_w', 'aerial_a']
GKX = ['saves', 'gp', 'sweep', 'claim', 'punch']
LEAGUE = [47, 87, 54, 55, 53]
FM_START = out.date[out.comp.isin(LEAGUE)].min()
VINT = [pd.Timestamp(y, m, 1) for y in range(FM_START.year, AS_OF.year + 1) for m in (3, 11)]
VINT = [v for v in VINT if FM_START + pd.Timedelta(days=60) <= v <= AS_OF]
json.dump({'fm_start': str(FM_START.date()), 'vintages': [str(v.date()) for v in VINT]}, open(C + 'xr_vintages.json', 'w'))
print('match data from', FM_START.date(), '| xRating vintages', [str(v.date()) for v in VINT])
for tag, cut in [('xr_' + v.strftime('%Y%m%d'), v) for v in VINT]:
    out[tag] = np.nan
    fit = (out.date < cut) & (out['min'] >= 20) & out.rating.notna() & out.comp.isin(LEAGUE)
    for g in out.pg.unique():
        feats = EV + (GKX if g == 'GK' else [])
        X = out[feats].div(out['min'].clip(lower=20) / 90, axis=0)
        X['lbp'] = X.lbp.where(out.lbp_min > 0)     # not recorded: use the average, not zero
        mg = out.pg == g
        tr = fit & mg
        mu, sd = X[tr].mean(), X[tr].std() + 1e-9
        Z = lambda M: ((M - mu) / sd).clip(-5, 5).fillna(0)
        r = Ridge(alpha=10).fit(Z(X[tr]), out.rating[tr], sample_weight=out['min'][tr])
        out.loc[mg, tag] = r.predict(Z(X[mg]))
        print(tag, g, 'n_fit', int(tr.sum()), 'R2 %.2f' % r.score(Z(X[tr]), out.rating[tr], sample_weight=out['min'][tr]))

out.to_pickle(C + 'fm_rows.pkl'); team.to_pickle(C + 'fm_team.pkl')

# season lists: one row per (fm_id, league, season) with end date
# complete seasons in the fixture table: every pair of teams met twice
fx = tm.groupby(['season', 'comp']).agg(last=('date', 'max'), n=('match_id', 'size'),
                                        teams=('home', lambda x: len(set(x))))
fx = fx[fx.n >= fx.teams * (fx.teams - 1)]
lend = {(s_, c_): d_ for (s_, c_), d_ in fx['last'].items()}
big5 = {'premier_league': 47, 'la_liga': 87, 'bundesliga': 54, 'serie_a': 55, 'ligue_1': 53}
TIER = {'premier_league': 1, 'la_liga': 1, 'bundesliga': 1, 'serie_a': 1, 'ligue_1': 1, 'eredivisie': 2, 'primeira': 2,
        'championship': 3, 'belgian': 3, 'super_lig': 3, 'brazil': 3, 'scottish': 4, 'danish': 4, 'mls': 4, 'allsvenskan': 4, 'league_one': 5}
rows = []
for f in ['fotmob_hist.json', 'fotmob_2026.json']:
    for k, v in json.load(open(R + f)).items():
        lg, s = k.split('|')
        if '/' in s:
            y2 = int(s.split('/')[1])
            end = lend.get((s, big5.get(lg)), pd.Timestamp(f'{y2}-06-05'))
        else:
            if lg not in ('allsvenskan', 'brazil', 'mls'): continue
            end = pd.Timestamp(f'{s}-12-15')
        for pid, p in v['players'].items():
            mn = p.get('min') or p.get('mins_played') or 0
            rows.append((str(pid), lg, TIER.get(lg, 5), s, end + pd.Timedelta(days=3), mn, p.get('mp', 0), p.get('rating'),
                         p.get('expected_goals'), p.get('expected_assists'), p.get('goals', 0), p.get('goal_assist', 0)))
S = pd.DataFrame(rows, columns=['fm_id', 'lg', 'tier', 'season', 'avail', 'min', 'mp', 'rating', 'xg', 'xa', 'g', 'a'])
S = S.drop_duplicates(['fm_id', 'lg', 'season'])
S.to_pickle(C + 'fm_seasons.pkl')
print('season rows', len(S), '| complete big-5 seasons in fixtures:', sorted(set(k[0] for k in lend)))
