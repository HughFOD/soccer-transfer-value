"""Step 2: link Transfermarkt ids to FotMob ids. Club-first (TM club label -> FotMob team name by majority vote of
unique exact-name matches), then fuzzy name within the player's clubs since Jul 2022. FotMob files carry no DOB, so
DOB cannot be used; ambiguous (margin < 10) or weak (< 80) matches stay unlinked (features = NaN, not 0).
Output: cache/link.csv (tm_id, fm_id, score)."""
import json, unicodedata, re, pickle, collections
import pandas as pd, numpy as np
from rapidfuzz import fuzz
from common import R, C, ROOT
SP = {'ø': 'o', 'Ø': 'O', 'ß': 'ss', 'ł': 'l', 'Ł': 'L', 'đ': 'd', 'Đ': 'D', 'æ': 'ae', 'Æ': 'AE', 'ı': 'i', 'œ': 'oe'}
def norm(s):
    s = ''.join(SP.get(c, c) for c in str(s))
    s = unicodedata.normalize('NFKD', s).encode('ascii', 'ignore').decode().lower()
    return ' '.join(re.sub(r'[^a-z ]', ' ', s.replace('-', ' ')).split())

tm = pickle.load(open(C + 'tm.pkl', 'rb'))
names, teams = {}, collections.defaultdict(set)
for f in ['fotmob_2026.json', 'fotmob_hist.json']:
    for k, v in json.load(open(R + f)).items():
        for pid, p in v['players'].items():
            names.setdefault(pid, p['n']); teams[pid].add(p['t'])
for k, v in json.load(open(R + 'fotmob_deep.json')).items():
    for stat, lst in v['p'].items():
        for r in lst:
            pid = str(r[0]); names.setdefault(pid, r[1]); teams[pid].add(r[2])
team_players = collections.defaultdict(set)
for pid, ts in teams.items():
    for t in ts: team_players[t].add(pid)
byname = collections.defaultdict(list)
for pid, n in names.items(): byname[norm(n)].append(pid)

mvh = tm['mvh']; pl = tm['players'].set_index('id')
rec = mvh[mvh.date >= '2022-07-01']
clubs_of = rec.groupby('id').club.agg(lambda s: set(s.dropna())).to_dict()
votes = collections.defaultdict(collections.Counter)
for i, cs in clubs_of.items():
    c = byname.get(norm(pl.name.get(i, '')), [])
    if len(c) == 1:
        for cl in cs:
            for t in teams[c[0]]: votes[cl][t] += 1
clubmap = collections.defaultdict(set)
for cl, v in votes.items():
    tot = sum(v.values())
    for t, n in v.most_common(3):
        if n >= 3 and n >= 0.25 * v.most_common(1)[0][1]: clubmap[cl].add(t)  # spelling variants across files
print('TM club labels mapped', len(clubmap))

def score(a, b):
    a, b = norm(a), norm(b); ta, tb = a.split(), b.split()
    if not ta or not tb: return 0
    s = fuzz.token_sort_ratio(a, b)
    if ta[-1] == tb[-1]: s = max(s, 90 if ta[0][0] == tb[0][0] else 80)
    if set(ta) <= set(tb) or set(tb) <= set(ta): s = max(s, 85)
    return s

out = []
for i, cs in clubs_of.items():
    pool = set()
    for cl in cs: 
        for t in clubmap.get(cl, ()): pool |= team_players[t]
    nm = pl.name.get(i, '')
    if not pool or not isinstance(nm, str): continue
    sc = sorted(((score(nm, names[f]), f) for f in pool), reverse=True)
    s1, f1 = sc[0]; s2 = sc[1][0] if len(sc) > 1 else 0
    if s1 == 100 and s2 == 100: continue
    if s1 >= 80 and (s1 - s2 >= 10 or s1 == 100): out.append((i, f1, s1, s2))
L = pd.DataFrame(out, columns=['tm_id', 'fm_id', 's1', 's2'])
# one FotMob id must not map to two TM ids: keep the best score, drop ties
L = L.sort_values('s1', ascending=False)
dup = L.duplicated('fm_id', keep=False) & (L.groupby('fm_id').s1.transform('max') == L.s1) & (L.groupby('fm_id').s1.transform(lambda s: (s == s.max()).sum()) > 1)
L = L[~dup].drop_duplicates('fm_id')
# players this step misses but the page's own matching (src/fotmob.py: names, clubs and src/player_links.json) finds.
# Links set by hand win over the fuzzy match above. Without a link the stats view is made with no match stats at all.
hand = {k: v[0] for k, v in json.load(open(ROOT / 'src/player_links.json')).items() if v[0]}   # null: no FotMob record
L = L[~L.tm_id.isin(hand) & ~L.fm_id.isin(hand.values())]
page = pd.read_csv(ROOT / 'data/interim/players_b5.csv', usecols=['id', 'fm_id'], dtype={'id': str}, low_memory=False).dropna()
page = {i: str(int(float(f))) for i, f in zip(page.id, page.fm_id)}
page.update(hand)
add = [(i, f, 100, 0) for i, f in page.items() if i in set(pl.index) - set(L.tm_id) and f not in set(L.fm_id)]
L = pd.concat([L, pd.DataFrame(add, columns=L.columns)], ignore_index=True).drop_duplicates('fm_id')
print('links added from the page matching', len(add))
L.to_csv(C + 'link.csv', index=False)
T = tm['current'].merge(tm['players'][['id', 'pg']], on='id', how='left')
lk = T.id.isin(L.tm_id)
print('linked TM players', len(L), '| live players linked %.1f%%' % (100 * lk.mean()))
print(T.assign(lk=lk).groupby('pg').lk.mean().round(3).sort_values().head(4).to_dict())
