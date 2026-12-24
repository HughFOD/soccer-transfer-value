"""Step 1: parse Transfermarkt raw files into tidy tables (players, mvh points, transfers, injuries, national team).
Output: data/v24_cache/tm.pkl. Uses only data/raw. The live player list (id, name, current club, published value) comes
from the current Transfermarkt profiles (transfermarkt_2026.json + transfermarkt_big5_2026.json), players with a value."""
import json, ast, os, re, pickle
import numpy as np, pandas as pd
from common import R, C as OUT

def lit(x):
    if isinstance(x, str):
        try: return ast.literal_eval(x)
        except Exception: return None
    return x

def dmy(s):
    try: return pd.Timestamp(pd.to_datetime(str(s)[:10], format='%d/%m/%Y'))
    except Exception: return pd.NaT

P = {}   # id -> dict(name, dob, pos, height, foot, mvh, trf, inj, nat, src)
def upd(i, **kw):
    i = str(i); d = P.setdefault(i, {})
    for k, v in kw.items():
        if v is None or (isinstance(v, (list, str)) and len(v) == 0): continue
        if k == 'mvh' and k in d and len(d[k]) >= len(v): continue
        if k in ('trf', 'inj', 'nat') and k in d and len(d[k]) >= len(v): continue
        if k not in d or k in ('mvh', 'trf', 'inj', 'nat'): d[k] = v

# current profiles (2,618 targets)
cur = json.load(open(R + 'transfermarkt_2026.json')) + json.load(open(R + 'transfermarkt_big5_2026.json'))
for p in cur:
    upd(p['id'], name=p['name'], dob=dmy(p.get('dob_age', '')), pos=p.get('position'), height=p.get('height'),
        foot=p.get('foot'), mvh=lit(p.get('mvh')), cur=1)
for k, v in json.load(open(R + 'transfermarkt_big5_extra_2026.json')).items():
    upd(k, mvh=lit(v.get('mvh')), inj=lit(v.get('inj')), nat=lit(v.get('nat')))
for k, v in json.load(open(R + 'tm_big5_raw.json'))['P'].items():
    upd(k, mvh=lit(v.get('mvh')), inj=lit(v.get('inj')), nat=lit(v.get('nat')), trf=lit(v.get('trf')))
e2 = json.load(open(R + 'transfermarkt_extra_2026.json'))
for k, v in e2['players'].items():
    upd(k, mvh=lit(v.get('mvh')), inj=lit(v.get('inj')), nat=lit(v.get('nat')))
for f in ['transfermarkt_transfers_2026.json', 'transfermarkt_big5_transfers_2026.json']:
    for k, v in json.load(open(R + f)).items(): upd(k, trf=lit(v))
past = json.load(open(R + 'tm_big5_past_raw.json'))
for k, v in past['X'].items():
    upd(k, mvh=lit(v.get('mvh')), inj=lit(v.get('inj')), nat=lit(v.get('nat')))

# squads: club->league map and static fields of past players
club_league = {}
for yr, rows in past['squads'].items():
    for r in rows:
        upd(r[0], name=r[1], pos=r[3], dob=dmy(r[4]), foot=r[6]); club_league[r[2]] = r[-1]
for yr, rows in e2['squads'].items():
    for r in rows:
        upd(r[0], name=r[1], pos=r[3], dob=dmy(r[4]), height=r[5], foot=r[7]); club_league[r[2]] = 'GB1'
for p in cur:
    club_league[p['club']] = p.get('league') or 'GB1'


# mvh long table
rows = []
for i, d in P.items():
    for e in (d.get('mvh') or []):
        if not e or len(e) < 2 or e[1] in (None, '', 0): continue
        rows.append((i, dmy(e[0]), float(e[1]), e[2] if len(e) > 2 else None))
mvh = pd.DataFrame(rows, columns=['id', 'date', 'v', 'club']).dropna(subset=['date'])
mvh = mvh.drop_duplicates(['id', 'date']).sort_values(['id', 'date']).reset_index(drop=True)

# live players: current profiles with a published value; their latest mvh point is the value being explained
def money0(s):
    m = re.search(r'€([\d.]+)(bn|M|K|k|m)?', str(s))
    if not m: return np.nan
    return float(m.group(1)) * {'bn': 1e9, 'M': 1e6, 'm': 1e6, 'K': 1e3, 'k': 1e3}.get(m.group(2) or '', 1)
cur_df = pd.DataFrame([{'id': str(p['id']), 'name': p['name'], 'club': p.get('club'), 'mv': money0(p.get('mv'))} for p in cur])
cur_df = cur_df.drop_duplicates('id')
cur_df = cur_df[(cur_df.mv > 0) & cur_df.id.isin(set(mvh.id))].reset_index(drop=True)
last = mvh.groupby('id').tail(1).set_index('id')
chk = cur_df.set_index('id').join(last, rsuffix='_m')
print('live players with a value', len(cur_df), '| latest mvh point == published value: %.3f' % np.isclose(chk.mv, chk.v).mean())

def pos_group(p):
    p = (p or '').lower()
    if 'goal' in p: return 'GK'
    if 'centre-back' in p: return 'CB'
    if 'back' in p: return 'FB'
    if 'defensive' in p: return 'DM'
    if 'attacking' in p or 'second' in p: return 'AM'
    if 'winger' in p or 'left mid' in p or 'right mid' in p: return 'W'
    if 'forward' in p or 'striker' in p: return 'ST'
    if 'mid' in p: return 'CM'
    return 'UNK'

def height(h):
    try: return float(str(h).replace('m', '').replace(',', '.').strip())
    except Exception: return np.nan

players = pd.DataFrame([{'id': i, 'name': d.get('name'), 'dob': d.get('dob'), 'pos': d.get('pos'),
                         'pg': pos_group(d.get('pos')), 'height': height(d.get('height')),
                         'foot': d.get('foot') or 'unk', 'cur': d.get('cur', 0)} for i, d in P.items()])
print('players', len(players), 'mvh points', len(mvh), 'with dob', players.dob.notna().mean())

def money(s):
    s = str(s); m = re.search(r'€([\d.]+)(bn|M|K|k|m)?', s)
    if not m: return np.nan
    x = float(m.group(1)); u = m.group(2) or ''
    return x * {'bn': 1e9, 'M': 1e6, 'm': 1e6, 'K': 1e3, 'k': 1e3}.get(u, 1)

tr = []
for i, d in P.items():
    for r in (d.get('trf') or []):
        if len(r) < 6 or r[5] == 1: continue
        fee = str(r[3]); loan = 'loan' in fee.lower() and 'end of loan' not in fee.lower()
        tr.append((i, pd.to_datetime(r[0], errors='coerce'), r[1], r[2], fee, money(fee) if (fee.startswith('€')) else np.nan,
                   loan, 'end of loan' in fee.lower(), 'free' in fee.lower(), money(r[4])))
trf = pd.DataFrame(tr, columns=['id', 'date', 'frm', 'to', 'fee_str', 'fee', 'loan', 'eol', 'free', 'mv_at']).dropna(subset=['date'])
inj = []
for i, d in P.items():
    for r in (d.get('inj') or []):
        if len(r) < 5: continue
        inj.append((i, dmy(r[2]), dmy(r[3]) if r[3] else pd.NaT))
inj = pd.DataFrame(inj, columns=['id', 'start', 'end']).dropna(subset=['start'])
nat = []
for i, d in P.items():
    for r in (d.get('nat') or []):
        if len(r) < 4: continue
        nat.append((i, str(r[0]), r[1] or 0, pd.to_datetime(r[3], errors='coerce'), pd.to_datetime(r[4], errors='coerce')))
nat = pd.DataFrame(nat, columns=['id', 'team', 'caps', 'debut', 'last']).dropna(subset=['debut'])
pickle.dump(dict(players=players, mvh=mvh, trf=trf, inj=inj, nat=nat, club_league=club_league, current=cur_df), open(OUT + 'tm.pkl', 'wb'))
print('trf', len(trf), 'inj', len(inj), 'nat', len(nat), 'club_league', len(club_league))
