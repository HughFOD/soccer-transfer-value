"""Read Gradient Sports' (was PFF FC) 2022 World Cup files into the same `Match` the A-League data uses.

Private practice only: no usage terms came with the files, so keep them, and anything rebuilt from them, out of
the repo and off the site. Expects DATA/{track,events,meta,roster}/<match>.*, and keeps a small copy in CACHE.
Tracking comes at 29.97 frames a second; every third frame is used, to match the A-League's ten.
"""
import bz2
import json
import os
from dataclasses import dataclass

import numpy as np

from load import GROUPS, Match, smooth

EVERY = 3
ROLES = {**GROUPS, 'CM': 'Midfielder', 'MCB': 'Centre-back'}


@dataclass
class Label:
    """A pressure logged by a person watching the match: who, when (row in Match.frames) and what kind."""
    player: int
    frame: int
    kind: str      # P pressured, A attempted, L blocking a passing lane, N none
    touch: int     # which spell on the ball
    moment: str    # 'first touch' or 'release'


def _json(path):
    with open(path) as f:
        d = json.load(f)
    return d


def arrays(data, i, cache):
    """Raw positions at about ten frames a second, kept in CACHE after the first read."""
    path = f'{cache}/{i}.npz'
    if os.path.exists(path):
        return dict(np.load(path))
    import orjson
    roster = _json(f'{data}/roster/{i}.json')
    meta = _json(f'{data}/meta/{i}.json')
    home = (meta[0] if isinstance(meta, list) else meta)['homeTeam']['id']
    col = {(0 if p['team']['id'] == home else 1, int(p['shirtNumber'])): k for k, p in enumerate(roster)}
    frames, period, time, ball, xy, seen = [], [], [], [], [], []
    with bz2.open(f'{data}/track/{i}.jsonl.bz2', 'rb') as f:
        last = -1
        for line in f:
            a = line.find(b'"frameNum":') + 11
            n = int(line[a:line.find(b',', a)])
            if n % EVERY or n == last:  # frames with two events are written twice
                continue
            last = n
            r = orjson.loads(line)
            if r['period'] is None:
                continue
            pos, on = np.full((len(roster), 2), np.nan, np.float32), np.zeros(len(roster), bool)
            for side, key in enumerate(('homePlayers', 'awayPlayers')):
                for q in r[key] or []:
                    k = col.get((side, int(q['jerseyNum'])))
                    if k is not None and q['x'] is not None:
                        pos[k], on[k] = (q['x'], q['y']), q['visibility'] == 'VISIBLE'
            b = r['ballsSmoothed'] or {}
            b = b[0] if isinstance(b, list) else b
            ball.append((b.get('x') if b.get('x') is not None else np.nan, b.get('y') if b.get('y') is not None else np.nan))
            frames.append(n), period.append(r['period']), time.append(r['videoTimeMs'] / 1000), xy.append(pos), seen.append(on)
    out = dict(frames=np.array(frames), period=np.array(period), time=np.array(time),
               ball=np.array(ball, np.float32), xy=np.array(xy), seen=np.array(seen))
    os.makedirs(cache, exist_ok=True)
    np.savez(path, **out)
    return out


def bridge(ball, longest=10):
    """Fill short holes in the ball's path, up to `longest` frames."""
    bad = np.isnan(ball[:, 0])
    d = np.diff(np.r_[0, bad.astype(int), 0])
    t = np.arange(len(ball))
    for a, b in zip(np.where(d == 1)[0], np.where(d == -1)[0]):
        if b - a <= longest and a and b < len(ball):
            for c in (0, 1):
                ball[a:b, c] = np.interp(t[a:b], [a - 1, b], [ball[a - 1, c], ball[b, c]])
    return ball


def load(data, i, cache):
    """The match, and the pressure labels made by people."""
    r = arrays(data, i, cache)
    roster, events = _json(f'{data}/roster/{i}.json'), _json(f'{data}/events/{i}.json')
    meta = _json(f'{data}/meta/{i}.json')
    meta = meta[0] if isinstance(meta, list) else meta
    home, away = meta['homeTeam'], meta['awayTeam']
    ids = np.array([int(p['player']['id']) for p in roster])
    col = {p: k for k, p in enumerate(ids)}
    T, time, ball = len(r['frames']), r['time'], bridge(r['ball'].astype(float))
    breaks = np.r_[False, (np.diff(r['period']) != 0) | (np.diff(r['frames']) != EVERY)]
    xy, vel = smooth(r['xy'].astype(float), breaks)
    at = lambda s: min(int(np.searchsorted(time, s - 0.05)), T - 1)  # noqa: E731

    carrier, dead, labels = np.full(T, -1), np.zeros(T, bool), []
    events = sorted(events, key=lambda e: (e['startTime'], e['eventTime'] or 0))
    before, stopped, touch, last = 0, True, -1, None
    for e in events:
        g, p = e['gameEvents'], e['possessionEvents']
        if g['gameEventType'] != 'OTB' or g['playerId'] is None:
            stopped = True
            continue
        s, t = at(e['startTime']), at(max(e['endTime'] or 0, e['startTime']))
        if e['gameEventId'] != last:
            last, touch = e['gameEventId'], touch + 1
            if stopped or g['setpieceType'] not in ('O', None):
                dead[before:s] = True
            if int(g['playerId']) in col:
                carrier[s:t + 1] = col[int(g['playerId'])]
            stopped = False
            first = e['initialTouch']
            who = first['initialPressurePlayerId']
            labels.append(Label(col.get(int(who), -1) if who else -1, s, first['initialPressureType'], touch, 'first touch'))
        elif int(g['playerId']) in col:
            carrier[s:t + 1] = col[int(g['playerId'])]
        before = max(before, t + 1)
        if p['possessionEventType'] != 'IT' and p['pressureType']:
            who = p['pressurePlayerId']
            labels.append(Label(col.get(int(who), -1) if who else -1, at(e['eventTime'] or e['startTime']),
                                p['pressureType'], touch, 'release'))
        if e['fouls']['foulType']:
            stopped = True
    dead[before:] = True
    ball[dead & (carrier < 0)] = np.nan
    left, extra = meta['homeTeamStartLeft'], meta['homeTeamStartLeftExtraTime']
    way = {1: left, 2: not left, 3: extra, 4: not extra}
    m = Match(int(i), r['frames'], r['period'], ball, xy, vel, r['seen'], carrier, ids,
              np.array([0 if p['team']['id'] == home['id'] else 1 for p in roster]),
              np.array([ROLES[p['positionGroupType']] for p in roster]), [p['player']['nickname'] for p in roster],
              [home['name'], away['name']], np.array([1 if way[p] else -1 for p in r['period']]),
              (meta['stadium']['pitches'][0]['length'], meta['stadium']['pitches'][0]['width']))
    return m, labels


def soundness(data, i, cache):
    """Two checks that players are who the files say, neither of which looks at pressing.

    agree: how often the tracking and event files put the same named player in the same place (within 0.3 m).
    away:  how often the man on the ball is more than 5 m from it."""
    r, events = arrays(data, i, cache), _json(f'{data}/events/{i}.json')
    col = {int(p['player']['id']): k for k, p in enumerate(_json(f'{data}/roster/{i}.json'))}
    agree, away, T = [], [], len(r['time'])
    for e in events:
        if e['eventTime'] is None or not e['homePlayers'] or not e['awayPlayers']:
            continue
        t = int(np.searchsorted(r['time'], e['eventTime'] - 0.05))
        near = r['xy'][max(t - 1, 0):min(t + 2, T)]
        men = {col[q['playerId']]: (q['x'], q['y']) for q in e['homePlayers'] + e['awayPlayers'] if q['playerId'] in col}
        gap = np.linalg.norm(near[:, list(men)] - np.array(list(men.values()), float), axis=2)
        agree += (np.nan_to_num(gap, nan=99).min(axis=0) < 0.3).tolist()
        ball, who = e['ball'], e['gameEvents']['playerId']
        ball = ball[0] if isinstance(ball, list) and ball else ball
        if e['gameEvents']['gameEventType'] == 'OTB' and ball and ball.get('x') is not None and col.get(who) in men:
            x, y = men[col[who]]
            away.append(np.hypot(x - ball['x'], y - ball['y']) > 5)
    return dict(match=i, agree=float(np.mean(agree)), away=float(np.mean(away)))


def match_ids(data):
    return sorted(int(f.split('.')[0]) for f in os.listdir(f'{data}/meta'))
