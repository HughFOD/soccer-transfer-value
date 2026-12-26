"""Read SkillCorner open tracking data into arrays, with smoothed velocities.

Positions are in metres and turned round so that, for every player, +x is the way HIS team attacks
(`oriented`). Raw pitch coordinates are kept in `xy`.
"""
import glob
import json
import os
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

FPS = 10
MAX_SPEED = 12.0  # m/s; faster than any footballer, so a tracking error
WINDOW = 9  # frames (0.9 s) used to smooth positions


@dataclass
class Match:
    id: int
    frames: np.ndarray      # (T,) SkillCorner frame numbers
    period: np.ndarray      # (T,)
    ball: np.ndarray        # (T, 2), NaN when the ball is dead
    xy: np.ndarray          # (T, P, 2), smoothed, NaN when not on the pitch
    vel: np.ndarray         # (T, P, 2)
    seen: np.ndarray        # (T, P) True if on camera, False if SkillCorner estimated him
    carrier: np.ndarray     # (T,) column of the player on the ball, -1 if nobody
    player_ids: np.ndarray  # (P,)
    team: np.ndarray        # (P,) 0 home, 1 away
    group: np.ndarray       # (P,) position group
    names: list
    team_names: list
    home_dir: np.ndarray    # (T,) +1 if the home team attacks +x in this frame
    pitch: tuple

    def sign(self, team):
        return self.home_dir if team == 0 else -self.home_dir


def _segments(ok):
    """Start and end of each run of True."""
    d = np.diff(np.r_[0, ok.astype(int), 0])
    return zip(np.where(d == 1)[0], np.where(d == -1)[0])


def smooth(xy, breaks):
    """Smoothed positions and velocities, never smoothing across a gap or a break in play."""
    pos = np.full_like(xy, np.nan)
    vel = np.full_like(xy, np.nan)
    edges = np.r_[0, np.where(breaks)[0], len(xy)]
    for p in range(xy.shape[1]):
        for a0, b0 in zip(edges[:-1], edges[1:]):
            for a, b in _segments(~np.isnan(xy[a0:b0, p, 0])):
                a, b = a + a0, b + a0
                if b - a < WINDOW:
                    pos[a:b, p] = xy[a:b, p]
                    continue
                pos[a:b, p] = savgol_filter(xy[a:b, p], WINDOW, 2, axis=0)
                vel[a:b, p] = savgol_filter(xy[a:b, p], WINDOW, 2, deriv=1, delta=1 / FPS, axis=0)
    vel[np.hypot(vel[..., 0], vel[..., 1]) > MAX_SPEED] = np.nan
    return pos, vel


GROUPS = {'GK': 'Goalkeeper', 'CB': 'Centre-back', 'LCB': 'Centre-back', 'RCB': 'Centre-back',
          'LB': 'Full-back', 'RB': 'Full-back', 'LWB': 'Full-back', 'RWB': 'Full-back',
          'DM': 'Midfielder', 'LDM': 'Midfielder', 'RDM': 'Midfielder', 'LM': 'Midfielder', 'RM': 'Midfielder',
          'AM': 'Attacking midfielder', 'LW': 'Winger', 'RW': 'Winger', 'LF': 'Winger', 'RF': 'Winger',
          'CF': 'Striker'}


def carriers(events_csv, frames, col):
    """Who is on the ball in each frame, from the possession events.

    The tracking file has a possession field too, but it names the player in under a fifth of frames."""
    d = pd.read_csv(events_csv, low_memory=False,
                    usecols=['event_type', 'frame_start', 'frame_end', 'player_id', 'game_interruption_after'])
    d = d[d.event_type == 'player_possession'].sort_values('frame_start')
    out, dead = np.full(len(frames), -1), np.zeros(len(frames), bool)
    for a, b, p, stop in zip(d.frame_start, d.frame_end, d.player_id, d.game_interruption_after):
        s, e = np.searchsorted(frames, [a, b])
        if p in col and s < len(frames):
            out[s:e + 1] = col[p]
            if isinstance(stop, str) and e + 1 < len(frames):
                dead[e + 1] = True
    dead &= out < 0
    return out, dead


def load(match_json, tracking_jsonl, events_csv):
    with open(match_json) as f:
        meta = json.load(f)
    home = meta['home_team']['id']
    players = [p for p in meta['players'] if p['playing_time']['total']]
    ids = np.array([p['id'] for p in players])
    col = {i: k for k, i in enumerate(ids)}
    rows = []
    with open(tracking_jsonl) as f:
        for line in f:
            r = json.loads(line)
            if r['period'] is not None:
                rows.append(r)
    T, P = len(rows), len(ids)
    xy = np.full((T, P, 2), np.nan)
    ball = np.full((T, 2), np.nan)
    seen = np.zeros((T, P), bool)
    for t, r in enumerate(rows):
        b = r['ball_data']
        if b['x'] is not None:
            ball[t] = b['x'], b['y']
        for q in r['player_data']:
            k = col.get(q['player_id'])
            if k is not None:
                xy[t, k] = q['x'], q['y']
                seen[t, k] = q['is_detected']
    period = np.array([r['period'] for r in rows])
    frames = np.array([r['frame'] for r in rows])
    carrier, dead = carriers(events_csv, frames, col)
    ball[dead] = np.nan  # play stopped after this touch
    breaks = np.r_[False, (np.diff(period) != 0) | (np.diff(frames) != 1)]
    xy, vel = smooth(xy, breaks)
    sides = [1 if s == 'left_to_right' else -1 for s in meta['home_team_side']]
    return Match(meta['id'], frames, period, ball, xy, vel, seen, carrier, ids,
                 np.array([0 if p['team_id'] == home else 1 for p in players]),
                 np.array([GROUPS[p['player_role']['acronym']] for p in players]),
                 [p['short_name'] for p in players],
                 [meta['home_team']['short_name'], meta['away_team']['short_name']],
                 np.array([sides[p - 1] for p in period]), (meta['pitch_length'], meta['pitch_width']))


def match_ids(open_data):
    return sorted(int(os.path.basename(d)) for d in glob.glob(f'{open_data}/data/matches/*'))


def load_id(open_data, tracking_dir, i):
    return load(f'{open_data}/data/matches/{i}/{i}_match.json', f'{tracking_dir}/{i}.jsonl',
                f'{open_data}/data/matches/{i}/{i}_dynamic_events.csv')
