"""Compare our presses with SkillCorner's own 'on-ball engagement' labels."""
import numpy as np
import pandas as pd

from load import FPS
from measures import runs, spells, targets

PRESS_TYPES = ['pressing', 'pressure', 'counter_press', 'recovery_press']  # 'other' is holding or jockeying


def engagements(open_data, m):
    d = pd.read_csv(f'{open_data}/data/matches/{m.id}/{m.id}_dynamic_events.csv', low_memory=False)
    d = d[d.event_type == 'on_ball_engagement']
    col = {i: k for k, i in enumerate(m.player_ids)}
    at = {f: t for t, f in enumerate(m.frames)}
    return [dict(player=col[p], start=at[a], end=at[b] + 1, kind=k)
            for p, a, b, k in zip(d.player_id, d.frame_start, d.frame_end, d.event_subtype)
            if p in col and a in at and b in at and m.group[col[p]] != 'Goalkeeper']


def within(m, metres=4.57, min_time=0.3):
    """The simple rule to beat: a defender within five yards of the man on the ball."""
    out = []
    for team, a, b, _ in spells(m):
        tpos = m.xy[np.arange(a, b), targets(m, a, b)]
        for p in np.where((m.team != team) & (m.group != 'Goalkeeper'))[0]:
            with np.errstate(invalid='ignore'):
                near = np.linalg.norm(m.xy[a:b, p] - tpos, axis=1) <= metres
            out += [dict(player=p, start=a + s, end=a + e) for s, e in runs(near, round(min_time * FPS), FPS)]
    return out


def agree(ours, theirs, slack=round(0.5 * FPS)):
    """How many of ours overlap one of theirs (same player, same moment), and the other way round."""
    by = {}
    for k, o in enumerate(ours):
        by.setdefault(o['player'], []).append((o['start'], o['end'], k))
    hit_ours, hit = set(), []
    for t in theirs:
        ks = [k for s, e, k in by.get(t['player'], []) if s < t['end'] + slack and e > t['start'] - slack]
        hit.append(bool(ks))
        if t['kind'] in PRESS_TYPES:
            hit_ours.update(ks)
    return len(hit_ours), np.array(hit)


def score(pairs):
    """Precision, recall and F1 over [(ours, theirs)], one pair a match, plus the hit rate for each label."""
    n = h = 0
    kinds, hits = [], []
    for ours, theirs in pairs:
        a, b = agree(ours, theirs)
        h, n = h + a, n + len(ours)
        hits.append(b)
        kinds += [t['kind'] for t in theirs]
    hits, kinds = np.concatenate(hits), np.array(kinds)
    press = np.isin(kinds, PRESS_TYPES)
    p, r = h / n, hits[press].mean()
    return dict(n=n, precision=p, recall=r, f1=2 * p * r / (p + r),
                by_kind={k: round(float(hits[kinds == k].mean()), 3) for k in np.unique(kinds)})
