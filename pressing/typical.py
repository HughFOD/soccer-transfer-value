"""Compare each defender, second by second, with a typical player in the same picture.

Idea from Tim Swartz and colleagues, "off-the-ball" (Simon Fraser University). A model learns where a
defending outfielder goes in the next second from where everyone and the ball are, and his position
group. It never sees his name or his own current speed. `over` is how much further he went in the
expected direction than expected (metres in that second): 0 is typical, above 0 is more.

Because the picture includes the shape of his own team and the men near him, staying put when a typical
player would also stay put isn't marked down.

Run: python pressing/typical.py OPENDATA_DIR TRACKING_DIR OUT.pkl
"""
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd

from load import load_id, match_ids
from measures import spells

GROUPS = ['Centre-back', 'Full-back', 'Midfielder', 'Attacking midfielder', 'Winger', 'Striker']
STEP = 10        # frames looked ahead (1 s)
OPPONENTS, MATES = 6, 5   # nearest players the model sees
SHAPE = 7        # of 9 other outfielders behind the ball: the team is already in shape
SET = 6          # the same, but enough for staying to be right if he also has a man or is the outlet
MARKING = 4.0    # m, goal side of an opponent who isn't on the ball
CLOSING = 5.0    # m from the man he has gone to by the end
HIS_MAN = 12.0   # m from that man at the start
UPFIELD = 2.0    # m ahead of the ball: caught upfield


def nearest(points, me, flip, n):
    """The n nearest points as seen from `me`, padded with NaN."""
    q = (points - me) * flip
    q = q[~np.isnan(q[:, 0])]
    q = q[np.argsort((q ** 2).sum(1))][:n]
    return np.vstack([q, np.full((n - len(q), 2), np.nan)]).ravel()


def rows(m):
    """One row per visible outfielder per second without the ball: (what he saw, where he went, who)."""
    outfield = np.isin(m.group, GROUPS)
    ball_vel = np.vstack([np.zeros((5, 2)), (m.ball[5:] - m.ball[:-5]) * 2])
    seen, went, who = [], [], []
    for team, a, b, _ in spells(m):
        d = 1 - team
        sg = m.sign(d)[a]
        us = np.where((m.team == d) & outfield)[0]
        them = np.where((m.team == team) & outfield)[0]
        for t in range(a, b - STEP, STEP):
            if np.isnan(m.ball[[t, t + STEP]]).any():
                continue
            P, P2, Q, ball = m.xy[t, us] * sg, m.xy[t + STEP, us] * sg, m.xy[t, them] * sg, m.ball[t] * sg
            on = ~np.isnan(P[:, 0]) & ~np.isnan(P2[:, 0])
            if on.sum() < 8 or (~np.isnan(Q[:, 0])).sum() < 8:
                continue
            for j in np.where(on & m.seen[t, us] & m.seen[t + STEP, us])[0]:
                p, others = P[j], np.delete(P, j, 0)
                flip = np.array([1, -1 if p[1] < 0 else 1])   # mirrored, so his side of the pitch is always the same
                seen.append(np.r_[p * flip, (ball - p) * flip, ball_vel[t] * sg * flip,
                                  nearest(Q, p, flip, OPPONENTS), nearest(others, p, flip, MATES),
                                  np.sum(others[:, 0] < ball[0]), np.sum(Q[:, 0] < ball[0]), np.sum(others[:, 0] > p[0]),
                                  np.nanmean(others[:, 0]) - p[0], (t - a) / 10, GROUPS.index(m.group[us[j]])])
                went.append((P2[j] - p) * flip)
                who.append((m.id, m.player_ids[us[j]], m.names[us[j]], m.group[us[j]], d, a, t,
                            (t - a) / 10, p[0] - ball[0] >= UPFIELD))
    return (np.array(seen, np.float32), np.array(went, np.float32),
            pd.DataFrame(who, columns=['match', 'id', 'name', 'group', 'side', 'start', 't', 'since', 'upfield']))


def predict(X, Y, match, folds=4, seed=0):
    """Expected movement of a typical player, always from a model that never saw that match."""
    import lightgbm as lgb
    ids = np.random.default_rng(seed).permutation(np.unique(match))
    fold = pd.Series(match).map({m: i % folds for i, m in enumerate(ids)}).to_numpy()
    P = np.zeros_like(Y)
    par = dict(objective='l2', num_leaves=63, learning_rate=.12, min_data_in_leaf=200, feature_fraction=.7,
               bagging_fraction=.5, bagging_freq=1, max_bin=63, verbose=-1, seed=seed)
    for k in range(folds):
        for c in (0, 1):
            fit = lgb.train(par, lgb.Dataset(X[fold != k], Y[fold != k, c]), 130)
            P[fold == k, c] = fit.predict(X[fold == k])
    return P


def score(P, Y):
    """(expected metres, metres beyond expected) in the expected direction."""
    size = np.linalg.norm(P, axis=1)
    return size, (Y * P).sum(1) / np.maximum(size, .1) - size


def reasons(m, p, start, end):
    """Good reasons for a player not to have run back, from Hugh's notes. A list; empty means none found.

    `start` is the frame the ball was lost. These explain a grade, they don't change it.
    """
    d = m.team[p]
    sg = m.sign(d)[start]
    outfield = m.group != 'Goalkeeper'
    mates = np.where((m.team == d) & outfield)[0]
    mates = mates[mates != p]
    them = np.where((m.team != d) & outfield)[0]
    out = []
    x = m.xy[start, mates, 0] * sg
    if m.group[p] in ('Striker', 'Winger', 'Attacking midfielder') and np.sum(x > m.xy[start, p, 0] * sg) <= 1:
        out.append('left up as an outlet')
    if np.sum(x < m.ball[start, 0] * sg) >= SHAPE:
        out.append('team already in shape')
    close = []
    for t in range(start, end):
        gap = (m.xy[t, them] - m.xy[t, p]) * sg
        close.append(np.any((np.linalg.norm(gap, axis=1) < MARKING) & (gap[:, 0] >= 0) & (them != m.carrier[t])))
    if np.mean(close) >= .5 or stays_with_a_man(m, p, them, start, end):
        out.append('marking a man')
    return out


def stays_with_a_man(m, p, them, start, end):
    """The same opponent, not the man on the ball, is his nearest throughout, and he closes at least 2 m on him
    to end up close."""
    far = np.linalg.norm(m.xy[start:end, them] - m.xy[start:end, p][:, None], axis=2)
    far = np.where(np.isnan(far), 99, far)
    on_ball = m.carrier[start:end, None] == them
    free = np.where(on_ball, 99, far)
    q = np.argmin(free.mean(0))
    end_gap = far[-10:, q].mean()
    return bool(far[0, q] < HIS_MAN and end_gap < CLOSING and far[0, q] - end_gap >= 2 and on_ball[:, q].mean() < .2
                and np.mean(np.argmin(free, 1) == q) >= .7)


def right_to_stay(m, p, start, end):
    """Enough team-mates are back, and he has a man or is the outlet. One of those alone isn't enough:
    any single reason covers 8 in 10 of the players who stay, which would excuse nearly everyone."""
    d = m.team[p]
    mates = np.where((m.team == d) & (m.group != 'Goalkeeper'))[0]
    sg = m.sign(d)[start]
    back = np.sum(m.xy[start, mates[mates != p], 0] * sg < m.ball[start, 0] * sg)
    why = reasons(m, p, start, end)
    return bool(back >= SET and ('left up as an outlet' in why or 'marking a man' in why))


def cover(m, p, t, reach=12.0):
    """Team-mates goal side of the ball and within `reach` of a presser: who's there if he's beaten."""
    d = m.team[p]
    sg = m.sign(d)[t]
    mates = np.where((m.team == d) & (m.group != 'Goalkeeper'))[0]
    mates = mates[mates != p]
    near = np.linalg.norm(m.xy[t, mates] - m.xy[t, p], axis=1) < reach
    return int(np.sum(near & (m.xy[t, mates, 0] * sg < m.ball[t, 0] * sg)))


def lanes(m, t, carrier, p):
    """Forward passes on for the man on the ball, and how many `p` is in the way of: (options, blocked).

    An option is a team-mate 5 to 30 m away and at least 3 m nearer goal. A pass is blocked if `p` stands
    between them within 0.8 m of its line, widening by 10 cm a metre up to 2 m."""
    sg = m.sign(m.team[carrier])[t]
    men = np.where((m.team == m.team[carrier]) & (m.group != 'Goalkeeper'))[0]
    v = m.xy[t, men[men != carrier]] - m.xy[t, carrier]
    far = np.linalg.norm(v, axis=1)
    v = v[(v[:, 0] * sg > 3) & (far > 5) & (far < 30)]
    if not len(v):
        return 0, 0
    far = np.linalg.norm(v, axis=1)
    u, d = v / far[:, None], m.xy[t, p] - m.xy[t, carrier]
    along, off = u @ d, np.abs(d[0] * u[:, 1] - d[1] * u[:, 0])
    return len(v), int(np.sum((along > .5) & (along < far) & (off < np.minimum(.8 + .1 * along, 2))))


def _one(a):
    return rows(load_id(*a))


if __name__ == '__main__':
    opendata, tracking, out = sys.argv[1:4]
    with Pool() as pool:
        X, Y, who = zip(*pool.map(_one, [(opendata, tracking, i) for i in match_ids(opendata)], chunksize=1))
    X, Y, who = np.concatenate(X), np.concatenate(Y), pd.concat(who, ignore_index=True)
    P = predict(X, Y, who.match.to_numpy())
    who['expected'], who['over'] = score(P, Y)
    who.to_pickle(out)
    print(f'{len(who)} player-seconds, r {np.corrcoef(P[:, 0], Y[:, 0])[0, 1]:.2f} up the pitch, '
          f'{np.corrcoef(P[:, 1], Y[:, 1])[0, 1]:.2f} across it')
