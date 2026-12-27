"""Two measures of off-the-ball defending: pressing and tracking back. See README.md for the definitions."""
from dataclasses import dataclass

import numpy as np

from load import FPS

# ---- time for a defender to reach the man on the ball: Bekkers, "Pressing Intensity" (arXiv 2501.04712).
# The paper gives sigma, T and the 2 m/s cut-off. Reaction time and top speed are the usual pitch-control values.
REACTION = 0.7   # s
TOP_SPEED = 5.0  # m/s
SIGMA = 0.45
T_PRESS = 1.5    # s


@dataclass
class PressRule:
    prob: float = 0.1         # chance of getting there within T_PRESS (tuned on 10 matches, see README.md)
    closing: float = 2.0      # m/s towards the man on the ball
    min_time: float = 0.3     # s it has to last
    join_gap: float = 1.0     # s; shorter pauses are the same press
    lead: float = 0.3         # s before the opponent's first touch that also count, for a man already closing
    tight: float = 1.0        # m/s; the closing speed needed once he is within `touch`
    clear: float = 0.35       # pressure (0-1) that makes it a clear press; about 4 m away, goal side
    faint: float = 0.10       # below this he never got there; about 6.5 m away, goal side
    touch: float = 2.75       # m; this close is a clear press from any side (coaches say 2 to 3 yards)
    seen: float = 0.5         # less of it on camera than this and it can't be called clear
    after: float = 0.5        # s allowed for him to arrive once he stops closing
    near: float = 15.0        # m; this close to the ball carrier counts as a chance to press
    chance_time: float = 0.5  # s he has to be that close


@dataclass
class BackRule:
    ahead: float = 2.0       # m upfield of the ball when his team loses it
    window: float = 6.0      # s we watch him for
    min_window: float = 3.0  # s the opponent must keep it, or there was nothing to chase
    advance: float = 10.0    # m the opponent moves the ball towards his goal: he was needed
    run_speed: float = 4.0   # m/s towards his own goal (14 km/h)
    run_time: float = 1.0    # s it has to last
    sprint_speed: float = 5.5  # m/s (19.8 km/h), the usual line for high-intensity running
    walk_speed: float = 2.0  # m/s; no credit at or below this
    jog_speed: float = 3.0   # m/s; slower than this is not an effort to get back
    seen: float = 0.5        # less of it on camera than this and it can't be called clear
    outlet: int = 1          # a striker with this many teammates or fewer ahead of him may stay up


def reach_probability(dpos, dvel, tpos, tvel):
    """Chance each defender reaches the target within T_PRESS. Arrays (..., 2)."""
    start = dpos + dvel * REACTION
    end = tpos + tvel
    run = np.linalg.norm(end - start, axis=-1) / TOP_SPEED
    to = end - dpos
    speed = np.linalg.norm(dvel, axis=-1)
    cos = (dvel * to).sum(-1) / (speed * np.linalg.norm(to, axis=-1) + 1e-5)
    turn = speed * np.arccos(np.clip(cos, -1, 1)) / np.pi
    t = REACTION + run + turn
    return 1 / (1 + np.exp(-np.pi / (np.sqrt(3) * SIGMA) * (T_PRESS - t)))


def runs(ok, min_len=1, join=0):
    """(start, end) of runs of True, joining gaps up to `join`, then dropping short ones by True count."""
    d = np.diff(np.r_[0, ok.astype(int), 0])
    out = []
    for a, b in zip(np.where(d == 1)[0], np.where(d == -1)[0]):
        if out and a - out[-1][1] <= join:
            out[-1][1] = b
        else:
            out.append([a, b])
    return [(a, b) for a, b in out if longest(ok[a:b]) >= min_len]


def longest(ok):
    d = np.diff(np.r_[0, ok.astype(int), 0])
    s, e = np.where(d == 1)[0], np.where(d == -1)[0]
    return (e - s).max() if len(s) else 0


def held(v, n):
    """For each frame, the best level kept up for n frames in a row that include it."""
    if len(v) < n:
        return np.zeros(len(v))
    floor = np.lib.stride_tricks.sliding_window_view(v, n).min(axis=1)
    out = np.zeros(len(v))
    for k in range(n):
        out[k:k + len(floor)] = np.maximum(out[k:k + len(floor)], floor)
    return out


def zone_pressure(dpos, tpos, goal):
    """Andrienko et al. (2017): pressure, 0 to 1, from an oval reaching 9 m on the goal side of the ball and 3 m behind."""
    d, g = dpos - tpos, goal - tpos
    dist = np.linalg.norm(d, axis=-1)
    cos = (d * g).sum(-1) / (dist * np.linalg.norm(g, axis=-1) + 1e-6)
    z = (1 + cos) / 2
    reach = 3 + (9 - 3) * (z ** 3 + 0.3 * z) / 1.3
    return np.clip(1 - dist / reach, 0, None) ** 1.75


def spells(m):
    """Team possessions: [team, first touch, last touch + 1, how it ended]. A dead ball or half-time ends one."""
    dead = np.isnan(m.ball[:, 0]) | np.r_[False, np.diff(m.period) != 0]
    out, cur = [], None
    for t in np.where(dead | (m.carrier >= 0))[0]:
        if dead[t]:
            if cur:
                out.append(cur + ['dead'])
            cur = None
            continue
        team = m.team[m.carrier[t]]
        if cur and cur[0] == team:
            cur[2] = t + 1
        else:
            if cur:
                out.append(cur + ['lost'])
            cur = [team, t, t + 1]
    if cur:
        out.append(cur + ['dead'])
    return out


def targets(m, a, b):
    """The man on the ball in frames a..b. While a pass travels, it is the man about to receive it."""
    c = m.carrier[a:b].copy()
    nxt = -1
    for i in range(len(c) - 1, -1, -1):
        if c[i] >= 0:
            nxt = c[i]
        else:
            c[i] = nxt
    return c


def presses(m, rule=PressRule()):
    """Every press, and every chance to press. Returns two lists of dicts.

    grade: 2 a clear press, 1 borderline, 0 he set off but never got near."""
    found, chances = [], []
    dead = np.isnan(m.ball[:, 0]) | np.r_[False, np.diff(m.period) != 0]
    for team, first, b, end in spells(m):
        a = first
        while a > 0 and first - a < round(rule.lead * FPS) and not dead[a] and not dead[a - 1]:
            a -= 1
        tgt = targets(m, first, b)
        tgt = np.r_[np.full(first - a, tgt[0]), tgt]
        T = np.arange(a, b)
        tpos, tvel = m.xy[T, tgt], np.nan_to_num(m.vel[T, tgt])
        for p in np.where((m.team != team) & (m.group != 'Goalkeeper'))[0]:
            dpos, dvel = m.xy[a:b, p], m.vel[a:b, p]
            if np.isnan(dpos[:, 0]).all():
                continue
            gap = tpos - dpos
            dist = np.linalg.norm(gap, axis=1)
            closing = (dvel * gap).sum(1) / (dist + 1e-6)
            with np.errstate(invalid='ignore'):
                prob = reach_probability(dpos, dvel, tpos, tvel)
                on = (prob >= rule.prob) & (closing >= rule.closing) | (dist <= rule.touch) & (closing >= rule.tight)
                near = dist <= rule.near
            mine = runs(on, round(rule.min_time * FPS), round(rule.join_gap * FPS))
            goal = np.stack([-m.sign(m.team[p])[a:b] * m.pitch[0] / 2, np.zeros(b - a)], axis=1)
            force = np.nan_to_num(zone_pressure(dpos, tpos, goal))
            grade = []
            for s, e in mine:
                k = a + s
                stop = min(e + round(rule.after * FPS), b - a)
                same = np.isin(tgt[s:stop], tgt[s:e])  # arriving at the next man after a pass doesn't count
                peak, got = force[s:stop][same].max(), np.nanmin(dist[s:stop][same])
                g = 2 if peak >= rule.clear or got <= rule.touch else 1 if peak >= rule.faint else 0
                grade.append(min(g, 1) if m.seen[k:a + e, p].mean() < rule.seen else g)
                found.append(dict(player=p, start=k, end=a + e, target=int(tgt[s]), spell_start=first, spell_end=b,
                                  spell_end_type=end, min_dist=float(got),
                                  grade=grade[-1], pressure=float(peak),
                                  peak_closing=float(np.nanmax(closing[s:e])),
                                  x=float(m.xy[k, tgt[s], 0] * m.sign(m.team[p])[k]),
                                  seen=float(m.seen[k:a + e, p].mean())))
            for s, e in runs(near, round(rule.chance_time * FPS), round(rule.join_gap * FPS)):
                chances.append(dict(player=p, start=a + s, end=a + e,
                                    pressed=any(x < e and y > s for x, y in mine),
                                    score=max([g / 2 for (x, y), g in zip(mine, grade) if x < e and y > s], default=0.0),
                                    seen=float(m.seen[a + s:a + e, p].mean())))
    return found, chances


def losses(m, rule=BackRule()):
    """Open-play losses: (team that lost it, frame, end of the window)."""
    out, prev = [], None
    for team, a, b, end in spells(m):
        if prev and prev[3] == 'lost' and prev[0] != team:
            stop = min(a + round(rule.window * FPS), b)
            if stop - a >= rule.min_window * FPS:
                out.append((prev[0], a, stop))
        prev = (team, a, b, end)
    return out


def tracking_back(m, found, rule=BackRule()):
    """One row for each player caught upfield of the ball when his team lost it.

    grade: 3 clearly ran back, 2 ran but didn't get there, 1 jogged, 0 didn't.
    score: 0 at walking pace up to 1 at a sprint, or 1 if he ran and got goal side.
    react: seconds until he sets off for his own goal, NaN if he never does. Shown beside the grade, not part of it."""
    rows = []
    pressed = {}
    for f in found:
        pressed.setdefault(f['player'], []).append((f['start'], f['end']))
    for n, (team, a, stop) in enumerate(losses(m, rule)):
        sg = m.sign(team)[a]
        ball = m.ball[a:stop, 0] * sg
        if np.isnan(ball).any():
            continue
        advance = ball[0] - ball.min()
        for p in np.where((m.team == team) & (m.group != 'Goalkeeper'))[0]:
            x, v = m.xy[a:stop, p, 0] * sg, m.vel[a:stop, p, 0] * sg
            if np.isnan(x).any() or np.isnan(v).any() or x[0] - ball[0] < rule.ahead:
                continue
            back = -v
            mates = (m.team == team) & (m.group != 'Goalkeeper')
            with np.errstate(invalid='ignore'):
                higher = int((m.xy[a, mates, 0] * sg > x[0]).sum())
            pace = held(back, round(rule.run_time * FPS)).max()
            to_goal = np.array([-m.pitch[0] / 2, 0]) - m.xy[a:stop, p] * sg
            off = held((m.vel[a:stop, p] * sg * to_goal).sum(1) / (np.linalg.norm(to_goal, axis=1) + 1e-6), 3) >= rule.jog_speed
            behind = x[-1] < ball[-1]
            clear = pace >= rule.sprint_speed or (pace >= rule.run_speed and behind)
            grade = 3 if clear else 2 if pace >= rule.run_speed else 1 if pace >= rule.jog_speed or behind else 0
            score = 1.0 if clear else np.clip((pace - rule.walk_speed) / (rule.sprint_speed - rule.walk_speed), 0, 1)
            seen = float(m.seen[a:stop, p].mean())
            if seen < rule.seen:
                grade = min(grade, 2)
            rows.append(dict(
                player=p, loss=n, start=a, end=stop, needed=bool(advance >= rule.advance), advance=float(advance),
                higher=higher, job=bool(m.group[p] != 'Striker' or higher > rule.outlet),
                ahead=float(x[0] - ball[0]), x0=float(x[0]), ball0=float(ball[0]),
                side=float(abs(m.xy[a, p, 1] - m.ball[a, 1])), v0=float(back[0]), secs=(stop - a) / FPS,
                metres=float(x[0] - x[-1]), peak=float(back.max()),
                ran=bool(longest(back >= rule.run_speed) >= rule.run_time * FPS),
                pace=float(pace), grade=grade, score=float(score),
                goalside=bool(behind), react=float(np.argmax(off) / FPS) if off.any() else np.nan,
                pressed=any(s < stop and e > a for s, e in pressed.get(p, [])),
                seen=seen))
    return rows
