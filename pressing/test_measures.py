"""Made-up plays where the right answer is obvious. Run: python -m pytest pressing"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(__file__))
from load import Match, carriers, smooth  # noqa: E402
from measures import presses, spells, tracking_back  # noqa: E402


def play(paths, carrier, ball=None, secs=6, home_dir=1):
    """paths: {(name, team, group): f(t) -> (x, y)}; carrier: f(t) -> column or -1."""
    t = np.arange(round(secs * 10)) / 10
    xy = np.stack([np.array([f(s) for s in t], float) for f in paths.values()], axis=1)
    pos, vel = smooth(xy, np.zeros(len(t), bool))
    c = np.array([carrier(s) for s in t])
    if ball is None:
        who = c.copy()
        for i in range(1, len(who)):
            who[i] = who[i] if who[i] >= 0 else who[i - 1]
        b = xy[np.arange(len(t)), who]
    else:
        b = np.array([ball(s) for s in t], float)
    keys = list(paths)
    return Match(0, np.arange(len(t)), np.ones(len(t), int), b, pos, vel, np.ones(xy.shape[:2], bool), c,
                 np.arange(len(keys)), np.array([k[1] for k in keys]), np.array([k[2] for k in keys]),
                 [k[0] for k in keys], ['A', 'B'], np.full(len(t), home_dir), (105, 68))


CARRIER = ('carrier', 0, 'Midfielder')
DEF = ('defender', 1, 'Winger')


def n_presses(defender, **kw):
    return len(presses(play({CARRIER: lambda s: (0, 0), DEF: defender}, lambda s: 0, **kw))[0])


def test_sprinting_at_the_man_on_the_ball_is_one_press():
    assert n_presses(lambda s: (max(20 - 6 * s, 1), 0)) == 1


def test_standing_near_him_is_not_a_press_but_was_a_chance():
    found, chances = presses(play({CARRIER: lambda s: (0, 0), DEF: lambda s: (4, 0)}, lambda s: 0))
    assert found == [] and [c['pressed'] for c in chances] == [False]


def test_attacker_dribbling_at_a_standing_defender_is_not_a_press():
    m = play({CARRIER: lambda s: (-20 + 5 * s, 0), DEF: lambda s: (5, 0)}, lambda s: 0)
    assert presses(m)[0] == []


def test_running_away_or_past_is_not_a_press():
    assert n_presses(lambda s: (3 + 6 * s, 0)) == 0
    assert n_presses(lambda s: (-18 + 6 * s, 14)) == 0


def test_sprint_from_too_far_away_is_not_yet_a_press():
    assert n_presses(lambda s: (50 - 6 * s, 0), secs=5) == 0


def test_two_separate_presses_count_twice():
    def twice(s):
        if s < 2:
            return 12 - 5 * s, 0
        if s < 5:
            return 2 + 10 * (s - 2) / 3, 0
        return max(12 - 5 * (s - 5), 1), 0
    assert n_presses(twice, secs=8) == 2


def test_teammates_and_goalkeepers_never_press():
    for who in (('mate', 0, 'Winger'), ('keeper', 1, 'Goalkeeper')):
        m = play({CARRIER: lambda s: (0, 0), who: lambda s: (max(20 - 6 * s, 1), 0)}, lambda s: 0)
        assert presses(m)[0] == []


def grade_when_stopping_at(metres, side=1):
    # team 1 defends the +x goal, so a defender at +x is goal side
    m = play({CARRIER: lambda s: (0, 0), DEF: lambda s: (side * max(20 - 6 * s, metres), 0)}, lambda s: 0)
    return max((f['grade'] for f in presses(m)[0]), default=None)


def test_a_press_is_graded_by_how_close_he_gets():
    assert [grade_when_stopping_at(d) for d in (1, 3.5, 5.5)] == [2, 2, 1]
    assert grade_when_stopping_at(2, side=-1) == 2  # near enough to tackle, even from behind
    assert grade_when_stopping_at(5.5, side=-1) == 0  # chasing 5 m behind him bothers nobody


def test_an_off_camera_press_is_never_clear():
    m = play({CARRIER: lambda s: (0, 0), DEF: lambda s: (max(20 - 6 * s, 1), 0)}, lambda s: 0)
    m.seen[:] = False
    assert [f['grade'] for f in presses(m)[0]] == [1]


def test_running_back_is_graded_by_pace_and_getting_goal_side():
    back = lambda pace, start=20, opp=5: runner_row(  # noqa: E731
        lost_ball(lambda s: (start - pace * max(s - 2, 0), 25), opp_speed=opp))['grade']
    assert [back(p) for p in (7, 4.5, 3.5, 1.5)] == [3, 2, 1, 0]
    assert back(5, start=4, opp=3) == 3  # not a sprint, but he got goal side


# Team 0 loses the ball after 2 s; team 1 carries it towards team 0's goal (team 0 attacks +x).
def lost_ball(runner, home_dir=1, opp_speed=5, secs=9):
    d = home_dir
    flip = lambda f: (lambda s: (d * f(s)[0], f(s)[1]))  # noqa: E731
    return play({
        ('loser', 0, 'Midfielder'): flip(lambda s: (0, 0)),
        ('opponent', 1, 'Winger'): flip(lambda s: (1 - opp_speed * max(s - 2, 0), 1)),
        ('runner', 0, 'Winger'): flip(runner),
    }, lambda s: 0 if s < 1.8 else (-1 if s < 2 else 1), secs=secs, home_dir=d)


def runner_row(m):
    rows = [r for r in tracking_back(m, presses(m)[0]) if r['player'] == 2]
    assert len(rows) == 1
    return rows[0]


@pytest.mark.parametrize('home_dir', [1, -1])
def test_sprinting_back_counts_whichever_way_they_play(home_dir):
    r = runner_row(lost_ball(lambda s: (20 - 7 * max(s - 2.5, 0), 25), home_dir))
    assert r['needed'] and r['ran'] and r['metres'] > 20


def test_standing_or_walking_back_does_not_count():
    assert not runner_row(lost_ball(lambda s: (20, 25)))['ran']
    assert not runner_row(lost_ball(lambda s: (20 - 1.5 * max(s - 2, 0), 25)))['ran']


def test_a_faster_run_back_never_scores_less():
    s = [runner_row(lost_ball(lambda s, p=p: (20 - p * max(s - 2, 0), 25)))['score'] for p in (1, 2.5, 3.5, 4.5, 7)]
    assert s == sorted(s) and s[0] == 0 and s[-1] == 1 and len(set(s)) == 5


def test_running_forward_does_not_count():
    r = runner_row(lost_ball(lambda s: (20 + 5 * max(s - 2, 0), 25)))
    assert not r['ran'] and r['metres'] < 0


def test_not_needed_if_the_opponent_stands_still():
    assert not runner_row(lost_ball(lambda s: (20, 25), opp_speed=0))['needed']


def test_man_already_behind_the_ball_is_left_out():
    m = lost_ball(lambda s: (-20, 25))
    assert [r for r in tracking_back(m, []) if r['player'] == 2] == []


def striker_with(mates_ahead, group='Striker'):
    m = lost_ball(lambda s: (20, 25))
    n = len(m.frames)
    spots = np.array([[25 + k, -10] for k in range(mates_ahead)], float).reshape(-1, 2)
    m.xy = np.concatenate([m.xy, np.broadcast_to(spots, (n, mates_ahead, 2))], axis=1)
    m.vel = np.concatenate([m.vel, np.zeros((n, mates_ahead, 2))], axis=1)
    m.seen = np.ones(m.xy.shape[:2], bool)
    m.team = np.r_[m.team, np.zeros(mates_ahead, int)]
    m.group = np.array([*m.group[:2], group] + ['Winger'] * mates_ahead)
    return runner_row(m)['job']


def test_highest_strikers_may_stay_up_but_others_must_run_back():
    assert not striker_with(0) and not striker_with(1)
    assert striker_with(2)
    assert striker_with(0, 'Winger')


def test_ball_out_of_play_is_not_an_open_play_loss():
    m = lost_ball(lambda s: (20, 25))
    m.ball[19] = np.nan
    m.carrier[19] = -1
    assert [s[3] for s in spells(m)] == ['dead', 'dead']
    assert tracking_back(m, []) == []


def test_impossible_speed_is_dropped():
    xy = np.zeros((40, 1, 2))
    xy[20:, 0, 0] = 40
    _, vel = smooth(xy, np.zeros(40, bool))
    assert np.isnan(vel).any() and np.nanmax(np.hypot(vel[..., 0], vel[..., 1])) <= 12


def test_carrier_comes_from_events_and_stoppages_are_marked(tmp_path):
    f = tmp_path / 'e.csv'
    f.write_text('event_type,frame_start,frame_end,player_id,game_interruption_after\n'
                 'player_possession,12,14,7,\nplayer_possession,16,17,8,throw_in_for\npassing_option,10,19,9,\n')
    who, dead = carriers(f, np.arange(10, 20), {7: 0, 8: 1, 9: 2})
    assert who.tolist() == [-1, -1, 0, 0, 0, -1, 1, 1, -1, -1]
    assert np.where(dead)[0].tolist() == [8]


def test_already_charging_in_when_the_ball_changes_hands_is_a_press():
    # the new man has it for a tenth of a second, too short on its own to see the defender closing
    paths = {CARRIER: lambda s: (0, 0), DEF: lambda s: (max(6 - 4 * s, .5), 0), ('mate', 1, 'Midfielder'): lambda s: (20, 0)}
    m = play(paths, lambda s: 2 if s < 1 else 0 if s < 1.05 else -1)
    assert [f['player'] for f in presses(m)[0]] == [1]


def test_standing_still_beside_the_man_on_the_ball_is_not_a_press():
    assert n_presses(lambda s: (2, 0)) == 0
