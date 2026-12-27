import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from test_measures import play  # noqa: E402
from typical import cover, lanes, reasons, right_to_stay, rows, score  # noqa: E402

BALL = ('carrier', 0, 'Midfielder')


def mates(n, x):
    return {(f'mate{i}', 1, 'Midfielder'): (lambda s, i=i: (x, 4 * i - 16)) for i in range(n)}


# team 0 attacks +x, so team 1 defends the +x goal: goal side is a bigger x, upfield is a smaller one
def scene(extra, me='Winger', at=(-20, 0)):
    return play({BALL: lambda s: (0, 0), ('me', 1, me): lambda s: at, **extra}, lambda s: 0)


def test_team_in_shape_is_a_reason_but_a_thin_one_is_not():
    up = {('high1', 1, 'Striker'): lambda s: (-30, 5), ('high2', 1, 'Striker'): lambda s: (-30, -5)}
    assert reasons(scene({**mates(7, 20), **up}), 1, 0, 60) == ['team already in shape']
    assert reasons(scene({**mates(4, 20), **up}), 1, 0, 60) == []


def test_only_attackers_can_be_the_outlet():
    assert reasons(scene(mates(3, 20)), 1, 0, 60) == ['left up as an outlet']
    assert reasons(scene(mates(3, 20), me='Full-back'), 1, 0, 60) == []


def test_marking_means_goal_side_of_someone_without_the_ball():
    def at(x):
        return scene({**mates(3, 20), ('man', 0, 'Striker'): lambda s: (x, 0)}, me='Full-back')
    assert reasons(at(-22), 1, 0, 60) == ['marking a man']
    assert reasons(at(-18), 1, 0, 60) == []        # wrong side of him


def test_cover_counts_only_near_mates_goal_side_of_the_ball():
    near = {('a', 1, 'Midfielder'): lambda s: (6, 0), ('b', 1, 'Midfielder'): lambda s: (-6, 0),
            ('c', 1, 'Midfielder'): lambda s: (30, 0)}
    assert cover(scene(near, at=(2, 0)), 1, 10) == 1


def test_over_is_zero_for_a_typical_run_and_negative_for_standing_still():
    P = np.array([[-4., 0], [-4, 0], [-4, 0]])
    assert np.allclose(score(P, np.array([[-4., 0], [0, 0], [-6, 0]]))[1], [0, -4, 2])


def test_rows_are_one_a_second_and_know_who_is_upfield():
    men = {(f'o{i}', 0, 'Midfielder'): (lambda s, i=i: (5, 4 * i - 16)) for i in range(8)}
    X, Y, who = rows(scene({**mates(8, 20), **men}))
    assert len(X) == len(Y) == len(who) and np.allclose(Y, 0, atol=1e-6)
    assert set(who[who.upfield].name) == {'me'} and (who[who.name == 'me'].t.diff().dropna() == 10).all()


def test_standing_on_the_line_of_a_forward_pass_blocks_it():
    man = {('man', 0, 'Striker'): lambda s: (20, 0), ('back', 0, 'Centre-back'): lambda s: (-20, 0)}
    assert lanes(scene(man, at=(5, 0)), 10, 0, 1) == (1, 1)
    assert lanes(scene(man, at=(5, 4)), 10, 0, 1) == (1, 0)    # beside it
    assert lanes(scene(man, at=(-5, 0)), 10, 0, 1) == (1, 0)   # only a back pass is blocked


def test_react_is_when_he_sets_off():
    from test_measures import play as p
    from measures import tracking_back
    ball = lambda s: (min(5 * s, 45), 0)
    def react(go):
        # his own team has it first, then loses it
        m = p({BALL: ball, ('me', 1, 'Winger'): lambda s: (-20 + (0 if s < go else 6 * (s - go)), 5)}, lambda s: 0, ball=ball)
        m.team[:] = [0, 1]
        return m
    import measures
    old, measures.losses = measures.losses, lambda m, rule: [(1, 0, 60)]
    try:
        late, soon = (tracking_back(react(g), [])[0]['react'] for g in (2.5, .5))
        never = tracking_back(react(99), [])[0]['react']
    finally:
        measures.losses = old
    assert abs(late - 2.5) < .5 and abs(soon - .5) < .5 and np.isnan(never)


def test_right_to_stay_needs_team_mates_back_and_a_man():
    man = {('man', 0, 'Full-back'): lambda s: (-28 + s, 0)}      # comes from 9 m to 3 m away on the wrong side
    up = {('up1', 1, 'Striker'): lambda s: (-40, 20), ('up2', 1, 'Striker'): lambda s: (-40, -20)}
    def ok(n, extra):
        return right_to_stay(scene({**mates(n, 20), **up, **extra}, at=(-19, 0)), 1, 0, 60)
    assert ok(6, man) and not ok(3, man) and not ok(6, {})
