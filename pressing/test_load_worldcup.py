"""Checks on the World Cup reader, using a small made-up match (no real data)."""
import bz2
import json
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(__file__))
pytest.importorskip('orjson')
from load_worldcup import bridge, load  # noqa: E402

START = 100.0  # video seconds at frame 0


def event(k, kind, start, end, player=None, piece='O', first='N', first_by=None, press='N', press_by=None, at=None):
    return dict(gameEventId=k, startTime=start, endTime=end, eventTime=at or end or start,
                gameEvents=dict(gameEventType=kind, playerId=player, setpieceType=piece),
                initialTouch=dict(initialPressureType=first, initialPressurePlayerId=first_by),
                possessionEvents=dict(possessionEventType='PA' if player else None, pressureType=press, pressurePlayerId=press_by),
                fouls=dict(foulType=None))


@pytest.fixture
def match(tmp_path):
    for d in ('track', 'events', 'meta', 'roster'):
        (tmp_path / d).mkdir()
    team = lambda i: dict(id=str(i), name=f'Team {i}')  # noqa: E731
    roster = [dict(player=dict(id=str(10 * t + n), nickname=f'P{t}{n}'), positionGroupType=g, shirtNumber=str(n), team=team(t))
              for t in (1, 2) for n, g in ((1, 'GK'), (9, 'CM'))]
    meta = dict(homeTeam=team(1), awayTeam=team(2), homeTeamStartLeft=False, homeTeamStartLeftExtraTime=None,
                stadium=dict(pitches=[dict(length=105.0, width=68.0)]))
    man = lambda n, x, seen: dict(jerseyNum=str(n), x=x, y=0.0, visibility='VISIBLE' if seen else 'ESTIMATED')  # noqa: E731
    with bz2.open(tmp_path / 'track/7.jsonl.bz2', 'wt') as f:
        for n in range(900):
            row = dict(frameNum=n, videoTimeMs=1000 * (START + n / 29.97), period=1 if n < 600 else 2,
                       homePlayers=[man(1, 50, False), man(9, n / 30, True)], awayPlayers=[man(1, -50, False), man(9, 5, True)],
                       ballsSmoothed=dict(x=n / 30, y=0.0))
            f.write((json.dumps(row, separators=(',', ':')) + '\n') * (2 if n == 30 else 1))
    events = [event(1, 'OTB', 101, 103, 19, first='A', first_by=29, press='P', press_by=29),
              event(2, 'OTB', 105, 105, 29),
              event(3, 'OUT', 107, None),
              event(4, 'OTB', 110, 110, 19, piece='T')]
    for name, d in (('events', events), ('meta', [meta]), ('roster', roster)):
        (tmp_path / name / '7.json').write_text(json.dumps(d))
    return load(str(tmp_path), 7, str(tmp_path / 'cache'))


def test_frames_players_and_speed(match):
    m, _ = match
    assert len(m.frames) == 300 and (np.diff(m.frames) == 3).all()  # the doubled frame is read once
    assert m.group.tolist() == ['Goalkeeper', 'Midfielder'] * 2 and m.team.tolist() == [0, 0, 1, 1]
    assert np.nanmedian(m.vel[:, 1, 0]) == pytest.approx(1, abs=.01)
    assert m.seen[:, 1].all() and not m.seen[:, 0].any()


def test_sides_swap_at_half_time(match):
    m, _ = match
    assert set(m.home_dir[m.period == 1]) == {-1} and set(m.home_dir[m.period == 2]) == {1}


def test_carrier_and_stoppage(match):
    m, _ = match
    t = START + m.frames / 29.97
    assert set(m.carrier[(t > 101.1) & (t < 102.9)]) == {1} and m.carrier[np.argmin(abs(t - 105))] == 3
    assert (m.carrier[(t > 103.2) & (t < 104.8)] == -1).all()
    dead = np.isnan(m.ball[:, 0])
    assert not dead[(t > 101) & (t < 105)].any()       # a pass in flight is still live
    assert dead[(t > 105.3) & (t < 109.8)].all()       # out of play until the throw-in


def test_labels_keep_the_presser_and_the_moment(match):
    _, labels = match
    got = [(q.player, q.kind, q.touch, q.moment) for q in labels if q.kind != 'N']
    assert got == [(3, 'A', 0, 'first touch'), (3, 'P', 0, 'release')]


def test_bridge_fills_only_short_holes():
    ball = np.column_stack([np.arange(40.), np.zeros(40)])
    ball[5:8], ball[15:35] = np.nan, np.nan
    out = bridge(ball)
    assert out[6, 0] == 6 and np.isnan(out[20, 0])
