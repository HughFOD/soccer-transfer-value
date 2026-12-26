"""Run both measures on the open matches and test them. Usage:

    python pressing/evaluate.py OPEN_DATA TRACKING_DIR [OUT_DIR]

Settings were tuned on every other match (TUNE); label agreement is reported on the rest.
"""
import os
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from labels import agree, engagements, score, within  # noqa: E402
from load import load_id, match_ids  # noqa: E402
from measures import presses, spells, tracking_back  # noqa: E402

SITUATION = ['ahead', 'x0', 'side', 'v0', 'secs', 'higher']  # how a player was placed when the ball was lost
RNG = np.random.default_rng(0)


def one(args):
    open_data, tracking, i = args
    m = load_id(open_data, tracking, i)
    found, chances = presses(m)
    back = tracking_back(m, found)
    who = lambda rows: pd.DataFrame(rows).assign(  # noqa: E731
        match=i, id=lambda d: m.player_ids[d.player], name=lambda d: np.array(m.names)[d.player],
        group=lambda d: m.group[d.player], team=lambda d: np.array(m.team_names)[m.team[d.player]])
    defending = np.zeros((2, len(m.frames)), bool)
    for team, a, b, _ in spells(m):
        defending[1 - team, a:b] = True
    mins = pd.DataFrame(dict(match=i, id=m.player_ids, mins=[
        (defending[m.team[p]] & ~np.isnan(m.xy[:, p, 0])).sum() / 600 for p in range(len(m.player_ids))]))
    # size of the correction when an estimated player comes back into shot
    step = np.hypot(*np.moveaxis(np.diff(m.xy, axis=0), -1, 0))
    back_in = m.seen[1:] & ~m.seen[:-1]
    jump = step[back_in & ~np.isnan(step)]
    touches = possessions(open_data, m, found)
    return dict(id=i, labels=engagements(open_data, m), found=found, near=within(m), jump=jump, touches=touches,
                presses=who(found), chances=who(chances), back=who(back), mins=mins)


def possessions(open_data, m, found):
    """Every spell on the ball: was he pressed, and did his side lose it?"""
    d = pd.read_csv(f'{open_data}/data/matches/{m.id}/{m.id}_dynamic_events.csv', low_memory=False)
    d = d[(d.event_type == 'player_possession') & d.end_type.isin(['pass', 'possession_loss'])]
    col = {i: k for k, i in enumerate(m.player_ids)}
    hits = {}
    for f in found:
        hits.setdefault(f['spell_start'], []).append((f['start'], f['end'], f['grade']))
    starts = np.array(sorted({s[1] for s in spells(m)}))
    rows = []
    for a, b, p, end, out, third, sc in zip(d.frame_start, d.frame_end, d.player_id, d.end_type, d.pass_outcome,
                                            d.third_start, d.overall_pressure_end_id):
        s, e = np.searchsorted(m.frames, [a, b])
        if p not in col or not len(starts) or s < starts[0]:
            continue
        spell = starts[np.searchsorted(starts, s, side='right') - 1]
        rows.append(dict(match=m.id, third=third, sc=sc, lost=end == 'possession_loss' or out == 'unsuccessful',
                         press=max([g + 1 for x, y, g in hits.get(spell, []) if x <= e and y > s], default=0)))
    return pd.DataFrame(rows)


# ---- comparing a player with what is normal for his position and situation
def expected(d, y, cols):
    """Out-of-match prediction: each match is predicted from the others (linear, plus position)."""
    X = np.column_stack([np.ones(len(d))] + [d[c] for c in cols] + [d.group == g for g in sorted(set(d.group))[1:]])
    X = X.astype(float)
    pred = np.zeros(len(d))
    for i in d.match.unique():
        out = (d.match == i).to_numpy()
        pred[out] = X[out] @ np.linalg.lstsq(X[~out], d.loc[~out, y].astype(float), rcond=None)[0]
    return pred


def steadiness(d, value, half, least, reps=1000):
    """Correlation between two halves of each player's chances, with a 90% range from resampling players."""
    g = d.assign(half=half).groupby(['id', 'half'])[value].agg(['mean', 'size']).unstack()
    g = g[(g['size'] >= least).all(axis=1)]['mean'].to_numpy()
    if len(g) < 10:
        return f'only {len(g)} players with enough chances, too few to say'
    r = np.corrcoef(g.T)[0, 1]
    boot = [np.corrcoef(g[RNG.integers(0, len(g), len(g))].T)[0, 1] for _ in range(reps)]
    return dict(players=len(g), r=round(r, 2), low=round(np.quantile(boot, .05), 2), high=round(np.quantile(boot, .95), 2))


def matches_needed(d, value, target=0.7):
    """Matches per player for a score that is `target` signal, from the spread between and within players.

    Optimistic: it treats chances in the same match as separate evidence."""
    g = d.groupby('id')[value].agg(['mean', 'size', 'var'])
    g = g[g['size'] >= 5]
    n, total = g['size'].to_numpy(), g['size'].sum()
    noise = (g['var'] * (n - 1)).sum() / (total - len(g))
    between = (n * (g['mean'] - np.average(g['mean'], weights=n)) ** 2).sum() / (len(g) - 1)
    signal = (between - noise) / ((total - (n ** 2).sum() / total) / (len(g) - 1))
    if signal <= 0:
        return 'no signal found'
    return round(target / (1 - target) * noise / signal / d.groupby(['id', 'match']).size().mean(), 1)


def halves(d):
    """Split each player's matches into two sets, so the halves never share a match."""
    order = d.groupby('id').match.transform(lambda s: s.rank(method='dense'))
    return (order % 2).astype(int)


def main(open_data, tracking, out=None):
    ids = match_ids(open_data)
    with Pool(4) as pool:
        R = pool.map(one, [(open_data, tracking, i) for i in ids], chunksize=1)
    cat = lambda k: pd.concat([r[k] for r in R], ignore_index=True)  # noqa: E731
    P, C, B, M, T = (cat(k) for k in ('presses', 'chances', 'back', 'mins', 'touches'))

    print('== 1. Agreement with SkillCorner press labels')
    for name, part in (('tuning matches', R[::2]), ('held-out matches', R[1::2])):
        for rule, k in (('ours', 'found'), ('within 5 yards', 'near')):
            s = score([(r[k], r['labels']) for r in part])
            print(f"{name:17}{rule:15}", {a: round(float(b), 3) for a, b in s.items() if a != 'by_kind'}, s['by_kind'])
    f1 = [float(score([(r['found'], r['labels'])])['f1']) for r in R[1::2]]
    print('held-out F1 by match:', np.round(f1, 3))

    print('\n== 2. Does being pressed go with losing the ball?')
    T['press'] = T.press.map({0: '0 no press', 1: '1 never got near', 2: '2 borderline', 3: '3 clear'})
    print(T.groupby(['third', 'press']).lost.agg(['mean', 'size']).unstack().round(3).to_string())
    print('all thirds:', T.groupby('press').lost.mean().round(3).to_dict())
    print('SkillCorner pressure on the ball carrier (1-5), average:', T.groupby('press').sc.mean().round(2).to_dict())
    held = [r for r in R[1::2]]
    for g, word in enumerate(['never got near', 'borderline', 'clear']):
        some = [[f for f in r['found'] if f['grade'] == g] for r in held]
        hit = sum(agree(f, r['labels'])[0] for f, r in zip(some, held))
        print(f'{word:15} share of presses {(P.grade == g).mean():.2f}, SkillCorner agrees (held-out) {hit / sum(map(len, some)):.2f}')

    print('\n== 3. By position')
    opp = M.merge(P.groupby(['match', 'id']).size().rename('presses').reset_index(), how='left').fillna({'presses': 0})
    group = pd.concat([P, C, B])[['match', 'id', 'group']].drop_duplicates()
    opp = opp.merge(group)
    t = opp.groupby('group')[['presses', 'mins']].sum()
    N = B[B.needed & B.job].copy()  # a striker left up as the outlet isn't marked down
    out_ball = B[B.needed & ~B.job]
    N['responded'] = N.ran | N.pressed
    print(pd.DataFrame({'presses_per_30': t.presses / t.mins * 30, 'press_rate': C.groupby('group').pressed.mean(),
                        'needed': N.groupby('group').size(), 'ran_back': N.groupby('group').ran.mean(),
                        'responded': N.groupby('group').responded.mean(),
                        'back_score': N.groupby('group').score.mean()}).round(3).to_string())
    print('presses', len(P), 'chances', len(C), 'caught upfield', len(B), 'needed and his job', len(N))
    print('ran back: clearly, ran but not there, jogged, no:', [round(float((N.grade == g).mean()), 2) for g in (3, 2, 1, 0)])
    print('strikers staying up as the outlet, not counted:', len(out_ball), 'of whom ran back anyway', round(out_ball.ran.mean(), 3))

    print('\n== 4. Off-camera guessing')
    print('share of player-moments on camera: presses', round(P.seen.mean(), 2), 'tracking back', round(N.seen.mean(), 2))
    j = np.concatenate([r['jump'] for r in R])
    print('metres moved in the frame a player comes back into shot (50/90/99%):', np.round(np.quantile(j, [.5, .9, .99]), 2))
    N['e_ran'] = expected(N, 'ran', SITUATION)
    N['view'] = pd.cut(N.seen, [-1, .2, .8, 1], labels=['mostly guessed', 'mixed', 'mostly seen'])
    print(N.groupby('view', observed=True).agg(n=('ran', 'size'), ran=('ran', 'mean'), expected=('e_ran', 'mean'),
                                               ahead=('ahead', 'mean')).round(3).to_string())

    print('\n== 5. Steady across matches? (halves never share a match; r=1 perfect, 0 noise)')
    C['above'] = C.pressed - expected(C, 'pressed', [])
    N['above'] = N.ran - N.e_ran
    C['above_score'] = C.score - expected(C, 'score', [])
    N['above_score'] = N.score - expected(N, 'score', SITUATION)
    for d, cols, least in ((C, ['pressed', 'above', 'score', 'above_score'], 60),
                           (N, ['ran', 'above', 'score', 'above_score'], 5)):
        for c in cols:
            print(f'{c:11}', steadiness(d, c, halves(d), least))
        d['vs_mates'] = d['above_score'] - d.groupby(['match', 'team']).above_score.transform('mean')
        print('vs_mates   ', steadiness(d, 'vs_mates', halves(d), least))
        d['shuffled'] = d.groupby(['match', 'group']).above_score.transform(lambda s: RNG.permutation(s.to_numpy()))
        print('shuffled   ', steadiness(d, 'shuffled', halves(d), least))
    for word, c in (('yes or no', 'above'), ('graded', 'above_score')):
        print('matches needed per player for a 0.7 score,', word, '- pressing', matches_needed(C, c),
              'tracking back', matches_needed(N, c))
    seen = N[N.seen >= .8]
    print('ran, seen  ', steadiness(seen, 'ran', halves(seen), 5))

    print('\n== 6. Against SkillCorner season running without the ball (same supplier, whole season)')
    a = pd.read_csv(f'{open_data}/data/aggregates/aus1league_physicalaggregates_20242025.csv')
    a = a.groupby('player_id')[['hi_distance_full_otip', 'minutes_full_otip']].sum()
    fast = (a.hi_distance_full_otip / a.minutes_full_otip).rename('fast')
    for name, d, c, least in (('press score', C, 'above_score', 100), ('back score', N, 'above_score', 15)):
        g = d.groupby('id').agg(v=(c, 'mean'), n=(c, 'size'), group=('group', 'first')).join(fast, how='inner')
        g = g[g.n >= least]
        g['fast'] -= g.groupby('group').fast.transform('mean')
        print(name, 'players', len(g), 'r', round(g.v.corr(g.fast), 2))

    if out:
        os.makedirs(out, exist_ok=True)
        info = pd.concat([C, N]).groupby('id').agg(name=('name', 'first'), team=('team', 'first'),
                                                   position=('group', lambda s: s.mode()[0]), matches=('match', 'nunique'))
        t = info.join(opp.groupby('id')[['mins', 'presses']].sum())
        t['presses_per_30'] = t.presses / t.mins * 30
        t = t.join(C.groupby('id').agg(press_chances=('pressed', 'size'), press_rate=('pressed', 'mean'), press_score=('score', 'mean'), press_above=('above_score', 'mean')))
        t = t.join(N.groupby('id').agg(back_chances=('ran', 'size'), back_rate=('ran', 'mean'), back_score=('score', 'mean'), back_above=('above_score', 'mean')))
        t.round(3).sort_values('mins', ascending=False).to_csv(f'{out}/players.csv')


if __name__ == '__main__':
    main(*sys.argv[1:])
