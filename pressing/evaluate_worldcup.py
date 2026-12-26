"""Test both measures, with no setting changed, on the 2022 World Cup. Usage:

    python pressing/evaluate_worldcup.py DATA CACHE [OUT_DIR] [AWAY]

Matches whose tracking and event files disagree about who is where are left out (12 of 64). AWAY also drops those
where the man on the ball is more than 5 m from it in over that share of touches; 0.15 leaves the soundest 30.
Every rule was fixed on A-League matches first, so all 64 matches are a fresh test. People logged the pressure
labels, one presser at most for each touch and each release.
"""
import os
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from evaluate import RNG, SITUATION, expected, halves, matches_needed, steadiness  # noqa: E402
from labels import within  # noqa: E402
from load import FPS  # noqa: E402
from load_worldcup import load, match_ids, soundness  # noqa: E402
from measures import presses, spells, tracking_back  # noqa: E402

SLACK = round(0.5 * FPS)
AGREE = 0.95


def touches(m, labels, rules):
    """One row a spell on the ball: what the person logged, what each rule says, and whether his side lost it."""
    by = {}
    for q in labels:
        by.setdefault(q.touch, []).append(q)
    on = {k: [[(f['start'], f['end']) for f in v if f['player'] in side]
              for side in (set(np.where(m.team == 0)[0]), set(np.where(m.team == 1)[0]))] for k, v in rules.items()}
    ends = {b - 1: e for _, _, b, e in spells(m)}
    rows, hits = [], []
    for t, qs in by.items():
        a, b = qs[0].frame, max(q.frame for q in qs)
        who = m.carrier[a]
        if who < 0 or m.group[who] == 'Goalkeeper':
            continue
        kinds = {q.kind for q in qs}
        other = 1 - m.team[who]
        row = dict(match=m.id, human=next((k for k in 'PAL' if k in kinds), 'N'), length=(b - a) / FPS,
                   lost=ends.get(b) == 'lost', seen=m.seen[a:b + 1, who].mean())
        for k, v in on.items():
            row[k] = any(s < b + SLACK and e > a - SLACK for s, e in v[other])
        rows.append(row)
        for q in qs:
            if q.player >= 0 and m.team[q.player] == other and m.group[q.player] != 'Goalkeeper':
                hit = dict(match=m.id, kind=q.kind, player=m.player_ids[q.player], touch=t,
                           metres=float(np.hypot(*(m.xy[q.frame, q.player] - m.xy[q.frame, who]))))
                for k, v in rules.items():
                    hit[k] = any(f['player'] == q.player and f['start'] < q.frame + SLACK and f['end'] > q.frame - SLACK for f in v)
                hits.append(hit)
    return rows, hits


def one(args):
    data, cache, i = args
    m, labels = load(data, i, cache)
    found, chances = presses(m)
    back = tracking_back(m, found)
    rules = {'ours, any': found, 'ours, clear or borderline': [f for f in found if f['grade'] >= 1],
             'ours, clear': [f for f in found if f['grade'] == 2], 'within 5 yards': within(m), 'within 3 yards': within(m, 2.74)}
    t, h = touches(m, labels, rules)
    who = lambda rows: pd.DataFrame(rows).assign(  # noqa: E731
        match=i, id=lambda d: m.player_ids[d.player], name=lambda d: np.array(m.names)[d.player],
        group=lambda d: m.group[d.player], team=lambda d: np.array(m.team_names)[m.team[d.player]])
    defending = np.zeros((2, len(m.frames)), bool)
    for team, a, b, _ in spells(m):
        defending[1 - team, a:b] = True
    mins = pd.DataFrame(dict(match=i, id=m.player_ids, name=m.names, group=m.group,
                             team=np.array(m.team_names)[m.team], mins=[
                                 (defending[m.team[p]] & ~np.isnan(m.xy[:, p, 0])).sum() / 600 for p in range(len(m.player_ids))]))
    return dict(presses=who(found), chances=who(chances), back=who(back), mins=mins[mins.mins > 0],
                touches=pd.DataFrame(t), hits=pd.DataFrame(h))


def check(args):
    return soundness(*args)


def f1(truth, guess):
    p, r = truth[guess].mean(), guess[truth].mean()
    return dict(precision=round(float(p), 3), recall=round(float(r), 3), f1=round(float(2 * p * r / (p + r)), 3), says_pressed=round(float(guess.mean()), 3))


def main(data, cache, out=None, away=1):
    with Pool(4) as pool:
        good = pool.map(check, [(data, i, cache) for i in match_ids(data)], chunksize=1)
        ids = [g['match'] for g in good if g['agree'] >= AGREE and g['away'] <= float(away)]
        print(len(ids), 'of', len(good), 'matches pass the checks on who is who')
        R = pool.map(one, [(data, cache, i) for i in ids], chunksize=1)
    P, C, B, M, T, H = (pd.concat([r[k] for r in R], ignore_index=True)
                        for k in ('presses', 'chances', 'back', 'mins', 'touches', 'hits'))
    rules = [c for c in T.columns if c.startswith(('ours', 'within'))]
    print(len(ids), 'matches;', len(T), 'spells on the ball; people logged', T.human.value_counts(normalize=True).round(3).to_dict())

    print('\n== 1. Was the man on the ball pressed? Against people')
    for word, kinds in (('pressured or attempted', 'PA'), ('pressured only', 'P'), ('any, lane blocking too', 'PAL')):
        print(word)
        for c in rules:
            print(f'   {c:27}', f1(T.human.isin(list(kinds)), T[c]))
    by = T.groupby('match').apply(lambda d: pd.Series({c: f1(d.human.isin(['P', 'A']), d[c])['f1'] for c in rules}), include_groups=False)
    print('f1 by match, 10/50/90%:\n', by.quantile([.1, .5, .9]).round(3).T.to_string())
    print('best rule by match:', by.idxmax(axis=1).value_counts().to_dict())
    print('\nshare of each human call we also call:\n', T.groupby('human')[rules].mean().round(3).to_string())
    print('\ndo we name the same presser?\n', H.groupby('kind')[rules].mean().round(3).assign(n=H.groupby('kind').size(), metres=H.groupby('kind').metres.median().round(2)).to_string())
    T['call'] = np.select([T['ours, clear'], T['ours, clear or borderline'], T['ours, any']], ['3 clear', '2 borderline', '1 never near'], '0 none')
    print('\nwhat people said, for each of our grades:\n', pd.crosstab(T.call, T.human, normalize='index').round(3).assign(n=T.groupby('call').size()).to_string())
    print('\nlost the ball:', T.groupby('call').lost.mean().round(3).to_dict(), 'by human call', T.groupby('human').lost.mean().round(3).to_dict())

    N = B[B.needed & B.job].copy()
    print('\n== 2. By position')
    n = P[P.grade >= 1].groupby(['match', 'id']).size().rename('ours').reset_index()
    h = H[H.kind.isin(['P', 'A'])].rename(columns={'player': 'id'}).drop_duplicates(['match', 'id', 'touch'])
    h = h.groupby(['match', 'id']).size().rename('human').reset_index()
    O = M.merge(n, how='left').merge(h, how='left').fillna({'ours': 0, 'human': 0})
    O = O[O.group != 'Goalkeeper']
    t = O.groupby('group')[['ours', 'human', 'mins']].sum()
    print(pd.DataFrame({'ours_per_30': t.ours / t.mins * 30, 'people_per_30': t.human / t.mins * 30,
                        'press_rate': C.groupby('group').pressed.mean(), 'needed': N.groupby('group').size(),
                        'back_score': N.groupby('group').score.mean()}).round(3).to_string())
    print('ran back: clearly, ran but not there, jogged, no:', [round(float((N.grade == g).mean()), 2) for g in (3, 2, 1, 0)], 'n', len(N))
    print('on camera: presses', round(P.seen.mean(), 2), 'tracking back', round(N.seen.mean(), 2))

    print('\n== 3. Do we rank players as people do? (presses per 30 minutes defending, position removed)')
    tot = O.groupby('id').agg(ours=('ours', 'sum'), human=('human', 'sum'), mins=('mins', 'sum'), group=('group', 'first'), matches=('match', 'nunique'))
    for least in (45, 90):
        g = tot[tot.mins >= least]
        r = g[['ours', 'human']].div(g.mins, axis=0)
        print('at least', least, 'minutes defending:', len(g), 'players, r', round(r.ours.corr(r.human), 2),
              'position removed', round((r.ours - r.ours.groupby(g.group).transform('mean')).corr(r.human - r.human.groupby(g.group).transform('mean')), 2))

    print('\n== 4. Steady across matches? (halves never share a match)')
    O['n_ours'], O['n_human'] = O.ours / O.mins * 30, O.human / O.mins * 30
    U = O[O.mins >= 10].copy()
    for c in ('n_ours', 'n_human'):
        U['v'] = U[c] - expected(U, c, [])
        for k in (2, 3):
            print(f'{c} per 30, {k}+ matches a half', steadiness(U, 'v', halves(U), k))
    C['above_score'] = C.score - expected(C, 'score', [])
    N['above_score'] = N.score - expected(N, 'score', SITUATION)
    for name, d, sizes in (('pressing', C, (60, 100)), ('tracking back', N, (3, 5, 8))):
        d['vs_mates'] = d.above_score - d.groupby(['match', 'team']).above_score.transform('mean')
        d['shuffled'] = d.groupby(['match', 'group']).above_score.transform(lambda s: RNG.permutation(s.to_numpy()))
        for least in sizes:
            for c in ('above_score', 'vs_mates', 'shuffled'):
                print(f'{name:14}{c:12} at least {least:3} a half', steadiness(d, c, halves(d), least))
        print(name, 'matches needed for 0.7:', matches_needed(d, 'above_score'), 'chances a match', round(d.groupby(['id', 'match']).size().mean(), 1))
    if out:
        os.makedirs(out, exist_ok=True)
        for k, d in dict(presses=P, chances=C, back=N, minutes=O, touches=T, hits=H).items():
            d.to_pickle(f'{out}/{k}.pkl')


if __name__ == '__main__':
    main(*sys.argv[1:])
