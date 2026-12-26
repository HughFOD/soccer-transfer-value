# Pressing and tracking back (practice version)

Two measures of off-the-ball defending, built on [SkillCorner's open data](https://github.com/SkillCorner/opendata):
20 A-League matches from 2024-25 (their README says 10). Nothing here feeds the site or the value model.

## Definitions

**Press.** An outfield defender closes on the man on the ball at 2 m/s or more, for at least 0.3 s, with at least a
10% chance of reaching him within 1.5 s. The chance comes from
[Bekkers' Pressing Intensity](https://arxiv.org/html/2501.04712v2). While a pass travels, the man about to receive it
counts as the man on the ball. Pauses under a second are the same press.
*Press rate* is presses per chance to press; a chance is being within 15 m of the ball for half a second.

**Tracking back.** When a team loses the ball in open play and the opponent keeps it for 3 s, we watch each outfield
player who was 2 m or more upfield of the ball for up to 6 s. He was *needed* if the opponent moved the ball 10 m towards
his goal. He *ran back* if he moved towards his own goal at 4 m/s or more for a full second.

Both are graded, because many plays are borderline:

| | Clear | Borderline | No |
|---|---|---|---|
| Press | 35% pressure or more, or within 2.75 m | 10% to 35% pressure | set off but never got near |
| Tracking back | 5.5 m/s for a second, or 4 m/s and finishes goal side of the ball | *ran but didn't get there*: 4 m/s for a second; *jogged*: 3 m/s, or finishes goal side | neither |

Pressure is [Andrienko et al.'s](http://geoanalytics.net/and/papers/dmkd17.pdf) oval, 9 m on the goal side of the man on
the ball and 3 m behind him. [Merckx et al.](https://dtai.cs.kuleuven.be/events/MLSA21/papers/MLSA21_paper_merckx.pdf)
use 35%, about 4 m away. Coaches say
[2 to 3 yards](https://hollistonsoccer.org/wp-content/uploads/2014/05/Teaching-The-Basics-of-Defending.pdf). 5.5 m/s for a
second is the filter in [Ju et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC9806759/), who define a recovery run as
running back "to be goal side when out of position". A press scores 1, a half or 0. A run back scores on a
sliding scale from 0 at 2 m/s (walking) to 1 at 5.5 m/s, or 1 if clear. The 10%, 2, 3 and 4 m/s values and the scores are our
own choices. A player
on camera for less than half the play is never graded clear.

*Whose job it was.* A striker with at most one outfield teammate ahead of him when the ball is lost may stay up as the
outlet, so he isn't marked down for it (Hugh, 26 December 2026). In these matches such strikers ran back 10% of the
time, against 25% for strikers with two or more teammates ahead. How many defenders were covering made little difference.
The rule was chosen on all 20 matches. Writing on [rest attack](https://oravenfc.substack.com/p/defending-while-attacking-and-attacking)
also has teams leaving one or two players up, sometimes a winger; wingers here are still expected back. It can't know a coach's instructions.

Both are also compared with what is normal for the player's position (and, for tracking back, where he started and how many teammates were ahead of him),
always predicted from other matches.

## Results (26 December 2026)

| Check | Pressing | Tracking back |
|---|---|---|
| Made-up plays (`test_measures.py`) | pass | pass |
| Agreement with SkillCorner's labels, 10 held-out matches (F1) | 0.79; 0.71 for "within five yards" | no labels exist |
| Watched by Hugh | "most looked like real presses", but it isn't clear which group he watched; called one borderline, which is now graded borderline | led to the rule for strikers |
| Chances per player per match | 65 | 3 to 4 |
| Same players, different matches, position removed (r) | 0.46 (90% range 0.32 to 0.59), 87 players; -0.08 when shuffled | 0.43 (0.15 to 0.65), 22 players with 5+ chances in each half; 0.06 (-0.36 to 0.41) when shuffled: promising, not proven |
| Same, against teammates in the same match | 0.45 (0.31 to 0.59) | 0.28 (-0.01 to 0.52) |
| Matches per player for a 0.7 score (optimistic) | about 4 | about 7 |
| Player-moments on camera | 97% | 66% |

- Press settings were tuned on the other 10 matches. SkillCorner's labels come from their software, not from people
  watching, and share our tracking data and possession list, so agreement isn't proof that either is right.
- The man on the ball loses it 30% of the time when clearly pressed, 18% when the press is borderline, 21% when the
  presser never got near and 19% with no press. SkillCorner's own 1-to-5 pressure rating averages 3.5, 2.6, 2.7 and 2.0. That is
  an association, not proof that the press caused it: longer spells on the ball give pressers more time to arrive.
- 61% of presses are clear, 19% borderline and 20% never got near. For tracking back, 19% clearly ran back, 30%
  ran but didn't get there, 24% jogged and 27% didn't go.
- We compared six ways to score a run back: yes or no, three grades, share of the ground to the ball made up, average speed,
  best one-second speed, and a mix. None was reliably steadier than the rest. Best one-second speed was among the
  steadiest and the least affected by off-camera guessing, so the score uses that.
- Making up more ground went with fewer shots against, but most of that vanished once we allowed for how far the
  opponent had got, so it isn't evidence that the score measures good defending.
- Also tried: how often a player is behind the ball while the opponent attacks in his half. It gives 36 chances a match, but
  attackers' scores weren't steady across matches (r 0.31, 0.38 when shuffled). Its "matches needed" figure came out near 1,
  which shows that figure is far too hopeful when chances bunch within a match. Read ours as a minimum.
- People labelling World Cup passes called pressure half the time at [2.8 m](https://github.com/ChunghyeonNa/SSAC2027_soccer_pressure),
  close to our 2.75 m line for a clear press.
- Simple counts as a stand-in for pressing (position removed; correlation with clear presses in other matches, 30 players):
  ball won in the attacking third 0.42, tackles 0.00, interceptions -0.08, all ball-winning 0.02. FotMob's
  `poss_won_att_3rd` is the big-five version. It exists for 2026-27 only and about a third of its spread looks real, so it is a
  weak clue and not a stand-in.
- With made-up position errors of about 1.4 m, 52% of clear presses stay clear, but players' average scores still match the
  originals at r 0.76. The 2022 World Cup data may be about that rough.
- Players who are mostly off camera appear to run back less than their situation predicts (35% v 39%), and players
  mostly on camera more (60% v 56%). SkillCorner's guesses may be hiding some runs.
- The order of players depends on what counts as a run: moving the cut-off from 4 m/s to 3 or 5 gives a rank
  correlation of only 0.64 to 0.69 with the original
  (checked before the rule for strikers).
- A low score isn't laziness. A coach may tell any player to stay up.

## Trap

The tracking file's own possession field names the player in under a fifth of frames. Using it hid about half the
presses. `load.py` takes the man on the ball from the events file instead.

## Run it

Needs numpy, pandas, scipy and pytest. Clone the open data with `GIT_LFS_SKIP_SMUDGE=1`, then download each match's
tracking file to `TRACKING_DIR/<match id>.jsonl` from
`https://media.githubusercontent.com/media/SkillCorner/opendata/master/data/matches/<id>/<id>_tracking_extrapolated.jsonl`
and check it against the sha256 in the clone's pointer file. The results used commit `4340d27`.

```bash
python -m pytest pressing
python pressing/evaluate.py OPEN_DATA TRACKING_DIR OUT_DIR   # tests and players.csv
python pressing/viewer.py OPEN_DATA TRACKING_DIR viewer.html # watch random plays
```
