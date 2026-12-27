# Pressing and tracking back (practice version)

Two measures of off-the-ball defending, built on [SkillCorner's open data](https://github.com/SkillCorner/opendata):
20 A-League matches from 2024-25 (their README says 10), and tested again on the 2022 World Cup (see below). Nothing here
feeds the site or the value model.

## Definitions

**Press.** An outfield defender closes on the man on the ball at 2 m/s or more, for at least 0.3 s, with at least a
10% chance of reaching him within 1.5 s. Within 2.75 m, closing at 1 m/s is enough. The 0.3 s before the opponent's first
touch counts too, so a man already charging in when the ball changes hands isn't missed. The chance comes from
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
| Agreement with SkillCorner's labels, 10 held-out matches (F1) | 0.77 (0.79 before the World Cup fix); 0.71 for "within five yards" | no labels exist |
| Watched by Hugh | "most looked like real presses", but it isn't clear which group he watched; called one borderline, which is now graded borderline | led to the rule for strikers |
| Chances per player per match | 65 | 3 to 4 |
| Same players, different matches, position removed (r) | 0.39 (90% range 0.24 to 0.53), 87 players; 0.12 on average over 100 shuffles, none as high | 0.43 (0.15 to 0.65), 22 players with 5+ chances in each half; -0.09 over 100 shuffles, 2 as high: promising, not proven |
| Same, against teammates in the same match | 0.37 (0.22 to 0.51) | 0.28 (-0.01 to 0.52) |
| Matches per player for a 0.7 score (optimistic) | about 4 | about 7 |
| Player-moments on camera | 97% | 66% |

- Press settings were tuned on the other 10 matches. SkillCorner's labels come from their software, not from people
  watching, and share our tracking data and possession list, so agreement isn't proof that either is right.
- The man on the ball loses it 31% of the time when clearly pressed, 18% when the press is borderline, 22% when the
  presser never got near and 16% with no press. SkillCorner's own 1-to-5 pressure rating averages 3.6, 2.6, 2.6 and 1.8. That is
  an association, not proof that the press caused it: longer spells on the ball give pressers more time to arrive.
- 63% of presses are clear, 18% borderline and 19% never got near. For tracking back, 19% clearly ran back, 30%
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

- The stand-in, position-error and cut-off checks above were run before the World Cup fix and not repeated.

## The 2022 World Cup (26 December 2026)

Gradient Sports (was PFF FC) shares tracking and events for all 64 matches, with pressure logged by people. **Private
practice only**: the files carry no usage terms and are marked "proprietary information", so neither they nor anything
rebuilt from them belongs in this repo or on the site.

*Who is who.* In 12 matches the tracking and event files put named players in different places, so those are left out. In
others the man on the ball is often far from it. Neither check looks at pressing. 52 matches pass the first, and 30 also
have the man on the ball within 5 m in at least 85% of touches. Those 30 are used for single moments, the 52 for players.

*What it caught.* Our first rules agreed with people less than "within five yards" did, in every match. We were missing
defenders already closing in when the ball changed hands (9 in 10 of them), and tight marking at walking pace. Both were
fixed using 15 matches and half the A-League, then checked on the rest:

| Held-out matches | Before | After | Within five yards |
|---|---|---|---|
| Was he pressed? Against people, 15 World Cup matches (F1) | 0.67 | 0.71 | 0.72 |
| Same defender named as the person did | 52% | 66% | 67% |
| SkillCorner's software labels, 10 A-League matches (F1) | 0.79 | 0.77 | 0.71 |

- So on single moments we match the simple rule against people, and don't beat it. Their own guide starts from five
  yards, which favours it. Of our clear presses, people logged some kind of pressure on 82%.
- Presses per minute rank players much as people do: r 0.76 with position removed (214 players). Five yards does as well (0.77).
- Pressing is steady across matches: 0.34 (0.24 to 0.44) on 140 players, 0.07 when shuffled.
- Tracking back gives nearly the same mix as the A-League (21% clearly ran back, 30% ran but didn't get there, 22% jogged,
  27% didn't). Steadiness is 0.23 (-0.04 to 0.50) on 63 players with 5+ chances a half and 0.44 (0.17 to 0.67) on 27 with
  8+. 1 and 2 of 100 shuffles did as well. It is a real but weak signal, and people logged nothing to check it against.
- 63% of tracking-back moments were on camera.

## Typical player, reasons and press cover (27 December 2026)

Hugh judged 20 World Cup runs back without seeing our grades. All 5 we called clear he called yes, but he was unsure about
half of the 20, and said why: a player can be right to stay if he was meant to be up, the team is already in shape, or he is
marking his man. The 20 are a rough guide, not a truth to tune on.

*Typical player (`typical.py`).* For each second without the ball, how far did he go in the direction a typical player in
the same picture would? Trained on 52 World Cup and 20 A-League matches, always predicting matches it hadn't seen. It is
reported beside the run-back grade and doesn't replace it. Steadiness across different matches, with position removed:

| Seconds used | World Cup | A-League |
|---|---|---|
| First 9 s after losing it, caught upfield | 0.41 (0.30 to 0.51), 148 players | 0.49 (0.31 to 0.63), 55 |
| Same, against his own team-mates | 0.56 (0.47 to 0.65), 148 | 0.55 (0.38 to 0.70), 55 |

- None of 100 shuffles came close (highest 0.23 World Cup, 0.36 A-League).
- For the same players it beat the old score in all six comparisons, but every range includes no difference. The clear gain
  is that it scores far more players. Against Hugh's 18 definite calls it does no better (0.49, old score 0.57).
- Players published sources praise for defensive work averaged the 62nd percentile for their position, and four known for
  staying up the 19th. The list is short, two praised names had no source and two came from article titles only, and two praised players came out low.

*Reasons.* `reasons()` names Hugh's three cases beside a grade. It never changes the grade: "didn't go and had no reason"
was not steady from match to match, so it can't be a player score. The 7-behind-the-ball line was picked after seeing data.

*Did the press help?* When a new man gets the ball 4 to 15 m from the nearest defender, we compare going with not going in
like situations. Going cuts how often opponents play through him by 4.7 points when a team-mate covers within 12 m, and
0.8 when nobody does. The gap is 3.9 points (1.2 to 6.6) in both leagues together, and on its own not certain in the
A-League. `cover()` counts the cover. Situations are matched only on what we measure, so this isn't proof of cause.
A player's own press results are not steady (-0.31 to 0.16 at the World Cup), so there is no good-presser score.

## Forcing play back, blocking passes, reaction time (27 December 2026)

*Forced backwards.* When a new man gets the ball, going to him rather than staying makes the next pass or carry end 2 m or
more behind where he got it 5.4 points more often at the World Cup (4.0 to 6.8) and 4.2 in the A-League (0.9 to 7.5). Like
the cover test, it matches only on what we measure. SkillCorner's "forced backwards" label agrees with ours: 89% of those
plays go back in our data, against 31% of the rest.

*Blocked a pass (`lanes()`).* Close in (within 3 m), the man people named as blocking a lane is on a forward pass 71% of
the time, others 45%. For SkillCorner's "affected a line break" it is 79%, against 51% for its other engagements. Presses
that block a forward pass send play back more often than expected (by 2.7 points World Cup, 5.4 A-League, ranges exclude 0).

Neither is ready as a player score. The best of eight checks at the World Cup was 0.26 (101 players) and none of the four in
the A-League passed 0.09 (32 players).

*Run-back ideas from Hugh's calls*, tested on all 3,147 World Cup and 1,289 A-League chances:

| Idea | Result | Decision |
|---|---|---|
| How soon he reacts | Fits Hugh's calls best (0.80, current score 0.57, 18 plays). Half reaction and half score is steadier at the World Cup (0.36 against 0.23) but not in the A-League (0.40 against 0.43) | Shown as `react`, not in the grade |
| Closes the gap to the ball | Doesn't fit his calls (0.10) or repeat (0.05 and 0.07). The gap grows in 54% of good runs, because the ball is faster | Dropped |
| Compared with team-mates near him in the same play (within 25 m, allowing for position) | Players' scores repeat no better: 0.51 against 0.51 at the World Cup (50 players), 0.09 against 0.30 in the A-League (18). Usually only two team-mates to compare with | Useful for explaining one play, not in the grade |
| Tired, by match minute and hard running in the last minute | Real but small. Every 10 minutes takes 0.01 off a 0 to 1 score in both leagues, and 50 m of fast running in the last minute takes 0.04 (World Cup) or 0.10 (A-League) | Not in the grade |
| Expect more from full-backs | They ran back on 77 to 78% of chances, wingers 39%, strikers 25 to 28% | Player scores already allow for position |
| A "right to stay" outcome | `right_to_stay()`: 6 of 9 others back, and he has a man or is the outlet. Covers 37 to 38% of no-shows by players expected back, and 16% of runs back; any one reason alone covers over 80% of all no-shows. When it applies, opponents reach the box area after 20% of no-shows against 38% (A-League 27% against 42%), partly because more players are back. The line of 6 and the "closing on his man" part came after seeing one of Hugh's plays. It also calls one of his no's right to stay | Shown for single plays. Not used to drop plays from player scores, which made them less steady (0.08 against 0.23 at the World Cup, 0.13 against 0.43 in the A-League) |
| Blocking a forward pass instead of running | He does it for a third of the play or more in only 2 to 5% of chances. No clear effect on opponents reaching the box, and it doesn't repeat | Shown for single plays |
| Could the runner be caught? | Starting from his real speed and direction with 4 m/s² of acceleration. At his own top speed (his 99.95th percentile second in each match) he gets within 2 m in 91 to 92% of chances with a runner near him. At the speed he usually reaches after his team loses the ball it is 34 to 40% | Left out of the grade |
| His own usual speed | Best second in the 6 s after a loss, median over his chances. It repeats between matches (0.57 World Cup, 0.69 A-League), but only 4 in 10 players have the 8 chances needed. A player who never runs back has a low "usual", so it would excuse him | Shown for single plays, never as an excuse |
| Goal side at any point | Happens without finishing goal side in 4 to 6% of chances and would change 1.7% of scores | Left alone |

*Speed is more than top speed.* Hugh's caution: some players are quicker over a few metres or when turning. We tried each,
using a player's best five in a match, and asked whether it repeats between matches with position removed:

| Measure | World Cup | A-League |
|---|---|---|
| Top speed held for a second | 0.31 (190 players) | 0.24 (84) |
| Distance in 1.5 s from under 2 m/s (about 7 m) | 0.21 (226) | 0.26 (97) |
| Distance in 2.5 s from under 2 m/s (about 13 m) | 0.24 (226) | 0.36 (97) |
| Speed a second after turning 90 degrees or more | 0.23 (226) | 0.30 (97) |

All are real (the 90% ranges exclude 0) but too weak to rate a player on 1 to 7 matches. They are different skills: bursts and
turning match top speed at only 0.04 to 0.32. Single-frame peaks are useless, since half the World Cup players "reach" 10.8 m/s.
Usual speed's 0.57 and 0.69 above don't have position removed, so part of that is position. "Could the runner be caught?"
uses straight-line speed only and doesn't know about turning, so treat it as weak evidence.

The reaction result is the pick of about a dozen variants, so read it as a lead rather than a finding.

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
python pressing/evaluate_worldcup.py DATA CACHE [OUT_DIR] [AWAY]   # also needs orjson; keep DATA and CACHE out of the repo
python pressing/viewer.py OPEN_DATA TRACKING_DIR viewer.html # watch random plays
python pressing/typical.py OPEN_DATA TRACKING_DIR OUT.pkl    # typical-player comparison, A-League only; needs lightgbm
```
