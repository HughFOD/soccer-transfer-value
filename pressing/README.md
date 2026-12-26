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

Both are also compared with what is normal for the player's position (and, for tracking back, where he started),
always predicted from other matches.

## Results (26 December 2026)

| Check | Pressing | Tracking back |
|---|---|---|
| Made-up plays (`test_measures.py`) | pass | pass |
| Agreement with SkillCorner's labels, 10 held-out matches (F1) | 0.79; 0.71 for "within five yards" | no labels exist |
| Chances per player per match | 65 | 5 when needed |
| Same players, different matches, position removed (r) | 0.50 (90% range 0.36 to 0.64), 87 players; 0.19 when shuffled | 0.58, but only 11 players, and 0.50 when shuffled: not shown |
| Matches per player for a 0.7 score (optimistic) | about 3 | about 10 |
| Player-moments on camera | 97% | 61% |

- Press settings were tuned on the other 10 matches. SkillCorner's labels come from their software, not from people
  watching, and share our tracking data and possession list, so agreement isn't proof that either is right.
- Pressed players lose the ball more often in the defensive third (26% v 20%) and middle third (23% v 15%), but not in
  the attacking third (32% v 33%). That is an association, not proof that the press caused it.
- Players who are mostly off camera appear to run back less than their situation predicts (23% v 27%), and players
  mostly on camera more (49% v 45%). SkillCorner's guesses may be hiding some runs.
- The order of players depends on what counts as a run: moving the cut-off from 4 m/s to 3 or 5 gives a rank
  correlation of only 0.64 to 0.69 with the original.
- A low score isn't laziness. A coach may tell a striker to stay up.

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
