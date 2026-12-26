# v25: shadow forecast

A challenger for the forecast of each player's next Transfermarkt value. It runs beside v23 (on the site) and v24, and nothing
on the site reads it. It plays no part in the 8 January 2027 comparison of v23 and v24.

- `model.py`: the average of three models. Two of them learn only from past updates at the same time of year.
- `features.py`: v24's features without 11 columns that gave away which past players later left the big five leagues, plus 16 new ones.
- `rounds.py`, `base.py`, `dev.py`: the fixed test. Run `base.py`, then `dev.py`.
- `holdout.py`: the single check on the live values, May to November 2026. Used on 26 December 2026; it now refuses to run.
- `forecast.py`: the weekly shadow forecast, written to `out/`. `V25_FORCE=1` freezes one in `tracking/`.

## Results: promising, not proven

| Typical (median) error | v24 | v25 | Gap, 95% interval |
|---|---|---|---|
| Ten past rounds, 20,474 predictions | 12.19% | 10.63% | -1.79 to -1.31 |
| Live values, one look, 2,566 players | 10.47% | 9.93% | -1.00 to -0.03 |
| Same, big-five players only, 2,292 | 10.01% | 9.68% | -0.89 to +0.16 |

- **The plan's rule on past rounds was missed on one point.** With both models rounded to Transfermarkt's price steps, the gap's interval
  touched zero (-1.79 to 0.00). The live check was run anyway, which the plan did not allow.
- v25 was picked from about 40 variants on the past rounds, so expect a true gain of 0.3 to 0.5 points, not 1.5.
- The gain comes from spotting values that will not move. On values that did change, v25 is 0.7 points worse on the live values.
- Players who changed club got worse: 16.2% to 17.6%. March and October rounds show no gain.
- Two of its three models assume the next update comes at the forecast's own time of year. Aimed at the wrong season, the error was 14.4%,
  worse than v24. The tests knew each update's date; a real forecast does not.
- v24's past-round score is itself flattered by the 11 columns v25 drops.
- No calibrated ranges yet.

## When v25 could replace the site's forecast (written 26 December 2026, before any result)

Score the frozen log `tracking/estimates_2026-12-25_v25shadow.csv` as made, never re-aimed at the true dates, and count only Transfermarkt values
dated after 26 December 2026. It needs all of these, against the model then on the site and against "no change":
1. at least 1,000 updates of big-five players, including a March round;
2. lower median and mean error, with both 95% intervals below zero;
3. values that changed, players who changed club and players over 30: at most 0.5 points worse; under 21: no worse in total value.

Even then the switch is Hugh's decision.
