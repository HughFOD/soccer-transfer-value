# v26: experiment, not in use

Forecasts a player's next Transfermarkt value without knowing when it will be published. Nothing runs this code: not the site, not the weekly refresh.

- `origins.py`: players as they stood on fixed past dates, with whatever value came next. `score.py`: the fixed test and its pass marks.
- `base.py`: "no change", v24 and v25 on that test. `variants.py`, `final_dev.py`, `model26.py`: the 12 versions tried.

| Past forecasts, 36,051 | Median error | Mean error |
|---|---|---|
| No change | 15.4% | 19.0% |
| v24 | 14.9% | 21.4% |
| v25 | 14.7% | 20.9% |
| v26 | 12.9% | 17.7% |

v26 missed 2 of 19 pass marks by a hair, so the round stopped on 26 December 2026. The last check (forecast dates July 2025 to April 2026) has not
been scored: do not run `base.py check` or `final_dev.py check` without a new plan. An audit found no leak. It also found that v25 aimed at
Transfermarkt's next big round scores 12.1% / 17.5%, which was seen after the fact and needs its own test.
