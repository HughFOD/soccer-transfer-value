# Prediction log

`estimates_2026-11-20.csv` freezes every out-of-sample estimate the site showed on 20 Nov 2026 (model v17: LightGBM + ridge + Extra Trees predicting the change from each player's previous valuation; players 21 and under use a youth model also trained on three past summers),
before Transfermarkt's next update round. `call` is the model's verdict: **undervalued** (estimate at least 25%
above Transfermarkt), **overvalued** (at least 25% below) or **fair**.

After Transfermarkt's next update, re-pull current values and compare: did the "undervalued" group rise more
than the "fair" group, and the "overvalued" group fall? That is the real test of the model, and the result goes
on the site's Track record section. Values are euros; `tm_value_nov2026_money` is the published value restated
to 16 Nov 2026 money at 10% a year.

## Five-league log (29 Nov 2026)

`estimates_2026-11-29.csv` freezes the v20 site for all 2,618 valued players in the Premier League, La Liga,
Bundesliga, Serie A and Ligue 1: the main estimate (`model_estimate`, out-of-sample; Premier League players
average the five-league and Premier League-only models), the `stats_view` (underlying numbers only, no
Transfermarkt history) and the `likely_fee`. `call` uses the same ±25% rule. `stats_call` flags where the stats
view is at least 50% above (`stats_say_higher`) or a third below (`stats_say_lower`) Transfermarkt: in testing,
Transfermarkt's next update moved toward such gaps 77% of the time. After the winter update, check both.

## Point-in-time forecast log (23 Dec 2026)

`estimates_2026-12-23.csv` freezes v23. From this version the models are trained only on what was known on
the day each Transfermarkt value was set (`src/pit.py`), and the site shows a forecast: the model applied to
today's numbers with the player's current value as his latest valuation, after removing the average lean of
Transfermarkt's in-season updates. `estimate_next_tm` is where Transfermarkt's next update should put him and
`range80_lo`/`range80_hi` the 80% range. The honest out-of-sample scores at freezing: main 11.8% median error,
stats view 30.8%. Scoring after the winter update: median error of `estimate_next_tm` against the new value
(restated to Nov 2026 money), coverage of the 80% range, and whether "estimate ≥25% above" players rose more
than the rest. Compare with the naive "no change" forecast on the same players.

## Expert-panel log (24 Dec 2026)

`estimates_2026-12-24.csv` freezes the site after the 15-expert panel round. Unlike the 23 Dec log, values are
**as published** by Transfermarkt (`tm_value_as_published`), and `estimate_next_tm` is in the money of its next
update, so a "no change" forecast equals the published value. Also `asking_price` (stars at elite clubs). Honest
out-of-sample scores at freezing: main 11.8% median error (Premier League 9.7%), stats view 31.0%. Score it the
same way as the 23 Dec log, against the new published values directly (no restatement).

When scoring any of these logs, count only Transfermarkt valuations dated after the log's date: the logs were built
from a 16 Nov 2026 Transfermarkt snapshot, and the winter updates started on 1 Dec.

## Second 24 Dec log (`estimates_2026-12-24_v2.csv`)

Same format as `estimates_2026-12-24.csv`, frozen after the "fix all" round on the same day (roles from FotMob
match positions, per-metric shrinkage, ratings and passing from matches before each valuation, loan-aware fees, and a
keeper-only stats-view correction approved by the goalkeeper panelist). Main 11.8% (PL 9.9%), stats view 30.8%
(keepers 40.2%). This is the log the site showed from 24 Dec; score it the same way.

## v24 shadow forecast (`estimates_<date>_v24shadow.csv`)

From 24 Dec 2026 the site's stats view and its under/overvalued lists come from the from-scratch v24 model
(`src/v24`), but the headline "Next TM update (forecast)" stays v23's (the `_v2` log above). v24's own forecast of
Transfermarkt's next update runs in **shadow**. Only the frozen `estimates_2026-12-24_v24shadow.csv` is kept here and in
git; every weekly refresh writes its latest shadow log to `out/estimates_<AS_OF>_v24shadow.csv` (not tracked), and to
`tracking/` only when run with `V24_FORCE=1` (to freeze a new round on purpose). Columns: `id`, `name`, `tm_value` (published value on that date), `forecast` (v24's
estimate of the next published value, EUR as published) and `lo80`/`hi80` (80% band from the latest same-month
backtest's residuals, in-round, so likely optimistic). No global shift; players worth €1m or less with under 900
league minutes in the last year can rise at most +100%. Score it like the 24 Dec logs, on valuations dated after
the log's date: median error of `forecast` vs the new value, against v23's `estimate_next_tm` and against "no change"
(`tm_value`), plus band coverage. v24's forecast replaces v23's on the site only if it beats both. About 40% of
winter values stay flat, so read `forecast` as a median, not a point.

Known limits, accepted for a shadow log: the `lo80`/`hi80` bands are not recalibrated (about a third of them exclude the
player's current value, e.g. Raya), and a few small cells of the site's v24 ranges (n < 30) still cover under 78%.
`src/build_page.py` (v23) still picks the open league tables by the season key "2026/2027"; update it when the
2027/28 season starts.

## v25 shadow forecast (`estimates_2026-12-25_v25shadow.csv`)

A second challenger, frozen on 26 December 2026 from the 25 December data. Not shown on the site and not part of the 8 January comparison of
v23 and v24. Columns: `id`, `name`, `tm_value`, `forecast`; no ranges. For each player take the first value dated after 16 November 2026, and
count it only if it is dated after 26 December 2026. Scoring and switch rule: `src/v25/README.md`.
