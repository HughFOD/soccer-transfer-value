# Rebuilding the model from scratch

The full pipeline, step by step. For the weekly update, see `./refresh.sh` in the README.

## Commands

```bash
pip install lightgbm scikit-learn pandas rapidfuzz unidecode
python3 src/build_dataset.py        # data/raw/*.json -> data/interim/players_all.csv (Premier League, v17)
python3 src/convert_big5.py         # v19: raw La Liga/Bundesliga/Serie A/Ligue 1 + FBref Big-5 scrape -> data/raw/*big5*
BIG5=1 OUTFILE=players_b5.csv python3 src/build_dataset.py   # all five leagues -> data/interim/players_b5.csv
python3 src/train.py > out/train_log.txt 2>&1   # nested-CV comparison (~6 min); don't pipe to head
python3 src/fee.py                  # likely-fee ratios from 610 real transfers -> data/interim/fee_model.pkl
# v19 site: five-league OOF runs, then export (also needs the v17 PL OOF files for the 50/50 PL average)
(cd src && INPUT=players_b5.csv FS=full_iy_lg TARGET=change ET=1 REPEATS=2 TAG=b5big BIGGRID=1 python3 allpos.py)
(cd src && INPUT=players_b5.csv FS=stats_xg_lg TARGET=level REPEATS=2 TAG=b5 BIGGRID=1 python3 allpos.py)
V19=1 INPUT=players_b5.csv FULL_FS=full_iy_lg FULL_TAG=_b5big STATS_FS=stats_xg_lg TAG=b5 BIGGRID=1 python3 src/export.py > out/export_log.txt 2>&1
# v21: data/raw/fotmob_matches.json (match-by-match, src/matchstats.py) and wiki_pageviews.json (src/popularity.py)
python3 src/underlying.py           # v20/v21: deep FotMob metrics + match features (fotmob_deep.json + season files) -> underlying_b5.csv
(cd src && INPUT=players_b5.csv DEEP=1 FS=stats_deep REPEATS=2 BIGGRID=1 python3 stats_first.py)   # stats view OOF
(cd src && INPUT=players_b5.csv DEEP=1 POP=1 FS=full_pop TARGET=change ET=1 REPEATS=2 TAG=b5pop BIGGRID=1 python3 allpos.py)
(cd src && INPUT=players_b5.csv DEEP=1 POP=1 FS=full_pop TARGET=change ET=1 REPEATS=2 TAG=b5pop BIGGRID=1 AGEMAX=23 python3 allpos.py)
# export: V19=1 DEEP=1 POP=1 INPUT=players_b5.csv FULL_FS=full_pop FULL_TAG=_b5pop STATS_FS=stats_deep TAG=b5 BIGGRID=1
#   SF_OOF=oof_sf_stats_deep.pkl YOUNG_OOF=oof_allpos_full_pop_change_et_u23_b5pop.pkl python3 src/export.py, then:
python3 src/checks.py outputs       # needed first: without a pass, build_page.py writes only the preview
python3 src/build_page.py           # -> dashboard/scouting_report.html (preview) + docs/index.html (publishes on push)
```


## Raw data (first collected 2026-11-16)

- `data/raw/transfermarkt_2026.json`: 547 players from all 20 PL squads, including profiles, contracts, caps, full value history
  (`/ceapi/marketValueDevelopment/graph/<id>`).
- `data/raw/fbref_2026.json`: PL 2026-27 standard/shooting/misc/playing time/wages, PL 2025-26 equivalents, and Big-5
  2025-26 standard/shooting/misc. FBref no longer
  publishes xG/xA/passing stats.


## Loading new Transfermarkt values

Transfermarkt moves prices in rounds (mid to late March, June, late September to mid October, December), so this runs after
each round, not weekly:

1. Paste `scrape/tm_update.js` into the console of a transfermarkt.com tab; copy the download to `data/raw/tm_update.json`.
2. `python3 src/merge_tm.py --need` prints the ids for step 2. In the same tab set `window.TM_IDS = <that line>`, paste the
   script again, and copy `tm_update2.json` to `data/raw/`.
3. `python3 src/merge_tm.py`, then `./refresh.sh`. `src/snapshot.py` moves every "today" to the day of the pull and
   `src/winter.py` aims the forecast at each player's next update after it. Old files are kept in `data/raw_before_tm/`.

When a new season starts, change `SEASON` in the script and the season keys listed elsewhere. A pull is refused if any squad is missing.


## Version history

v17 (2026-11-21): Premier League only, 545 players. v19: all five leagues. v20–v21: deep FotMob match data and popularity. v22: goalkeeper features.
