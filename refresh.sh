#!/usr/bin/env bash
# Weekly rebuild of the Scouting Report (about 45-60 minutes on 2 cores).
# Needs the data bundle unpacked into data/ (data/raw + the frozen v17 files in data/interim) and, optionally,
# data/raw/fotmob_weekly.json and data/raw/fbref_weekly.json from scrape/*.js.
#
# v23: models train on point-in-time rows (features as of each player's Transfermarkt valuation date, src/pit.py)
# and the site shows their forecast from today's numbers. Set LEGACY=1 for the v22 November-snapshot models.
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONWARNINGS=ignore
mkdir -p out
log() { echo "[$(date +%H:%M:%S)] $*"; }
# v23 panel: if a step fails, say which one and show the end of its log
trap 'echo "[$(date +%H:%M:%S)] FAILED at: $BASH_COMMAND"; for f in $(ls -t out/*.txt 2>/dev/null | grep -v refresh_log | head -1); do echo "--- end of $f"; tail -15 "$f"; done' ERR

log "merge weekly pulls";            python3 src/merge_weekly.py
log "dataset (five leagues)";        BIG5=1 OUTFILE=players_b5.csv python3 src/build_dataset.py > out/build.txt 2>&1
log "roles from match positions";    python3 src/roles.py > out/roles.txt 2>&1
log "underlying + match features";   python3 src/underlying.py > out/underlying.txt 2>&1
log "fee model";                     python3 src/fee.py > out/fee.txt 2>&1
log "past-season rows";              python3 src/history.py > out/history.txt 2>&1
log "winter-history model";          python3 src/winter.py > out/winter.txt 2>&1
if [ "${LEGACY:-0}" = "1" ]; then
  cd src
  log "stats view (nested CV)";      INPUT=players_b5.csv DEEP=1 FS=stats_deep REPEATS=2 BIGGRID=1 python3 stats_first.py > ../out/sf.txt 2>&1
  log "main model (nested CV)";      INPUT=players_b5.csv DEEP=1 POP=1 FS=full_pop TARGET=change ET=1 REPEATS=2 TAG=b5pop BIGGRID=1 python3 allpos.py > ../out/main.txt 2>&1
  log "young-player model";          INPUT=players_b5.csv DEEP=1 POP=1 FS=full_pop TARGET=change ET=1 REPEATS=2 TAG=b5pop BIGGRID=1 AGEMAX=23 python3 allpos.py > ../out/young.txt 2>&1
  cd ..
  log "export";                      V19=1 DEEP=1 POP=1 INPUT=players_b5.csv FULL_FS=full_pop FULL_TAG=_b5pop STATS_FS=stats_deep TAG=b5 BIGGRID=1 \
                                     SF_OOF=oof_sf_stats_deep.pkl YOUNG_OOF=oof_allpos_full_pop_change_et_u23_b5pop.pkl python3 src/export.py > out/export.txt 2>&1
else
  log "point-in-time rows";          python3 src/pit.py > out/pit.txt 2>&1
  log "underlying (point-in-time)";  PIT=1 python3 src/underlying.py > out/underlying_pit.txt 2>&1
  cd src
  log "stats view (nested CV)";      PIT=1 INPUT=players_b5_pit.csv DEEP=1 FS=stats_deep REPEATS=2 BIGGRID=1 python3 stats_first.py > ../out/sf.txt 2>&1
  log "keeper standing correction";  PIT=1 python3 gk_fix.py > ../out/gk_fix.txt 2>&1
  log "main model (nested CV)";      PIT=1 INPUT=players_b5_pit.csv DEEP=1 POP=1 FS=full_pop TARGET=change ET=1 REPEATS=2 TAG=b5pit BIGGRID=1 python3 allpos.py > ../out/main.txt 2>&1
  cd ..
  log "export";                      PIT=1 FORECAST=1 V19=1 DEEP=1 POP=1 INPUT=players_b5_pit.csv FULL_FS=full_pop FULL_TAG=_b5pit STATS_FS=stats_deep TAG=b5 BIGGRID=1 \
                                     SF_OOF=oof_sf_stats_deep_pit_gk.pkl FC_FULL=fc_allpos_full_pop_change_et_b5pit.pkl FC_STATS=fc_sf_stats_deep_pit_gk.pkl \
                                     python3 src/export.py > out/export.txt 2>&1
fi
log "validate";                      python3 src/validate.py
log "page";                          python3 src/build_page.py
grep -h "^ALL\|^GB1\|yardstick" out/sf.txt || true
grep -h "'ALL'\|'PL_ALL'" out/main.txt | cut -c1-140 || true
grep -h "keepers" out/gk_fix.txt || true
grep -h "range coverage\|forecast lean" out/export.txt || true
log "done"
