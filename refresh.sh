#!/usr/bin/env bash
# Weekly rebuild of the Scouting Report (about 70-85 minutes on 2 cores: v23 45-60, v24 about 10, plus about 12 for the strict OOF when data/v24_cache is missing or a month old).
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
log "checks on the inputs";          python3 -W ignore src/checks.py inputs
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
# v24 (src/v24, from-scratch model): its stats view, the under/overvalued gap and lists and the model-section numbers
# replace v23's on the site (src/swap_estimates.py); its forecast of the next TM update runs in SHADOW (logged to
# out/estimates_<date>_v24shadow.csv, not shown; only the frozen tracking/estimates_2026-12-24_v24shadow.csv is in git,
# set V24_FORCE=1 to freeze a new one in tracking/). Weekly about 10 min (s01-s04 ~9, stats fit ~0.5, forecast ~1 on 2 cores);
# the strict out-of-sample run (s06, ~10 min) only when older than 28 days or when TM published new values.
export AS_OF="${AS_OF:-$(date +%F)}"
cd src/v24
log "v24 Transfermarkt tables";      python3 s01_load_tm.py > ../../out/v24_s01.txt 2>&1
log "v24 FotMob link";               python3 s02_link_fotmob.py > ../../out/v24_s02.txt 2>&1
log "v24 FotMob tables";             python3 s03_fotmob.py > ../../out/v24_s03.txt 2>&1
log "v24 point-in-time features";    python3 s04_features.py > ../../out/v24_s04.txt 2>&1
log "v24 strict OOF (if needed)";    python3 s06_oof.py --if-needed > ../../out/v24_s06.txt 2>&1
log "v24 ranges";                    python3 s07_ranges.py > ../../out/v24_s07.txt 2>&1
log "v24 stats view today";          python3 s10_stats_today.py > ../../out/v24_s10.txt 2>&1
log "v24 shadow forecast";           python3 s08_forecast.py > ../../out/v24_s08.txt 2>&1
cd ../..
# v25 (src/v25, shadow only: nothing on the site reads it). A failure here must not stop the weekly page.
log "v25 shadow forecast";           timeout 600 python3 src/v25/forecast.py > out/v25.txt 2>&1 || log "v25 shadow forecast FAILED (page not affected), see out/v25.txt"
log "swap in v24 stats view";        python3 src/swap_estimates.py
log "validate";                      python3 src/validate.py
# the kinds of mistake found by hand in Dec 2026 (src/checks.py). If one is back, build_page.py leaves docs/index.html as
# it is and writes only the preview (dashboard/scouting_report.html), and this script ends with an error.
CHECKS=ok
log "checks on the results";         python3 -W ignore src/checks.py outputs || CHECKS=failed
log "page";                          python3 src/build_page.py
grep -h "^ALL\|^GB1\|yardstick" out/sf.txt || true
grep -h "'ALL'\|'PL_ALL'" out/main.txt | cut -c1-140 || true
grep -h "keepers" out/gk_fix.txt || true
grep -h "range coverage\|forecast lean" out/export.txt || true
grep -h "STRICT OOF\|up to date" out/v24_s06.txt || true
grep -h "overall coverage\|cells with" out/v24_s07.txt || true
grep -h "backtest\|median change\|shadow log" out/v24_s08.txt || true
grep -h "^LOOK\|^STOP" out/checks_inputs.txt out/checks_outputs.txt || true
if [ "$CHECKS" != ok ]; then log "NOT PUBLISHED: a check failed, docs/index.html was left as it was. See out/checks_outputs.txt"; exit 1; fi
log "done"
