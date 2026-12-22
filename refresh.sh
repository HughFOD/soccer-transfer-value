#!/usr/bin/env bash
# Weekly rebuild of the Scouting Report (about 60-90 minutes on 2 cores).
# Needs the data bundle unpacked into data/ (data/raw + the frozen v17 files in data/interim) and, optionally,
# data/raw/fotmob_weekly.json and data/raw/fbref_weekly.json from scrape/*.js.
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONWARNINGS=ignore
mkdir -p out
log() { echo "[$(date +%H:%M:%S)] $*"; }

log "merge weekly pulls";            python3 src/merge_weekly.py
log "dataset (five leagues)";        BIG5=1 OUTFILE=players_b5.csv python3 src/build_dataset.py > out/build.txt 2>&1
log "underlying + match features";   python3 src/underlying.py > out/underlying.txt 2>&1
log "fee model";                     python3 src/fee.py > out/fee.txt 2>&1
cd src
log "stats view (nested CV)";        INPUT=players_b5.csv DEEP=1 FS=stats_deep REPEATS=2 BIGGRID=1 python3 stats_first.py > ../out/sf.txt 2>&1
log "main model (nested CV)";        INPUT=players_b5.csv DEEP=1 POP=1 FS=full_pop TARGET=change ET=1 REPEATS=2 TAG=b5pop BIGGRID=1 python3 allpos.py > ../out/main.txt 2>&1
log "young-player model";            INPUT=players_b5.csv DEEP=1 POP=1 FS=full_pop TARGET=change ET=1 REPEATS=2 TAG=b5pop BIGGRID=1 AGEMAX=23 python3 allpos.py > ../out/young.txt 2>&1
cd ..
log "past-season rows";              python3 src/history.py > out/history.txt 2>&1
log "export";                        V19=1 DEEP=1 POP=1 INPUT=players_b5.csv FULL_FS=full_pop FULL_TAG=_b5pop STATS_FS=stats_deep TAG=b5 BIGGRID=1 \
                                     SF_OOF=oof_sf_stats_deep.pkl YOUNG_OOF=oof_allpos_full_pop_change_et_u23_b5pop.pkl python3 src/export.py > out/export.txt 2>&1
log "page";                          python3 src/build_page.py
grep -h "^ALL\|^GB1\|yardstick" out/sf.txt || true
grep -h "'ALL'\|'PL_ALL'" out/main.txt | cut -c1-140 || true
grep -h "range coverage" out/export.txt || true
log "done"
