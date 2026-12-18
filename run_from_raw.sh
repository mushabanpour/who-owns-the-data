#!/usr/bin/env bash
# Route B: rebuild the four panels in results/panel/ from the public BTS files,
# then run Route A (run.sh).
#
#   bash run_from_raw.sh
#   IJIO_DATA=/big/disk/ijio IJIO_THREADS=16 IJIO_MEM=48GB bash run_from_raw.sh
#
# Needs curl and unzip on PATH and less than 55 GB of free disk under IJIO_DATA
# (default ./data). Every step can be re-run: downloads resume and finished
# files are skipped.
set -euo pipefail
cd "$(dirname "$0")"
PY="${PYTHON:-python}"
export IJIO_THREADS="${IJIO_THREADS:-12}"
export IJIO_MEM="${IJIO_MEM:-40GB}"

step() { printf '\n== %s  (%s)\n' "$1" "$(date '+%H:%M:%S')"; }

cd pipeline

step "Download DB1C Market, July 2025 to July 2026 (13 files)"
"$PY" download.py db1c
step "DB1C Market to clean parquet"
"$PY" extract.py db1c
step "Route x carrier x month panels"
"$PY" aggregate.py --only db1c

step "Download T-100 Domestic Segment 2025-2026 and on-time marketing-carrier files, July 2025 to July 2026"
"$PY" download.py t100
"$PY" download.py ontime_mkt
step "Download Form 41 Schedule P-12(a) fuel cost, 2025-2026"
"$PY" download.py fuel
step "Capacity and fuel panels"
"$PY" aggregate_capacity.py

cd ..
bash run.sh
