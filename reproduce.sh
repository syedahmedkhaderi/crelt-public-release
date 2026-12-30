#!/usr/bin/env bash
# Reproduce every number, test, interval, table and data figure of the paper
# from the released counts (5 to 15 minutes, CPU only). Outputs go to
# analysis/output/ and are compared with analysis/expected/ and
# results/figures/*.csv; the script exits non-zero if anything differs.
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONHASHSEED=0
python -m analysis.reproduce "$@"
