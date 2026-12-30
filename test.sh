#!/usr/bin/env bash
# Quick check that the environment works (under a minute, CPU only).
# Runs the unit tests, then reproduces every number except the mixed-effects
# regression and compares it with analysis/expected/.
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONHASHSEED=0
python -m pytest -q tests
python -m analysis.reproduce --skip-mixed
