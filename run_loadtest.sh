#!/usr/bin/env bash
# Run an open-loop load test and plot the results in one shot.
#
# Any arguments are passed straight through to loadtest.py, e.g.:
#   ./run_loadtest.sh --rate 8 --duration 60 --max-tokens 128
#
# Override output paths with env vars:
#   RESULTS=run1.jsonl PLOT=run1.png ./run_loadtest.sh --rate 4
set -euo pipefail

cd "$(dirname "$0")"

RESULTS="${RESULTS:-loadtest_results.jsonl}"
PLOT="${PLOT:-loadtest_plot.png}"

uv run python loadtest.py --output "$RESULTS" "$@"
uv run python analyze.py "$RESULTS" -o "$PLOT"
