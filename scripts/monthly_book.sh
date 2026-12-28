#!/bin/bash
# Monthly book: run after the last trading day of the month.
#   scripts/monthly_book.sh                      # long-only summary, $100k
#   scripts/monthly_book.sh --aum 250000 --mode long_short
# Then review results/platform/dashboard_<date>.html and commit
# results/platform/books/<date>.csv (the forward record).
set -euo pipefail
cd "$(dirname "$0")/.."
.venv/bin/python -m src.platform.refresh --membership
.venv/bin/python -m src.platform "$@"
