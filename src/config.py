"""Central configuration. All paths absolute, all constants in one place."""
from __future__ import annotations
from pathlib import Path
import os

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RAW, INTERIM, PROCESSED, REFERENCE = DATA / "raw", DATA / "interim", DATA / "processed", DATA / "reference"
RESULTS, FIGURES, TABLES, RUNS = ROOT / "results", ROOT / "results/figures", ROOT / "results/tables", ROOT / "results/runs"
LOGS, DOCS, CACHE = ROOT / "logs", ROOT / "docs", ROOT / ".cache"
for _p in (RAW, INTERIM, PROCESSED, REFERENCE, FIGURES, TABLES, RUNS, LOGS, DOCS, CACHE):
    _p.mkdir(parents=True, exist_ok=True)

# ── Identity (SEC requires a descriptive UA with contact) ────────────────────
SEC_USER_AGENT = os.environ.get("SEC_USER_AGENT", "quant-research jory gutman.j@northeastern.edu")
SEC_RATE_LIMIT = 9.0          # requests/sec; SEC permits 10

# ── Sample window ────────────────────────────────────────────────────────────
SAMPLE_START = "2007-04-01"   # first Wikipedia revision carrying a ticker table; covers GFC onward
SAMPLE_END   = "2026-12-15"

# ── Universe construction ────────────────────────────────────────────────────
MIN_PRICE          = 5.0      # avoid penny-stock microstructure noise
MIN_DOLLAR_VOLUME  = 1_000_000  # 20d median ADV floor
UNIVERSE_SIZE      = 1000     # top-N by market cap, rebalanced monthly

# ── Labels ───────────────────────────────────────────────────────────────────
HORIZONS = (1, 5, 21)         # forward trading days
LABEL_PRIMARY = 21            # the horizon headline results are reported on

# ── Validation ───────────────────────────────────────────────────────────────
EMBARGO_DAYS   = 21           # >= max horizon; prevents label leakage across folds
PURGE_DAYS     = 21
TRAIN_MIN_YEARS = 5
TEST_MONTHS     = 12          # walk-forward test window

# ── Costs (basis points, applied per side on turnover) ───────────────────────
COST_SPREAD_BPS   = 2.0       # half-spread, large-cap US equities
COST_IMPACT_COEF  = 0.1       # Amihud-scaled impact multiplier
COST_COMMISSION_BPS = 0.5

SEED = 42
