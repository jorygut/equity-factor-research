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
# SEC and Wikimedia both require a descriptive User-Agent with a contact
# address. Set CONTACT_EMAIL in your environment before running any data build;
# the placeholder below will be rejected by SEC with a 403.
CONTACT_EMAIL = os.environ.get("CONTACT_EMAIL", "your.email@example.com")
SEC_USER_AGENT = os.environ.get("SEC_USER_AGENT", f"quant-research {CONTACT_EMAIL}")
SEC_RATE_LIMIT = 9.0          # requests/sec; SEC permits 10

# ── Sample window ────────────────────────────────────────────────────────────
SAMPLE_START = "2007-04-01"   # first Wikipedia revision carrying a ticker table; covers GFC onward
# The research sample ended 2026-12-15. `python -m src.platform.refresh`
# extends it by writing data/processed/sample_end.txt; QR_SAMPLE_END overrides.
_END_FILE = Path(__file__).resolve().parents[1] / "data" / "processed" / "sample_end.txt"
SAMPLE_END   = (os.environ.get("QR_SAMPLE_END")
                or (_END_FILE.read_text().strip() if _END_FILE.exists() else "")
                or "2026-12-15")

# ── Universe construction ────────────────────────────────────────────────────
MIN_PRICE          = 5.0      # avoid penny-stock microstructure noise
MIN_DOLLAR_VOLUME  = 1_000_000  # 20d median ADV floor
UNIVERSE_SIZE      = 1000     # top-N by market cap, rebalanced monthly

# ── Labels ───────────────────────────────────────────────────────────────────
HORIZONS = (1, 5, 21)         # forward trading days

# Longer horizons, built as labels but NOT swept across the whole registry.
# The issuance literature works at annual-to-5-year horizons (Pontiff &
# Woodgate 2008; Daniel & Titman 2006), so testing issuance only at 21 days
# measures it at a twelfth of its documented horizon. Evaluating all 158
# features here would buy 474 trials on a hunch; see
# docs/PREREGISTRATION_issuance_horizon.md for the scoped test.
LONG_HORIZONS = (63, 126, 252)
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

# ── Modeling frequency ───────────────────────────────────────────────────────
# Primary cross-section is monthly with a ~21-trading-day forward label, matching
# Gu, Kelly & Xiu (2020). This is also what 8GB of RAM allows: a daily panel of
# 596 names x 4,900 days x ~200 features would be >2GB before pandas overhead,
# while monthly is ~140k rows and fits comfortably. A weekly/5-day panel is built
# as a secondary robustness check.
REBAL_FREQ = "ME"            # month-end cross-sections
REBAL_FREQ_FAST = "W-FRI"    # secondary weekly panel

# Fundamentals are only usable once XBRL filing was phased in (2009-2011).
# Before 2011 fewer than half the universe has any filed data, so the
# fundamentals-inclusive sample starts here. Price-only features still use the
# full 2007+ history.
FUNDAMENTAL_START = "2011-01-01"

# Daily history is clipped to each ticker's index-membership window plus a
# warmup buffer. 500 calendar days (~340 trading days) covers the longest
# feature lookback (12-month momentum needs 252 bars) with margin.
WARMUP_DAYS = 500
POST_MEMBERSHIP_DAYS = 60

# A ticker with more than this many >100% single-day returns inside its
# membership window is treated as a corrupted adjustment series and dropped
# entirely. Genuine cases exist (HIG +102% on 2008-12-05) but are isolated.
MAX_EXTREME_RETURNS = 2
