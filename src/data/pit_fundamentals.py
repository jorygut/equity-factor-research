"""
Turn dated XBRL facts into an as-of-date fundamentals panel.

Design decisions that matter for correctness:

AS-REPORTED, NOT RESTATED. For each (ticker, concept, period_end) we keep the
EARLIEST filing. That is the number the market actually saw when the period was
first reported. Using the latest restatement instead would hand the model
information that did not exist at decision time -- restatements of the 2008
figures were filed in 2010.

INSTANT vs DURATION. Balance-sheet items (Assets, Equity) are instantaneous and
used directly. Income and cash-flow items are flows over a period and must be
aggregated to a trailing twelve months before they can be compared across firms
with different fiscal calendars or mixed quarterly/annual reporting.

TTM CONSTRUCTION. Preference order: (1) four consecutive quarters, (2) an annual
figure. A TTM value becomes available on the filing date of its LAST constituent
quarter, never earlier.

STEP FUNCTION ON `filed`. The panel is a right-continuous step function of the
filing date: as of date t, each concept carries the value from the most recent
period_end among everything filed on or before t. No interpolation, no
forward-looking fill.

Run: python -m src.data.pit_fundamentals
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from src.config import RAW, PROCESSED
from src.data.sec_fundamentals import TAGS
from src.logging_utils import get_logger

log = get_logger("data.pit")

FACTS = RAW / "sec_facts_long.parquet"
PIT_QUARTERLY = PROCESSED / "fundamentals_quarterly_pit.parquet"

# Concepts that are stocks (balance-sheet instants) rather than flows.
# A concept absent from all three sets is silently DROPPED here, which is how
# 14 newly mapped XBRL concepts reached the feature layer as all-NaN: eleven
# features computed without error on empty inputs and only the three using
# _lag4 raised, because a missing column is a KeyError while a missing concept
# is a NaN Series. Anything added to sec_fundamentals.TAGS must be classified
# below, and tests/test_pit_concepts.py now fails if it is not.
INSTANT_CONCEPTS = {
    "assets", "assets_current", "liabilities", "liabilities_current", "equity",
    "cash", "inventory", "receivables", "ppe", "debt_lt", "debt_current",
    "shares_outstanding",
    # balance-sheet additions (2026-12-23)
    "deferred_revenue", "allowance_doubtful", "accounts_payable", "goodwill",
    "intangibles", "op_lease_liab", "pension_funded", "nol_carryforward",
    "aoci",
    # ASC 606 (2026-12-27)
    "rpo", "contract_asset",
    # payout intent (2026-12-27)
    "buyback_remaining",
}
# Flows aggregated to TTM.
FLOW_CONCEPTS = {
    "revenue", "cogs", "gross_profit", "opinc", "netinc", "cfo", "capex",
    "rnd", "sgna", "sbc", "tax", "interest_exp", "dividends", "buyback",
    "depreciation",
    # cash-flow / income-statement additions (2026-12-23)
    "debt_proceeds", "debt_repaid", "equity_proceeds", "goodwill_impair",
    "restructuring",
    # ASC 606 (2026-12-27)
    "contract_liab_recognized",
    # payout intent (2026-12-27): per-share, but quarterly DPS add up to TTM
    "dps_declared",
}
# Per-share / average-share items: use the latest period's value, not a sum.
LATEST_CONCEPTS = {"eps_diluted", "shares_diluted", "shares_basic"}

Q_MIN, Q_MAX = 60, 120        # days defining a "quarter"
A_MIN, A_MAX = 330, 400       # days defining a "year"


# Filer typos in XBRL dates. VICR filed a 2016 loss carryforward with
# period_end 6016-06-30; FUL filed one as 2105-11-28; SRPT reported 1980 cash
# in a 2012 filing. Five such period_end values and 271 period_start values
# exist in the mid-cap facts, and pandas cannot even hold year 6016 as a
# nanosecond timestamp, so the whole build raises OutOfBoundsDatetime. These
# only surfaced when the concept set widened: the corrupt rows were on tags
# the pipeline previously discarded at ingest.
DATE_MIN = pd.Timestamp("1990-01-01")
DATE_MAX = pd.Timestamp("2035-01-01")


def _drop_impossible_dates(df: pd.DataFrame) -> pd.DataFrame:
    """Remove rows whose reported dates cannot be real."""
    out = df
    for col in ("period_end", "period_start", "filed"):
        if col not in out.columns:
            continue
        d = pd.to_datetime(out[col], errors="coerce")
        bad = d.isna() | (d < DATE_MIN) | (d > DATE_MAX)
        # period_start is legitimately absent for instant (balance-sheet)
        # facts, so a missing value there is not corruption.
        if col == "period_start":
            bad = (~d.isna()) & ((d < DATE_MIN) | (d > DATE_MAX))
        if bad.any():
            log.warning("dropping %d row(s) with impossible %s (e.g. %s)",
                        int(bad.sum()), col, d[bad].iloc[0])
            out = out[~bad]
    return out


def _classify(df: pd.DataFrame) -> pd.DataFrame:
    dur = (df["period_end"] - df["period_start"]).dt.days
    kind = pd.Series("other", index=df.index, dtype=object)
    kind[df["period_start"].isna()] = "instant"
    kind[(dur >= Q_MIN) & (dur <= Q_MAX)] = "quarter"
    kind[(dur >= A_MIN) & (dur <= A_MAX)] = "annual"
    kind[(dur > Q_MAX) & (dur < A_MIN)] = "interim"   # H1/9M cumulative
    df = df.copy()
    df["kind"] = kind
    df["duration_days"] = dur
    return df


def _as_reported(df: pd.DataFrame, tag_priority: dict[str, int] | None = None) -> pd.DataFrame:
    """Earliest-filed value per (ticker, concept, period_end, kind).

    Ties on filing date are broken by tag priority (the order tags are listed in
    TAGS). Selecting by filing date rather than by a single preferred tag is what
    keeps history continuous across accounting-standard changes: ASC 606
    introduced RevenueFromContractWithCustomer* in 2018-19, and picking one
    "best" tag per ticker silently discarded a decade of Revenues/SalesRevenueNet
    history for every filer who switched.

    Caveat recorded honestly: coalescing tags can splice slightly different
    definitions of the same concept across the switch date. For rank-normalized
    cross-sectional features this is a far smaller problem than losing the
    pre-2019 sample entirely, but it is a real seam in the data.
    """
    df = df.copy()
    df["_tagprio"] = df["tag"].map(tag_priority or {}).fillna(999).astype(int)
    df = df.sort_values(["filed", "_tagprio"])
    return (df.groupby(["ticker", "concept", "period_end", "kind"], as_index=False)
              .agg(value=("value", "first"), filed=("filed", "first"), form=("form", "first")))


def _ttm_from_quarters(q: pd.DataFrame) -> pd.DataFrame:
    """Four-consecutive-quarter TTM. Availability = filing of the last quarter.

    Implemented with shifts rather than groupby/rolling: pandas cannot roll over
    datetimes, and a per-group lambda over ~9k (ticker, concept) groups is slow.
    Group boundaries are enforced by checking that the row 3 positions back
    belongs to the same (ticker, concept).
    """
    if q.empty:
        return pd.DataFrame(columns=["ticker", "concept", "period_end", "value", "filed", "source"])

    q = q.sort_values(["ticker", "concept", "period_end"]).reset_index(drop=True)
    v = q["value"].to_numpy(dtype="float64")
    pe = q["period_end"].to_numpy("datetime64[ns]")
    fl = q["filed"].to_numpy("datetime64[ns]")

    n = len(q)
    ttm = np.full(n, np.nan)
    span = np.full(n, np.nan)
    filed_max = np.empty(n, dtype="datetime64[ns]")
    filed_max[:] = np.datetime64("NaT")

    if n > 3:
        ttm[3:] = v[3:] + v[2:-1] + v[1:-2] + v[:-3]
        span[3:] = (pe[3:] - pe[:-3]).astype("timedelta64[D]").astype(float)
        filed_max[3:] = np.maximum.reduce([fl[3:], fl[2:-1], fl[1:-2], fl[:-3]])

    # A window is only valid if all 4 rows share the same (ticker, concept).
    key = (q["ticker"].astype(str) + "\x00" + q["concept"].astype(str)).to_numpy()
    same = np.zeros(n, dtype=bool)
    if n > 3:
        same[3:] = key[3:] == key[:-3]

    ok = same & np.isfinite(ttm) & (span >= 300) & (span <= 430)
    out = pd.DataFrame({
        "ticker": q["ticker"].to_numpy()[ok],
        "concept": q["concept"].to_numpy()[ok],
        "period_end": pe[ok],
        "value": ttm[ok],
        "filed": filed_max[ok],
    })
    return out.assign(source="ttm_4q", kind="ttm")


def _ttm_from_annual(a: pd.DataFrame) -> pd.DataFrame:
    return (a[["ticker", "concept", "period_end", "value", "filed"]]
            .assign(source="annual", kind="annual"))


def build_pit_quarterly(force: bool = False) -> pd.DataFrame:
    """Long table: (ticker, concept, period_end, value, filed, source)."""
    if PIT_QUARTERLY.exists() and not force:
        return pd.read_parquet(PIT_QUARTERLY)

    facts = pd.read_parquet(FACTS)
    log.info("raw facts: %d rows", len(facts))
    facts = _drop_impossible_dates(facts)

    facts = _classify(facts)
    tag_priority = {t: i for concept, tags in TAGS.items() for i, t in enumerate(tags)}
    rep = _as_reported(facts, tag_priority)
    log.info("as-reported: %d rows", len(rep))

    inst = rep[(rep["kind"] == "instant") & rep["concept"].isin(INSTANT_CONCEPTS)]
    inst = inst[["ticker", "concept", "period_end", "value", "filed"]].assign(
        source="instant", kind="instant")

    flow = rep[rep["concept"].isin(FLOW_CONCEPTS)]
    ttm_q = _ttm_from_quarters(flow[flow["kind"] == "quarter"])
    ttm_a = _ttm_from_annual(flow[flow["kind"] == "annual"])
    # Quarterly TTM wins where both exist for the same period_end.
    ttm = pd.concat([ttm_q, ttm_a], ignore_index=True)
    ttm["prio"] = (ttm["source"] == "ttm_4q").astype(int)
    ttm = (ttm.sort_values("prio", ascending=False)
              .drop_duplicates(["ticker", "concept", "period_end"])
              .drop(columns="prio"))

    # Per-share and average-share items keep their reporting kind, because a
    # quarterly EPS and an annual EPS are not comparable: mixing them silently
    # breaks every year-over-year surprise calculation downstream.
    latest = rep[rep["concept"].isin(LATEST_CONCEPTS) & rep["kind"].isin(["quarter", "annual"])]
    latest = latest[["ticker", "concept", "period_end", "value", "filed", "kind"]].assign(source="latest")

    out = pd.concat([inst, ttm, latest], ignore_index=True)
    out = out.sort_values(["ticker", "concept", "period_end"]).reset_index(drop=True)

    # Drop corrupt filer data: a period cannot end materially after the filing
    # that reports it. These are XBRL entry errors (e.g. AAL tagging a period
    # ending 2027-07-17 inside a 2026 filing), ~20 rows in 730k, and they would
    # otherwise inject impossible future values into the as-of panel.
    bad = out["filed"] < out["period_end"] - pd.Timedelta(days=5)
    if bad.any():
        log.warning("dropping %d rows where period_end postdates filing (filer errors): %s",
                    int(bad.sum()), out.loc[bad, "concept"].value_counts().to_dict())
        out = out[~bad].reset_index(drop=True)

    out.to_parquet(PIT_QUARTERLY, index=False)
    log.info("pit quarterly: %d rows, %d tickers, %d concepts",
             len(out), out["ticker"].nunique(), out["concept"].nunique())
    return out


def asof_panel(dates: pd.DatetimeIndex, tickers: list[str] | None = None,
               concepts: list[str] | None = None) -> pd.DataFrame:
    """
    As-of fundamentals on `dates`: wide (date, ticker) x concept.

    For each (ticker, concept) we keep only filings that ADVANCE the period
    frontier, then step-fill onto the requested dates by filing date. A filing
    that reports an older period than one already public adds nothing and is
    dropped, which prevents a late-filed prior-year restatement from appearing
    to be the newest data.
    """
    pit = build_pit_quarterly()
    if tickers is not None:
        pit = pit[pit["ticker"].isin(tickers)]
    if concepts is not None:
        pit = pit[pit["concept"].isin(concepts)]

    pit = pit.sort_values(["ticker", "concept", "filed", "period_end"])
    frontier = pit.groupby(["ticker", "concept"])["period_end"].cummax()
    pit = pit[pit["period_end"] >= frontier]
    pit = pit.drop_duplicates(["ticker", "concept", "filed"], keep="last")

    dates = pd.DatetimeIndex(sorted(set(pd.DatetimeIndex(dates).normalize())))
    frames = []
    for concept, grp in pit.groupby("concept", sort=False):
        w = (grp.pivot_table(index="filed", columns="ticker", values="value", aggfunc="last")
                .sort_index())
        # Union the filing dates with the target dates, ffill, then select.
        w = w.reindex(w.index.union(dates)).ffill().reindex(dates)
        s = w.stack(future_stack=True).rename(concept)
        frames.append(s)
    out = pd.concat(frames, axis=1)
    out.index.names = ["date", "ticker"]
    return out.reset_index()


if __name__ == "__main__":
    pit = build_pit_quarterly(force=True)
    print("\n=== source mix ===")
    print(pit["source"].value_counts().to_string())
    print("\n=== concepts ===")
    print(pit.groupby("concept").agg(rows=("value", "size"), tickers=("ticker", "nunique"),
                                     first=("period_end", "min"), last=("period_end", "max")).to_string())
    lag = (pit["filed"] - pit["period_end"]).dt.days
    print("\n=== availability lag (filed - period_end), days ===")
    print({q: int(lag.quantile(q)) for q in (0.05, 0.25, 0.5, 0.75, 0.95, 0.99)})


def asof_lagged(dates: pd.DatetimeIndex, concept: str, n_lags: int = 4,
                tickers: list[str] | None = None, kind: str | None = None) -> pd.DataFrame:
    """
    As-of panel retaining the k most recent reported periods, not just the latest.

    Needed for anything comparing a figure to its own past: earnings surprise
    (this quarter vs the year-ago quarter), asset growth, share issuance. Taking
    today's value and today's value-four-quarters-ago from two separate as-of
    joins would mix reporting vintages.

    Implementation: within each ticker, filings are ordered by filing date and
    the value series is shifted by k. Shifting on the filing axis per ticker --
    rather than on a shared date index -- is what keeps one company's filing
    history from leaking into another's.

    Returns long (date, ticker) with columns {concept}_lag0 .. {concept}_lag{k}.
    """
    pit = build_pit_quarterly()
    pit = pit[pit["concept"] == concept]
    if kind is not None:
        # e.g. kind="quarter" for EPS, so annual figures do not enter the lag
        # sequence and corrupt a year-over-year comparison.
        pit = pit[pit["kind"] == kind]
    if tickers is not None:
        pit = pit[pit["ticker"].isin(tickers)]
    if pit.empty:
        idx = pd.MultiIndex.from_product([pd.DatetimeIndex(dates), []], names=["date", "ticker"])
        return pd.DataFrame(index=idx)

    # Keep only filings that advance the period frontier, one row per filing.
    pit = pit.sort_values(["ticker", "filed", "period_end"])
    frontier = pit.groupby("ticker")["period_end"].cummax()
    pit = pit[pit["period_end"] >= frontier]
    pit = pit.drop_duplicates(["ticker", "filed"], keep="last")

    g = pit.groupby("ticker", sort=False)
    for k in range(n_lags + 1):
        pit[f"lag{k}"] = g["value"].shift(k)
        pit[f"pe{k}"] = g["period_end"].shift(k)

    dates = pd.DatetimeIndex(sorted(set(pd.DatetimeIndex(dates).normalize())))
    frames = []
    for k in range(n_lags + 1):
        w = pit.pivot_table(index="filed", columns="ticker", values=f"lag{k}", aggfunc="last").sort_index()
        w = w.reindex(w.index.union(dates)).ffill().reindex(dates)
        frames.append(w.stack(future_stack=True).rename(f"{concept}_lag{k}"))
    # Period-end of the most recent report, so callers can check staleness.
    w_pe = pit.pivot_table(index="filed", columns="ticker", values="pe0", aggfunc="last").sort_index()
    w_pe = w_pe.reindex(w_pe.index.union(dates)).ffill().reindex(dates)
    frames.append(w_pe.stack(future_stack=True).rename(f"{concept}_period_end"))

    out = pd.concat(frames, axis=1)
    out.index.names = ["date", "ticker"]
    return out
