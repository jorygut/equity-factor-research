"""
Split histories, and the cumulative factors needed to undo Yahoo's adjustment.

WHY THIS MODULE EXISTS -- a look-ahead bug, not a cosmetic one.

Yahoo back-adjusts BOTH price and volume for splits, onto today's basis. SEC
share counts are as-reported at the time. Multiplying one by the other gives a
market capitalization that is wrong by exactly the split factor applied AFTER
that date:

    AAPL Jan-2011 : 12.12 x 930M shares  = $11.2B   (actual ~$310B, 28x off)
    NVDA Jan-2015 :                        $0.3B    (actual ~$11B,  40x off)
    MSFT Jan-2011 :                        $233B    (actual ~$240B, correct)
    JNJ  Jan-2011 :                        $164B    (actual ~$165B, correct)

The error is zero for firms that never split and large for firms that did -- and
whether a firm splits AFTER date t is FUTURE INFORMATION. Firms split after large
price appreciation, so the bug systematically understates the market cap of
future winners, inflates their earnings/cash-flow yields, and makes future
winners look cheap. Any market-cap-scaled value feature is therefore
contaminated with future returns.

Returns are unaffected (split adjustment is return-neutral), so price-based
features are fine. Only quantities that MIX adjusted prices or volumes with
as-reported share counts are wrong: market cap and share turnover.

Convention, verified empirically in __main__:
    price_adj(t)  = price_actual(t)  / cum_factor(t)
    volume_adj(t) = volume_actual(t) * cum_factor(t)
where cum_factor(t) = product of all split ratios with ex-date AFTER t.

Run: python -m src.data.splits
"""
from __future__ import annotations
import logging
import numpy as np
import pandas as pd
import yfinance as yf
from src.config import RAW, REFERENCE, SAMPLE_START, SAMPLE_END
from src.logging_utils import get_logger

logging.getLogger("yfinance").setLevel(logging.CRITICAL)
log = get_logger("data.splits")

SPLITS = REFERENCE / "splits.parquet"
CUMFACTOR = REFERENCE / "split_cum_factor.parquet"
BATCH = 40


def fetch_splits(force: bool = False) -> pd.DataFrame:
    """Split events (date, ticker, ratio) for every usable ticker."""
    if SPLITS.exists() and not force:
        return pd.read_parquet(SPLITS)

    from src.data.prices import coverage_report
    tickers = sorted(coverage_report().query("verdict == 'ok'")["ticker"])

    rows = []
    for i in range(0, len(tickers), BATCH):
        chunk = tickers[i:i + BATCH]
        try:
            raw = yf.download(chunk, start=SAMPLE_START, end=SAMPLE_END, progress=False,
                              auto_adjust=False, actions=True, group_by="ticker", threads=True)
        except Exception as e:
            log.warning("splits batch %d failed: %s", i // BATCH, e)
            continue
        for t in chunk:
            try:
                sub = raw[t]
            except (KeyError, TypeError):
                continue
            if "Stock Splits" not in sub.columns:
                continue
            sp = sub["Stock Splits"]
            sp = sp[(sp.notna()) & (sp > 0) & (sp != 1.0)]
            for d, r in sp.items():
                rows.append({"ticker": t, "date": pd.Timestamp(d).tz_localize(None).normalize(),
                             "ratio": float(r)})
        log.info("splits batch %d/%d: %d events so far",
                 i // BATCH + 1, (len(tickers) + BATCH - 1) // BATCH, len(rows))

    df = pd.DataFrame(rows).sort_values(["ticker", "date"]).reset_index(drop=True)
    df.to_parquet(SPLITS, index=False)
    log.info("splits: %d events across %d tickers", len(df), df["ticker"].nunique())
    return df


def cumulative_factor(dates: pd.DatetimeIndex, tickers: list[str] | None = None,
                      force: bool = False) -> pd.DataFrame:
    """Wide (date x ticker) product of split ratios occurring strictly AFTER each date.

    1.0 means no subsequent split, so multiplying an adjusted price by this
    recovers the as-traded price.
    """
    sp = fetch_splits()
    dates = pd.DatetimeIndex(sorted(set(pd.DatetimeIndex(dates).normalize())))
    cols = sorted(set(sp["ticker"]) | set(tickers or []))
    out = pd.DataFrame(1.0, index=dates, columns=cols, dtype="float64")
    for t, grp in sp.groupby("ticker"):
        if t not in out.columns:
            continue
        # For each target date, multiply ratios with ex-date > date.
        ev = grp.sort_values("date")
        ratios = ev["ratio"].to_numpy()
        ev_dates = ev["date"].to_numpy()
        # Suffix products: index i -> product of ratios[i:]
        suffix = np.concatenate([np.cumprod(ratios[::-1])[::-1], [1.0]])
        pos = np.searchsorted(ev_dates, dates.to_numpy(), side="right")
        out[t] = suffix[pos]
    return out


if __name__ == "__main__":
    sp = fetch_splits(force=True)
    print(f"\nsplit events: {len(sp)}, tickers {sp['ticker'].nunique()}")
    print(sp.groupby(sp["date"].dt.year).size().tail(10).to_string())

    # Verify the convention against known market caps.
    from src.features.engine import FeatureContext
    ctx = FeatureContext.build()
    cf = cumulative_factor(ctx.rebal, tickers=sorted(ctx.px.columns))
    print("\n=== verification: adjusted price x cum_factor = as-traded price ===")
    for t, d, expect in [("AAPL", "2011-01-31", 340), ("AAPL", "2020-01-31", 309),
                         ("NVDA", "2015-01-30", 20), ("MSFT", "2011-01-31", 27),
                         ("JNJ", "2011-01-31", 60)]:
        dt = pd.Timestamp(d)
        if dt not in ctx.close_rebal.index or t not in ctx.close_rebal.columns:
            continue
        adj = ctx.close_rebal.loc[dt, t]
        fac = cf.loc[dt, t] if t in cf.columns else 1.0
        print(f"  {t:5} {d}: adj={adj:8.2f} x factor={fac:6.1f} = {adj*fac:9.2f}   "
              f"(actual ~${expect})")
    cf.to_parquet(CUMFACTOR)
    print(f"\nwrote {CUMFACTOR}")
