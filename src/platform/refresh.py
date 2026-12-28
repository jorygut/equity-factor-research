"""Bring the data up to today without damaging history.

    python -m src.platform.refresh            # then: python -m src.platform

Three choices here protect the backtest from the refresh itself:

1. PRICES ARE APPENDED, NOT RE-DOWNLOADED. A fresh download of the whole
   history silently drops every ticker Yahoo has stopped serving since the
   last build (acquired or delisted names). That is survivorship bias added
   by a cron job. Instead the last WINDOW_DAYS are downloaded for tickers
   that already have data, and the stored history is rescaled at the overlap
   so the splice carries no fake return (dividends and splits since the last
   build change Yahoo's whole adjusted series).
2. SPLITS ARE MERGED (union), for the same reason.
3. SEC CACHES ARE REFETCHED ONLY FOR COMPANIES THAT FILED a 10-K or 10-Q
   since their cache was written, found from EDGAR's quarterly form index.

Derived caches (daily panels, PIT fundamentals, cleaned shares, the feature
matrices) are moved to data/processed/_pre_refresh_<stamp>/, never deleted,
and rebuilt by the normal lazy builders.

The new sample end is written to data/processed/sample_end.txt, which
src.config reads (env QR_SAMPLE_END overrides it).
"""
from __future__ import annotations
import argparse
import os
import shutil
import subprocess
import sys
from datetime import datetime, timedelta
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
END_FILE = ROOT / "data" / "processed" / "sample_end.txt"
WINDOW_DAYS = 45
DERIVED = ["daily_returns", "daily_midsmall", "panel_base_monthly", "features_monthly",
           "features_monthly_us_equity_midsmall", "fundamentals_quarterly_pit",
           "fundamentals_quarterly_pit_midsmall", "shares_outstanding_clean"]
FORMS = ("10-K", "10-Q", "10-K/A", "10-Q/A", "10-KT", "10-QT")


# ── prices ─────────────────────────────────────────────────────────────────

def splice(old: pd.DataFrame, new: pd.DataFrame) -> pd.DataFrame:
    """Append `new` bars to `old`, rescaling old history at the overlap.

    For each ticker the ratio new/old on overlapping dates (median, robust to
    one bad bar) rescales the old adj_close, and separately the old
    open/high/low/close (Yahoo's split adjustment) with volume divided by the
    same factor. Tickers absent from `new` keep their history untouched.
    """
    if new.empty:
        return old
    out = []
    newt = set(new["ticker"])
    for t, o in old.groupby("ticker", sort=False):
        if t not in newt:
            out.append(o)
            continue
        n = new[new["ticker"] == t]
        j = o.merge(n, on="date", suffixes=("_o", "_n"))
        o = o.copy()
        if len(j) >= 3:
            ra = float(np.nanmedian(j["adj_close_n"] / j["adj_close_o"]))
            rc = float(np.nanmedian(j["close_n"] / j["close_o"]))
            if np.isfinite(ra) and ra > 0:
                o["adj_close"] = o["adj_close"] * ra
            if np.isfinite(rc) and rc > 0 and abs(rc - 1) > 1e-6:
                for c in ("open", "high", "low", "close"):
                    o[c] = o[c] * rc
                o["volume"] = o["volume"] / rc
        elif len(j) == 0 and len(o):
            # No overlap at all: refuse to splice blindly.
            out.append(o)
            continue
        o = o[o["date"] < n["date"].min()]
        out.append(pd.concat([o, n[o.columns]], ignore_index=True))
    for t in newt - set(old["ticker"]):
        out.append(new[new["ticker"] == t])
    df = pd.concat(out, ignore_index=True).sort_values(["ticker", "date"]).reset_index(drop=True)
    for c in ("open", "high", "low", "close", "adj_close"):
        df[c] = df[c].astype("float32")
    return df


def _download(tickers: list[str], start: str, end: str) -> pd.DataFrame:
    import logging
    import yfinance as yf
    logging.getLogger("yfinance").setLevel(logging.CRITICAL)
    frames = []
    for i in range(0, len(tickers), 40):
        chunk = tickers[i:i + 40]
        try:
            raw = yf.download(chunk, start=start, end=end, progress=False, auto_adjust=False,
                              group_by="ticker", threads=True, timeout=30)
        except Exception as e:
            print(f"  batch {i // 40} failed: {e}")
            continue
        for t in chunk:
            try:
                sub = raw[t].dropna(how="all")
            except (KeyError, TypeError):
                continue
            if sub.empty:
                continue
            df = sub.rename(columns={"Open": "open", "High": "high", "Low": "low", "Close": "close",
                                     "Adj Close": "adj_close", "Volume": "volume"})
            df = df[[c for c in ("open", "high", "low", "close", "adj_close", "volume") if c in df]]
            df = df.assign(ticker=t).rename_axis("date").reset_index()
            frames.append(df)
    if not frames:
        return pd.DataFrame()
    out = pd.concat(frames, ignore_index=True)
    out["date"] = pd.to_datetime(out["date"]).dt.tz_localize(None).dt.normalize()
    out["volume"] = out["volume"].astype("float64")
    return out.dropna(subset=["adj_close"])


def refresh_prices(path: Path, end: str) -> dict:
    old = pd.read_parquet(path)
    last = old["date"].max()
    start = (last - pd.Timedelta(days=WINDOW_DAYS)).date().isoformat()
    # Only tickers still trading near the end of the stored history.
    alive = old.groupby("ticker")["date"].max()
    tick = sorted(alive[alive >= last - pd.Timedelta(days=10)].index)
    new = _download(tick, start, end)
    df = splice(old, new)
    path.rename(path.with_suffix(".parquet.bak"))
    df.to_parquet(path, index=False)
    return {"file": path.name, "tickers_requested": len(tick),
            "tickers_got": int(new["ticker"].nunique()) if len(new) else 0,
            "old_end": str(last.date()), "new_end": str(df["date"].max().date())}


def refresh_splits(path: Path, tickers: list[str], end: str) -> int:
    import logging
    import yfinance as yf
    logging.getLogger("yfinance").setLevel(logging.CRITICAL)
    old = pd.read_parquet(path)
    start = (pd.Timestamp(end) - pd.Timedelta(days=120)).date().isoformat()
    rows = []
    for i in range(0, len(tickers), 40):
        chunk = tickers[i:i + 40]
        try:
            raw = yf.download(chunk, start=start, end=end, progress=False, auto_adjust=False,
                              actions=True, group_by="ticker", threads=True)
        except Exception:
            continue
        for t in chunk:
            try:
                sp = raw[t]["Stock Splits"]
            except (KeyError, TypeError):
                continue
            sp = sp[(sp.notna()) & (sp > 0) & (sp != 1.0)]
            rows += [{"ticker": t, "date": pd.Timestamp(d).tz_localize(None).normalize(),
                      "ratio": float(r)} for d, r in sp.items()]
    new = pd.DataFrame(rows, columns=["ticker", "date", "ratio"])
    df = (pd.concat([old, new]).drop_duplicates(["ticker", "date"], keep="first")
          .sort_values(["ticker", "date"]).reset_index(drop=True))
    df.to_parquet(path, index=False)
    return len(df) - len(old)


# ── SEC ────────────────────────────────────────────────────────────────────

def recent_filers(since: pd.Timestamp, until: pd.Timestamp, forms=FORMS) -> pd.DataFrame:
    """(cik, form, filed) for `forms` filed in [since, until] from EDGAR form.idx."""
    from src.data.http import get
    rows = []
    for q in pd.period_range(since.to_period("Q"), until.to_period("Q"), freq="Q"):
        url = f"https://www.sec.gov/Archives/edgar/full-index/{q.year}/QTR{q.quarter}/form.idx"
        try:
            txt = get(url, kind="sec", timeout=120, no_cache=True).text
        except Exception as e:
            print(f"  index {q} failed: {e}")
            continue
        body = txt.split("-" * 20, 1)[-1].splitlines()
        for ln in body:
            parts = ln.split()
            if len(parts) < 5 or parts[0] not in forms:
                continue
            # columns: form, company..., cik, date, file
            try:
                filed = pd.Timestamp(parts[-2]); cik = int(parts[-3])
            except Exception:
                continue
            rows.append((cik, parts[0], filed))
    df = pd.DataFrame(rows, columns=["cik", "form", "filed"])
    return df[(df["filed"] >= since) & (df["filed"] <= until)]


def invalidate_sec(today: pd.Timestamp) -> int:
    from src.data.sec_fundamentals import SEC_DIR
    files = {int(p.name[3:13]): p for p in SEC_DIR.glob("CIK*.json.gz")}
    if not files:
        return 0
    mt = {c: pd.Timestamp(datetime.fromtimestamp(p.stat().st_mtime).date()) for c, p in files.items()}
    since = min(mt.values()) - pd.Timedelta(days=1)
    rf = recent_filers(since, today)
    last = rf.groupby("cik")["filed"].max()
    n = 0
    for cik, filed in last.items():
        if cik in files and filed >= mt[cik] - pd.Timedelta(days=1):
            files[cik].unlink(missing_ok=True)
            n += 1
    return n


# ── orchestration ──────────────────────────────────────────────────────────

def backup_derived(stamp: str) -> list[str]:
    proc = ROOT / "data" / "processed"
    dest = proc / f"_pre_refresh_{stamp}"
    moved = []
    for n in DERIVED:
        p = proc / f"{n}.parquet"
        if p.exists():
            dest.mkdir(parents=True, exist_ok=True)
            shutil.move(str(p), dest / p.name)
            moved.append(p.name)
    return moved


def refresh_membership() -> dict:
    """Month-end index snapshots from Wikipedia revisions, all three indexes."""
    from src.data.universe import fetch_revision_index, build_membership
    out = {}
    for idx in ("sp500", "sp400", "sp600"):
        fetch_revision_index(force=True, index=idx)
        m = build_membership(force=True, index=idx)
        out[idx] = str(m["date"].max().date())
    return out


def run_steps(skip_sec: bool = False, skip_text: bool = False,
              membership: bool = False) -> None:
    """Runs in a process whose src.config already sees the new SAMPLE_END."""
    from src.config import SAMPLE_END, RAW, REFERENCE
    from src.logging_utils import get_logger
    log = get_logger("platform.refresh")
    end = SAMPLE_END
    today = pd.Timestamp(end) - pd.Timedelta(days=1)
    log.info("refresh to %s", end)

    if membership:
        log.info("membership snapshots through %s", refresh_membership())

    from src.data import macro
    macro.fetch_benchmarks(force=True)
    try:
        macro.fetch_factors(force=True)
    except Exception as e:
        log.warning("factors refresh failed (kept old): %s", e)

    for f in (RAW / "prices_daily.parquet", RAW / "prices_midsmall.parquet"):
        log.info("prices %s", refresh_prices(f, end))
    for sp, px in ((REFERENCE / "splits.parquet", RAW / "prices_daily.parquet"),
                   (REFERENCE / "splits_midsmall.parquet", RAW / "prices_midsmall.parquet")):
        p = pd.read_parquet(px, columns=["ticker", "date"])
        alive = p.groupby("ticker")["date"].max()
        tick = sorted(alive[alive >= alive.max() - pd.Timedelta(days=10)].index)
        log.info("splits %s: +%d events", sp.name, refresh_splits(sp, tick, end))

    if not skip_sec:
        n = invalidate_sec(today)
        log.info("sec: %d company caches invalidated (filed since cached)", n)
        from src.data import sec_fundamentals, sec_midsmall
        sec_fundamentals.build_facts(force=True)
        sec_midsmall.build_facts(force=True)

        # Filing metadata (10-K/10-Q/8-K): the HTTP cache never expires, so
        # re-fetch uncached for companies that filed since the stored list.
        from src.data import sec_filings
        meta = pd.read_parquet(sec_filings.FILINGS, columns=["filed"])
        since = meta["filed"].max() - pd.Timedelta(days=3)
        rf = recent_filers(since, today, forms=FORMS + ("8-K", "8-K/A"))
        ciks = {f"{int(c):010d}" for c in rf["cik"].unique()}
        log.info("filings meta: %d new rows from %d filers since %s",
                 sec_filings.update(ciks), len(ciks), since.date())

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log.info("derived caches moved: %s", backup_derived(stamp))

    from src.features import registry
    from src.features.engine import FeatureContext, compute_all
    from src.data.panel import build_base
    registry.load_all()
    build_base(force=True)
    compute_all(FeatureContext.build(), force=True, asset_class="us_equity_large")
    from src.validation.evaluate_midsmall import build_context
    compute_all(build_context(), force=True, asset_class="us_equity_midsmall")

    if not skip_text:
        try:
            from src.data import tenk_text
            tenk_text.fetch_all()
            tenk_text.build_similarity(force=True)
        except Exception as e:
            log.warning("10-K text refresh failed (watch signal stays stale): %s", e)
    log.info("refresh done")


def refresh(end: str | None = None, skip_sec: bool = False, skip_text: bool = False,
            membership: bool = False) -> None:
    end = end or (pd.Timestamp.today().normalize() + pd.Timedelta(days=1)).date().isoformat()
    END_FILE.parent.mkdir(parents=True, exist_ok=True)
    END_FILE.write_text(end + "\n")
    env = dict(os.environ, QR_SAMPLE_END=end)
    cmd = [sys.executable, "-m", "src.platform.refresh", "--run"]
    if skip_sec:
        cmd.append("--skip-sec")
    if skip_text:
        cmd.append("--skip-text")
    if membership:
        cmd.append("--membership")
    subprocess.run(cmd, check=True, cwd=ROOT, env=env)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--end")
    ap.add_argument("--skip-sec", action="store_true")
    ap.add_argument("--skip-text", action="store_true")
    ap.add_argument("--membership", action="store_true",
                    help="also rebuild index membership (run after a month ends)")
    a = ap.parse_args()
    if a.run:
        run_steps(a.skip_sec, a.skip_text, a.membership)
    else:
        refresh(a.end, a.skip_sec, a.skip_text, a.membership)
