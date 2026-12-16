"""
Point-in-time S&P 500 membership, reconstructed from Wikipedia page history.

Why this way: the usual retail shortcut is to take today's index constituents and
run them back through history. That silently deletes every company that was
dropped after underperforming or going bankrupt, and inflates backtest returns by
roughly 1-4%/yr depending on the period. Reading the page as it stood on each
historical date gives genuine as-of membership instead.

Known limitations (measured and reported, not hidden):
  - The page existed from 2005-09, but until 2007-04 it was a bulleted list of
    company *names* with no tickers. Mapping ~500 mostly-defunct 2006 company
    names to tickers is error-prone enough to do more harm than good, so the
    sample starts 2007-04. The GFC peak-to-trough is still fully covered.
  - Wikipedia lags real index changes by days to weeks. For monthly rebalancing
    at a 21-day horizon this is immaterial, and it errs toward *late* inclusion,
    which is conservative.
  - Some removed tickers have no downloadable price history (acquired, delisted).
    `coverage_report()` quantifies exactly how many, so the residual survivorship
    bias is a number in the write-up rather than an unknown.

Run: python -m src.data.universe
"""
from __future__ import annotations
import io, re, json
import pandas as pd
from src.config import REFERENCE, SAMPLE_START, SAMPLE_END
from src.data.http import get
from src.logging_utils import get_logger

log = get_logger("data.universe")

API = "https://en.wikipedia.org/w/api.php"
PAGE = "List of S&P 500 companies"
REV_INDEX = REFERENCE / "wiki_revisions.parquet"
MEMBERSHIP = REFERENCE / "sp500_membership.parquet"

# Column header spellings used by the page across its history.
TICKER_COLS = ["ticker symbol", "symbol", "ticker"]
NAME_COLS = ["security", "company", "company name"]
SECTOR_COLS = ["gics sector", "gics  sector", "sector"]
SUBIND_COLS = ["gics sub industry", "gics sub-industry", "sub industry"]
CIK_COLS = ["cik"]


def _norm(s: str) -> str:
    return re.sub(r"[^a-z ]", " ", str(s).lower()).replace("  ", " ").strip()


def _pick(cols: list[str], candidates: list[str]) -> str | None:
    normed = {_norm(c): c for c in cols}
    for cand in candidates:
        if cand in normed:
            return normed[cand]
    for cand in candidates:                      # substring fallback
        for n, orig in normed.items():
            if cand in n:
                return orig
    return None


def normalize_ticker(t: str) -> str | None:
    """Yahoo/Stooq-compatible ticker. Class shares use '-' (BRK.B -> BRK-B)."""
    if not isinstance(t, str):
        return None
    t = t.strip().upper()
    t = re.sub(r"\s*\(.*?\)\s*", "", t)          # strip footnote parens
    t = t.replace(".", "-").replace("_", "-")
    t = re.sub(r"[^A-Z0-9-]", "", t)
    if not t or len(t) > 8 or not re.match(r"^[A-Z]", t):
        return None
    return t


def fetch_revision_index(force: bool = False) -> pd.DataFrame:
    """All revisions of the page: revid + timestamp. Paginated, ~100 calls."""
    if REV_INDEX.exists() and not force:
        return pd.read_parquet(REV_INDEX)
    rows, cont = [], None
    while True:
        params = {"action": "query", "prop": "revisions", "titles": PAGE,
                  "rvlimit": "500", "rvdir": "newer", "rvprop": "ids|timestamp",
                  "format": "json", "formatversion": "2"}
        if cont:
            params["rvcontinue"] = cont
        data = get(API, kind="wiki", params=params).json()
        page = data["query"]["pages"][0]
        rows.extend(page.get("revisions", []))
        cont = data.get("continue", {}).get("rvcontinue")
        if not cont:
            break
        if len(rows) % 5000 < 500:
            log.info("revisions fetched: %d", len(rows))
    df = pd.DataFrame(rows)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values("timestamp").reset_index(drop=True)
    df.to_parquet(REV_INDEX, index=False)
    log.info("revision index: %d revisions, %s to %s", len(df),
             df["timestamp"].min().date(), df["timestamp"].max().date())
    return df


def parse_revision(revid: int) -> pd.DataFrame | None:
    """Extract the constituent table from one rendered revision."""
    try:
        html = get(API, kind="wiki", params={
            "action": "parse", "oldid": int(revid), "prop": "text",
            "format": "json", "formatversion": "2"}).json()["parse"]["text"]
    except Exception as e:
        log.warning("parse revid=%s failed: %s", revid, e)
        return None

    try:
        tables = pd.read_html(io.StringIO(html), flavor="bs4")
    except Exception:
        try:
            tables = pd.read_html(io.StringIO(html), flavor="html5lib")
        except Exception as e:
            log.warning("read_html revid=%s failed: %s", revid, e)
            return None

    best = None
    for t in tables:
        if t.shape[0] < 50:                       # constituent table has ~500 rows
            continue
        t.columns = [" ".join(map(str, c)) if isinstance(c, tuple) else str(c) for c in t.columns]
        tcol = _pick(list(t.columns), TICKER_COLS)
        if tcol is None:
            continue
        if best is None or t.shape[0] > best[0].shape[0]:
            best = (t, tcol)
    if best is None:
        return None

    t, tcol = best
    out = pd.DataFrame({"ticker": t[tcol].map(normalize_ticker)})
    for key, cands in (("name", NAME_COLS), ("sector", SECTOR_COLS),
                       ("sub_industry", SUBIND_COLS), ("cik", CIK_COLS)):
        c = _pick(list(t.columns), cands)
        out[key] = t[c].astype(str).str.strip() if c else pd.NA
    out = out.dropna(subset=["ticker"]).drop_duplicates("ticker")
    return out if len(out) >= 50 else None


def build_membership(force: bool = False) -> pd.DataFrame:
    """Monthly PIT membership snapshots -> tidy (date, ticker, sector, ...)."""
    if MEMBERSHIP.exists() and not force:
        return pd.read_parquet(MEMBERSHIP)

    revs = fetch_revision_index()
    month_ends = pd.date_range(SAMPLE_START, SAMPLE_END, freq="ME", tz="UTC")

    # Resume support: a long rate-limited crawl should never restart from zero.
    done: dict = {}
    if MEMBERSHIP.exists():
        prev = pd.read_parquet(MEMBERSHIP)
        done = {d: g for d, g in prev.groupby("date")}
        log.info("resuming: %d months already built", len(done))

    frames, missing = list(done.values()), 0
    for me in month_ends:
        key = me.tz_localize(None).normalize()
        if key in done:
            continue
        prior = revs[revs["timestamp"] <= me]
        if prior.empty:
            continue
        revid = int(prior.iloc[-1]["revid"])
        snap = parse_revision(revid)
        if snap is None:
            missing += 1
            log.warning("no table for %s (revid=%s)", me.date(), revid)
            continue
        snap["date"] = me.tz_localize(None).normalize()
        snap["revid"] = revid
        frames.append(snap)
        if len(frames) % 12 == 0:
            log.info("%s -> %d names (%d months done)", me.date(), len(snap), len(frames))
            pd.concat(frames, ignore_index=True).to_parquet(MEMBERSHIP, index=False)

    df = pd.concat(frames, ignore_index=True)
    df = df[["date", "ticker", "name", "sector", "sub_industry", "cik", "revid"]]
    df.to_parquet(MEMBERSHIP, index=False)
    log.info("membership: %d rows, %d months, %d unique tickers, %d months missing",
             len(df), df["date"].nunique(), df["ticker"].nunique(), missing)
    return df


def all_tickers() -> list[str]:
    """Every ticker that was ever an index member in the sample -- including
    those later removed. This list is what we attempt to download prices for."""
    return sorted(build_membership()["ticker"].unique())


def members_on(date) -> list[str]:
    df = build_membership()
    d = pd.Timestamp(date).normalize()
    prior = df[df["date"] <= d]
    if prior.empty:
        return []
    return sorted(prior[prior["date"] == prior["date"].max()]["ticker"].tolist())


if __name__ == "__main__":
    m = build_membership()
    print(m.groupby("date").size().describe())
    print("unique tickers ever:", m["ticker"].nunique())
