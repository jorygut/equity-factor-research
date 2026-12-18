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

# Supported indices. The S&P 500 defaults are preserved byte-for-byte so every
# existing artefact and result continues to reproduce; 400 and 600 are added
# for the pre-registered out-of-sample confirmation test.
INDEX_PAGES = {
    "sp500": "List of S&P 500 companies",
    "sp400": "List of S&P 400 companies",
    "sp600": "List of S&P 600 companies",
}

# Expected constituent count per index, used to reject snapshots that parsed
# the WRONG TABLE. Early revisions of the S&P 600 page carry a 1,003-row table
# -- the combined S&P 1000 (MidCap 400 + SmallCap 600) -- which would otherwise
# enter the panel as if it were the SmallCap 600. An index named "S&P 600" has
# ~600 members by definition, so this is an objective structural check, not a
# tuning knob: the bounds come from the index definition and are blind to any
# outcome.
INDEX_SIZE = {"sp500": (470, 530), "sp400": (380, 420), "sp600": (570, 630)}
PAGE = INDEX_PAGES["sp500"]
REV_INDEX = REFERENCE / "wiki_revisions.parquet"
MEMBERSHIP = REFERENCE / "sp500_membership.parquet"


def _paths(index: str) -> tuple[str, "Path", "Path"]:
    """Page title and cache paths for an index key."""
    if index not in INDEX_PAGES:
        raise ValueError(f"unknown index {index!r}; expected one of {list(INDEX_PAGES)}")
    if index == "sp500":
        return PAGE, REV_INDEX, MEMBERSHIP
    return (INDEX_PAGES[index],
            REFERENCE / f"wiki_revisions_{index}.parquet",
            REFERENCE / f"{index}_membership.parquet")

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


def fetch_revision_index(force: bool = False, index: str = "sp500") -> pd.DataFrame:
    """Every revision of the page: revid + timestamp.

    Paginates newest-first and VERIFIES completeness before caching. The
    previous version silently stopped after ~500 revisions for the S&P 400/600
    pages -- their indices ended at 2026-02-16 while the pages had been edited
    through 2026-12-12 -- which made every membership snapshot after that date
    fall back to a stale revision. A truncated revision index is invisible
    downstream (it just looks like a quiet page), so the completeness check
    below is the guard rather than the pagination itself.
    """
    page, rev_path, _ = _paths(index)
    if rev_path.exists() and not force:
        return pd.read_parquet(rev_path)

    rows, cont, pages = [], None, 0
    while True:
        params = {"action": "query", "prop": "revisions", "titles": page,
                  "rvlimit": "500", "rvdir": "older", "rvprop": "ids|timestamp",
                  "format": "json", "formatversion": "2"}
        if cont:
            params["rvcontinue"] = cont
        # Bypass the HTTP cache: a stale continuation token silently truncates
        # the walk, which is exactly the failure this function is guarding.
        data = get(API, kind="wiki", params=params, no_cache=True).json()
        pg = data["query"]["pages"][0]
        batch = pg.get("revisions", [])
        rows.extend(batch)
        pages += 1
        cont = data.get("continue", {}).get("rvcontinue")
        if not cont or not batch:
            break
        if pages % 10 == 0:
            log.info("[%s] %d revisions fetched", index, len(rows))
        if pages > 200:                      # ~100k revisions; nothing here is close
            log.warning("[%s] pagination guard tripped at %d pages", index, pages)
            break

    df = pd.DataFrame(rows)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values("timestamp").drop_duplicates("revid").reset_index(drop=True)

    # Completeness check against the live newest revision.
    head = get(API, kind="wiki", no_cache=True, params={
        "action": "query", "prop": "revisions", "titles": page, "rvlimit": "1",
        "rvdir": "older", "rvprop": "timestamp", "format": "json",
        "formatversion": "2"}).json()["query"]["pages"][0]
    newest = pd.Timestamp(head["revisions"][0]["timestamp"])
    if df["timestamp"].max() < newest - pd.Timedelta(days=1):
        raise RuntimeError(
            f"[{index}] revision index truncated: have {df['timestamp'].max()}, "
            f"page newest is {newest}. Refusing to cache an incomplete history.")

    df.to_parquet(rev_path, index=False)
    log.info("revision index [%s]: %d revisions, %s to %s", index, len(df),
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
        if t.shape[0] < 50:                       # constituent table has ~400-600 rows
            continue
        t.columns = [" ".join(map(str, c)) if isinstance(c, tuple) else str(c) for c in t.columns]
        normed = [_norm(c) for c in t.columns]

        # Reject the "selected changes" table. On the S&P 400/600 pages it has
        # MORE rows than the constituents table (630 vs 400) and its "Added
        # Ticker" column matches the ticker substring search, so a naive
        # largest-table rule picks the wrong one and produces a membership
        # series built from index ADDITIONS rather than members.
        if any("added" in c for c in normed) and any("removed" in c for c in normed):
            continue

        tcol = _pick(list(t.columns), TICKER_COLS)
        if tcol is None:
            continue
        # Prefer an exact header match over a substring hit.
        exact = _norm(tcol) in TICKER_COLS
        score = (1 if exact else 0, t.shape[0])
        if best is None or score > best[2]:
            best = (t, tcol, score)
    if best is None:
        return None

    t, tcol = best[0], best[1]
    out = pd.DataFrame({"ticker": t[tcol].map(normalize_ticker)})
    for key, cands in (("name", NAME_COLS), ("sector", SECTOR_COLS),
                       ("sub_industry", SUBIND_COLS), ("cik", CIK_COLS)):
        c = _pick(list(t.columns), cands)
        out[key] = t[c].astype(str).str.strip() if c else pd.NA
    out = out.dropna(subset=["ticker"]).drop_duplicates("ticker")
    return out if len(out) >= 50 else None


def build_membership(force: bool = False, index: str = "sp500") -> pd.DataFrame:
    """Monthly PIT membership snapshots -> tidy (date, ticker, sector, ...)."""
    _, _, mem_path = _paths(index)
    if mem_path.exists() and not force:
        return pd.read_parquet(mem_path)

    revs = fetch_revision_index(index=index)
    month_ends = pd.date_range(SAMPLE_START, SAMPLE_END, freq="ME", tz="UTC")

    # Resume support: a long rate-limited crawl should never restart from zero.
    done: dict = {}
    if mem_path.exists():
        prev = pd.read_parquet(mem_path)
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
        lo, hi = INDEX_SIZE[index]
        if not (lo <= len(snap) <= hi):
            missing += 1
            log.warning("[%s] %s: parsed %d constituents, outside the expected "
                        "%d-%d for this index -- wrong table, skipping (revid=%s)",
                        index, me.date(), len(snap), lo, hi, revid)
            continue
        snap["date"] = me.tz_localize(None).normalize()
        snap["revid"] = revid
        frames.append(snap)
        if len(frames) % 12 == 0:
            log.info("%s -> %d names (%d months done)", me.date(), len(snap), len(frames))
            pd.concat(frames, ignore_index=True).to_parquet(mem_path, index=False)

    df = pd.concat(frames, ignore_index=True)
    df = df[["date", "ticker", "name", "sector", "sub_industry", "cik", "revid"]]
    df.to_parquet(mem_path, index=False)
    log.info("membership [%s]: %d rows, %d months, %d unique tickers, %d months missing",
             index, len(df), df["date"].nunique(), df["ticker"].nunique(), missing)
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
