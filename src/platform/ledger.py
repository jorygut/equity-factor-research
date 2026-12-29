"""Append-only record of every book the platform issued, and how it did.

Books are written to results/platform/books/<as_of>.csv (tracked in git, so
the record cannot be quietly rewritten). Once a book's forward 21-day labels
exist, `realised()` scores it with the same leg-mean convention as the
backtest and `report()` sets the result against the band it would have to
escape to mean anything (see src/models/paper_track.py for why a year of
forward data confirms nothing).
"""
from __future__ import annotations
import numpy as np
import pandas as pd

from src.config import ROOT
from src.models.paper_track import sharpe_se, months_to_significance

BOOKS_DIR = ROOT / "results" / "platform" / "books"


def record(rec) -> tuple[str, bool]:
    """Write the long-short book (its long leg is the long-only book). Idempotent."""
    BOOKS_DIR.mkdir(parents=True, exist_ok=True)
    path = BOOKS_DIR / f"{rec.as_of.date().isoformat()}.csv"
    if path.exists():
        return str(path), False
    p = rec.positions[["universe", "side", "weight", "score_pct", "close"]].copy()
    p.reset_index().to_csv(path, index=False, float_format="%.6g")
    return str(path), True


def record_top100(rec) -> tuple[str, bool]:
    """T6 book (amendment 5), kept in its own folder so `realised` reads only the default book."""
    d = BOOKS_DIR / "top100"
    d.mkdir(parents=True, exist_ok=True)
    path = d / f"{rec.as_of.date().isoformat()}.csv"
    if path.exists():
        return str(path), False
    rec.positions[["universe", "side", "weight", "score_pct", "close"]].reset_index().to_csv(
        path, index=False, float_format="%.6g")
    return str(path), True


def record_challenger(rec, folder: str) -> tuple[str, bool]:
    """Forward-only ML challenger book (ML round 1, amendment A). Idempotent."""
    d = BOOKS_DIR / folder
    d.mkdir(parents=True, exist_ok=True)
    path = d / f"{rec.as_of.date().isoformat()}.csv"
    if path.exists():
        return str(path), False
    rec.positions[["universe", "side", "weight", "score_pct", "close"]].reset_index().to_csv(
        path, index=False, float_format="%.6g")
    return str(path), True


def realised(us: dict) -> pd.DataFrame:
    y = pd.concat([u.y for u in us.values()])
    y = y[~y.index.duplicated(keep="first")].dropna()
    rows = []
    for f in sorted(BOOKS_DIR.glob("*.csv")):
        d = pd.Timestamp(f.stem)
        b = pd.read_csv(f)
        b["y"] = [y.get((d, t), np.nan) for t in b["ticker"]]
        if b["y"].notna().sum() < 10:
            continue
        lo = b.loc[(b.side == "long") & b.y.notna(), "y"].mean()
        sh = b.loc[(b.side == "short") & b.y.notna(), "y"].mean()
        rows.append({"as_of": d, "long_only_vs_mkt": lo, "long_short": lo - sh,
                     "n_labelled": int(b["y"].notna().sum())})
    return pd.DataFrame(rows)


def forward(us: dict, horizon: int = 21) -> list[dict]:
    """Every issued book with the date its first result is due and, once its
    forward labels exist, its realised result measured as in the backtest:
    long-only books against the equal-weighted mean of all scored names,
    the long-short book as long leg minus short leg."""
    from src.platform import books as B
    y = pd.concat([u.y for u in us.values()]); y = y[~y.index.duplicated(keep="first")]
    sc = pd.concat([u.score for u in us.values()]); sc = sc[~sc.index.duplicated(keep="first")]
    bench = B.universe_mean(sc, y)
    rows = []
    for book, folder in (("default", BOOKS_DIR), ("top100", BOOKS_DIR / "top100"),
                         ("ml_challenger", BOOKS_DIR / "challenger_m4")):
        for f in sorted(folder.glob("*.csv")):
            d = pd.Timestamp(f.stem)
            b = pd.read_csv(f)
            b["y"] = [y.get((d, t), np.nan) for t in b["ticker"]]
            lab = b[b["y"].notna()]
            r = {"book": book, "as_of": d.date().isoformat(),
                 "due": (d + pd.offsets.BDay(horizon + 1)).date().isoformat(),
                 "n_long": int((b.side == "long").sum()), "n_short": int((b.side == "short").sum()),
                 "labelled": int(len(lab))}
            if len(lab) >= 10 and pd.notna(bench.get(d, np.nan)):
                lo = lab.loc[lab.side == "long", "y"].mean()
                r["long_only_active"] = float(lo - bench[d])
                if book in ("default", "ml_challenger") and (lab.side == "short").any():
                    r["long_short"] = float(lo - lab.loc[lab.side == "short", "y"].mean())
            rows.append(r)
    return rows


def report(us: dict, sharpe: float, break_12m: float | None = None) -> str:
    r = realised(us)
    L = [f"Issued books: {len(list(BOOKS_DIR.glob('*.csv')))}; with realised returns: {len(r)}"]
    if len(r):
        x = r["long_short"]
        if break_12m is not None and len(x) >= 12:
            last12 = float((1 + x.iloc[-12:]).prod() - 1)
            L.append(f"last 12 months {last12:+.1%} vs break threshold {break_12m:+.1%}: "
                     + ("BREAK" if last12 < break_12m else "within the backtest's range"))
        L.append(f"realised long-short, mean per month {x.mean():+.2%} over {len(x)} months")
        se = sharpe_se(sharpe, len(x))
        L.append(f"band any {len(x)}-month Sharpe must escape to be a break: "
                 f"below {sharpe - 1.96 * se:+.2f}")
    L.append(f"months to separate Sharpe {sharpe:.2f} from zero at t=2: "
             f"{months_to_significance(sharpe):.0f}")
    return "\n".join(L)
