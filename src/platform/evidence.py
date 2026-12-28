"""The pre-registered book-construction tests (docs/PREREGISTRATION_platform.md)
and the evidence card the platform shows next to every recommendation.

  T1  long-only top quintile, active vs universe equal weight
      pass: NW t >= 2.0 on S&P 400 AND positive mean on S&P 500 and S&P 600
  T2  banded long-short vs plain quintile long-short
      adopt banding if net Sharpe >= plain on >= 2 of 3 universes
  T3  pooled S&P 1500 long-short (descriptive)
  +   long-only banded (reported, no decision)

Run: python -m src.platform.evidence
"""
from __future__ import annotations
import json
import numpy as np
import pandas as pd

from src.config import TABLES
from src.platform import books as B
from src.platform.data import Universe, load_all
from src.logging_utils import get_logger

log = get_logger("platform.evidence")

OUT_CSV = TABLES.parent / "tables_csv" / "platform_tests.csv"
OUT_SERIES = TABLES / "platform_book_returns.parquet"
OUT_JSON = TABLES / "platform_evidence.json"
T_PASS = 2.0


def book_series(u: Universe, kind: str) -> pd.DataFrame:
    h = u.history()
    w = B.BOOKS[kind](h.score)
    bench = B.universe_mean(h.score, h.y) if kind.endswith("long") else None
    return B.returns(w, h.y, benchmark=bench)


def pooled_ls(us: dict[str, Universe]) -> pd.DataFrame:
    ws, ys = [], []
    for u in us.values():
        h = u.history()
        ws.append(B.quintile_ls(h.score))
        ys.append(h.y)
    w = pd.concat(ws)
    w = w[~w.index.duplicated(keep="first")]
    y = pd.concat(ys)
    y = y[~y.index.duplicated(keep="first")]
    # Re-normalise: each name equal weight within its pooled leg.
    side = np.sign(w)
    n = side.groupby([w.index.get_level_values("date"), side]).transform("size")
    w = side / n
    return B.returns(w, y)


def run() -> tuple[pd.DataFrame, dict]:
    us = load_all()
    rows, series = [], []
    for name, u in us.items():
        for kind in B.BOOKS:
            r = book_series(u, kind)
            s = B.summary(r, "net")
            g = B.summary(r, "ret")
            rows.append({"universe": name, "book": kind, **s,
                         "gross_sharpe": g.get("sharpe"), "gross_t_nw": g.get("t_nw"),
                         "gross_ann": g.get("ann_return")})
            series.append(r.assign(universe=name, book=kind).reset_index())
        # Reported, no decision: what a long-only holder sees against the market.
        h = u.history()
        r = B.returns(B.quintile_long(h.score), h.y)
        s = B.summary(r, "net")
        rows.append({"universe": name, "book": "quintile_long_vs_market", **s})
        series.append(r.assign(universe=name, book="quintile_long_vs_market").reset_index())
    r = pooled_ls(us)
    rows.append({"universe": "sp1500_pooled", "book": "quintile_ls", **B.summary(r, "net"),
                 "gross_sharpe": B.summary(r, "ret").get("sharpe")})
    series.append(r.assign(universe="sp1500_pooled", book="quintile_ls").reset_index())

    df = pd.DataFrame(rows)
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_CSV, index=False)
    pd.concat(series, ignore_index=True).to_parquet(OUT_SERIES, index=False)
    dec = decide(df)
    OUT_JSON.write_text(json.dumps(dec, indent=2, default=str))
    return df, dec


def decide(df: pd.DataFrame) -> dict:
    def get(u, b, c):
        x = df[(df["universe"] == u) & (df["book"] == b)]
        return float(x[c].iloc[0]) if len(x) and pd.notna(x[c].iloc[0]) else np.nan

    t1 = {u: {"t_nw": get(u, "quintile_long", "t_nw"),
              "mean_month": get(u, "quintile_long", "mean_month")}
          for u in ("sp500", "sp400", "sp600")}
    t1_pass = bool(t1["sp400"]["t_nw"] >= T_PASS
                   and t1["sp500"]["mean_month"] > 0 and t1["sp600"]["mean_month"] > 0)
    t2 = {u: {"banded": get(u, "banded_ls", "sharpe"), "plain": get(u, "quintile_ls", "sharpe"),
              "turnover_banded": get(u, "banded_ls", "turnover"),
              "turnover_plain": get(u, "quintile_ls", "turnover")}
          for u in ("sp500", "sp400", "sp600")}
    wins = sum(1 for v in t2.values() if v["banded"] >= v["plain"])
    return {"T1_long_only": {"by_universe": t1, "pass": t1_pass},
            "T2_banding": {"by_universe": t2, "wins": wins, "adopt": wins >= 2},
            "T3_pooled": {"sharpe": get("sp1500_pooled", "quintile_ls", "sharpe"),
                          "t_nw": get("sp1500_pooled", "quintile_ls", "t_nw")}}


if __name__ == "__main__":
    df, dec = run()
    cols = ["universe", "book", "n_periods", "ann_return", "ann_vol", "sharpe", "t_nw",
            "max_dd", "hit_rate", "turnover", "gross_sharpe"]
    pd.set_option("display.width", 200)
    print(df[cols].to_string(index=False, float_format=lambda v: f"{v:8.3f}"))
    print(json.dumps(dec, indent=2, default=str))
