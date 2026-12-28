"""Self-contained HTML dashboard for one recommendation date.

All data is embedded as JSON; the page recomputes dollars and share counts
client-side when the AUM or book mode changes, using the same rule as
recommend.py (equal weight within each leg, floor to whole shares).
"""
from __future__ import annotations
import json
import math
from pathlib import Path
import numpy as np
import pandas as pd

TEMPLATE = Path(__file__).with_name("dashboard.html")


def _clean(v):
    if isinstance(v, (float, np.floating)):
        return None if not math.isfinite(float(v)) else round(float(v), 6)
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.bool_,)):
        return bool(v)
    if isinstance(v, pd.Timestamp):
        return v.date().isoformat()
    return v


def _records(df: pd.DataFrame, cols: list[str]) -> list[dict]:
    d = df.reset_index()
    cols = [c for c in cols if c in d.columns]
    return [{k: _clean(v) for k, v in r.items()} for r in d[cols].to_dict("records")]


def payload(rec_ls, ev: dict, meta: dict) -> dict:
    """rec_ls: the long-short Recommendation (its long leg IS the long-only book)."""
    pos = rec_ls.positions.copy()
    pos["nsi_pct_chg"] = np.expm1(pos["net_share_issuance"])
    pos["dil_pct_chg"] = np.expm1(pos["nsi_diluted"])
    cols = ["ticker", "company", "universe", "sector", "side", "status", "close", "adv20",
            "score_pct", "nsi_pct_chg", "dil_pct_chg", "share_conflict",
            "deferred_revenue_growth", "beta_252", "vol_252", "size_log_mcap",
            "tenk_rf_cosine_sim", "rpo_growth", "dps_growth", "why"]
    tr = rec_ls.trades.copy()
    tcols = ["ticker", "company", "universe", "sector", "action", "close", "score_pct"]
    # ev: {universe-subset key: {mode: config_evidence dict}}
    series, stats = {}, {}
    for key, modes in ev.items():
        series[key], stats[key] = {}, {}
        for mode, e in modes.items():
            s = e["series"]
            series[key][mode] = {"dates": [d.date().isoformat() for d in s.index],
                                 "curve": [round(float(v), 5) for v in s["curve"]],
                                 "dd": [round(float(v), 5) for v in s["drawdown"]]}
            stats[key][mode] = {k: ({kk: _clean(vv) for kk, vv in v.items()} if isinstance(v, dict)
                                    else _clean(v)) for k, v in e.items()
                                if k not in ("series", "universes")}
    return {"as_of": rec_ls.as_of.date().isoformat(),
            "prev": rec_ls.prev_date.date().isoformat() if rec_ls.prev_date is not None else None,
            "positions": _records(pos, cols), "trades": _records(tr[tr["action"] != "HOLD"], tcols),
            "series": series, "stats": stats,
            "meta": {k: (v if k != "robustness" else
                         {m: [{kk: _clean(vv) for kk, vv in r.items()} for r in rows]
                          for m, rows in v.items()}) for k, v in meta.items()}}


def render(data: dict, out: Path, external: bool = False) -> Path:
    """Write the dashboard. external=True writes data.json beside index.html
    (for hosting); the default embeds the data so the file opens offline."""
    html = TEMPLATE.read_text()
    blob = json.dumps(data, separators=(",", ":"), allow_nan=False)
    out.parent.mkdir(parents=True, exist_ok=True)
    if external:
        (out.parent / "data.json").write_text(blob)
        html = html.replace("__DATA__", "EXTERNAL")
    else:
        html = html.replace("__DATA__", blob.replace("</", "<\\/"))   # never close the script tag
    out.write_text(html)
    return out
