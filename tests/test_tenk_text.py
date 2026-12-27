"""10-K text parsing and the Lazy Prices point-in-time rule."""
from collections import Counter
import numpy as np
import pandas as pd

from src.data import tenk_text as T
from src.features import text_features as X


def test_to_text_strips_hidden_xbrl_and_tags():
    html = ("<html><ix:header><ix:hidden>secretxbrl</ix:hidden></ix:header>"
            "<style>.a{}</style><p>Revenue&nbsp;grew</p></html>")
    t = T.to_text(html)
    assert "secretxbrl" not in t and "Revenue" in t and "grew" in t


def test_risk_factors_skips_table_of_contents():
    text = ("Table of contents Item 1A. Risk Factors 12 Item 1B. Unresolved 20 Item 2. Properties 21 "
            "Item 1. Business we make widgets. "
            "Item 1A. Risk Factors competition could hurt us and rates may rise and more risk words here "
            "Item 1B. Unresolved Staff Comments none Item 2. Properties offices")
    rf = T.risk_factors(text)
    assert "competition" in rf and "widgets" not in rf and "Unresolved Staff" not in rf


def test_risk_factors_missing():
    assert T.risk_factors("no such section here at all") is None


def test_cosine():
    a = Counter({"risk": 2, "rate": 1})
    assert abs(T.cosine(a, a) - 1) < 1e-12
    assert T.cosine(a, Counter({"widget": 3})) == 0
    assert np.isnan(T.cosine(a, Counter()))


def test_asof_strictly_before_and_expires():
    sim = pd.DataFrame({"ticker": ["A", "A"], "filed": pd.to_datetime(["2015-02-27", "2016-02-26"]),
                        "cos_all": [0.9, 0.5]})
    rebal = pd.DatetimeIndex(["2015-02-27", "2015-03-31", "2016-02-29", "2017-03-31", "2017-04-28"])
    s = X.asof(rebal, sim, "cos_all")
    assert (pd.Timestamp("2015-02-27"), "A") not in s.index          # filed that day: not yet
    assert s[(pd.Timestamp("2015-03-31"), "A")] == 0.9
    assert s[(pd.Timestamp("2016-02-29"), "A")] == 0.5
    assert s[(pd.Timestamp("2017-03-31"), "A")] == 0.5                # 399 days old
    assert (pd.Timestamp("2017-04-28"), "A") not in s.index          # > 400 days: expired


def test_peer_asof_quarter_and_min_peers():
    from src.features import text_peer_features as TP
    rebal = pd.DatetimeIndex(["2019-03-29", "2019-04-30"])
    aq = TP.asof_quarter(rebal, pd.DatetimeIndex(["2018-12-31", "2019-03-31"]))
    # 2019-03-29 is before the 2019-03-31 quarter end: must use 2018-12-31
    assert aq.tolist() == [pd.Timestamp("2018-12-31"), pd.Timestamp("2019-03-31")]

    class Ctx:
        _cache = {}
    ctx = Ctx()
    ctx.rebal = pd.DatetimeIndex(["2019-04-30"])
    ctx.px = pd.DataFrame(columns=["A", "B"] + [f"P{i}" for i in range(12)])
    peers = [("A", f"P{i}", i + 1) for i in range(12)] + [("B", f"P{i}", i + 1) for i in range(4)]
    ctx._cache[("tenk", "peers")] = pd.DataFrame(peers, columns=["ticker", "peer", "rank"]).assign(
        asof=pd.Timestamp("2019-03-31"), sim=0.5)
    r = pd.DataFrame([[np.nan, np.nan] + list(range(12))], index=ctx.rebal,
                     columns=["A", "B"] + [f"P{i}" for i in range(12)], dtype=float)
    s = TP.peer_mean(ctx, r)
    assert s[(pd.Timestamp("2019-04-30"), "A")] == np.mean(range(10))   # first 10 ranked peers
    assert (pd.Timestamp("2019-04-30"), "B") not in s.index             # only 4 peers: missing
