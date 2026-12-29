"""Trade recommendation platform: book construction, returns, trades, report."""
import json
import numpy as np
import pandas as pd
import pytest

from src.platform import books as B
from src.platform.data import Universe, CHECK_TOL


def _scores(n_dates=4, n=100, seed=0, drift=None):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2020-01-31", periods=n_dates, freq="ME")
    tick = [f"T{i:03d}" for i in range(n)]
    base = rng.normal(size=n)
    rows = {}
    for k, d in enumerate(dates):
        s = base + (drift[k] if drift is not None else rng.normal(scale=0.3, size=n))
        rows[d] = pd.Series(s, index=tick)
    out = pd.concat(rows, names=["date", "ticker"])
    return out


def test_quintile_book_legs_sum_and_size():
    s = _scores()
    w = B.quintile_ls(s)
    for d, g in w.groupby(level="date"):
        assert g[g > 0].sum() == pytest.approx(1.0)
        assert g[g < 0].sum() == pytest.approx(-1.0)
        assert (g > 0).sum() == 20 and (g < 0).sum() == 20
    lo = B.quintile_long(s)
    assert (lo > 0).all() and lo.groupby(level="date").sum().round(9).eq(1).all()


def test_thin_dates_get_no_book():
    s = _scores(n=40)
    assert B.quintile_ls(s).empty and B.banded_ls(s).empty


def test_banding_holds_until_exit_threshold():
    n = 100
    dates = pd.date_range("2020-01-31", periods=3, freq="ME")
    tick = [f"T{i:03d}" for i in range(n)]
    v0 = pd.Series(np.arange(n, dtype=float), index=tick)     # T099 best
    v1 = v0.copy(); v1["T099"] = 65.0                          # falls to ~66th pct: kept
    v2 = v0.copy(); v2["T099"] = 50.0                          # falls to ~51st pct: dropped
    s = pd.concat({dates[0]: v0, dates[1]: v1, dates[2]: v2}, names=["date", "ticker"])
    w = B.banded_long(s)
    held = lambda d: set(w.xs(d, level="date").index)
    assert "T099" in held(dates[0])
    assert "T099" in held(dates[1])
    assert "T099" not in held(dates[2])
    # a name that never reached the top 20% never enters on the band alone
    assert "T070" not in held(dates[0])


def test_book_at_date_never_depends_on_later_scores():
    s1 = _scores(n_dates=6, seed=1)
    s2 = s1.copy()
    last = s2.index.get_level_values("date").max()
    s2.loc[last] = np.random.default_rng(9).normal(size=(s2.loc[last].shape[0],))
    for f in (B.quintile_ls, B.banded_ls):
        a, b = f(s1), f(s2)
        early = a.index.get_level_values("date") < last
        pd.testing.assert_series_equal(a[early], b[b.index.get_level_values("date") < last])


def test_returns_leg_means_turnover_and_benchmark():
    d = pd.Timestamp("2020-01-31")
    idx = pd.MultiIndex.from_tuples([(d, "A"), (d, "B"), (d, "C")], names=["date", "ticker"])
    w = pd.Series([0.5, 0.5, -1.0], index=idx)
    y = pd.Series([0.02, np.nan, -0.01], index=idx)          # B unlabelled: dropped from leg mean
    r = B.returns(w, y, cost_bps=10)
    assert r.loc[d, "ret"] == pytest.approx(0.02 - (-0.01))
    assert r.loc[d, "turnover"] == pytest.approx(2.0)
    assert r.loc[d, "net"] == pytest.approx(0.03 - 2.0 * 10 / 1e4)
    bench = pd.Series([0.005], index=[d])
    r2 = B.returns(w[w > 0], y, benchmark=bench)
    assert r2.loc[d, "ret"] == pytest.approx(0.02 - 0.005)


def _universe(name, s, y=None, last_live=True):
    p = pd.DataFrame({"score_raw": s, "score_checked": s, "score_cash": s})
    p["y"] = y if y is not None else 0.0
    dates = p.index.get_level_values("date")
    p["hist"] = True
    p["live"] = dates == dates.max() if last_live else False
    for c in ("net_share_issuance", "deferred_revenue_growth", "nsi_diluted", "beta_252",
              "vol_252", "size_log_mcap", "tenk_rf_cosine_sim"):
        p[c] = 0.0
    p["share_conflict"] = False
    p["close"], p["adv20"], p["sector"], p["company"] = 10.0, 1e7, "X", "Co"
    return Universe(name, p)


def test_recommend_trades_and_dollars():
    from src.platform.recommend import recommend
    n = 100
    dates = pd.date_range("2020-01-31", periods=2, freq="ME")
    tick = [f"T{i:03d}" for i in range(n)]
    v0 = pd.Series(np.arange(n, dtype=float), index=tick)
    v1 = v0.copy(); v1["T099"] = 10.0; v1["T010"] = 1000.0    # T099 sold, T010 bought
    s = pd.concat({dates[0]: v0, dates[1]: v1}, names=["date", "ticker"])
    rec = recommend({"sp400": _universe("sp400", s)}, mode="long_only", aum=10_000)
    t = rec.trades["action"]
    assert t["T099"] == "SELL" and t["T010"] == "BUY"
    pos = rec.positions
    assert (pos["side"] == "long").all()
    assert pos["dollars"].sum() == pytest.approx(10_000)
    assert pos.loc["T010", "shares"] == pytest.approx(pos.loc["T010", "dollars"] / 10.0)
    assert pos.loc["T010", "status"] == "NEW"
    rec2 = recommend({"sp400": _universe("sp400", s)}, mode="long_short", aum=10_000)
    assert rec2.positions["weight"].sum() == pytest.approx(0.0, abs=1e-12)
    # T099 went from the long leg straight to the bottom fifth
    assert rec2.trades.loc["T099", "action"] == "SELL+SHORT"


def test_reason_reports_conflicts_instead_of_fake_buyback():
    from src.platform.recommend import _reason
    r = {"net_share_issuance": np.log(0.6), "nsi_diluted": 0.0, "share_conflict": True,
         "deferred_revenue_growth": 0.05}
    txt = _reason(r)
    assert "conflict" in txt and "bought back" not in txt and "deferred revenue +5.0%" in txt
    r["share_conflict"] = False
    assert "bought back" in _reason(r)


def test_share_check_masks_only_disagreeing_names():
    from src.platform.data import _assemble
    d = pd.Timestamp("2020-01-31")
    tick = [f"T{i:03d}" for i in range(60)]
    idx = pd.MultiIndex.from_product([[d], tick], names=["date", "ticker"])
    nsi = pd.Series(np.linspace(-0.2, 0.2, 60), index=idx)
    feats = pd.DataFrame({"net_share_issuance": nsi, "deferred_revenue_growth": np.nan}, index=idx)
    dil = nsi.copy()
    dil.iloc[0] = nsi.iloc[0] + CHECK_TOL + 0.01             # disagrees
    dil.iloc[1] = nsi.iloc[1] + CHECK_TOL - 0.01             # within tolerance
    dil = dil.drop(idx[2])                                    # no diluted reading
    meta = pd.DataFrame(index=idx)
    u = _assemble("sp400", feats, pd.Series(0.0, index=idx), meta, idx, idx[:0], set(), dil)
    p = u.panel
    assert bool(p["share_conflict"].iloc[0]) and not p["share_conflict"].iloc[1:].any()
    assert np.isnan(p["score_checked"].iloc[0]) and not np.isnan(p["score_raw"].iloc[0])
    assert p["score_checked"].iloc[1:].notna().all()


def test_decide_rules():
    from src.platform.evidence import decide
    rows = []
    for u, t, m, bs, ps in (("sp500", 0.5, 0.001, 0.9, 0.8), ("sp400", 2.1, 0.002, 0.7, 0.8),
                            ("sp600", 1.0, 0.001, 1.1, 1.0)):
        rows += [{"universe": u, "book": "quintile_long", "t_nw": t, "mean_month": m},
                 {"universe": u, "book": "banded_ls", "sharpe": bs, "turnover": 0.2},
                 {"universe": u, "book": "quintile_ls", "sharpe": ps, "turnover": 0.4}]
    rows.append({"universe": "sp1500_pooled", "book": "quintile_ls", "sharpe": 1.0, "t_nw": 4.0})
    dec = decide(pd.DataFrame(rows))
    assert dec["T1_long_only"]["pass"] is True
    assert dec["T2_banding"]["wins"] == 2 and dec["T2_banding"]["adopt"] is True
    rows[3]["t_nw"] = 1.99                                     # S&P 400 just short
    assert decide(pd.DataFrame(rows))["T1_long_only"]["pass"] is False


def test_render_escapes_script_close_and_rejects_nan(tmp_path):
    from src.platform.report import render, _clean
    assert _clean(float("nan")) is None and _clean(np.float32(1.5)) == 1.5
    out = render({"x": "</script><b>"}, tmp_path / "d.html")
    html = out.read_text()
    assert "</script><b>" not in html and "__DATA__" not in html
    with pytest.raises(ValueError):
        render({"x": float("nan")}, tmp_path / "e.html")


def _bars(t, dates, adj, close):
    return pd.DataFrame({"date": pd.DatetimeIndex(dates), "ticker": t, "open": close, "high": close,
                         "low": close, "close": close, "adj_close": adj, "volume": 100.0})


def test_splice_rescales_history_and_keeps_dead_tickers():
    from src.platform.refresh import splice
    d = pd.bdate_range("2026-12-01", periods=10)
    old = pd.concat([_bars("A", d[:8], np.linspace(10, 17, 8), np.linspace(20, 34, 8)),
                     _bars("DEAD", d[:5], 5.0, 5.0)])
    # New download: a 2:1 split after the last stored bar halves Yahoo's whole
    # close history, and a dividend shifts the adjusted series by 1%.
    new = _bars("A", d[5:], np.linspace(15, 19, 5) * 0.99, np.linspace(30, 38, 5) / 2)
    out = splice(old, new)
    a = out[out.ticker == "A"].set_index("date")
    assert len(a) == 10 and a.index.is_unique
    r = a["adj_close"].pct_change().dropna()
    assert r.abs().max() < 0.12                              # no fake jump at the splice
    assert a.loc[d[0], "close"] == pytest.approx(10.0)       # old history split-adjusted
    assert a.loc[d[0], "volume"] == pytest.approx(200.0)
    assert len(out[out.ticker == "DEAD"]) == 5               # not dropped


def test_issuance_filing_window_is_strictly_before_and_zero_filled():
    from src.data.issuance_filings import window_counts
    f = pd.DataFrame({"ticker": ["A", "A", "A"], "form": ["S-8", "S-8", "424B5"],
                      "filed": pd.to_datetime(["2020-01-31", "2020-06-15", "2020-03-01"])})
    rebal = pd.DatetimeIndex(["2020-01-31", "2020-02-28", "2021-02-26", "2021-06-10"])
    w = window_counts(rebal, f, {"S-8"}, ["A", "B"], days=365)
    assert w.loc["2020-01-31", "A"] == 0          # filed ON the date: not yet usable
    assert w.loc["2020-02-28", "A"] == 1
    assert w.loc["2021-02-26", "A"] == 1          # Jan 2020 filing aged out (>365d)
    assert w.loc["2021-06-10", "A"] == 1          # June 2020 still inside
    assert (w["B"] == 0).all()                    # non-filer is zero, not missing
    ever = window_counts(rebal, f, {"S-8"}, ["A"], days=None)
    assert ever.loc["2021-06-10", "A"] == 2


def test_cap_weight_legs_and_weighted_returns():
    d = pd.Timestamp("2020-01-31")
    idx = pd.MultiIndex.from_tuples([(d, "A"), (d, "B"), (d, "C")], names=["date", "ticker"])
    w = pd.Series([0.5, 0.5, -1.0], index=idx)
    m = pd.Series([3.0, 1.0, 5.0], index=idx)
    cw = B.cap_weight(w, m)
    assert cw[(d, "A")] == pytest.approx(0.75) and cw[(d, "B")] == pytest.approx(0.25)
    assert cw[(d, "C")] == pytest.approx(-1.0)
    y = pd.Series([0.04, 0.0, 0.01], index=idx)
    r = B.returns(cw, y, cost_bps=0)
    assert r.loc[d, "ret"] == pytest.approx(0.75 * 0.04 - 0.01)
    bench = B.universe_mean_vw(pd.Series(1.0, index=idx), y, m)
    assert bench.empty                                   # fewer than MIN_NAMES names


def test_impact_cost_square_root():
    from src.platform.evidence import trade_frame, impact_cost
    d = pd.to_datetime(["2020-01-31", "2020-02-28"])
    idx = pd.MultiIndex.from_tuples([(d[0], "A"), (d[1], "B")], names=["date", "ticker"])
    W = pd.DataFrame({"weight": [1.0, 1.0], "universe": ["sp500", "sp600"]}, index=idx)
    pidx = pd.MultiIndex.from_product([d, ["A", "B"]], names=["date", "ticker"])
    panel = pd.DataFrame({"adv20": 1e8, "vol_252": np.sqrt(252) * 0.01}, index=pidx)
    tf = trade_frame(W, panel)
    # date 1: buy A (dw 1); date 2: sell A (dw 1, carried sp500) and buy B (dw 1, sp600)
    assert tf.loc[d[0]]["dw"].tolist() == [1.0]
    assert sorted(tf.loc[d[1]]["dw"].tolist()) == [1.0, 1.0]
    c0, _ = impact_cost(tf, 1e6, spread_only=True)
    assert c0.loc[d[0]] == pytest.approx(2e-4) and c0.loc[d[1]] == pytest.approx(8e-4)
    c, p95 = impact_cost(tf, 1e6)
    # impact = 1.0 * 1% * sqrt(1e6 / 1e8) = 10 bps per name traded
    assert c.loc[d[0]] == pytest.approx(2e-4 + 1e-3)
    assert c.loc[d[1]] == pytest.approx(8e-4 + 2e-3)
    assert p95.loc[d[0]] == pytest.approx(0.01)


def test_topn_long_banding():
    d = pd.to_datetime(["2020-01-31", "2020-02-28"])
    names = [f"T{i:02d}" for i in range(60)]
    s1 = pd.Series(np.linspace(1, 0, 60), index=names)          # T00 best
    s2 = s1.copy(); s2["T00"] = s1["T05"] - 1e-9                    # T00 drops to rank 7 (<= 2N)
    s2["T01"] = 0.0                                                 # T01 drops out of the top 2N
    pct = pd.concat({d[0]: s1, d[1]: s2}, names=["date", "ticker"])
    w = B.topn_long(pct, 3)
    first = set(w.loc[d[0]].index); second = set(w.loc[d[1]].index)
    assert first == {"T00", "T01", "T02"}
    assert second == {"T00", "T02", "T03"} and len(second) == 3
    assert w.loc[d[1]].sum() == pytest.approx(1.0)


def test_cash_conflict_rule():
    from src.platform.data import cash_conflict
    nsi = pd.Series(np.log([0.80, 0.80, 0.80, 0.97, 1.10]))
    by = pd.Series([0.20, 0.03, np.nan, 0.0, 0.0])
    # 20% shrink fully paid; 20% shrink with 3% cash; cash unreported; 3% shrink; issuer
    assert cash_conflict(nsi, by).tolist() == [False, True, False, False, False]


def test_parse_form_idx_fixed_width_forms():
    from src.platform.deals import parse_form_idx
    hdr = "Form Type   Company Name   CIK   Date Filed  File Name\n" + "-" * 40 + "\n"
    rows = ["SC 14D9          AYTU BIOPHARMA, INC        1385818     2026-11-20  edgar/data/x.txt",
            "DEFM14A          ADT Inc.                   1703056     2026-12-02  edgar/data/y.txt",
            "DEF 14A          Some Co                    1111111     2026-12-02  edgar/data/z.txt",
            "SC TO-T          Bidder Corp                2222222     2026-12-03  edgar/data/w.txt"]
    df = parse_form_idx(hdr + "\n".join(rows))
    assert df["form"].tolist() == ["SC 14D9", "DEFM14A"]
    assert df["cik"].tolist() == [1385818, 1703056]
    assert df["filed"].iloc[0] == pd.Timestamp("2026-11-20")


def test_long_only_trades_maps_side_flips():
    from src.platform.__main__ import long_only_trades
    t = pd.DataFrame({"action": ["BUY", "SHORT", "COVER+BUY", "SELL+SHORT", "COVER", "SELL", "HOLD"]},
                     index=list("ABCDEFG"))
    out = long_only_trades(t)
    assert out["action"].to_dict() == {"A": "BUY", "C": "BUY", "D": "SELL", "F": "SELL"}


def test_ledger_forward_scores_against_universe_mean(tmp_path, monkeypatch):
    from src.platform import ledger
    monkeypatch.setattr(ledger, "BOOKS_DIR", tmp_path)
    d = pd.Timestamp("2020-01-31")
    tick = [f"T{i:02d}" for i in range(60)]
    idx = pd.MultiIndex.from_product([[d], tick], names=["date", "ticker"])
    y = pd.Series(np.arange(60) / 1000.0, index=idx)           # universe mean 0.0295
    panel = pd.DataFrame({"score_raw": 1.0, "score_checked": 1.0, "score_cash": 1.0, "y": y})
    u = Universe("sp500", panel)
    pd.DataFrame({"ticker": [f"T{i:02d}" for i in list(range(50, 60)) + list(range(10))],
                  "side": ["long"] * 10 + ["short"] * 10, "universe": "sp500",
                  "weight": [.1] * 10 + [-.1] * 10, "score_pct": 1, "close": 1}
                 ).to_csv(tmp_path / "2020-01-31.csv", index=False)
    pd.DataFrame({"ticker": [f"T{i:02d}" for i in range(50, 60)], "side": "long", "universe": "sp500",
                  "weight": .1, "score_pct": 1, "close": 1}).to_csv(tmp_path / "2020-02-28.csv", index=False)
    rows = ledger.forward({"sp500": u})
    r = rows[0]
    assert r["long_only_active"] == pytest.approx(0.0545 - 0.0295)
    assert r["long_short"] == pytest.approx(0.0545 - 0.0045)
    assert "long_only_active" not in rows[1] and rows[1]["due"] > rows[1]["as_of"]   # no labels yet


def test_ftd_window_end_is_mid_previous_month():
    """FTD features may only use settlement dates up to the 15th of the month
    before the rebalance (SEC posts each half-month file weeks after it ends)."""
    import pandas as pd
    from src.features.ftd_features import _ends
    e = _ends(pd.DatetimeIndex(["2020-01-31", "2020-03-31", "2021-12-31"]))
    assert list(e) == [pd.Timestamp("2019-12-15"), pd.Timestamp("2020-02-15"),
                       pd.Timestamp("2021-11-15")]


def test_ledger_forward_scores_ml_challenger_long_short(tmp_path, monkeypatch):
    """The challenger's books live in their own folder and are scored as the
    default long-short book is (leg mean minus leg mean)."""
    from src.platform import ledger
    monkeypatch.setattr(ledger, "BOOKS_DIR", tmp_path)
    d = pd.Timestamp("2020-01-31")
    tick = [f"T{i:02d}" for i in range(60)]
    idx = pd.MultiIndex.from_product([[d], tick], names=["date", "ticker"])
    y = pd.Series(np.arange(60) / 1000.0, index=idx)
    u = Universe("sp500", pd.DataFrame({"score_raw": 1.0, "score_checked": 1.0, "score_cash": 1.0, "y": y}))
    (tmp_path / "challenger_m4").mkdir()
    pd.DataFrame({"ticker": [f"T{i:02d}" for i in list(range(0, 10)) + list(range(50, 60))],
                  "side": ["long"] * 10 + ["short"] * 10, "universe": "sp500",
                  "weight": [.1] * 10 + [-.1] * 10, "score_pct": 1, "close": 1}
                 ).to_csv(tmp_path / "challenger_m4" / "2020-01-31.csv", index=False)
    rows = [r for r in ledger.forward({"sp500": u}) if r["book"] == "ml_challenger"]
    assert len(rows) == 1
    assert rows[0]["long_short"] == pytest.approx(0.0045 - 0.0545)      # a losing book scores negative
