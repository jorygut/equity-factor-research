"""The store's public interface must describe its own gaps accurately."""
import pandas as pd

from src import store
from src.features import registry


def test_every_asset_class_has_a_data_status():
    s = store.summary()
    assert set(s["asset_class"]) == set(registry.ASSET_CLASSES)
    assert s["data_status"].isin({"tested", "awaiting_data", "not_run"}).all()


def test_awaiting_data_is_distinct_from_tested_and_null():
    """A class with no data and a class tested to a null result are not the same.

    Reporting equity_option as "0 tested" next to fixed_income -- which WAS
    tested, 14 features, and found nothing -- reads as though both were
    measured. Only one was.
    """
    s = store.summary().set_index("asset_class")
    assert s.loc["equity_option", "data_status"] == "awaiting_data"
    assert s.loc["fixed_income", "data_status"] == "tested"
    assert s.loc["fixed_income", "n_tested"] > 0


def test_gap_blocker_reports_live_snapshot_count():
    """The blocker text must be computed, not frozen -- it changes daily."""
    g = store.gaps()
    assert not g.empty
    blocker = g.set_index("asset_class").loc["equity_option", "blocker"]
    from src.options.chain_logger import CHAIN_DIR
    n = len(sorted(CHAIN_DIR.glob("chains_*.parquet")))
    if n:
        assert f"{n} daily snapshot" in blocker, blocker
    assert str(store.MIN_CROSS_SECTIONS) in blocker
