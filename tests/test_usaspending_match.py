"""Name normalisation for USAspending matching. Offline: no API calls."""
from unittest.mock import patch
from src.data import usaspending as U


def test_corporate_form_is_dropped():
    assert U.normalize_name("Lockheed Martin Corp") == U.normalize_name("LOCKHEED MARTIN CORPORATION")
    assert U.normalize_name("Leidos Holdings, Inc.") == "LEIDOS"
    assert U.normalize_name("The Boeing Company") == "BOEING"


def test_ampersand_and_parentheses():
    assert U.normalize_name("Johnson & Johnson") == U.normalize_name("JOHNSON AND JOHNSON")
    assert U.normalize_name("Alphabet Inc. (Class A)") == "ALPHABET"


def test_keyword_stops_at_ampersand():
    # Raw recipient names spell "&" both ways, so the substring keyword must not include it.
    assert U._keyword("Johnson & Johnson") == "JOHNSON"
    assert U._keyword("Booz Allen Hamilton Holding Corp") == "BOOZ ALLEN HAMILTON"


def test_bad_input():
    assert U.normalize_name(None) == ""
    assert U.search_recipients("AB") == []      # too short to search


def _fake(results):
    return patch.object(U, "search_recipients", return_value=results)


def test_only_exact_parent_matches_are_accepted():
    res = [
        {"name": "LEIDOS HOLDINGS, INC.", "uei": "P1", "id": "h1-P", "recipient_level": "P"},
        {"name": "LEIDOS, INC.", "uei": "P2", "id": "h2-P", "recipient_level": "P"},
        {"name": "LEIDOS, INC.", "uei": "C1", "recipient_level": "C"},          # child: never
        {"name": "LEIDOS DIGITAL SOLUTIONS INC", "uei": "P3", "recipient_level": "P"},
    ]
    with _fake(res):
        m = U.match_names(["Leidos Holdings Inc"])
    assert m["status"] == "exact"
    assert m["ueis"] == ["P1", "P2"]          # both parent records kept
    assert m["recipient_ids"] == ["h1-P", "h2-P"]
    assert m["fuzzy_ueis"] == ["P3"]          # near-miss recorded, not used


def test_fuzzy_only_is_not_a_match():
    res = [{"name": "ACME FEDERAL SERVICES LLC", "uei": "X", "recipient_level": "P"}]
    with _fake(res):
        m = U.match_names(["Acme Corp"])
    assert m["status"] == "fuzzy" and m["ueis"] == []


def test_fiscal_to_calendar():
    import pandas as pd
    assert U.fiscal_to_calendar(2009, 1) == pd.Period("2008-10", "M")
    assert U.fiscal_to_calendar(2009, 3) == pd.Period("2008-12", "M")
    assert U.fiscal_to_calendar(2009, 4) == pd.Period("2009-01", "M")
    assert U.fiscal_to_calendar(2026, 12) == pd.Period("2026-09", "M")


def test_single_letters_are_identity():
    # Stripping "A" made L.A. Brands match L Brands.
    assert U.normalize_name("L.A. BRANDS LLC") != U.normalize_name("L Brands")


def test_feature_path_never_fetches(tmp_path, monkeypatch):
    import pytest
    monkeypatch.setattr(U, "OBLIG_PATH", tmp_path / "missing.parquet")
    monkeypatch.setattr(U, "post_json", lambda *a, **k: pytest.fail("network call from feature path"))
    with pytest.raises(FileNotFoundError):
        U.build_obligations(fetch=False)
