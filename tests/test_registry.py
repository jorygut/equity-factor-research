"""Invariants the feature registry must satisfy at all times."""
import pytest
from src.features import registry


@pytest.fixture(scope="module")
def specs():
    registry.load_all()
    return registry.all_specs()


def test_registry_is_populated(specs):
    assert len(specs) > 100, "registry should hold the full feature library"


def test_no_duplicate_ids(specs):
    assert len(specs) == len({s.id for s in specs.values()})


def test_metadata_is_complete(specs):
    """Every feature must document what it is and where it came from.

    A store whose entries lack a citation or hypothesis cannot distinguish a
    replication from an invention, which is the distinction that decides how
    much weight a result deserves.
    """
    missing = {}
    for fid, s in specs.items():
        gaps = [f for f in ("name", "category", "citation", "hypothesis", "formula")
                if not str(getattr(s, f, "")).strip()]
        if not s.inputs:
            gaps.append("inputs")
        if gaps:
            missing[fid] = gaps
    assert not missing, f"incomplete metadata: {missing}"


def test_expected_sign_is_preregistered(specs):
    for fid, s in specs.items():
        assert s.expected_sign in (-1, 0, 1), f"{fid}: bad expected_sign"


def test_asset_classes_are_valid(specs):
    for fid, s in specs.items():
        assert s.asset_classes, f"{fid}: declares no asset class"
        for ac in s.asset_classes:
            assert ac in registry.ASSET_CLASSES, f"{fid}: unknown asset class {ac}"


def test_eval_mode_is_valid(specs):
    for fid, s in specs.items():
        assert s.eval_mode in ("cross_sectional", "time_series", "both"), fid


def test_availability_lag_is_non_negative(specs):
    for fid, s in specs.items():
        assert s.availability_lag_days >= 0, f"{fid}: negative availability lag"


def test_role_is_valid(specs):
    for fid, s in specs.items():
        assert s.role in ("hypothesis", "control", "discriminator"), f"{fid}: {s.role}"


def test_agnostic_controls_declare_no_direction(specs):
    """An agnostic control must not assert a direction.

    Controls police a hypothesis rather than carrying one; a signed prior would
    silently make it a second hypothesis. A SIGNED control that exists to
    separate two competing hypotheses is a `discriminator` instead, which is a
    different thing and is allowed a sign.
    """
    for fid, s in specs.items():
        if s.role == "control":
            assert s.expected_sign == 0, f"{fid} is an agnostic control but declares a sign"


def test_control_notes_match_declared_role(specs):
    """Anything calling itself a CONTROL in prose must say so in metadata too."""
    for fid, s in specs.items():
        if "CONTROL" in (s.notes or "").upper():
            assert s.role in ("control", "discriminator"), (
                f"{fid}: notes call it a control but role={s.role!r}")


def test_for_asset_class_query(specs):
    eq = registry.for_asset_class("us_equity_large")
    assert len(eq) > 100
    cm = registry.for_asset_class("commodity")
    assert cm, "commodity should have features"
    for s in cm.values():
        assert "commodity" in s.asset_classes


def test_unknown_asset_class_rejected():
    with pytest.raises(ValueError):
        registry.for_asset_class("dogecoin_futures")


def test_coverage_matrix_shape():
    m = registry.coverage_matrix()
    assert set(m.index) == set(registry.ASSET_CLASSES)
    assert (m["n_features"] >= 0).all()
