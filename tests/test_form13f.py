"""13F parsing and feature point-in-time rules."""
import zipfile
import numpy as np
import pandas as pd
import pytest

from src.data import form13f as F
from src.features import f13_features as X


def _zip(tmp_path, nested=False):
    pre = "X/" if nested else ""
    sub = ("ACCESSION_NUMBER\tFILING_DATE\tSUBMISSIONTYPE\tCIK\tPERIODOFREPORT\n"
           "A1\t14-FEB-2019\t13F-HR\t0000000001\t31-DEC-2018\n"      # on time
           "A2\t20-MAR-2019\t13F-HR\t0000000002\t31-DEC-2018\n"      # late: dropped
           "A3\t01-MAR-2019\t13F-HR/A\t0000000003\t31-DEC-2018\n"    # amendment: dropped
           "A4\t10-JAN-2019\t13F-HR\t0000000004\t31-DEC-2018\n"      # superseded by A5
           "A5\t12-FEB-2019\t13F-HR\t0000000004\t31-DEC-2018\n")
    cov = ("ACCESSION_NUMBER\tISAMENDMENT\tREPORTTYPE\n"
           "A1\tN\t13F HOLDINGS REPORT\nA2\tN\t13F HOLDINGS REPORT\n"
           "A3\tY\t13F HOLDINGS REPORT\nA4\t\t13F HOLDINGS REPORT\nA5\t\t13F HOLDINGS REPORT\n")
    hdr = "ACCESSION_NUMBER\tNAMEOFISSUER\tTITLEOFCLASS\tCUSIP\tVALUE\tSSHPRNAMT\tSSHPRNAMTTYPE\tPUTCALL\n"
    info = hdr + "".join(f"{a}\tAPPLE INC\tCOM\t37833100\t{v}\t{s}\tSH\t\n" for a, v, s in
                         [("A1", 1577, 10), ("A2", 1577, 10), ("A3", 1577, 10), ("A4", 1577, 99), ("A5", 3154, 20)])
    info += "A1\tAPPLE INC\tCOM\t037833100\t100\t1\tSH\tCall\n"          # option: dropped
    info += "A1\tSOME BOND\tNOTE\t123456AB1\t100\t100\tPRN\t\n"         # principal: dropped
    p = tmp_path / "t_form13f.zip"
    with zipfile.ZipFile(p, "w") as z:
        z.writestr(pre + "SUBMISSION.tsv", sub)
        z.writestr(pre + "COVERPAGE.tsv", cov)
        z.writestr(pre + "INFOTABLE.tsv", info)
    return p


@pytest.mark.parametrize("nested", [False, True])
def test_parse_keeps_only_on_time_originals(tmp_path, nested):
    df = F.parse_zip(_zip(tmp_path, nested))
    assert sorted(df["filer"]) == [1, 4]
    a5 = df[df["filer"] == 4].iloc[0]
    assert a5["shares"] == 20                                     # last original wins
    assert a5["value_usd"] == 3154 * 1000                         # pre-2023: thousands
    assert set(df["cusip"]) == {"037833100"}                      # lost leading zero restored


def test_norm_cusip():
    s = F.norm_cusip(pd.Series(["037833100", "37833100", " 30303m102 ", "123", "G1151C101"]))
    assert s.tolist()[:3] == ["037833100", "037833100", "30303M102"]
    assert pd.isna(s.iloc[3]) and s.iloc[4] == "G1151C101"


def test_unit_ok():
    r = pd.Series([1.0, 1.9, 2.5, 1000.0, 0.001, 37.0])
    assert F.unit_ok(r).tolist() == [True, True, False, True, True, False]


def test_availability_and_no_stale_fill():
    periods = pd.DatetimeIndex(["2018-09-30", "2018-12-31"])
    rebal = pd.DatetimeIndex(["2019-01-31", "2019-02-15", "2019-02-28"])
    per = X._period_for(rebal, periods)
    # 2018-12-31 + 49d = 2019-02-18
    assert per.tolist() == [pd.Timestamp("2018-09-30")] * 2 + [pd.Timestamp("2018-12-31")]

    class Ctx:
        pass
    ctx = Ctx()
    ctx.rebal = rebal
    w = pd.DataFrame({"AAA": [1.0, 2.0], "BBB": [5.0, np.nan]}, index=periods)
    s = X._to_rebal(ctx, w)
    assert s.loc[(pd.Timestamp("2019-02-28"), "AAA")] == 2.0
    # BBB missing from the latest quarter: absent, not carried from Q3
    assert (pd.Timestamp("2019-02-28"), "BBB") not in s.index
    assert s.loc[(pd.Timestamp("2019-01-31"), "BBB")] == 5.0


def test_consecutive_quarters():
    idx = pd.DatetimeIndex(["2018-03-31", "2018-06-30", "2018-12-31", "2019-03-31"])
    assert X._consecutive(idx).tolist() == [False, True, False, True]


def test_feature_path_never_builds(monkeypatch, tmp_path):
    monkeypatch.setattr(F, "PANEL", tmp_path / "missing.parquet")
    with pytest.raises(FileNotFoundError):
        F.load_panel()


def test_names_agree():
    t = F._tok
    assert F.names_agree(t("INTL BUSINESS MACHS"), t("International Business Machines"))
    assert F.names_agree(t("BRISTOL-MYERS SQUIBB CO"), t("Bristol Myers Squibb"))
    assert F.names_agree(t("META PLATFORMS INC"), t("Meta Platforms"))
    assert not F.names_agree(t("COHEN & STEERS INC"), t("Coherent Corp"))
    assert not F.names_agree(t("FIRST TRUST VALUE LINE DIVID"), t("First Financial Bankshares"))
    assert not F.names_agree(t("FIRST TRUST CAPITAL STRENGTH"), t("FirstCash Holdings"))
    assert not F.names_agree(t("AMERICAN PUBLIC EDUCATION IN"), t("American Axle & Manufacturing"))
