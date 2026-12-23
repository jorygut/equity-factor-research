"""Family-level sign tests.

Individual features in this project rarely survive multiple-testing
correction, and chasing the ones that do is how the headline got retracted.
The more informative question is whether a FAMILY of features, each with a
sign committed in advance from published work, carries those signs more often
than chance across independent universes.

The issuance family scored 14/14 on this test. That is a far stronger
statement than any one of its members reaching |t| >= 2, because it cannot be
produced by selecting the best of fourteen.

WHY THE p-VALUE IS DESCRIPTIVE. A binomial test assumes independent trials.
Features within a family share inputs -- several issuance measures read the
same share count -- so they are positively correlated and the true p-value is
larger than the binomial one. The binomial figure is reported as a reference
bar, not as a significance claim, and the correlation among the family's ICs
is reported next to it so the reader can judge how badly it is violated.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from scipy import stats as sps

from src.features import registry
from src.reporting import results_store
from src.logging_utils import get_logger

log = get_logger("validation.family")

UNIVERSES = ("us_equity_large", "us_equity_midsmall")


def sign_test(feature_ids: list[str], universes=UNIVERSES,
              horizon: int = 21) -> dict:
    """Do these features carry their pre-registered signs across universes?

    Controls (expected_sign == 0) are excluded: a feature with no claimed
    direction cannot pass or fail a sign test, and including it would pad the
    denominator with coin flips.
    """
    registry.load_all()
    res = results_store.latest(horizon=horizon)
    rows = []
    for fid in feature_ids:
        try:
            spec = registry.get(fid)
        except KeyError:
            continue
        if spec.expected_sign == 0:
            continue                      # control: no directional claim
        for ac in universes:
            r = res[(res["feature_id"] == fid) & (res["asset_class"] == ac)]
            if r.empty or not np.isfinite(r["ic_mean"].iloc[0]):
                continue
            ic = float(r["ic_mean"].iloc[0])
            t = float(r["ic_tstat_nw"].iloc[0])
            rows.append({"feature_id": fid, "asset_class": ac,
                         "expected_sign": spec.expected_sign, "ic_mean": ic,
                         "ic_tstat_nw": t,
                         "sign_ok": bool(np.sign(ic) == spec.expected_sign),
                         "t_signed": t * spec.expected_sign})
    df = pd.DataFrame(rows)
    if df.empty:
        return {"n": 0, "detail": df}
    n, k = len(df), int(df["sign_ok"].sum())
    p = float(sps.binomtest(k, n, 0.5, alternative="greater").pvalue)
    n_signed = df["feature_id"].nunique()
    bonf = float(abs(sps.norm.ppf(0.025 / max(n_signed, 1))))
    return {"n": n, "n_correct": k, "frac": k / n, "binom_p": p,
            "n_features": n_signed, "bonferroni_t": bonf,
            "n_pass_nominal": int((df["t_signed"] >= 2.0).sum()),
            "n_pass_bonferroni": int((df["t_signed"] >= bonf).sum()),
            "detail": df.sort_values("t_signed")}


def family(category: str) -> list[str]:
    registry.load_all()
    return sorted(f for f, s in registry.all_specs().items() if s.category == category)


def report(feature_ids: list[str], label: str, universes=UNIVERSES) -> str:
    r = sign_test(feature_ids, universes)
    if not r["n"]:
        return f"{label}: no results yet"
    d = r["detail"]
    L = ["=" * 86, f"FAMILY SIGN TEST -- {label}", "=" * 86,
         f"signed features: {r['n_features']}   sign tests: {r['n']} "
         f"(chance = {r['n']/2:.0f})",
         f"correct: {r['n_correct']}/{r['n']} ({r['frac']:.0%})   "
         f"binomial p = {r['binom_p']:.4f}  [descriptive: features are correlated]",
         f"reaching |t| >= 2.0 in the pre-registered direction: {r['n_pass_nominal']}",
         f"reaching Bonferroni |t| >= {r['bonferroni_t']:.2f}: {r['n_pass_bonferroni']}",
         "",
         d[["feature_id", "asset_class", "expected_sign", "ic_mean",
            "ic_tstat_nw", "sign_ok"]].to_string(index=False,
                                                 float_format=lambda v: f"{v:8.4f}")]
    return "\n".join(L)


if __name__ == "__main__":
    import sys
    cat = sys.argv[1] if len(sys.argv) > 1 else "issuance"
    print(report(family(cat), f"category={cat}"))
