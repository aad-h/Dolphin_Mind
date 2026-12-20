"""Paired significance tests between systems: McNemar, paired bootstrap, Holm correction (offline)."""

import math

import numpy as np
import pytest

from dolphinmind.eval import compare_systems, format_significance, mcnemar_exact, paired_bootstrap
from dolphinmind.eval.metrics import bootstrap_ci
from dolphinmind.eval.significance import holm, values_by_system


# -- McNemar ------------------------------------------------------------------------

@pytest.mark.parametrize("a_only, b_only, p", [
    (0, 0, 1.0),
    (0, 5, 2 / 32),
    (5, 0, 2 / 32),
    (1, 9, 2 * 11 / 1024),
    (5, 5, 1.0),  # capped at 1
    (3, 4, 1.0),
])
def test_mcnemar_exact_known_values(a_only, b_only, p):
    assert mcnemar_exact(a_only, b_only) == pytest.approx(p)


def test_mcnemar_large_counts_stay_finite():
    p = mcnemar_exact(600, 400)
    assert 0 < p < 1e-9 and math.isfinite(p)
    assert mcnemar_exact(500, 500) == 1.0


def test_mcnemar_rejects_negative_counts():
    with pytest.raises(ValueError):
        mcnemar_exact(-1, 3)


# -- paired bootstrap -----------------------------------------------------------------

def test_paired_bootstrap_identical_systems():
    r = paired_bootstrap([1, 0, 1, 1], [1, 0, 1, 1], n_boot=200)
    assert (r.diff, r.lo, r.hi, r.p, r.n) == (0.0, 0.0, 0.0, 1.0, 4)


def test_paired_bootstrap_constant_nonzero_difference():
    r = paired_bootstrap([3, 4, 5], [1, 2, 3], n_boot=99)
    assert r.diff == r.lo == r.hi == 2.0
    assert r.p == pytest.approx(1 / 100)


def test_paired_bootstrap_clear_and_null_differences():
    rng = np.random.default_rng(1)
    b = rng.integers(0, 2, 200).astype(float)
    a = b.copy()
    a[:40] = 1.0  # a fixes some of b's misses, never breaks a hit
    clear = paired_bootstrap(a, b, n_boot=2000)
    assert clear.diff > 0 and clear.lo > 0 and clear.p < 0.01
    noise = paired_bootstrap(rng.integers(0, 2, 200), rng.integers(0, 2, 200), n_boot=2000)
    assert noise.lo <= 0 <= noise.hi and noise.p > 0.05


def test_paired_bootstrap_is_reproducible_and_validates():
    a, b = [1, 0, 1, 0, 1, 1], [0, 0, 1, 1, 0, 0]
    assert paired_bootstrap(a, b, seed=3) == paired_bootstrap(a, b, seed=3)
    assert paired_bootstrap([], [], n_boot=10).n == 0
    with pytest.raises(ValueError):
        paired_bootstrap([1, 0], [1])
    with pytest.raises(ValueError):
        paired_bootstrap([1], [1], confidence=1.5)
    with pytest.raises(ValueError):
        paired_bootstrap([1], [1], n_boot=0)


def test_pairing_detects_difference_hidden_by_overlapping_cis():
    # per-question difficulty dominates the variance; b is always slightly better on the same question
    rng = np.random.default_rng(0)
    difficulty = rng.normal(0, 10, 60)
    a = difficulty
    b = difficulty + 0.5 + rng.normal(0, 0.1, 60)
    ca, cb = bootstrap_ci(a), bootstrap_ci(b)
    assert ca.hi > cb.lo and cb.hi > ca.lo  # unpaired CIs overlap heavily
    r = paired_bootstrap(b, a, n_boot=2000)
    assert r.lo > 0 and r.p < 0.001


# -- Holm -------------------------------------------------------------------------------

def test_holm_adjustment():
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert holm([0.5]) == [0.5]
    out = holm([float("nan"), 0.02, 0.6])
    assert math.isnan(out[0]) and out[1:] == pytest.approx([0.04, 0.6])
    assert holm([0.9, 0.8]) == [1.0, 1.0]  # monotone and capped (2 * 0.8 > 1)


# -- comparing systems ------------------------------------------------------------------

def _values():
    keys = [("d", f"q{i}") for i in range(30)]
    good = {k: 1.0 for k in keys}
    good[keys[0]] = 0.0
    weak = {k: float(i % 3 == 0) for i, k in enumerate(keys)}
    same = dict(weak)
    return {"agent": good, "rag": weak, "rag2": same}


def test_compare_systems_all_pairs_with_mcnemar_and_holm():
    comps = compare_systems(_values(), "fuzzy", n_boot=500)
    assert [(c.a, c.b) for c in comps] == [("agent", "rag"), ("agent", "rag2"), ("rag", "rag2")]
    first, _, tie = comps
    assert first.n == 30 and first.a_only == 20 and first.b_only == 1
    assert first.diff == pytest.approx(29 / 30 - 10 / 30)
    assert first.p_mcnemar == pytest.approx(mcnemar_exact(20, 1)) and first.p == first.p_mcnemar
    assert first.p_adjusted >= first.p and first.significant()
    assert tie.a_only == tie.b_only == 0 and tie.p_mcnemar == 1.0 and not tie.significant()


def test_compare_systems_against_baseline():
    comps = compare_systems(_values(), "fuzzy", baseline="rag", n_boot=200)
    assert [(c.a, c.b) for c in comps] == [("agent", "rag"), ("rag2", "rag")]
    with pytest.raises(ValueError, match="baseline"):
        compare_systems(_values(), baseline="nope")


def test_compare_drops_missing_and_undefined_values():
    a = {"q1": 1.0, "q2": None, "q3": 0.5, "q4": 2.0}
    b = {"q1": 0.0, "q2": 1.0, "q3": float("nan"), "q5": 3.0}
    (c,) = compare_systems({"a": a, "b": b}, "evidence_recall", n_boot=50)
    assert c.n == 1 and c.diff == 1.0
    assert c.p_mcnemar is None and c.p == c.p_bootstrap  # continuous metric: bootstrap only
    (empty,) = compare_systems({"a": {"q1": None}, "b": {"q1": 1.0}}, "fuzzy", n_boot=50)
    assert empty.n == 0 and math.isnan(empty.p_mcnemar) and not empty.significant()


def test_format_significance_tables():
    md = format_significance(compare_systems(_values(), "fuzzy", n_boot=200))
    lines = md.splitlines()
    assert "p (McNemar)" in lines[0] and "only a / only b" in lines[0] and "p (Holm)" in lines[0]
    assert lines[2].startswith("| agent | rag | 30 | 96.7 | 33.3 | +63.3 [")
    assert "| 20 / 1 |" in lines[2] and lines[2].endswith("| yes |")
    assert lines[-1].endswith("| no |")
    tok = format_significance(compare_systems({"a": {1: 100.0, 2: 120.0}, "b": {1: 50.0, 2: 70.0}},
                                              "total_tokens", n_boot=50))
    assert "McNemar" not in tok and "+50.00 [+50.00, +50.00]" in tok
    assert format_significance([]) == ""


def test_values_by_system_from_csv_rows():
    rows = [
        {"system": "rag", "doc_id": "d", "id": "q1", "fuzzy": "True", "evidence_recall": ""},
        {"system": "rag", "doc_id": "d", "id": "q2", "fuzzy": "False", "evidence_recall": "0.5"},
        {"system": "react", "doc_id": "d", "id": "q1", "fuzzy": True, "evidence_recall": None},
    ]
    assert values_by_system(rows, "fuzzy") == {"rag": {("d", "q1"): 1.0, ("d", "q2"): 0.0},
                                               "react": {("d", "q1"): 1.0}}
    assert values_by_system(rows, "evidence_recall")["rag"] == {("d", "q1"): None, ("d", "q2"): 0.5}
