"""Metric kernel tests (T004, BOOK §7.1/§7.3)."""

import math

import numpy as np
import pytest

from affinityrepro.metrics import kendall_tau_b, mae, pearson_r, rmse
from affinityrepro.schema import (
    STATUS_CONSTANT_INPUT,
    STATUS_INSUFFICIENT_N,
    STATUS_NON_FINITE_INPUT,
    STATUS_OK,
)


def test_pearson_perfect_positive():
    v = pearson_r([1.0, 2.0, 3.0, 4.0], [2.0, 4.0, 6.0, 8.0])
    assert v.status == STATUS_OK
    assert v.value == pytest.approx(1.0, abs=1e-12)
    assert v.n == 4


def test_pearson_perfect_negative():
    v = pearson_r([1.0, 2.0, 3.0], [3.0, 2.0, 1.0])
    assert v.value == pytest.approx(-1.0, abs=1e-12)


def test_pearson_hand_value():
    # x=[1,2,3], y=[1,2,2]: r = 1/sqrt(2*2/3 * ... ) computed by hand:
    # xc=[-1,0,1], yc=[-2/3,1/3,1/3]; sxy=1; sxx=2; syy=2/3; r=1/sqrt(4/3)=sqrt(3)/2
    v = pearson_r([1.0, 2.0, 3.0], [1.0, 2.0, 2.0])
    assert v.value == pytest.approx(math.sqrt(3) / 2, abs=1e-12)


def test_pearson_zero_correlation_constructed():
    v = pearson_r([1.0, 2.0, 3.0, 4.0], [1.0, -1.0, -1.0, 1.0])
    assert v.value == pytest.approx(0.0, abs=1e-12)


def test_pearson_book_example():
    # BOOK §6.3 sample: T01 r=1.0, T02 r=0.5. Pooled r by §7.2A formula:
    # sxy=3, sxx=syy=4 -> r=0.75. (BOOK §11.2 prints 0.942857142857 for
    # this illustrative JSON; that figure is inconsistent with the §6.3
    # data under the §7.2A definition. The frozen formula governs; see
    # T004 handoff SPEC_ERRATUM_NOTE.)
    assert pearson_r([1.0, 2.0, 3.0], [1.0, 2.0, 3.0]).value == pytest.approx(1.0, abs=1e-12)
    assert pearson_r([1.0, 3.0, 2.0], [1.0, 2.0, 3.0]).value == pytest.approx(0.5, abs=1e-12)
    pooled = pearson_r([1.0, 2.0, 3.0, 1.0, 3.0, 2.0], [1.0, 2.0, 3.0, 1.0, 2.0, 3.0])
    assert pooled.value == pytest.approx(0.75, abs=1e-12)


def test_pearson_insufficient_n():
    assert pearson_r([1.0, 2.0], [1.0, 2.0]).status == STATUS_INSUFFICIENT_N
    assert pearson_r([1.0], [1.0]).status == STATUS_INSUFFICIENT_N
    assert pearson_r([], []).status == STATUS_INSUFFICIENT_N
    assert pearson_r([1.0, 2.0], [1.0, 2.0]).value is None


def test_pearson_constant_input():
    assert pearson_r([1.0, 1.0, 1.0], [1.0, 2.0, 3.0]).status == STATUS_CONSTANT_INPUT
    assert pearson_r([1.0, 2.0, 3.0], [5.0, 5.0, 5.0]).status == STATUS_CONSTANT_INPUT
    assert pearson_r([1.0, 1.0, 1.0], [1.0, 2.0, 3.0]).value is None


def test_pearson_non_finite():
    assert pearson_r([1.0, 2.0, np.inf], [1.0, 2.0, 3.0]).status == STATUS_NON_FINITE_INPUT
    assert pearson_r([1.0, 2.0, 3.0], [1.0, np.nan, 3.0]).status == STATUS_NON_FINITE_INPUT


def test_pearson_warnings_by_n():
    v = pearson_r([1.0, 2.0, 3.0], [1.0, 2.0, 3.0])
    assert v.warning_codes == ("LOW_N_STRONG",)
    x = list(range(15))
    v2 = pearson_r(x, x)
    assert v2.warning_codes == ("LOW_N_CAUTION",)
    x3 = list(range(40))
    assert pearson_r(x3, x3).warning_codes == ()


def test_pearson_scale_shift_invariance():
    x = [0.3, 1.7, 2.9, 4.1, 5.5]
    y = [1.1, 0.4, 3.3, 2.2, 5.0]
    r1 = pearson_r(x, y).value
    r2 = pearson_r([3 * v + 7 for v in x], [0.5 * v - 2 for v in y]).value
    assert r1 == pytest.approx(r2, abs=1e-12)


def test_kendall_perfect():
    assert kendall_tau_b([1, 2, 3, 4], [10, 20, 30, 40]).value == pytest.approx(1.0, abs=1e-12)
    assert kendall_tau_b([1, 2, 3, 4], [40, 30, 20, 10]).value == pytest.approx(-1.0, abs=1e-12)


def test_kendall_with_ties_hand_value():
    # x=[1,2,3], y=[1,2,2]: pairs: (1,2)c,(1,3)c,(2,3) tie-y. tau-b = 2/sqrt(3*2)=2/sqrt6
    v = kendall_tau_b([1.0, 2.0, 3.0], [1.0, 2.0, 2.0])
    assert v.value == pytest.approx(2 / math.sqrt(6), abs=1e-12)


def test_kendall_guards():
    assert kendall_tau_b([1, 2], [1, 2]).status == STATUS_INSUFFICIENT_N
    assert kendall_tau_b([1, 1, 1], [1, 2, 3]).status == STATUS_CONSTANT_INPUT
    assert kendall_tau_b([1, 2, np.inf], [1, 2, 3]).status == STATUS_NON_FINITE_INPUT


def test_mae_rmse_known_values():
    assert mae([1.0, 2.0, 3.0], [1.0, 2.0, 5.0]).value == pytest.approx(2 / 3, abs=1e-12)
    assert rmse([1.0, 2.0, 3.0], [1.0, 2.0, 5.0]).value == pytest.approx(math.sqrt(4 / 3), abs=1e-12)
    assert mae([2.0], [5.0]).value == pytest.approx(3.0, abs=1e-12)


def test_mae_rmse_guards():
    assert mae([], []).status == STATUS_INSUFFICIENT_N
    assert rmse([np.nan], [1.0]).status == STATUS_NON_FINITE_INPUT


def test_metrics_match_scipy_on_random_data():
    from scipy import stats

    rng = np.random.default_rng(123)
    for _ in range(20):
        x = rng.standard_normal(50)
        y = 0.5 * x + rng.standard_normal(50)
        assert pearson_r(x, y).value == pytest.approx(float(stats.pearsonr(x, y).statistic), abs=1e-12)
        assert kendall_tau_b(x, y).value == pytest.approx(float(stats.kendalltau(x, y, variant="b").statistic), abs=1e-12)


# --- R1 F1 regression: non-dyadic constants must be CONSTANT_INPUT ---

def test_pearson_non_dyadic_constant_input():
    # 0.1/0.3 are not exactly representable; mean subtraction leaves a
    # tiny non-zero sxx, which RC1 mistook for variance (fabricated r).
    for const in (0.1, 0.3, 0.7, 3.3):
        v = pearson_r([const, const, const], [1.0, 2.0, 3.0])
        assert v.status == STATUS_CONSTANT_INPUT, const
        assert v.value is None
        v2 = pearson_r([1.0, 2.0, 3.0], [const, const, const])
        assert v2.status == STATUS_CONSTANT_INPUT, const
        assert v2.value is None


def test_pearson_non_dyadic_constant_matches_oracle():
    from oracle import oracle_pearson

    for const in (0.1, 0.3, 1.1):
        value, status = oracle_pearson([const, const, const], [1.0, 2.0, 3.0])
        assert status == "CONSTANT_INPUT"
        assert value is None
        assert pearson_r([const, const, const], [1.0, 2.0, 3.0]).status == status
