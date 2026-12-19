"""Seam: the statistics functions, checked against statsmodels and the spec."""

import numpy as np
import pytest
from statsmodels.stats.contingency_tables import StratifiedTable
from statsmodels.stats.meta_analysis import combine_effects, effectsize_2proportions
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.proportion import (
    confint_proportions_2indep,
    power_proportions_2indep,
    proportions_chisquare,
    proportions_ztest,
)

from abtest.stats import (
    compare_rates,
    holm,
    lift_is_uniform,
    mantel_haenszel,
    minimum_detectable_lift,
    resample_states,
    split_is_uniform,
    split_test,
)

# Workbook totals: binds and quote starts for each arm.
OVERALL = dict(control_hits=4137, control_n=112912, variant_hits=4259, variant_n=112856)


def test_overall_throughput_matches_the_spec():
    result = compare_rates(**OVERALL)

    assert result.z == pytest.approx(1.38, abs=0.005)
    assert result.relative_lift == pytest.approx(0.030, abs=0.0005)
    assert result.relative_low == pytest.approx(-0.012, abs=0.0005)
    assert result.relative_high == pytest.approx(0.074, abs=0.0005)


def test_rate_comparison_matches_statsmodels():
    result = compare_rates(**OVERALL)

    hits, sizes = [4259, 4137], [112856, 112912]
    z, p = proportions_ztest(hits, sizes)
    low, high = confint_proportions_2indep(
        4259, 112856, 4137, 112912, method="wald", compare="diff"
    )
    ratio_low, ratio_high = confint_proportions_2indep(
        4259, 112856, 4137, 112912, method="log", compare="ratio"
    )
    assert (result.z, result.p_value) == pytest.approx((z, p))
    assert (result.absolute_low, result.absolute_high) == pytest.approx((low, high))
    assert (1 + result.relative_low, 1 + result.relative_high) == pytest.approx(
        (ratio_low, ratio_high)
    )


def test_split_test_matches_statsmodels():
    result = split_test(control_n=333874, variant_n=330549)

    _, p = proportions_ztest(330549, 333874 + 330549, value=0.5, prop_var=0.5)
    assert result.p_value == pytest.approx(p)
    assert result.variant_share == pytest.approx(0.4975, abs=0.0001)


CONTROL_N = np.array([1000, 400, 700])
VARIANT_N = np.array([900, 600, 710])


def test_joint_split_test_matches_statsmodels():
    result = split_is_uniform(CONTROL_N, VARIANT_N)

    chi2, p, _ = proportions_chisquare(VARIANT_N, CONTROL_N + VARIANT_N)
    assert (result.chi2, result.p_value) == pytest.approx((chi2, p))
    assert result.degrees_of_freedom == 2


def test_mix_adjusted_ratio_matches_statsmodels():
    control_hits, variant_hits = np.array([50, 8, 21]), np.array([54, 15, 20])

    result = mantel_haenszel(control_hits, CONTROL_N, variant_hits, VARIANT_N)

    tables = [
        np.array([[vh, vn - vh], [ch, cn - ch]])
        for ch, cn, vh, vn in zip(control_hits, CONTROL_N, variant_hits, VARIANT_N)
    ]
    assert 1 + result.relative_lift == pytest.approx(StratifiedTable(tables).riskratio_pooled)


def test_mix_adjustment_removes_a_gap_caused_only_by_mix():
    # Both arms convert at 10% in one group and 1% in the other, but Variant
    # has more traffic in the 10% group. The simple gap is positive; the fair one is 0.
    result = mantel_haenszel(
        np.array([10, 9]), np.array([100, 900]), np.array([90, 1]), np.array([900, 100])
    )

    assert result.absolute_lift == pytest.approx(0)
    assert result.relative_lift == pytest.approx(0)


@pytest.mark.parametrize(
    "p_values",
    [[0.01, 0.04, 0.03], [0.2, 0.000004, 0.87], [0.5, 0.6, 0.9], [0.02, 0.02, 0.001, 0.3]],
)
def test_holm_matches_statsmodels(p_values):
    assert holm(p_values) == pytest.approx(multipletests(p_values, method="holm")[1])


def test_minimum_detectable_lift_is_found_80_percent_of_the_time():
    lift = minimum_detectable_lift(4137, 112912, 112856)

    assert lift == pytest.approx(0.06, abs=0.001)  # the spec: "about 6%"
    control = 4137 / 112912
    power = power_proportions_2indep(
        diff=lift * control, prop2=control, nobs1=112856, ratio=112912 / 112856
    ).power
    # Slightly under 80%: the planning formula uses Control's spread for both arms.
    assert power == pytest.approx(0.80, abs=0.015)


def test_resampling_two_states_spans_their_separate_lifts():
    # One state has +50% lift, the other -50%. A quarter of draws pick the same
    # state twice, so the 95% interval must reach both lifts.
    low, high = resample_states(
        np.array([10, 10]), np.array([100, 100]), np.array([15, 5]), np.array([100, 100])
    )

    assert (low, high) == pytest.approx((-0.5, 0.5))


def test_resampling_gives_the_same_interval_every_time():
    counts = np.array([10, 12, 9]), np.array([100, 90, 110]), np.array([9, 14, 12]), np.array([99, 95, 105])
    assert resample_states(*counts) == resample_states(*counts)


def test_equal_lift_test_matches_statsmodels():
    control_hits, variant_hits = np.array([50, 8, 21]), np.array([84, 15, 20])

    result = lift_is_uniform(control_hits, CONTROL_N, variant_hits, VARIANT_N)

    log_ratio, variance = effectsize_2proportions(
        variant_hits, VARIANT_N, control_hits, CONTROL_N, statistic="risk-ratio"
    )
    expected = combine_effects(log_ratio, variance).test_homogeneity()
    assert (result.chi2, result.p_value) == pytest.approx((expected.statistic, expected.pvalue))
    assert result.degrees_of_freedom == 2


def test_same_relative_lift_from_different_baselines_is_not_a_difference():
    # 1% to 2% and 10% to 20%: the gaps in points differ, the relative lift does not.
    sizes = np.array([1000, 1000])
    result = lift_is_uniform(np.array([10, 100]), sizes, np.array([20, 200]), sizes)

    assert result.chi2 == pytest.approx(0)
    assert result.p_value == pytest.approx(1)
