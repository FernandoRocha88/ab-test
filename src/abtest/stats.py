"""Statistics for comparing two arms. Methods follow decisions D17, D24 and D32."""

from dataclasses import dataclass
from math import exp, log, sqrt

import numpy as np
from scipy.stats import chi2 as chi2_distribution
from scipy.stats import norm

Z95 = float(norm.ppf(0.975))


@dataclass(frozen=True)
class RateComparison:
    """Variant minus Control (absolute) and relative to Control (relative)."""

    control_rate: float
    variant_rate: float
    absolute_lift: float
    absolute_low: float
    absolute_high: float
    relative_lift: float
    relative_low: float
    relative_high: float
    z: float
    p_value: float


@dataclass(frozen=True)
class SplitTest:
    variant_share: float
    p_value: float


@dataclass(frozen=True)
class JointSplitTest:
    chi2: float
    degrees_of_freedom: int
    p_value: float


@dataclass(frozen=True)
class MixAdjustedGap:
    control_rate: float
    variant_rate: float
    absolute_lift: float
    relative_lift: float


def two_sided_p(z: float) -> float:
    return float(2 * norm.sf(abs(z)))


def compare_rates(
    control_hits: int, control_n: int, variant_hits: int, variant_n: int
) -> RateComparison:
    """Pooled two-proportion z-test, Wald absolute interval, log risk ratio relative interval."""
    control, variant = control_hits / control_n, variant_hits / variant_n
    gap = variant - control

    # P-value: assume no difference, so both arms share one pooled rate.
    pooled = (control_hits + variant_hits) / (control_n + variant_n)
    z = gap / sqrt(pooled * (1 - pooled) * (1 / control_n + 1 / variant_n))

    # Absolute interval: each arm keeps its own rate.
    gap_error = sqrt(control * (1 - control) / control_n + variant * (1 - variant) / variant_n)

    # Relative interval: work on the log of variant / control, then convert back.
    log_ratio = log(variant / control)
    log_error = sqrt(1 / variant_hits - 1 / variant_n + 1 / control_hits - 1 / control_n)

    return RateComparison(
        control_rate=control,
        variant_rate=variant,
        absolute_lift=gap,
        absolute_low=gap - Z95 * gap_error,
        absolute_high=gap + Z95 * gap_error,
        relative_lift=variant / control - 1,
        relative_low=exp(log_ratio - Z95 * log_error) - 1,
        relative_high=exp(log_ratio + Z95 * log_error) - 1,
        z=z,
        p_value=two_sided_p(z),
    )


def split_test(control_n: int, variant_n: int) -> SplitTest:
    """Test one traffic split against 50/50."""
    total = control_n + variant_n
    return SplitTest(
        variant_share=variant_n / total,
        p_value=two_sided_p((variant_n - control_n) / sqrt(total)),
    )


def split_is_uniform(control_n: np.ndarray, variant_n: np.ndarray) -> JointSplitTest:
    """Chi-square test that every group has the same split, whatever that split is."""
    totals = control_n + variant_n
    share = variant_n.sum() / totals.sum()
    chi2 = float(((variant_n - totals * share) ** 2 / (totals * share * (1 - share))).sum())
    freedom = len(totals) - 1
    return JointSplitTest(chi2, freedom, float(chi2_distribution.sf(chi2, freedom)))


def mantel_haenszel(
    control_hits: np.ndarray, control_n: np.ndarray, variant_hits: np.ndarray, variant_n: np.ndarray
) -> MixAdjustedGap:
    """Compare arms inside each group, then combine the groups with the same weights for both."""
    totals = control_n + variant_n
    variant_part = (variant_hits * control_n / totals).sum()
    control_part = (control_hits * variant_n / totals).sum()
    weight = (control_n * variant_n / totals).sum()
    return MixAdjustedGap(
        control_rate=float(control_part / weight),
        variant_rate=float(variant_part / weight),
        absolute_lift=float((variant_part - control_part) / weight),
        relative_lift=float(variant_part / control_part - 1),
    )
