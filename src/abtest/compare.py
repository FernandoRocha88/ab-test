"""Compare the two arms on one rate, two ways, and give a verdict (decisions D24 and D37)."""

from dataclasses import dataclass

import pandas as pd

from abtest.data import ARMS, CONTROL, RATES, VARIANT
from abtest.stats import RateComparison, compare_rates, minimum_detectable_lift, resample_states

SIGNIFICANT_BELOW = 0.05

BETTER, WORSE, INCONCLUSIVE = "Better", "Worse", "Inconclusive"
SUGGESTIVE = "suggestive, does not survive adjustment"
DISAGREE = "methods disagree"


@dataclass(frozen=True)
class ArmComparison:
    simple: RateComparison
    resampled_low: float
    resampled_high: float
    detectable_lift: float

    @property
    def methods_agree(self) -> bool:
        """Do both intervals give the same answer to "is zero lift ruled out"?"""
        return self._simple_excludes_zero == self._resampled_excludes_zero

    @property
    def _simple_excludes_zero(self) -> bool:
        return self.simple.relative_low > 0 or self.simple.relative_high < 0

    @property
    def _resampled_excludes_zero(self) -> bool:
        return self.resampled_low > 0 or self.resampled_high < 0

    def verdict(self, p_value: float) -> str:
        """Better or worse only if the p-value and the resampled interval both say so."""
        if p_value >= SIGNIFICANT_BELOW:
            return INCONCLUSIVE
        if self.resampled_low > 0 and self.simple.relative_lift > 0:
            return BETTER
        if self.resampled_high < 0 and self.simple.relative_lift < 0:
            return WORSE
        return INCONCLUSIVE

    def note(self, p_value: float) -> str:
        notes = []
        if self._simple_excludes_zero and p_value >= SIGNIFICANT_BELOW:
            notes.append(SUGGESTIVE)
        if not self.methods_agree:
            notes.append(DISAGREE)
        return "; ".join(notes)


def compare_arms_simply(data: pd.DataFrame, rate: str) -> RateComparison:
    """Sum counts over all rows of `data`, then compare the arms on one of `RATES`."""
    hits, size = RATES[rate]
    totals = data.groupby("Arm")[[hits, size]].sum()
    return compare_rates(
        totals.loc[CONTROL, hits],
        totals.loc[CONTROL, size],
        totals.loc[VARIANT, hits],
        totals.loc[VARIANT, size],
    )


def compare_arms(data: pd.DataFrame, rate: str) -> ArmComparison:
    """Compare the arms, and check the result by resampling whole states."""
    hits, size = RATES[rate]
    states = data.groupby(["State", "Arm"])[[hits, size]].sum().unstack("Arm")
    control, variant = (states.xs(arm, axis=1, level="Arm") for arm in ARMS)
    low, high = resample_states(
        control[hits].to_numpy(),
        control[size].to_numpy(),
        variant[hits].to_numpy(),
        variant[size].to_numpy(),
    )
    return ArmComparison(
        simple=compare_arms_simply(data, rate),
        resampled_low=low,
        resampled_high=high,
        detectable_lift=minimum_detectable_lift(
            control[hits].sum(), control[size].sum(), variant[size].sum()
        ),
    )
