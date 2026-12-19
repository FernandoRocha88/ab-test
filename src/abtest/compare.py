"""Compare the two arms on one rate, two ways, and give a verdict (decisions D24 and D37)."""

from dataclasses import dataclass

import pandas as pd

from abtest.answer import Formatter, p_value_text
from abtest.data import ARMS, CONTROL, GROUP, RATES, VARIANT
from abtest.stats import (
    MixAdjustedGap,
    RateComparison,
    compare_rates,
    mantel_haenszel,
    minimum_detectable_lift,
    resample_states,
)

SIGNIFICANT_BELOW = 0.05

BETTER, WORSE, INCONCLUSIVE = "Better", "Worse", "Inconclusive"
SUGGESTIVE = "suggestive, does not survive adjustment"
DISAGREE = "methods disagree"

PERCENT = "{:+.1%}"
LIFT_FORMATS: dict[str, Formatter] = {
    "Control": "{:.3%}",
    "Variant": "{:.3%}",
    "Difference (pts)": "{:+.3f}",
    "Diff 95% low": "{:+.3f}",
    "Diff 95% high": "{:+.3f}",
    "Relative lift": PERCENT,
    "95% low": PERCENT,
    "95% high": PERCENT,
    "Resampled low": PERCENT,
    "Resampled high": PERCENT,
    "Detectable lift": "{:.1%}",
    "Methods agree": lambda agree: "Yes" if agree else "No",
    "p-value": p_value_text,
    "Holm p": p_value_text,
}


@dataclass(frozen=True)
class ArmComparison:
    simple: RateComparison
    # Empty when there are too few states to resample (decision D45).
    resampled_low: float | None
    resampled_high: float | None
    detectable_lift: float

    @property
    def methods_agree(self) -> bool | None:
        """Do both intervals give the same answer to "is zero lift ruled out"?"""
        if self.resampled_low is None or self.resampled_high is None:
            return None
        resampled_excludes_zero = self.resampled_low > 0 or self.resampled_high < 0
        return self._simple_excludes_zero == resampled_excludes_zero

    @property
    def _simple_excludes_zero(self) -> bool:
        return self.simple.relative_low > 0 or self.simple.relative_high < 0

    def verdict(self, p_value: float) -> str:
        """Better or worse only if the p-value and the resampled interval, if any, both say so."""
        if p_value >= SIGNIFICANT_BELOW:
            return INCONCLUSIVE
        if self.simple.relative_lift > 0:
            return BETTER if self.resampled_low is None or self.resampled_low > 0 else INCONCLUSIVE
        return WORSE if self.resampled_high is None or self.resampled_high < 0 else INCONCLUSIVE

    def note(self, p_value: float) -> str:
        notes = []
        if self._simple_excludes_zero and p_value >= SIGNIFICANT_BELOW:
            notes.append(SUGGESTIVE)
        if self.methods_agree is False:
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


def compare_arms_mix_adjusted(data: pd.DataFrame, rate: str) -> MixAdjustedGap:
    """Compare the arms inside each state x channel x device group, then combine the groups."""
    hits, size = RATES[rate]
    groups = data.set_index([*GROUP, "Arm"])[[hits, size]].unstack("Arm")
    return mantel_haenszel(
        groups[hits][CONTROL].to_numpy(),
        groups[size][CONTROL].to_numpy(),
        groups[hits][VARIANT].to_numpy(),
        groups[size][VARIANT].to_numpy(),
    )


def compare_arms(data: pd.DataFrame, rate: str, by_state: bool = True) -> ArmComparison:
    """Compare the arms and, if `by_state`, check the result by resampling whole states."""
    hits, size = RATES[rate]
    states = data.groupby(["State", "Arm"])[[hits, size]].sum().unstack("Arm")
    control, variant = (states.xs(arm, axis=1, level="Arm") for arm in ARMS)
    low, high = None, None
    if by_state:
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


def lift_columns(result: ArmComparison) -> dict[str, object]:
    """One comparison as table columns, shown with `LIFT_FORMATS`."""
    return {
        "Control": result.simple.control_rate,
        "Variant": result.simple.variant_rate,
        "Difference (pts)": 100 * result.simple.absolute_lift,
        "Diff 95% low": 100 * result.simple.absolute_low,
        "Diff 95% high": 100 * result.simple.absolute_high,
        "Relative lift": result.simple.relative_lift,
        "95% low": result.simple.relative_low,
        "95% high": result.simple.relative_high,
        "p-value": result.simple.p_value,
        "Resampled low": result.resampled_low,
        "Resampled high": result.resampled_high,
        "Methods agree": result.methods_agree,
        "Detectable lift": result.detectable_lift,
    }


def interval_text(row: pd.Series) -> str:
    return f"{row['95% low']:+.1%} to {row['95% high']:+.1%}"
