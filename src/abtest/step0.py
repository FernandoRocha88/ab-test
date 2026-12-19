"""Step 0: can we trust this test?"""

from math import log

import numpy as np
import pandas as pd

from abtest.answer import Answer, Formatter, Rationale, Table, p_value_text
from abtest.data import ARMS, CONTROL, FUNNEL, GROUP, RATES, VARIANT, summarise
from abtest.stats import compare_rates, mantel_haenszel, split_is_uniform, split_test

TITLE = "Step 0: Can we trust this test?"
EXPECTED_STATES = 10
FLAG_BELOW = 0.01  # decision D17
STAGES = {"Clicks": "Clicks", "Quote starts": "Quote_Starts"}
CUTS = {"Overall": None, "Channel": "Channel", "Device": "Device", "Tier": "Tier", "State": "State"}

SPLIT_FORMATS: dict[str, Formatter] = {
    "Control": "{:,.0f}",
    "Variant": "{:,.0f}",
    "Variant share": "{:.1%}",
    "Gap vs 50/50 (pts)": "{:+.2f}",
    "p-value": p_value_text,
}


def answer_step0(data: pd.DataFrame) -> Answer:
    checks = _data_checks(data)
    check_table = Table(
        "Data checks", checks, "Is the table complete and consistent? No arms are compared here."
    )
    failed = checks.loc[checks["Result"] == "Fail", "Check"].str.lower().tolist()
    if failed:
        return _broken_data_answer(failed, check_table)

    split = _traffic_split(data)
    groups = {stage: _group_split(data, column) for stage, column in STAGES.items()}
    joint = _joint_split(data)
    performance = _performance_gap(data)
    cost = _cost_per_policy(data)
    differences = _cost_differences(data)

    joint_formats: dict[str, Formatter] = {"Chi-square": "{:,.1f}", "p-value": p_value_text}
    performance_formats: dict[str, Formatter] = {
        "Control": "{:.3%}",
        "Variant": "{:.3%}",
        "Difference (pts)": "{:+.3f}",
        "Relative lift": "{:+.1%}",
        "95% low": "{:+.1%}",
        "95% high": "{:+.1%}",
        "p-value": p_value_text,
    }
    tables = {
        "data_checks": check_table,
        "traffic_split": Table(
            "Traffic split, overall and by segment",
            split,
            "Did both arms get the same amount of traffic? This is about fairness, not performance. "
            "Gap is the Variant share minus 50%. Flagged means p < 0.01.",
            SPLIT_FORMATS,
        ),
        "joint_split": Table(
            "Joint test: is the split the same in all 40 groups?",
            joint,
            "A small p-value means the split changes from group to group by more than chance.",
            joint_formats,
        ),
        "performance_gap": Table(
            "Performance: simple, mix-adjusted and per click",
            performance,
            "Lift is Variant compared with Control. Mix-adjusted compares the arms inside each of the "
            "40 groups, then combines them with the same weights for both arms. It is a point "
            "estimate, with no range. Binds per click is a sensitivity check.",
            performance_formats,
        ),
        "cost_per_policy": Table(
            "Why Cost per Policy differs",
            cost,
            "Cost per Policy = cost per click / (quote starts per click x throughput). "
            "Share of change shows how much of the total difference each part accounts for. This is arithmetic, not "
            "proof that the Variant caused it.",
            {
                "Control": "{:,.4g}",
                "Variant": "{:,.4g}",
                "Difference": "{:+.1%}",
                "Share of change": "{:.0%}",
            },
        ),
        "cost_differences": Table(
            "Cost per click: Variant minus Control, by group",
            differences,
            "Only a few exact values appear. Real media costs would vary more.",
            {"Variant minus Control ($)": "{:+.0f}"},
        ),
        "cost_pattern": Table(
            "Cost per click ($), in workbook row order",
            _cost_pattern(data),
            "Read each line left to right: cost rises $1 per row, then restarts at the bottom of "
            "the channel's range.",
            {f"{device} {arm}": "{:.2f}" for device in ["Mobile", "Desktop"] for arm in ARMS},
        ),
        "premium_range": Table(
            "Premium per policy ($) across the 40 groups",
            _premium_range(data),
            "A check for implausible values, not a comparison of performance.",
            {name: "{:,.0f}" for name in ["Lowest group", "Overall", "Highest group"]},
        ),
        **{
            f"group_split_{column.lower()}": Table(
                f"Detail: {stage.lower()} split in each group",
                groups[stage],
                "Largest gap first.",
                SPLIT_FORMATS,
            )
            for stage, column in STAGES.items()
        },
    }

    flagged = {stage: int(table["Flagged"].sum()) for stage, table in groups.items()}
    total = len(groups["Clicks"])
    # A few flagged groups can be luck, so this looks at the overall and joint tests.
    overall_flagged = split.loc[split["Cut"] == "Overall", "Flagged"].any()
    uneven = bool(overall_flagged or (joint["p-value"] < FLAG_BELOW).any())
    return Answer(
        title=TITLE,
        headline=_headline(flagged, total, uneven),
        certainty=(
            "High that the table is complete and consistent. "
            + (
                "High that the split is uneven by more than chance; unknown why. "
                if uneven
                else "No sign of an uneven split, but the planned split is not documented. "
            )
            + "The cost data cannot tell us whether the Variant changed cost."
        ),
        tables=tables,
        rationale=_rationale(uneven, flagged, total, joint, performance, cost, differences),
    )


def _headline(flagged: dict[str, int], total: int, uneven: bool) -> str:
    if uneven:
        finding = (
            "Use the results, but treat them as provisional. The data is complete, but traffic is "
            f"uneven inside {flagged['Quote starts']} of {total} state x channel x device groups at "
            f"quote starts and {flagged['Clicks']} at clicks, more than chance would explain."
        )
    else:
        finding = (
            "Use the results, but treat them as provisional. The data is complete and we found no "
            "sign of a lopsided split, but the planned split is not documented."
        )
    return (
        f"{finding} Results depend on an unverified allocation: "
        "assignment logs must be checked before scaling."
    )


# --- Data checks -----------------------------------------------------------------------------


def _data_checks(data: pd.DataFrame) -> pd.DataFrame:
    key = [*GROUP, "Arm"]
    # Tier is joined on, so a gap there is reported by its own check.
    missing_values = int(data.drop(columns="Tier").isna().sum().sum())
    duplicates = int(data.duplicated(key).sum())

    states = data["State"].nunique()
    per_state = data["Channel"].nunique() * data["Device"].nunique() * len(ARMS)
    found = len(data[data["Arm"].isin(ARMS)].drop_duplicates(key))
    missing_combinations = max(states, EXPECTED_STATES) * per_state - found

    # Each funnel step must be no larger than the step before it.
    out_of_order = int((data[FUNNEL].diff(axis=1) > 0).any(axis=1).sum())
    no_tier = sorted(data.loc[data["Tier"].isna(), "State"].unique())

    rows: list[tuple[str, bool, str]] = [
        ("Missing values", missing_values == 0, f"{missing_values} empty cells in {len(data)} rows"),
        ("Duplicate rows", duplicates == 0, f"{duplicates} repeated state/channel/device/arm rows"),
        (
            "Missing combinations",
            missing_combinations == 0,
            f"{found} found, {missing_combinations} missing; {states} of {EXPECTED_STATES} states",
        ),
        ("Funnel order", out_of_order == 0, f"{out_of_order} rows where a step exceeds the one before"),
        (
            "State tiers",
            not no_tier,
            f"no tier for {', '.join(no_tier)}" if no_tier else "every state has a tier",
        ),
    ]
    return pd.DataFrame(
        [(name, "Pass" if passed else "Fail", detail) for name, passed, detail in rows],
        columns=["Check", "Result", "Detail"],
    )


def _broken_data_answer(failed: list[str], checks: Table) -> Answer:
    problems = ", ".join(failed)
    return Answer(
        title=TITLE,
        headline=f"Do not use these results yet. The data failed these checks: {problems}.",
        certainty="High that the data has a problem. Nothing else was calculated.",
        tables={"data_checks": checks},
        rationale=Rationale(
            question="Is the table complete and consistent enough to analyse?",
            metric_and_denominator="Counts of problems found in the table. No rates are calculated.",
            method_and_why="We check the data first, because a result from broken data is not reliable.",
            result_with_range=f"Failed: {problems}. These are exact counts, so there is no range.",
            what_it_does_not_show="Anything about how the Variant performed.",
            assumptions=f"The test should cover {EXPECTED_STATES} states with every channel, device "
            "and arm.",
            how_it_was_checked="Each check is tested on a deliberately damaged copy of the data.",
        ),
    )


# --- Traffic split ---------------------------------------------------------------------------


def _split_row(control: int, variant: int) -> dict[str, object]:
    result = split_test(control, variant)
    return {
        "Control": control,
        "Variant": variant,
        "Variant share": result.variant_share,
        "Gap vs 50/50 (pts)": 100 * (result.variant_share - 0.5),
        "p-value": result.p_value,
        "Flagged": result.p_value < FLAG_BELOW,
    }


def _traffic_split(data: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for stage, column in STAGES.items():
        for cut, by in CUTS.items():
            segments = [("All", data)] if by is None else data.groupby(by)
            for segment, part in segments:
                totals = part.groupby("Arm")[column].sum()
                rows.append(
                    {"Stage": stage, "Cut": cut, "Segment": segment}
                    | _split_row(totals[CONTROL], totals[VARIANT])
                )
    return pd.DataFrame(rows)


def _by_arm(data: pd.DataFrame, column: str) -> pd.DataFrame:
    """One line per test group, with a Control and a Variant column, in workbook order."""
    return data.set_index([*GROUP, "Arm"])[column].unstack("Arm", sort=False)[ARMS]


def _group_split(data: pd.DataFrame, column: str) -> pd.DataFrame:
    pairs = _by_arm(data, column)
    rows = [
        dict(zip(GROUP, group)) | _split_row(control, variant)
        for group, control, variant in zip(pairs.index, pairs[CONTROL], pairs[VARIANT])
    ]
    return pd.DataFrame(rows).sort_values(
        "Gap vs 50/50 (pts)", key=np.abs, ascending=False, ignore_index=True
    )


def _joint_split(data: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for stage, column in STAGES.items():
        pairs = _by_arm(data, column)
        result = split_is_uniform(pairs[CONTROL].to_numpy(), pairs[VARIANT].to_numpy())
        rows.append((stage, result.chi2, result.degrees_of_freedom, result.p_value))
    return pd.DataFrame(rows, columns=["Stage", "Chi-square", "Degrees of freedom", "p-value"])


# --- Performance gap -------------------------------------------------------------------------


def _performance_gap(data: pd.DataFrame) -> pd.DataFrame:
    totals = data.groupby("Arm")[FUNNEL].sum()

    def simple(measure: str, rate: str) -> dict[str, object]:
        hits, denominator = RATES[rate]
        result = compare_rates(
            totals.loc[CONTROL, hits],
            totals.loc[CONTROL, denominator],
            totals.loc[VARIANT, hits],
            totals.loc[VARIANT, denominator],
        )
        return {
            "Measure": measure,
            "Control": result.control_rate,
            "Variant": result.variant_rate,
            "Difference (pts)": 100 * result.absolute_lift,
            "Relative lift": result.relative_lift,
            "95% low": result.relative_low,
            "95% high": result.relative_high,
            "p-value": result.p_value,
        }

    binds, quotes = _by_arm(data, "Binds"), _by_arm(data, "Quote_Starts")
    adjusted = mantel_haenszel(
        binds[CONTROL].to_numpy(),
        quotes[CONTROL].to_numpy(),
        binds[VARIANT].to_numpy(),
        quotes[VARIANT].to_numpy(),
    )
    return pd.DataFrame(
        [
            simple("Throughput, simple", "Throughput"),
            {
                "Measure": "Throughput, mix-adjusted",
                "Control": adjusted.control_rate,
                "Variant": adjusted.variant_rate,
                "Difference (pts)": 100 * adjusted.absolute_lift,
                "Relative lift": adjusted.relative_lift,
            },
            simple("Binds per click", "Binds_per_Click"),
        ]
    )


# --- Cost ------------------------------------------------------------------------------------


def _cost_per_policy(data: pd.DataFrame) -> pd.DataFrame:
    """Split the Cost per Policy change. Logs turn the product into parts that add up."""
    rates = summarise(data, ["Arm"])
    change = {rate: log(rates.loc[VARIANT, rate] / rates.loc[CONTROL, rate]) for rate in rates}
    total = change["Cost_per_Policy"]
    parts = [
        ("Cost per click ($)", "Cost_per_Click", change["Cost_per_Click"]),
        # More quote starts or binds per click lowers Cost per Policy, hence the minus sign.
        ("Quote starts per click", "Quote_Starts_per_Click", -change["Quote_Starts_per_Click"]),
        ("Throughput", "Throughput", -change["Throughput"]),
        ("Cost per Policy ($)", "Cost_per_Policy", total),
    ]
    return pd.DataFrame(
        [
            {
                "Measure": measure,
                "Control": rates.loc[CONTROL, rate],
                "Variant": rates.loc[VARIANT, rate],
                "Difference": rates.loc[VARIANT, rate] / rates.loc[CONTROL, rate] - 1,
                "Share of change": effect / total,
            }
            for measure, rate, effect in parts
        ]
    )


def _cost_per_click(data: pd.DataFrame) -> pd.DataFrame:
    cost, clicks = RATES["Cost_per_Click"]
    return _by_arm(data.assign(Cost_per_Click=data[cost] / data[clicks]), "Cost_per_Click")


def _cost_differences(data: pd.DataFrame) -> pd.DataFrame:
    cost = _cost_per_click(data)
    gap = (cost[VARIANT] - cost[CONTROL]).round().astype(int).rename("Variant minus Control ($)")
    return gap.reset_index().groupby(["Channel", gap.name]).size().reset_index(name="Groups")


def _cost_pattern(data: pd.DataFrame) -> pd.DataFrame:
    wide = _cost_per_click(data).unstack("Device", sort=False)
    wide = wide[[(arm, device) for device in ["Mobile", "Desktop"] for arm in ARMS]]
    wide.columns = [f"{device} {arm}" for arm, device in wide.columns]
    return wide.reset_index().sort_values("Channel", kind="stable", ignore_index=True)


def _premium_range(data: pd.DataFrame) -> pd.DataFrame:
    by_group = summarise(data, [*GROUP, "Arm"])["Premium_per_Policy"].groupby("Arm")
    return pd.DataFrame(
        {
            "Lowest group": by_group.min(),
            "Overall": summarise(data, ["Arm"])["Premium_per_Policy"],
            "Highest group": by_group.max(),
        }
    ).reset_index()


# --- Explanation -----------------------------------------------------------------------------


def _rationale(
    uneven: bool,
    flagged: dict[str, int],
    total: int,
    joint: pd.DataFrame,
    performance: pd.DataFrame,
    cost: pd.DataFrame,
    differences: pd.DataFrame,
) -> Rationale:
    lifts = performance.set_index("Measure")
    simple, clicks = lifts.loc["Throughput, simple"], lifts.loc["Binds per click"]
    adjusted = lifts.loc["Throughput, mix-adjusted", "Relative lift"]
    chi2 = joint.set_index("Stage")["Chi-square"]
    parts = cost.set_index("Measure")
    share = parts["Share of change"]
    steps = differences.groupby("Variant minus Control ($)")["Groups"].sum()
    step_text = ", ".join(f"{gap:+d} dollars in {count} groups" for gap, count in steps.items())

    return Rationale(
        question=(
            "Before asking who won, we ask whether the comparison is fair. Both arms should have "
            "complete data and similar traffic."
        ),
        metric_and_denominator=(
            "Traffic split is the Variant's share of all clicks, and separately of all quote starts. "
            "Throughput is binds divided by quote starts. Binds per click is binds divided by "
            "clicks. Cost per Policy is marketing cost divided by binds. We always add up the counts "
            "first and then divide, so small rows do not count as much as large ones."
        ),
        method_and_why=(
            "Each split is tested against 50/50 and flagged when p < 0.01, a strict limit because we "
            "run many tests. The joint test (chi-square) asks one question of all groups together: "
            "is the split the same everywhere? The mix-adjusted gap (Mantel-Haenszel) compares the "
            "arms only inside the same state, channel and device, then combines the groups. The "
            "p-value for throughput is a pooled two-proportion z-test, and the range on relative "
            "lift uses the log risk ratio. The Cost per Policy change is split using logs, because "
            "its three parts multiply together and logs turn that into parts that add up."
        ),
        result_with_range=(
            f"Flagged groups: {flagged['Quote starts']} of {total} at quote starts and "
            f"{flagged['Clicks']} of {total} at clicks. With a fair 50/50 split, chance alone would "
            f"flag about {total * FLAG_BELOW:.1f}. The joint chi-square is "
            f"{chi2['Quote starts']:,.0f} at quote starts, where about {total - 1} is expected. "
            f"Throughput lift is {simple['Relative lift']:+.1%} "
            f"(95% range {simple['95% low']:+.1%} to {simple['95% high']:+.1%}), and "
            f"{adjusted:+.1%} after adjusting for mix. Binds per click lift is "
            f"{clicks['Relative lift']:+.1%} ({clicks['95% low']:+.1%} to {clicks['95% high']:+.1%}). "
            f"Cost per Policy changes by {parts.loc['Cost per Policy ($)', 'Difference']:+.1%}: "
            f"throughput accounts for {share['Throughput']:.0%} of that, quote starts per click "
            f"{share['Quote starts per click']:.0%} and cost per click "
            f"{share['Cost per click ($)']:.0%}. Cost per click differs by {step_text}."
        ),
        what_it_does_not_show=(
            "When the simple and mix-adjusted gaps agree, differences in state, channel and device "
            "mix are not what drives the result. That does not prove people were assigned at random: "
            "the arms could still differ in something we cannot see, such as age or driving history. "
            + (
                "The split tests show that traffic is uneven, not why. "
                if uneven
                else "Finding no uneven split does not prove that the split was exactly 50/50. "
            )
            + "The Cost per Policy split is arithmetic, not proof of cause: most of it comes through "
            "throughput, and that lift could still be zero. The cost data follows its row "
            "position in the workbook, so it cannot show whether the Variant changed cost; the data "
            "owner should explain how it was made."
        ),
        assumptions=(
            "The planned split was 50/50; the source does not say. One person can click several "
            "times. That may add to uneven clicks, but is unlikely to explain most of it, and it makes "
            "the binds per click range approximate. It cannot explain uneven quote starts, which "
            "count users. We do not know "
            "whether people were assigned at the click or at the quote start, so we show both."
        ),
        how_it_was_checked=(
            "The z-test, ranges, split tests and mix-adjusted relative lift match an independent "
            "statistics library (statsmodels). The throughput range will also be checked by "
            "resampling states in Q1. The data checks were run on deliberately damaged copies of the "
            "data to prove that they can fail. Key numbers match values worked out separately."
        ),
    )
