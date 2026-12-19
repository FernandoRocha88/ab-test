"""Q1: how did the test perform overall, and where in the funnel does the change appear?"""

from math import log1p

import pandas as pd

from abtest.answer import Answer, Formatter, Rationale, Table, p_value_text
from abtest.compare import BETTER, INCONCLUSIVE, WORSE, ArmComparison, compare_arms
from abtest.stats import STATE_DRAWS, holm

TITLE = "Q1: How did the test perform, and where in the funnel does the change appear?"

THROUGHPUT = "Throughput"
QUOTE_COMPLETE, BIND_START = "Quote Complete Rate", "Bind Start Rate"
BIND_COMPLETE = "Bind Complete Rate"
STEPS = [QUOTE_COMPLETE, BIND_START, BIND_COMPLETE]
METRICS = [THROUGHPUT, *STEPS]

ALL = "All"
DEVICES, CHANNELS = ["Mobile", "Desktop"], ["Aggregator", "Search"]
PAIRS = [f"{channel} {device}" for channel in CHANNELS for device in DEVICES]
# The step rates inside one family are Holm-adjusted together (decision D36).
FAMILIES = [[ALL], [*DEVICES, *CHANNELS], PAIRS]

PERCENT = "{:+.1%}"
FORMATS: dict[str, Formatter] = {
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
OVERALL_COLUMNS = [
    "Metric",
    "Role",
    "Control",
    "Variant",
    "Difference (pts)",
    "Diff 95% low",
    "Diff 95% high",
    "Relative lift",
    "95% low",
    "95% high",
    "p-value",
    "Holm p",
    "Verdict",
]
RELIABILITY_COLUMNS = [
    "Metric",
    "Relative lift",
    "95% low",
    "95% high",
    "Resampled low",
    "Resampled high",
    "Methods agree",
    "Detectable lift",
    "Verdict",
]
SEGMENT_COLUMNS = [
    "Segment",
    *[column for column in OVERALL_COLUMNS if column not in ("Role", "Verdict")],
    "Resampled low",
    "Resampled high",
    "Detectable lift",
    "Verdict",
    "Note",
]


def answer_q1(data: pd.DataFrame) -> Answer:
    results = _results(data)
    overall = results[results["Segment"] == ALL]
    split = _throughput_split(results)

    def segment_table(title: str, segments: list[str], note: str) -> Table:
        rows = results[results["Segment"].isin(segments)]
        note += (
            " Detectable lift is a best case: it ignores the Holm adjustment and differences "
            "between states."
        )
        return Table(title, rows[SEGMENT_COLUMNS].reset_index(drop=True), note, FORMATS)

    tables = {
        "overall": Table(
            "Overall: Control and Variant at each funnel step",
            overall[OVERALL_COLUMNS].reset_index(drop=True),
            "Throughput (binds / quote starts) is the primary metric and decides the result. The "
            "three step rates are diagnostics: they show where the change appears. Holm p is the "
            "p-value after adjusting for testing three steps.",
            FORMATS,
        ),
        "reliability": Table(
            "How reliable is the overall result?",
            overall[RELIABILITY_COLUMNS].reset_index(drop=True),
            "Resampled is a second 95% interval, from redrawing whole states. Methods agree means "
            "both intervals give the same answer on whether zero lift is ruled out. Detectable lift "
            "is the smallest true lift one such test would find 80% of the time. It is a best case "
            "where the resampled interval is wider.",
            FORMATS,
        ),
        "throughput_split": Table(
            "Where the throughput change comes from (log lift x 100)",
            split,
            "A log lift is a percentage change rescaled so that steps can be added. Read small "
            "numbers as roughly a percentage change. The three steps add up exactly to Throughput. This is arithmetic, not proof of cause.",
            {metric: "{:+.2f}" for metric in METRICS},
        ),
        "funnel_by_device": segment_table(
            "Funnel by device",
            DEVICES,
            "Step rates are Holm-adjusted across the 12 device and channel results. Q2 gives the "
            "verdicts on throughput.",
        ),
        "funnel_by_channel": segment_table(
            "Funnel by channel",
            CHANNELS,
            "Read with the next table: each channel mixes Mobile and Desktop, and device matters.",
        ),
        "funnel_by_channel_device": segment_table(
            "Funnel by channel and device (our extension)",
            PAIRS,
            "Step rates are Holm-adjusted across these 12 results. A resampled interval that ends at "
            "0.0% is borderline: another set of random draws could change that verdict.",
        ),
    }

    lookup = results.set_index(["Segment", "Metric"])
    return Answer(
        title=TITLE,
        headline=_headline(lookup),
        certainty=_certainty(lookup),
        tables=tables,
        rationale=_rationale(lookup, split.set_index("Segment")),
    )


# --- Results ---------------------------------------------------------------------------------


def _segment_rows(data: pd.DataFrame, segment: str) -> pd.DataFrame:
    if segment == ALL:
        return data
    for value in segment.split():
        column = "Channel" if value in CHANNELS else "Device"
        data = data[data[column] == value]
    return data


def _results(data: pd.DataFrame) -> pd.DataFrame:
    """One line per segment and metric."""
    rows = []
    for family in FAMILIES:
        compared = {
            (segment, metric): compare_arms(
                _segment_rows(data, segment), metric.replace(" ", "_")
            )
            for segment in family
            for metric in METRICS
        }
        steps = [key for key in compared if key[1] != THROUGHPUT]
        adjusted = dict(zip(steps, holm([compared[key].simple.p_value for key in steps])))
        rows += [
            _row(segment, metric, result, adjusted.get((segment, metric)))
            for (segment, metric), result in compared.items()
        ]
    return pd.DataFrame(rows)


def _row(
    segment: str, metric: str, result: ArmComparison, adjusted_p: float | None
) -> dict[str, object]:
    simple = result.simple
    if metric == THROUGHPUT and segment != ALL:
        # Q2 adjusts these for testing many segments, so it gives the verdict.
        verdict, note = "See Q2", ""
    else:
        p_value = simple.p_value if adjusted_p is None else adjusted_p
        verdict, note = result.verdict(p_value), result.note(p_value)
    return {
        "Segment": segment,
        "Metric": metric,
        "Role": "Primary" if metric == THROUGHPUT else "Diagnostic",
        "Control": simple.control_rate,
        "Variant": simple.variant_rate,
        "Difference (pts)": 100 * simple.absolute_lift,
        "Diff 95% low": 100 * simple.absolute_low,
        "Diff 95% high": 100 * simple.absolute_high,
        "Relative lift": simple.relative_lift,
        "95% low": simple.relative_low,
        "95% high": simple.relative_high,
        "p-value": simple.p_value,
        "Holm p": adjusted_p,
        "Resampled low": result.resampled_low,
        "Resampled high": result.resampled_high,
        "Methods agree": result.methods_agree,
        "Detectable lift": result.detectable_lift,
        "Verdict": verdict,
        "Note": note,
    }


def _throughput_split(results: pd.DataFrame) -> pd.DataFrame:
    """Throughput is the three step rates multiplied, so their log lifts add up to its own."""
    logs = results.assign(Log_lift=100 * results["Relative lift"].map(log1p))
    wide = logs.pivot(index="Segment", columns="Metric", values="Log_lift")
    order = [segment for family in FAMILIES for segment in family]
    wide = wide.loc[order, [*STEPS, THROUGHPUT]]
    wide.columns.name = None
    return wide.reset_index()


# --- Explanation -----------------------------------------------------------------------------


def _interval(row: pd.Series) -> str:
    return f"{row['95% low']:+.1%} to {row['95% high']:+.1%}"


def _opposite_devices(lookup: pd.DataFrame) -> bool:
    """Is the final step clearly better on one device and clearly worse on the other?"""
    verdicts = {lookup.loc[(device, BIND_COMPLETE), "Verdict"] for device in DEVICES}
    return verdicts == {BETTER, WORSE}


def _headline(lookup: pd.DataFrame) -> str:
    total = lookup.loc[(ALL, THROUGHPUT)]
    opening = {
        BETTER: "The Variant performs better overall.",
        WORSE: "The Variant performs worse overall.",
        INCONCLUSIVE: "Overall we cannot call a winner.",
    }[total["Verdict"]]
    parts = [
        f"{opening} Throughput is {total['Control']:.3%} for Control and {total['Variant']:.3%} for "
        f"Variant, a lift of {total['Relative lift']:+.1%} (95% range {_interval(total)})."
    ]

    changed = [
        f"{step} ({lookup.loc[(ALL, step), 'Relative lift']:+.1%})"
        for step in STEPS
        if lookup.loc[(ALL, step), "Verdict"] != INCONCLUSIVE
    ]
    if changed:
        parts.append(f"In the overall funnel, a clear change appears in {' and '.join(changed)}.")
    else:
        parts.append("No single funnel step shows a clear overall change.")

    if _opposite_devices(lookup):
        mobile, desktop = (lookup.loc[(d, BIND_COMPLETE), "Relative lift"] for d in DEVICES)
        sentence = (
            "At the final step, Mobile and Desktop move in opposite directions "
            f"({BIND_COMPLETE} {mobile:+.1%} and {desktop:+.1%})"
        )
        if lookup.loc[(ALL, BIND_COMPLETE), "Verdict"] == INCONCLUSIVE:
            sentence += ", so the flat average hides two clear changes"
        parts.append(f"{sentence}.")
        mobile, desktop = (lookup.loc[(d, THROUGHPUT), "Relative lift"] for d in DEVICES)
        if mobile * desktop < 0:
            parts.append(
                f"Throughput follows the same pattern ({mobile:+.1%} and {desktop:+.1%}; Q2 tests "
                "whether these hold up)."
            )
    return " ".join(parts)


def _certainty(lookup: pd.DataFrame) -> str:
    total = lookup.loc[(ALL, THROUGHPUT)]
    if total["Verdict"] == INCONCLUSIVE:
        text = (
            "Low on the overall winner. The test could reliably detect a lift of about "
            f"{total['Detectable lift']:.0%} or more, so a smaller gain or loss could be missed. "
        )
        if not total["Methods agree"]:
            text += (
                "The two methods disagree: the standard test and resampling states give different "
                "answers, so we state the weaker one. "
            )
    else:
        text = "High that the overall gap is more than chance: both methods agree. "
    if _opposite_devices(lookup):
        text += (
            "High that the final step moves differently on Mobile and Desktop: both changes pass "
            "both methods. "
        )
    return text + "All results are provisional until the assignment logs are checked (Step 0)."


def _rationale(lookup: pd.DataFrame, split: pd.DataFrame) -> Rationale:
    total = lookup.loc[(ALL, THROUGHPUT)]
    parts = split.loc[ALL]
    step_text = ", ".join(f"{step} {parts[step]:+.2f}" for step in STEPS)
    disputed = [
        f"{segment} {metric}"
        for (segment, metric), row in lookup.iterrows()
        if not row["Methods agree"]
    ]
    quote, bind = lookup.loc[(ALL, QUOTE_COMPLETE)], lookup.loc[(ALL, BIND_COMPLETE)]

    result = (
        f"Throughput lift is {total['Difference (pts)']:+.3f} percentage points, or "
        f"{total['Relative lift']:+.1%} (95% range {_interval(total)}; resampling states gives "
        f"{total['Resampled low']:+.1%} to {total['Resampled high']:+.1%}; p = "
        f"{p_value_text(total['p-value'])}). Split by step, in log lift x 100: {step_text}. "
        f"Together they make {parts[THROUGHPUT]:+.2f}."
    )
    if _opposite_devices(lookup):
        mobile, desktop = (lookup.loc[(d, BIND_COMPLETE)] for d in DEVICES)
        result += (
            f" {BIND_COMPLETE} changes by {mobile['Relative lift']:+.1%} on Mobile "
            f"({_interval(mobile)}) and {desktop['Relative lift']:+.1%} on Desktop "
            f"({_interval(desktop)}), but only "
            f"{lookup.loc[(ALL, BIND_COMPLETE), 'Relative lift']:+.1%} overall."
        )

    limits = (
        "The step rates do not prove which step caused the change. Each later step only includes "
        "people who passed the one before, and the Variant can change who those people are. "
    )
    if total["Verdict"] == INCONCLUSIVE:
        limits += (
            "Inconclusive means we cannot tell yet, not that nothing happened. "
        )
    limits += (
        "A flat average can also hide a gain in one group and a loss in another, which is why we "
        "show device and channel."
    )

    return Rationale(
        question=(
            "Did the Variant turn more quote starts into policies, and at which step of the funnel "
            "does the change appear?"
        ),
        metric_and_denominator=(
            "Throughput is binds divided by quote starts. Quote Complete Rate is quote completes "
            "divided by quote starts. Bind Start Rate is bind starts divided by quote completes. "
            "Bind Complete Rate is binds divided by bind starts. Counts are added up first, then "
            "divided. Absolute lift is the gap in percentage points. Relative lift is that gap as a "
            "percentage of the Control rate."
        ),
        method_and_why=(
            "One metric, throughput, decides the result, so we cannot pick whichever metric looks "
            "best. The p-value is a pooled two-proportion z-test: it says how often a gap this large "
            "would appear by luck if the arms were the same. The absolute range is an unpooled Wald "
            "interval: the gap plus or minus about two standard errors. The relative range uses the "
            "log risk ratio: the same idea applied to Variant divided by Control. The Holm adjustment asks for "
            "stronger evidence when several steps or segments are tested. Throughput is the three "
            "step rates multiplied together, and logs turn that into parts that add up. The second "
            f"interval redraws the 10 states at random {STATE_DRAWS:,} times, which allows for "
            "states behaving differently. We say better or worse only when the p-value is below "
            "0.05 and the resampled interval also rules out zero."
        ),
        result_with_range=result,
        what_it_does_not_show=limits,
        assumptions=(
            "The arms are comparable, which Step 0 could not confirm. The standard test treats every "
            "person as independent, which can make ranges too narrow when states differ. The resampled "
            f"range is {_relative_width(quote):.1f} times as wide as the standard one for "
            f"{QUOTE_COMPLETE}, but {_relative_width(bind):.1f} times as wide for {BIND_COMPLETE}. "
            "So resampling is not always the stricter check, and with only 10 states it is itself "
            "approximate. That is why a verdict must pass both methods. The detectable lift assumes "
            "one test at the 5% level and 80% power, so it is a best case."
        ),
        how_it_was_checked=(
            "The z-test, ranges, Holm adjustment and detectable lift were checked against an "
            "independent statistics library (statsmodels). The step parts add up to the throughput "
            "change in every view. "
            + (
                "The two intervals disagree on whether zero is ruled out for: "
                f"{', '.join(disputed)}. Where we give a verdict on these, it is the weaker one, "
                "inconclusive. "
                if disputed
                else "The two intervals agree on every result. "
            )
            + "Made-up tests confirm that the verdict can also come out better or worse."
        ),
    )


def _relative_width(row: pd.Series) -> float:
    """Width of the resampled interval compared with the standard one."""
    return (row["Resampled high"] - row["Resampled low"]) / (row["95% high"] - row["95% low"])
