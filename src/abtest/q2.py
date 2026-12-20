"""Q2: which channels, profitability tiers and devices did better or worse on throughput?"""

import pandas as pd

from abtest.answer import Answer, Rationale, Table, p_value_text
from abtest.compare import (
    BETTER,
    INCONCLUSIVE,
    LIFT_FORMATS,
    PERCENT,
    SIGNIFICANT_BELOW,
    WORSE,
    compare_arms,
    compare_arms_mix_adjusted,
    interval_text,
    lift_columns,
)
from abtest.data import (
    ARMS,
    CONTROL,
    DEVICES,
    DIMENSIONS,
    PAIRS,
    RATES,
    TIERS,
    VARIANT,
    segment_rows,
)
from abtest.stats import STATE_DRAWS, holm, lift_is_uniform
from abtest.step0 import SPLIT_FORMATS, split_row

TITLE = "Q2: Which channels, profitability tiers and devices did better or worse on throughput?"
THROUGHPUT = "Throughput"
DIFFER, NOT_DETECTABLY = "Yes", "Not detectably"

SEGMENT_COLUMNS = [
    "Dimension",
    "Segment",
    "Control",
    "Variant",
    "Difference (pts)",
    "Relative lift",
    "95% low",
    "95% high",
    "p-value",
    "Holm p",
    "Resampled low",
    "Resampled high",
    "Detectable lift",
    "Verdict",
    "Note",
]
CONTEXT_COLUMNS = ["Segment", "Control", "Variant", "Relative lift", "95% low", "95% high"]


def answer_q2(data: pd.DataFrame) -> Answer:
    segments = _segments(data)
    differences = _lift_differences(data)
    mix = _mix_adjusted(data, segments)
    pairs = pd.DataFrame(
        {"Segment": pair}
        | lift_columns(compare_arms(segment_rows(data, pair), THROUGHPUT, by_state=False))
        for pair in PAIRS
    )[CONTEXT_COLUMNS]
    tier_split = _tier_split(data)

    tables = {
        "segments": Table(
            "Throughput by channel, tier and device",
            segments,
            "Throughput is binds / quote starts. Holm p is the p-value after adjusting for testing "
            "seven segments. Better or worse needs a Holm p below 0.05. For channel and device, the "
            "resampled interval, from redrawing whole states, must also rule out zero. It is left "
            "out for tiers, which have too few states (2 to 4) for it to be reliable. Detectable lift is the smallest "
            "true lift one such test would find 80% of the time. It is a best case: it ignores the "
            "Holm adjustment and differences between states.",
            LIFT_FORMATS,
        ),
        "tier_split": Table(
            "Read with the tier results: traffic split inside each tier (quote starts)",
            tier_split,
            "A fair 50/50 split would give Variant half of each tier. Flagged means p < 0.01. An "
            "uneven split does not change a rate by itself, but it is a sign that people may not "
            "have been assigned at random.",
            SPLIT_FORMATS,
        ),
        "channel_by_device": Table(
            "Read with the channel results: each channel split by device",
            pairs,
            "Context only, with no verdicts: these four groups will be tested separately in the "
            "Channel x Device extension. Each channel average mixes two different device results.",
            LIFT_FORMATS,
        ),
        "lift_differences": Table(
            "Do segments respond differently?",
            differences,
            "One test for each dimension: do all its segments share the same relative lift? The "
            "three tiers are tested together. Holm p adjusts for running three tests.",
            {"Chi-square": "{:.2f}", "p-value": p_value_text, "Holm p": p_value_text},
        ),
        "mix_adjusted": Table(
            "Is uneven traffic mix driving the lifts?",
            mix,
            "Mix-adjusted compares the arms inside each state, channel and device, then combines "
            "the groups with the same weights for both arms. It is a point estimate, with no range.",
            {
                "Relative lift": PERCENT,
                "Mix-adjusted lift": PERCENT,
                "Change (pts)": "{:+.1f}",
            },
        ),
    }
    return Answer(
        title=TITLE,
        headline=_headline(segments, differences, pairs),
        certainty=_certainty(segments, differences),
        tables=tables,
        rationale=_rationale(segments, differences, mix, tier_split),
    )


# --- Results ---------------------------------------------------------------------------------


def _segments(data: pd.DataFrame) -> pd.DataFrame:
    """One line per segment. All seven form one Holm family (decision D16)."""
    # Tiers have too few states to resample (decision D45).
    compared = {
        (dimension, segment): compare_arms(
            segment_rows(data, segment), THROUGHPUT, by_state=dimension != "Tier"
        )
        for dimension, segments in DIMENSIONS.items()
        for segment in segments
    }
    adjusted = holm([result.simple.p_value for result in compared.values()])
    return pd.DataFrame(
        {
            "Dimension": dimension,
            "Segment": segment,
            **lift_columns(result),
            "Holm p": p_value,
            "Verdict": result.verdict(p_value),
            "Note": result.note(p_value),
        }
        for ((dimension, segment), result), p_value in zip(compared.items(), adjusted)
    )[SEGMENT_COLUMNS]


def _lift_differences(data: pd.DataFrame) -> pd.DataFrame:
    hits, size = RATES[THROUGHPUT]
    rows = []
    for dimension, segments in DIMENSIONS.items():
        totals = data.groupby([dimension, "Arm"])[[hits, size]].sum()
        control, variant = (totals.xs(arm, level="Arm").loc[segments] for arm in ARMS)
        result = lift_is_uniform(
            control[hits].to_numpy(),
            control[size].to_numpy(),
            variant[hits].to_numpy(),
            variant[size].to_numpy(),
        )
        rows.append((dimension, result.chi2, result.degrees_of_freedom, result.p_value))
    table = pd.DataFrame(rows, columns=["Dimension", "Chi-square", "Degrees of freedom", "p-value"])
    table["Holm p"] = holm(table["p-value"].tolist())
    table["Lifts differ"] = [
        DIFFER if p_value < SIGNIFICANT_BELOW else NOT_DETECTABLY for p_value in table["Holm p"]
    ]
    return table


def _mix_adjusted(data: pd.DataFrame, segments: pd.DataFrame) -> pd.DataFrame:
    table = segments[["Dimension", "Segment", "Relative lift"]].copy()
    table["Mix-adjusted lift"] = [
        compare_arms_mix_adjusted(segment_rows(data, segment), THROUGHPUT).relative_lift
        for segment in table["Segment"]
    ]
    table["Change (pts)"] = 100 * (table["Mix-adjusted lift"] - table["Relative lift"])
    return table


def _tier_split(data: pd.DataFrame) -> pd.DataFrame:
    totals = data.groupby(["Tier", "Arm"])["Quote_Starts"].sum()
    return pd.DataFrame(
        {"Segment": tier} | split_row(totals[tier, CONTROL], totals[tier, VARIANT])
        for tier in TIERS
    )


# --- Explanation -----------------------------------------------------------------------------


def _join(items: list[str]) -> str:
    return " and ".join([", ".join(items[:-1]), items[-1]] if len(items) > 1 else items)


def _with_lift(rows: pd.DataFrame) -> list[str]:
    return [
        f"{row['Segment']} ({row['Relative lift']:+.1%}{'; ' + row['Note'] if row['Note'] else ''})"
        for _, row in rows.iterrows()
    ]


def _dimensions(differences: pd.DataFrame, answer: str) -> list[str]:
    return differences.loc[differences["Lifts differ"] == answer, "Dimension"].str.lower().tolist()


def device_split_text(pairs: pd.DataFrame, channel: str) -> str:
    """A channel's lift on each device, with its range."""
    rows = pairs.set_index("Segment")
    parts = [
        f"{row['Relative lift']:+.1%} on {device} ({interval_text(row)})"
        for device in DEVICES
        for row in [rows.loc[f"{channel} {device}"]]
    ]
    return f"{channel} is {' and '.join(parts)}"


def _headline(segments: pd.DataFrame, differences: pd.DataFrame, pairs: pd.DataFrame) -> str:
    found = {
        verdict: _with_lift(segments[segments["Verdict"] == verdict])
        for verdict in (BETTER, WORSE, INCONCLUSIVE)
    }
    clear = [
        f"{word} on {_join(found[verdict])}"
        for verdict, word in [(BETTER, "better"), (WORSE, "worse")]
        if found[verdict]
    ]
    if clear:
        parts = [f"On throughput, the Variant does {', and '.join(clear)}."]
    else:
        parts = ["No segment is clearly better or worse on throughput."]
    if found[INCONCLUSIVE]:
        parts.append(f"Inconclusive, meaning we cannot tell yet: {_join(found[INCONCLUSIVE])}.")

    parts.append(
        f"Read each channel with its device split (context only, not yet tested): "
        f"{device_split_text(pairs, 'Aggregator')}; {device_split_text(pairs, 'Search')}."
    )

    differ, same = (_dimensions(differences, answer) for answer in (DIFFER, NOT_DETECTABLY))
    if differ:
        parts.append(f"Tested directly, the lift differs by {_join(differ)}.")
    if same:
        parts.append(f"We found no detectable difference in lift by {_join(same)}.")
    return " ".join(parts)


def _certainty(segments: pd.DataFrame, differences: pd.DataFrame) -> str:
    clear = segments.loc[segments["Verdict"] != INCONCLUSIVE, "Segment"].tolist()
    differ = _dimensions(differences, DIFFER)
    text = ""
    if clear:
        text += (
            f"High that the results for {_join(clear)} are more than chance: they hold after "
            "adjusting for seven tests. "
        )
    if differ:
        text += f"High that the lift differs by {_join(differ)}. "
    if len(clear) < len(segments):
        text += "Low on the inconclusive segments: a real gain or loss could still be there. "
    return text + (
        "We settled on these segments and rules after seeing exploratory results, so all "
        "verdicts are provisional until a new test confirms them. They also depend on checking "
        "the assignment logs (Step 0)."
    )


def _rationale(
    segments: pd.DataFrame, differences: pd.DataFrame, mix: pd.DataFrame, tier_split: pd.DataFrame
) -> Rationale:
    segment_text = "; ".join(
        f"{row['Segment']} {row['Relative lift']:+.1%} ({interval_text(row)}, Holm p "
        f"{p_value_text(row['Holm p'])})"
        for _, row in segments.iterrows()
    )
    difference_text = ", ".join(
        f"{row['Dimension'].lower()} {p_value_text(row['Holm p'])}"
        for _, row in differences.iterrows()
    )
    shares = ", ".join(
        f"{row['Segment']} {row['Variant share']:.1%}" for _, row in tier_split.iterrows()
    )
    same_direction = (mix["Relative lift"] * mix["Mix-adjusted lift"] > 0).all()

    return Rationale(
        question=(
            "In which channels, profitability tiers and devices did the Variant sell more or fewer "
            "policies per quote started, and do those segments really respond differently?"
        ),
        metric_and_denominator=(
            "Throughput is binds divided by quote starts. Counts are added up inside each segment "
            "first, then divided. Relative lift is the gap between the arms as a percentage of the "
            "Control rate, so segments with different starting rates can be compared."
        ),
        method_and_why=(
            "Each segment gets the same test as Q1. The p-value (pooled two-proportion z-test) says "
            "how often a gap this large would appear by luck if the arms were the same. The range "
            "(log risk ratio) shows which lifts fit the data. Testing seven segments gives luck seven chances, so "
            "the Holm adjustment asks for stronger evidence: the smallest p-value is multiplied by "
            "7, the next by 6, and so on, and an adjusted p-value is never lower than that of a stronger result. For channel and device, we also redraw the 10 states at "
            f"random {STATE_DRAWS:,} times, and a verdict must hold there too. One segment being "
            "clear and another not does not prove they differ, so we test that directly. Cochran's "
            "Q test measures how far each segment's lift is from their shared weighted average. "
            "The three tiers go into one test, so we do not pick the most different pair."
        ),
        result_with_range=(
            f"{segment_text}. Holm p for a difference in lift: {difference_text}. Adjusting for "
            f"traffic mix moves a lift by at most {mix['Change (pts)'].abs().max():.1f} percentage "
            "points" + (" and never changes its direction." if same_direction else ".")
        ),
        what_it_does_not_show=(
            "Segments overlap: every shopper is counted once by channel, once by tier and once by "
            "device. The seven results are three views of the same people, not seven separate "
            "findings, and their gains cannot be added. A one-way result can also hide opposite "
            "results inside it, which is why channel is shown with its device split. Inconclusive "
            "means we cannot tell yet, not that nothing happened. No detectable difference between "
            "tiers does not prove that tiers respond the same way."
        ),
        assumptions=(
            f"The arms are comparable, which Step 0 could not confirm. Variant's share of quote "
            f"starts by tier is {shares}, against an assumed 50%. The mix adjustment allows for "
            "state, channel and device, but not for anything we cannot see. The tests treat every "
            "shopper as independent. Resampling states checks this for channel and device. For "
            "tiers, with 2 to 4 states each, it cannot be checked, so their ranges may be too "
            "narrow. The difference tests make the same assumption. We settled on the segments and "
            "rules after seeing exploratory results, which makes lucky findings more likely than "
            "the p-values suggest."
        ),
        how_it_was_checked=(
            "The z-test, ranges, Holm adjustment, mix adjustment and difference test were checked "
            "against an independent statistics library (statsmodels). Lifts and adjusted p-values "
            "match the reference values worked out before this code was written. Made-up tests "
            "confirm that the answer changes when every segment wins, when none does, and when one "
            "state alone creates the win."
        ),
    )
