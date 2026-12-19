"""Short text and one chart for Q1. Both only display the answer; they calculate no statistics."""

import pandas as pd
from matplotlib.figure import Figure

from abtest.answer import Answer
from abtest.compare import BETTER, INCONCLUSIVE, WORSE
from abtest.data import DEVICES, PAIRS
from abtest.q1 import ALL, BIND_COMPLETE, STEPS, THROUGHPUT

MARKS = {BETTER: "▲", WORSE: "▼", INCONCLUSIVE: " "}
# What each step means for a shopper.
PLAIN = dict(zip(STEPS, ["finish the quote", "start to buy", "complete the purchase"]))
STAGES = ["Quote start", "Quote complete", "Bind start", "Bind"]
SEGMENTS = [ALL, *PAIRS]
OPENING = {
    BETTER: "The Variant sold more policies per quote started.",
    WORSE: "The Variant sold fewer policies per quote started.",
    INCONCLUSIVE: "No clear winner. The gap is small enough to be luck.",
}

CONTROL_COLOUR, VARIANT_COLOUR = "#9aa5b1", "#2563eb"
VERDICT_COLOURS = {BETTER: "#15803d", WORSE: "#b91c1c"}
UNCLEAR_COLOUR = "#c9ced6"


def _rows(answer: Answer) -> pd.DataFrame:
    """Overall and the four channel x device groups, by segment and metric."""
    overall = answer.tables["overall"].data.assign(Segment=ALL)
    pairs = answer.tables["funnel_by_channel_device"].data
    return pd.concat([overall, pairs]).set_index(["Segment", "Metric"])


def _label(segment: str) -> str:
    return "Overall" if segment == ALL else segment


def brief(answer: Answer) -> str:
    """Answer the two parts of Q1 in one screen of text."""
    rows = _rows(answer)
    total = rows.loc[(ALL, THROUGHPUT)]
    lines = [
        "Q1, PART 1: HOW DID THE TEST PERFORM?",
        "",
        OPENING[total["Verdict"]],
        f"Of every 1,000 quotes started, Control sold {1000 * total['Control']:.1f} policies and "
        f"Variant {1000 * total['Variant']:.1f}.",
        f"That is {total['Relative lift']:+.1%}, but the true change could be anywhere from "
        f"{total['95% low']:+.1%} to {total['95% high']:+.1%}.",
        "",
        f"{'':33}{'Control':>9}{'Variant':>9}{'Change':>9}   Result",
    ]
    for metric in [*STEPS, THROUGHPUT]:
        row = rows.loc[(ALL, metric)]
        lines.append(
            f"{metric:33}{row['Control']:>9.1%}{row['Variant']:>9.1%}"
            f"{row['Relative lift']:>+9.1%}   {row['Verdict']}"
        )

    lines += [
        "",
        "Q1, PART 2: WHERE IS THE LIFT OR DROP-OFF?",
        "",
        f"{'Change, Variant vs Control':27}"
        + "".join(f"{name:>13}" for name in ["", "Aggregator", "Aggregator", "Search", "Search"]),
        f"{'':27}"
        + "".join(f"{name:>13}" for name in ["Overall", "Mobile", "Desktop", "Mobile", "Desktop"]),
    ]
    for step in STEPS:
        cells = [rows.loc[(segment, step)] for segment in SEGMENTS]
        lines.append(
            f"{step:27}"
            + "".join(f"{row['Relative lift']:>+11.1%} {MARKS[row['Verdict']]}" for row in cells)
        )
    lines += ["▲ clearly better   ▼ clearly worse   no mark: we cannot tell", ""]

    for name, verdict in [("Lift", BETTER), ("Drop-off", WORSE)]:
        places = []
        for step in STEPS:
            found = [_label(x) for x in SEGMENTS if rows.loc[(x, step), "Verdict"] == verdict]
            if found:
                places.append(f"{step} ({', '.join(found)})")
        lines.append(f"{name + ':':10}{'; '.join(places) or 'no clear one at any step'}.")

    device = answer.tables["funnel_by_device"].data.set_index(["Segment", "Metric"])
    final = [device.loc[(name, BIND_COMPLETE)] for name in DEVICES]
    if {row["Verdict"] for row in final} == {BETTER, WORSE}:
        mobile, desktop = (row["Relative lift"] for row in final)
        lines.append(
            f"{'Hidden:':10}{BIND_COMPLETE} is {mobile:+.1%} on all Mobile and {desktop:+.1%} on all "
            "Desktop, in opposite directions."
        )

    worst = min(STEPS, key=lambda step: rows.loc[(ALL, step), "Control"])
    lost = 1 - rows.loc[(ALL, worst), ["Control", "Variant"]]
    lines.append(
        f"{'Both arms:':10} the largest loss of shoppers is at {worst} "
        f"({lost['Control']:.0%} Control, {lost['Variant']:.0%} Variant leave)."
    )

    lines += ["", "Provisional until the assignment logs are checked (Step 0)."]
    return "\n".join(lines)


def funnel_chart(answer: Answer) -> Figure:
    """Top: how many shoppers are left at each stage. Bottom: how much Variant changed each step."""
    rows = _rows(answer)
    figure = Figure(figsize=(20, 9.5), layout="constrained")
    axes = figure.subplots(2, len(SEGMENTS), sharey="row", sharex="row")

    for column, segment in enumerate(SEGMENTS):
        top, bottom = axes[0, column], axes[1, column]

        for arm, shift, colour in [
            ("Control", -0.2, CONTROL_COLOUR),
            ("Variant", 0.2, VARIANT_COLOUR),
        ]:
            left = [1.0]
            for step in STEPS:
                left.append(left[-1] * rows.loc[(segment, step), arm])
            places = [stage + shift for stage in range(len(STAGES))]
            top.barh(places, left, height=0.38, color=colour, label=arm)
            for place, share in zip(places, left):
                top.text(share + 0.02, place, f"{share:.1%}", va="center", fontsize=10)
        top.set_title(_label(segment), fontsize=14, fontweight="bold")
        top.set_xlim(0, 1.25)
        top.set_yticks(range(len(STAGES)), STAGES, fontsize=11)
        top.set_xticks([])

        for place, metric in enumerate([*STEPS, THROUGHPUT]):
            row = rows.loc[(segment, metric)]
            lift, low, high = (100 * row[name] for name in ["Relative lift", "95% low", "95% high"])
            untested = row["Verdict"] not in (BETTER, WORSE, INCONCLUSIVE)
            bottom.barh(
                place,
                lift,
                height=0.6,
                color="white" if untested else VERDICT_COLOURS.get(row["Verdict"], UNCLEAR_COLOUR),
                edgecolor="#4b5563" if untested else "none",
                hatch="///" if untested else None,
            )
            bottom.plot([low, high], [place, place], color="#111827", linewidth=1.2)
            bottom.text(43, place, f"{lift:+.1f}%", va="center", ha="left", fontsize=11)
        bottom.axvline(0, color="#111827", linewidth=0.8)
        bottom.axhline(2.5, color="#9ca3af", linewidth=0.8, linestyle=":")
        bottom.set_xlim(-36, 62)
        bottom.set_xticks([-20, 0, 20], ["-20%", "0", "+20%"])
        names = [*(f"{step}\n({PLAIN[step]})" for step in STEPS), "Throughput\n(all steps together)"]
        bottom.set_yticks(range(len(names)), names, fontsize=11)

    for row_axes in axes:
        row_axes[0].invert_yaxis()
        for axis in row_axes:
            axis.spines[["top", "right", "left"]].set_visible(False)
            axis.tick_params(left=False)
    axes[0, 0].set_ylabel("Share of quote starts\nstill in the funnel", fontsize=12)
    axes[1, 0].set_ylabel("Change at each step,\nVariant vs Control", fontsize=12)
    axes[0, 0].legend(loc="lower right", frameon=False, fontsize=11)

    total = rows.loc[(ALL, THROUGHPUT)]
    figure.suptitle(
        f"{OPENING[total['Verdict']]} Throughput {total['Relative lift']:+.1%} "
        f"({total['95% low']:+.1%} to {total['95% high']:+.1%})",
        fontsize=17,
        fontweight="bold",
    )
    figure.supxlabel(
        "Green: clearly better.  Red: clearly worse.  Grey: we cannot tell.  "
        "Striped: tested in Q2.  Black line: 95% range.  "
        "Provisional until assignment logs are checked.",
        fontsize=12,
    )
    return figure
