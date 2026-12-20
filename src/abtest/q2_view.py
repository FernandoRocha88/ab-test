"""Short text and one chart for Q2. Both only display the answer; they calculate no statistics."""

from matplotlib.figure import Figure

from abtest.answer import Answer, p_value_text
from abtest.compare import BETTER, INCONCLUSIVE, WORSE, interval_text
from abtest.data import CHANNELS, DEVICES
from abtest.q1_view import UNCLEAR_COLOUR, VERDICT_COLOURS
from abtest.q2 import DIFFER, device_split_text


def brief(answer: Answer) -> str:
    """Answer the two parts of Q2 in one screen of text."""
    segments = answer.tables["segments"].data
    shares = answer.tables["tier_split"].data.set_index("Segment")["Variant share"]
    lines = [
        "Q2, PART 1: THROUGHPUT BY CHANNEL, PROFITABILITY TIER AND DEVICE",
        "",
        f"{'':12}{'Control':>8}{'Variant':>9}{'Change':>9}  {'95% range':16}{'Holm p':>8}  Result",
    ]
    previous = None
    for _, row in segments.iterrows():
        if row["Dimension"] != previous:
            lines.append(f"{row['Dimension']}:")
            previous = row["Dimension"]
        result = row["Verdict"] + (f" ({row['Note']})" if row["Note"] else "")
        if row["Segment"] in shares:
            result += f" (Variant had {shares[row['Segment']]:.1%} of traffic)"
        lines.append(
            f"  {row['Segment']:10}{row['Control']:>8.2%}{row['Variant']:>9.2%}"
            f"{row['Relative lift']:>+9.1%}  {interval_text(row):16}"
            f"{p_value_text(row['Holm p']):>8}  {result}"
        )

    lines += ["", "Q2, PART 2: WHERE IS IT SIGNIFICANTLY BETTER OR WORSE?", ""]
    for verdict in (BETTER, WORSE, INCONCLUSIVE):
        names = segments.loc[segments["Verdict"] == verdict, "Segment"].tolist()
        label = "Unclear:" if verdict == INCONCLUSIVE else f"{verdict}:"
        lines.append(f"{label:10}{', '.join(names) or 'none'}.")
    unclear = segments[segments["Verdict"] == INCONCLUSIVE]
    if len(unclear):
        smallest = [f"{row['Segment']} {row['Detectable lift']:.0%}" for _, row in unclear.iterrows()]
        lines += [
            f"{'':10}We cannot tell yet. Smallest change each could reliably detect, at best:",
            f"{'':10}{', '.join(smallest)}.",
        ]

    differences = answer.tables["lift_differences"].data
    tests = [
        f"{row['Dimension']} {'yes' if row['Lifts differ'] == DIFFER else 'not detectably'} "
        f"(p {p_value_text(row['Holm p'])})"
        for _, row in differences.iterrows()
    ]
    lines.append(f"{'Differ?':10}Do their lifts differ? {', '.join(tests)}.")

    pairs = answer.tables["channel_by_device"].data
    lines += [
        f"{'Hidden:':10}Each channel mixes two device results (context only, not yet tested):",
        *(f"{'':10}{device_split_text(pairs, channel)}." for channel in CHANNELS),
        "",
        "Provisional: we settled on these segments and rules after seeing exploratory results,",
        "and the assignment logs still need checking (Step 0).",
    ]
    return "\n".join(lines)


def lift_chart(answer: Answer) -> Figure:
    """Each segment's lift with its 95% range, coloured by verdict."""
    segments = answer.tables["segments"].data
    pair_lift = answer.tables["channel_by_device"].data.set_index("Segment")["Relative lift"]
    shares = answer.tables["tier_split"].data.set_index("Segment")["Variant share"]
    figure = Figure(figsize=(12, 6.5), layout="constrained")
    axis = figure.subplots()

    for place, row in segments.iterrows():
        lift, low, high = (100 * row[name] for name in ["Relative lift", "95% low", "95% high"])
        colour = VERDICT_COLOURS.get(row["Verdict"], UNCLEAR_COLOUR)
        axis.plot([low, high], [place, place], color=colour, linewidth=5, solid_capstyle="round")
        axis.plot(lift, place, "o", color=colour, markeredgecolor="#111827", markersize=12)
        label = [f"{lift:+.1f}%  {row['Verdict']}", row["Note"]]
        if row["Dimension"] == "Channel":  # never shown without its device split (D18)
            label.append(
                ", ".join(f"{d} {pair_lift[f'{row['Segment']} {d}']:+.1%}" for d in DEVICES)
            )
        if row["Segment"] in shares:
            label.append(f"Variant had {shares[row['Segment']]:.1%} of traffic")
        axis.text(29, place, "\n".join(filter(None, label)), va="center", fontsize=11)
    starts = segments.index[segments["Dimension"] != segments["Dimension"].shift()]
    for start in starts[1:]:
        axis.axhline(start - 0.5, color="#9ca3af", linewidth=0.8, linestyle=":")
    axis.axvline(0, color="#111827", linewidth=1)
    axis.set_yticks(range(len(segments)), segments["Segment"], fontsize=12)
    axis.invert_yaxis()
    axis.set_xlim(-28, 52)
    axis.set_xticks([-20, -10, 0, 10, 20], ["-20%", "-10%", "0", "+10%", "+20%"])
    axis.spines[["top", "right", "left"]].set_visible(False)
    axis.tick_params(left=False)

    names = {
        verdict: ", ".join(segments.loc[segments["Verdict"] == verdict, "Segment"]) or "none"
        for verdict in (BETTER, WORSE)
    }
    figure.suptitle(
        f"Throughput change, Variant vs Control. Better: {names[BETTER]}. Worse: {names[WORSE]}.",
        fontsize=14,
        fontweight="bold",
    )
    figure.supxlabel(
        "Dot: lift. Line: 95% range, before adjustment. Colour: verdict after adjusting for seven "
        "tests.\nChannel, tier and device are three views of the same shoppers. Device splits under "
        "each channel are context only.\nProvisional: segments and rules were settled after seeing "
        "exploratory results, and assignment logs need checking.",
        fontsize=11,
    )
    return figure
