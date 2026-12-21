"""Presentation app for the Routing Optimization A/B test.

One page, one tab per question. Everything is computed live from the Excel file
with the same methods as the notebooks in notebooks/; only the case's assumptions
and fixed verdict wording are typed in. tests/test_app_numbers.py checks the
headline numbers against the notebook summaries.
Run: streamlit run app.py
"""

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from scipy import stats

DATA_FILE = Path(__file__).parent / "input" / "Marketing Analyst Case Exercise.xlsx"

COLORS = {
    "Control": "#9AA0A6",
    "Variant": "#1F77B4",
    "Win": "#2E7D32",
    "Lose": "#C62828",
    "Hint": "#EF6C00",
    "Hint up": "#EF6C00",
    "Hint down": "#EF6C00",
    "Inconclusive": "#9AA0A6",
}

# Verdict label -> (badge colour, material icon)
BADGE = {
    "Win": ("green", ":material/check_circle:"),
    "Lose": ("red", ":material/cancel:"),
    "Hint": ("orange", ":material/error:"),
    "Inconclusive": ("gray", ":material/help:"),
    "Provisional": ("orange", ":material/warning:"),
    "Differs": ("violet", ":material/compare_arrows:"),
    "Hint of difference": ("orange", ":material/error:"),
    "No evidence of difference": ("gray", ":material/drag_handle:"),
    "No sign of change": ("gray", ":material/drag_handle:"),
    "Scale": ("green", ":material/rocket_launch:"),
    "Pull": ("red", ":material/block:"),
    "Don't scale nationally yet": ("orange", ":material/pause_circle:"),
    "Deploy in stages": ("green", ":material/rocket_launch:"),
    "Test further": ("orange", ":material/science:"),
    "Keep Control: no proven benefit": ("gray", ":material/pause_circle:"),
    "Keep Control: harm": ("red", ":material/block:"),
    "Watch": ("orange", ":material/visibility:"),
    "Expand in waves": ("green", ":material/open_in_full:"),
}


# ---------------------------------------------------------------- helpers
@st.cache_data
def load_data() -> pd.DataFrame:
    """The 80 test rows (40 groups x Control/Variant), with each state's profitability tier."""
    data = pd.read_excel(DATA_FILE, sheet_name="Dataset")
    tiers = pd.read_excel(DATA_FILE, sheet_name="State Profitability")
    return data.merge(tiers.rename(columns={"Profitability Tier": "Tier"}), on="State", how="left")


def lift(df: pd.DataFrame, num: str = "Binds", den: str = "Quote_Starts") -> dict:
    """Relative lift of num/den, Variant vs Control, with 95% CI (log of the ratio) and two p-values.

    Same method as throughput_lift in notebooks/q2_segments.ipynb. Counts are added up first.
    "p" comes from the log of the ratio (used in Q2); "p_gap" from the gap in percentage points (used in Q1).
    """
    g = df.groupby("Variant")[[num, den]].sum()
    x_c, n_c = g.loc["Control", num], g.loc["Control", den]
    x_v, n_v = g.loc["Variant", num], g.loc["Variant", den]
    rate_c, rate_v = x_c / n_c, x_v / n_v
    ratio = rate_v / rate_c
    se = np.sqrt(1 / x_c - 1 / n_c + 1 / x_v - 1 / n_v)
    return {
        "rate_c": rate_c,
        "rate_v": rate_v,
        "lift": ratio - 1,
        "ci_low": ratio * np.exp(-1.96 * se) - 1,
        "ci_high": ratio * np.exp(1.96 * se) - 1,
        "p": 2 * stats.norm.sf(abs(np.log(ratio) / se)),
        "log_ratio": np.log(ratio),
        "se_log": se,
        "p_gap": 2 * stats.norm.sf(abs(
            (rate_v - rate_c) / np.sqrt(rate_c * (1 - rate_c) / n_c + rate_v * (1 - rate_v) / n_v)
        )),
    }


def badge(label: str, text: str | None = None) -> None:
    color, icon = BADGE[label]
    st.badge(text or label, color=color, icon=icon)


def pct(x: float, digits: int = 1) -> str:
    """Signed percentage with a real minus sign, e.g. +3.0% / −1.2%."""
    return f"{x * 100:+.{digits}f}%".replace("-", "−")


def segment(df: pd.DataFrame, channel: str, device: str) -> pd.DataFrame:
    return df[(df["Channel"] == channel) & (df["Device"] == device)]


# ---------------------------------------------------------------- projections
# Assumptions given in the case (Q3): national volume and throughput per month.
NATIONAL_QUOTE_STARTS = 500_000
NATIONAL_THROUGHPUT = 0.03


def project_everyone(df: pd.DataFrame, quote_starts: float = NATIONAL_QUOTE_STARTS,
                     throughput: float = NATIONAL_THROUGHPUT) -> dict:
    """Extra binds/month if everyone gets the Variant (notebook Q3, step 3.3).

    Baseline 500K x 3% = 15,000 binds, times the overall relative lift and its 95% CI.
    quote_starts and throughput are the case's assumptions; the "What if" sliders change them.
    """
    result = lift(df)
    baseline = quote_starts * throughput
    return {
        "baseline_binds": baseline,
        "lift": result["lift"],
        "binds": baseline * result["lift"],
        "low": baseline * result["ci_low"],
        "high": baseline * result["ci_high"],
    }


def project_targeted(df: pd.DataFrame, channel: str = "Aggregator", device: str = "Mobile") -> dict:
    """Extra binds/month if only one Channel x Device group gets the Variant (notebook Q5, step 5.4).

    Segment quote starts = 500K x the group's share of test quote starts (rounded to 0.1 pt, as in Q5).
    Segment baseline = 3% x (group's Control throughput / overall Control throughput).
    """
    part = segment(df, channel, device)
    result, overall = lift(part), lift(df)
    share = round(100 * part["Quote_Starts"].sum() / df["Quote_Starts"].sum(), 1) / 100
    baseline_rate = NATIONAL_THROUGHPUT * result["rate_c"] / overall["rate_c"]
    baseline = NATIONAL_QUOTE_STARTS * share * baseline_rate
    return {
        "share": share,
        "baseline_rate": baseline_rate,
        "baseline_binds": baseline,
        "lift": result["lift"],
        "binds": baseline * result["lift"],
        "low": baseline * result["ci_low"],
        "high": baseline * result["ci_high"],
    }


FUNNEL = ["Clicks", "Quote_Starts", "Quote_Completes", "Bind_Starts", "Binds"]
SPLIT_ALPHA = 0.001  # a split is "uneven beyond luck" below this p-value (S0-7)


# ---------------------------------------------------------------- Step 0 checks
def data_checks(df: pd.DataFrame) -> dict:
    """The four data checks from notebook Step 0 (0.2). True = pass."""
    keys = ["Channel", "State", "Device", "Variant"]
    money = ["Written_Premium", "Marketing Cost"]
    expected_rows = int(np.prod([df[k].nunique() for k in keys]))
    per_policy = pd.DataFrame({
        "premium": df["Written_Premium"] / df["Binds"],
        "cost": df["Marketing Cost"] / df["Binds"],
    })
    median = per_policy.median()
    return {
        "complete": len(df) == expected_rows
        and not df.duplicated(keys).any()
        and not df[keys + FUNNEL + money].isna().any().any(),
        "possible": all((df[after] <= df[before]).all() for before, after in zip(FUNNEL, FUNNEL[1:]))
        and bool((df[FUNNEL + money] > 0).all().all()),
        "sensible": not ((per_policy > 3 * median) | (per_policy < median / 3)).any().any(),
        "matching": bool(df["Tier"].notna().all()),
    }


def split_total(df: pd.DataFrame, measure: str) -> dict:
    """Variant share of a measure and the chi-square p-value against an equal split (0.3)."""
    totals = df.groupby("Variant")[measure].sum()
    control, variant = totals["Control"], totals["Variant"]
    return {
        "control": control,
        "variant": variant,
        "share": variant / (control + variant),
        "p": stats.chisquare([control, variant]).pvalue,
    }


def split_groups(df: pd.DataFrame, measure: str) -> pd.DataFrame:
    """The same split test inside each of the 40 State x Channel x Device groups (0.3b)."""
    groups = df.pivot_table(index=["State", "Channel", "Device"], columns="Variant",
                            values=measure, aggfunc="sum")
    groups["share"] = groups["Variant"] / (groups["Control"] + groups["Variant"])
    groups["p"] = [stats.chisquare([c, v]).pvalue for c, v in zip(groups["Control"], groups["Variant"])]
    groups["uneven"] = groups["p"] < SPLIT_ALPHA
    return groups.reset_index()


def mix_gap(df: pd.DataFrame) -> float:
    """Largest gap (pts) in share of quote starts, Variant vs Control, by channel, device or state (0.4)."""
    gaps = []
    for dim in ["Channel", "Device", "State"]:
        counts = df.groupby([dim, "Variant"])["Quote_Starts"].sum().unstack()
        shares = (counts / counts.sum() * 100).round(1)  # rounded first, as in the notebook
        gaps.append((shares["Variant"] - shares["Control"]).abs().max())
    return max(gaps)


def mde(df: pd.DataFrame) -> float:
    """Smallest relative lift in throughput the test could detect: 80% power, 5% two-sided (0.5)."""
    z = stats.norm.ppf(0.975) + stats.norm.ppf(0.80)
    c = df[df["Variant"] == "Control"][["Quote_Starts", "Binds"]].sum()
    v_starts = df[df["Variant"] == "Variant"]["Quote_Starts"].sum()
    p = c["Binds"] / c["Quote_Starts"]
    return z * np.sqrt(p * (1 - p) * (1 / c["Quote_Starts"] + 1 / v_starts)) / p


def segment_mdes(df: pd.DataFrame) -> pd.Series:
    """MDE for each Q2 segment (channel, tier, device)."""
    return pd.Series({
        f"{dim}: {value}": mde(part)
        for dim in ["Channel", "Tier", "Device"]
        for value, part in df.groupby(dim)
    })


# ---------------------------------------------------------------- Q1 funnel
STEP_RATES = {  # name -> (numerator, denominator), from the assessment's Digital Metrics
    "Quote Complete": ("Quote_Completes", "Quote_Starts"),
    "Bind Start": ("Bind_Starts", "Quote_Completes"),
    "Bind Complete": ("Binds", "Bind_Starts"),
    "Throughput": ("Binds", "Quote_Starts"),
}
Q1_ALPHA = 0.05
Q1_SEGMENT_BAR = 0.05 / 12  # 12 segment tests: 4 segments x 3 steps (Q1-10)


def funnel_table(df: pd.DataFrame) -> pd.DataFrame:
    """One row per funnel rate: Control and Variant rates, lift with 95% CI, and p-value (pp gap), as in Q1."""
    return pd.DataFrame({name: lift(df, num, den) for name, (num, den) in STEP_RATES.items()}).T.astype(float)


def funnel_label(p_gap: float, lift_value: float, bar: float) -> str:
    """Win/Lose below the bar; Hint between the bar and 0.05 (segments only); otherwise Inconclusive."""
    if p_gap < bar:
        return "Win" if lift_value > 0 else "Lose"
    if p_gap < Q1_ALPHA:
        return "Hint"
    return "Inconclusive"


# ---------------------------------------------------------------- Q2 segments
Q2_SEGMENTS = {"Channel": ["Aggregator", "Search"], "Device": ["Mobile", "Desktop"],
               "Tier": ["Red", "Yellow", "Green"]}
Q2_BAR = 0.05 / 10  # 10 tests: 7 segments + 3 interactions (Q2-3)


def segment_label(p: float, lift_value: float) -> str:
    """Q2 labels: Win/Lose below 0.005, Hint up/down below 0.05, else Inconclusive."""
    if p < Q2_BAR:
        return "Win" if lift_value > 0 else "Lose"
    if p < Q1_ALPHA:
        return "Hint up" if lift_value > 0 else "Hint down"
    return "Inconclusive"


def segment_table(df: pd.DataFrame) -> pd.DataFrame:
    """Throughput lift for each of the 7 segments, with p (log ratio) and label, as in Q2 (2.3, 2.4)."""
    rows = []
    for dim, values in Q2_SEGMENTS.items():
        for value in values:
            r = lift(df[df[dim] == value])
            rows.append({"dimension": dim, "segment": value, **r, "label": segment_label(r["p"], r["lift"])})
    return pd.DataFrame(rows).set_index("segment")


def interaction_tests(seg: pd.DataFrame) -> pd.DataFrame:
    """Does the lift differ within each dimension? z-test for 2 segments, Cochran's Q for 3 (2.5)."""
    rows = []
    for dim, values in Q2_SEGMENTS.items():
        s = seg.loc[values]
        if len(values) == 2:
            a, b = s.iloc[0], s.iloc[1]
            stat = (a["log_ratio"] - b["log_ratio"]) / np.sqrt(a["se_log"] ** 2 + b["se_log"] ** 2)
            p = 2 * stats.norm.sf(abs(stat))
        else:
            w = 1 / s["se_log"] ** 2
            mean = (w * s["log_ratio"]).sum() / w.sum()
            stat = (w * (s["log_ratio"] - mean) ** 2).sum()
            p = stats.chi2.sf(stat, len(values) - 1)
        label = "Differs" if p < Q2_BAR else "Hint of difference" if p < Q1_ALPHA else "No evidence of difference"
        rows.append({"dimension": dim, "stat": stat, "p": p, "label": label})
    return pd.DataFrame(rows).set_index("dimension")


def two_way(df: pd.DataFrame, rows: str, cols: str) -> pd.DataFrame:
    """Throughput lift for every rows x cols cell (descriptive only, Q2-6)."""
    out = []
    for (a, b), part in df.groupby([rows, cols]):
        out.append({rows: a, cols: b, **lift(part)})
    return pd.DataFrame(out)


def tier_mix_gap(df: pd.DataFrame) -> pd.Series:
    """Variant minus Control share of quote starts (pts) by tier (2.1)."""
    counts = df.groupby(["Tier", "Variant"])["Quote_Starts"].sum().unstack()
    shares = (counts / counts.sum() * 100).round(1)
    return shares["Variant"] - shares["Control"]


def binds(x: float) -> str:
    """Signed whole number of binds with a real minus sign, e.g. +450 / −185."""
    return f"{x:+,.0f}".replace("-", "−")


# ---------------------------------------------------------------- tabs
def summary_tab(data: pd.DataFrame) -> None:
    st.subheader(
        "Don't roll out nationally. Deploy to Aggregator × Mobile with a 20% holdout, after fixing the split."
    )

    overall = lift(data)
    target = lift(segment(data, "Aggregator", "Mobile"))
    everyone_proj = project_everyone(data)
    target_proj = project_targeted(data)
    clicks = data.groupby("Variant")["Clicks"].sum()
    variant_click_share = clicks["Variant"] / clicks.sum()

    col1, col2, col3 = st.columns(3)
    with col1, st.container(border=True, height="stretch"):
        st.markdown("#### :material/balance: National gain not proven")
        st.metric("Throughput lift, Variant vs Control", pct(overall["lift"]))
        st.markdown(
            f"95% range **{pct(overall['ci_low'])} to {pct(overall['ci_high'])}** includes zero: "
            "could be luck."
        )
        badge("Inconclusive")
        st.caption(":material/arrow_forward: tabs 1 · Funnel, 3 · National, 4 · Scale or pull")
    with col2, st.container(border=True, height="stretch"):
        st.markdown("#### :material/target: The gain is in Aggregator × Mobile")
        st.metric("Throughput lift, Aggregator × Mobile", pct(target["lift"]))
        st.markdown(
            f"≈ **{binds(target_proj['binds'])} binds/month** nationally if targeted, "
            f"vs **{binds(everyone_proj['binds'])}** for everyone."
        )
        badge("Win")
        st.caption(":material/arrow_forward: tabs 2 · Segments, 5 · Deploy")
    with col3, st.container(border=True, height="stretch"):
        st.markdown("#### :material/warning: Results are provisional")
        st.metric("Variant share of clicks (should be 50%)", f"{variant_click_share * 100:.2f}%")
        st.markdown("Split uneven **beyond luck**: confirm with a holdout and a daily split check.")
        badge("Provisional")
        st.caption(":material/arrow_forward: tabs 0 · Trust, 6 · Next steps")

    scenarios = [
        {
            "name": f"Everyone: {binds(everyone_proj['binds'])}/month",
            "proj": everyone_proj,
            "color": COLORS["Inconclusive"],
            "how": f"{everyone_proj['baseline_binds']:,.0f} binds/month × {pct(everyone_proj['lift'])} lift",
        },
        {
            "name": f"Aggregator × Mobile only: {binds(target_proj['binds'])}/month",
            "proj": target_proj,
            "color": COLORS["Win"],
            "how": (
                f"≈ {target_proj['baseline_binds']:,.0f} binds/month "
                f"({target_proj['share']:.1%} of quote starts at ≈ {target_proj['baseline_rate']:.2%}) "
                f"× {pct(target_proj['lift'])} lift"
            ),
        },
    ]
    values = [s["proj"]["binds"] for s in scenarios]
    fig = go.Figure(go.Bar(
        x=[s["name"] for s in scenarios],
        y=values,
        marker_color=[s["color"] for s in scenarios],
        error_y=dict(
            type="data",
            array=[s["proj"]["high"] - s["proj"]["binds"] for s in scenarios],
            arrayminus=[s["proj"]["binds"] - s["proj"]["low"] for s in scenarios],
            thickness=2,
            width=12,
        ),
        text=[f"{binds(s['proj']['binds'])}<br>({binds(s['proj']['low'])} to {binds(s['proj']['high'])})"
              for s in scenarios],
        textposition="inside",
        customdata=[s["how"] for s in scenarios],
        hovertemplate="%{x}<br>%{customdata}<extra></extra>",
    ))
    fig.add_hline(y=0, line_dash="dash", line_color="black")
    fig.update_layout(
        title="Targeting Aggregator × Mobile adds more binds, and its range stays above zero",
        yaxis_title="Extra binds per month (national)",
        height=420,
        margin=dict(t=60, b=20),
        showlegend=False,
    )
    st.plotly_chart(fig, width="stretch")
    st.caption(
        "Extra policies per month if rolled out nationally (500K quote starts, 3% throughput). "
        "Whiskers = 95% range: Everyone's crosses zero, so it might add nothing."
    )

    st.markdown("##### :material/checklist: What we'll do next")
    st.markdown(
        "1. :material/search: **Find why the split was uneven**, then re-test with a clean split.\n"
        "2. :material/shield: **Deploy to Aggregator × Mobile with a 20% holdout** and a success rule fixed in advance.\n"
        "3. :material/monitoring: **Check the split daily in every test**, on the totals and inside each group."
    )

    with st.expander("Key caveats", icon=":material/info:"):
        st.markdown(
            f"- **Winner's curse:** we picked the best group, so {pct(target['lift'])} "
            f"(and {binds(target_proj['binds'])}/month) is probably optimistic.\n"
            "- **Premium isn't profit:** no claims data, and the routed customers are higher-risk.\n"
            "- **Test ≠ country:** 10 higher-risk states, Aggregator and Search traffic only."
        )


STATUS = {
    "pass": ":green[:material/check_circle: **Pass**]",
    "fail": ":red[:material/cancel: **Fail**]",
    "partly": ":orange[:material/error: **Partly**]",
    "cant": ":gray[:material/help: **Can't check**]",
}


def p_text(p: float) -> str:
    return f"p ≈ {p:.2f}" if p >= 0.01 else f"p ≈ {p:.0e}".replace("e-0", "e-")


def trust_tab(data: pd.DataFrame) -> None:
    st.subheader("The data is clean, but the split is uneven beyond luck, so every result is provisional.")
    st.caption("Can we trust the data and the test? (our own check, before Q1)")

    checks = data_checks(data)
    clicks, starts = split_total(data, "Clicks"), split_total(data, "Quote_Starts")
    groups = {m: split_groups(data, m) for m in ["Clicks", "Quote_Starts"]}
    uneven = {m: int(g["uneven"].sum()) for m, g in groups.items()}
    n_groups = len(groups["Clicks"])
    overall_mde, seg_mde = mde(data), segment_mdes(data)

    col1, col2, col3 = st.columns(3)
    with col1, st.container(border=True, height="stretch"):
        st.metric(":material/database: Data checks", f"{sum(checks.values())} / {len(checks)} pass")
        st.caption("Complete, possible, sensible, matching")
    with col2, st.container(border=True, height="stretch"):
        st.metric(":material/ads_click: Variant share of clicks", f"{clicks['share'] * 100:.2f}%")
        st.caption(f"Uneven beyond luck ({p_text(clicks['p'])})")
    with col3, st.container(border=True, height="stretch"):
        st.metric(":material/request_quote: Variant share of quote starts", f"{starts['share'] * 100:.2f}%")
        st.caption(f"Looks even ({p_text(starts['p'])}), but see the groups below")

    totals_ok = clicks["p"] >= SPLIT_ALPHA and starts["p"] >= SPLIT_ALPHA
    gap = mix_gap(data)
    st.markdown(
        "| Check | Result | Status |\n|---|---|---|\n"
        f"| Data: complete, possible, sensible, matching | {len(data)}/{len(data)} rows, "
        f"{sum(checks.values())}/4 checks pass | {STATUS['pass' if all(checks.values()) else 'fail']} |\n"
        f"| Split 50/50, totals | Clicks {clicks['share']:.2%} ({p_text(clicks['p'])}) · "
        f"quote starts {starts['share']:.2%} ({p_text(starts['p'])}) | {STATUS['pass' if totals_ok else 'fail']} |\n"
        f"| Split 50/50, inside the {n_groups} groups | {uneven['Clicks']}/{n_groups} uneven on clicks, "
        f"{uneven['Quote_Starts']}/{n_groups} on quote starts | "
        f"{STATUS['fail' if any(uneven.values()) else 'pass']} |\n"
        f"| Mix (channel, device, state) | Largest gap {gap:.1f} pts (limit 2) | "
        f"{STATUS['pass' if gap <= 2 else 'fail']} |\n"
        f"| Test size | Can detect ~{overall_mde:.0%} overall; segments only "
        f"{seg_mde.min():.0%}–{seg_mde.max():.0%} | {STATUS['partly']} |\n"
        "| Random assignment, plan, duration, separation, one change | Not in the data | "
        f"{STATUS['cant']} |"
    )

    st.markdown("")
    labels = {"Quote starts": "Quote_Starts", "Clicks": "Clicks"}
    choice = st.segmented_control(
        "Split checked on", list(labels), default="Quote starts", key="trust_measure"
    ) or "Quote starts"
    measure = labels[choice]
    g = groups[measure].sort_values("share").reset_index(drop=True)
    total = split_total(data, measure)
    g["name"] = g["State"] + " · " + g["Channel"] + " · " + g["Device"]
    colors = np.where(g["uneven"], COLORS["Lose"], COLORS["Inconclusive"])

    fig = go.Figure()
    for i, row in g.iterrows():  # stems from the 50% line to each dot
        fig.add_shape(type="line", x0=i, x1=i, y0=50, y1=row["share"] * 100,
                      line=dict(color=colors[i], width=2))
    fig.add_trace(go.Scatter(
        x=g.index,
        y=g["share"] * 100,
        mode="markers",
        marker=dict(color=colors, size=10),
        customdata=np.stack([g["name"], g["Control"], g["Variant"], g["p"]], axis=1),
        hovertemplate="<b>%{customdata[0]}</b><br>Variant share %{y:.1f}%<br>"
                      "Control %{customdata[1]:,} vs Variant %{customdata[2]:,}<br>"
                      "p = %{customdata[3]:.1e}<extra></extra>",
    ))
    fig.add_hline(y=50, line_color="black", annotation_text="50% (plan)", annotation_position="top left")
    fig.add_hline(y=total["share"] * 100, line_dash="dot", line_color=COLORS["Variant"],
                  annotation_text=f"Total {total['share']:.2%}", annotation_position="bottom right")
    looks = "looks even" if total["p"] >= SPLIT_ALPHA else "is already uneven"
    joiner = "but" if total["p"] >= SPLIT_ALPHA else "and"
    fig.update_layout(
        title=f"{choice}: the total {looks} ({total['share']:.2%}), {joiner} {uneven[measure]} of {n_groups} "
              "groups are uneven beyond luck",
        xaxis=dict(title="40 groups (state · channel · device), sorted by Variant share",
                   showticklabels=False),
        yaxis=dict(title="Variant share (%)", ticksuffix="%"),
        height=440,
        margin=dict(t=60, b=40),
        showlegend=False,
    )
    st.plotly_chart(fig, width="stretch")
    st.caption(
        ":red[●] uneven beyond luck (p < 0.001) · :gray[●] within luck. "
        "Groups above and below 50% cancel out in the total."
    )

    with st.expander("Caveats & evidence", icon=":material/info:"):
        st.markdown(
            "- **Where people were split is unknown.** Throughput is fair only if they were split at quote start; "
            "binds per click is our backup measure.\n"
            "- **Consistent isn't the same as correct:** the numbers add up, but the tracking can't be verified. "
            "The data is used exactly as given.\n"
            f"- **Segments are small:** they can only detect lifts of {seg_mde.min():.0%}–{seg_mde.max():.0%}, "
            "so segment results are signals, not proof, and \"no difference\" there means inconclusive.\n"
            "- **Can't check from this data:** random assignment, a plan fixed before launch, duration and full weeks, "
            "whether one person saw both versions, and whether anything else changed.\n"
            "- **Found later (Q2):** the Variant got +3.4 pts more Red-tier traffic. It was missed here because "
            "every single state was under the 2-pt limit."
        )


def funnel_tab(data: pd.DataFrame) -> None:
    st.subheader(
        "Overall inconclusive. The lift is at Bind Start; the drop-off is at Bind Complete on Desktop, "
        "hidden by Mobile."
    )
    st.caption(
        "Q1: How did the test perform, control vs test? Breakout the results by key Digital metrics across "
        "the funnel. Where is the lift/drop-off happening in the funnel?"
    )

    overall = funnel_table(data)
    tp, bs = overall.loc["Throughput"], overall.loc["Bind Start"]
    bc_mobile = funnel_table(data[data["Device"] == "Mobile"]).loc["Bind Complete"]
    bc_desktop = funnel_table(data[data["Device"] == "Desktop"]).loc["Bind Complete"]

    col1, col2, col3 = st.columns(3)
    with col1, st.container(border=True, height="stretch"):
        st.metric(":material/conversion_path: Throughput (binds ÷ quote starts)",
                  f"{tp['rate_v']:.2%}", f"{pct(tp['lift'])} vs {tp['rate_c']:.2%}")
        badge(funnel_label(tp["p_gap"], tp["lift"], Q1_ALPHA))
        st.caption("The deciding measure: could still be luck.")
    with col2, st.container(border=True, height="stretch"):
        st.metric(":material/shopping_cart: Bind Start Rate",
                  f"{bs['rate_v']:.1%}", f"{pct(bs['lift'], 2)} vs {bs['rate_c']:.1%}")
        badge(funnel_label(bs["p_gap"], bs["lift"], Q1_ALPHA))
        st.caption("Real, but not yet shown to turn into more policies.")
    with col3, st.container(border=True, height="stretch"):
        st.metric(":material/devices: Bind Complete Rate, by device",
                  f"Mobile {pct(bc_mobile['lift'])} · Desktop {pct(bc_desktop['lift'])}")
        st.badge("Opposite effects", color="violet", icon=":material/swap_vert:")
        st.caption("Both beyond luck; they cancel out in the overall rate.")

    st.markdown("")
    choice = st.segmented_control(
        "Show the funnel for", ["Overall", "Mobile", "Desktop", "Aggregator", "Search"],
        default="Overall", key="funnel_segment",
    ) or "Overall"
    if choice == "Overall":
        table, bar = overall, Q1_ALPHA
    else:
        dim = "Device" if choice in ("Mobile", "Desktop") else "Channel"
        table, bar = funnel_table(data[data[dim] == choice]).drop("Throughput"), Q1_SEGMENT_BAR
    table = table.copy()
    table["label"] = [funnel_label(p, l, bar) for p, l in zip(table["p_gap"], table["lift"])]
    steps = [s if s != "Throughput" else "Whole funnel (throughput)" for s in table.index]

    col_a, col_b = st.columns(2)
    with col_a:
        fig = go.Figure()
        for arm, col in [("Control", "rate_c"), ("Variant", "rate_v")]:
            fig.add_trace(go.Bar(
                name=arm, x=steps, y=table[col] * 100, marker_color=COLORS[arm],
                text=[f"{v:.1f}%" if v >= 0.1 else f"{v:.2f}%" for v in table[col]],
                textposition="outside",
                hovertemplate=f"{arm}<br>%{{x}}: %{{y:.2f}}%<extra></extra>",
            ))
        fig.update_layout(
            title=f"Step rates, Control vs Variant ({choice})",
            yaxis=dict(title="Rate (% of the step before)", ticksuffix="%",
                       range=[0, table[["rate_c", "rate_v"]].to_numpy().max() * 100 * 1.15]),
            barmode="group", height=420, margin=dict(t=60, b=20),
            legend=dict(orientation="h", y=1.02, x=1, xanchor="right", yanchor="bottom"),
        )
        st.plotly_chart(fig, width="stretch")

    with col_b:
        clear = table[table["label"].isin(["Win", "Lose"])]
        if clear.empty:
            title = f"{choice}: no step changes beyond luck"
        else:
            title = f"{choice}: " + " · ".join(
                f"{'Whole funnel' if s == 'Throughput' else s} {'rises' if r['lift'] > 0 else 'falls'} "
                f"{pct(r['lift'])}" for s, r in clear.iterrows()
            )
        fig = go.Figure(go.Scatter(
            x=steps, y=table["lift"] * 100, mode="markers",
            marker=dict(size=14, color=[COLORS[lab] for lab in table["label"]]),
            error_y=dict(type="data", symmetric=False,
                         array=(table["ci_high"] - table["lift"]) * 100,
                         arrayminus=(table["lift"] - table["ci_low"]) * 100, thickness=2, width=10),
            customdata=np.stack([table["label"], table["ci_low"] * 100, table["ci_high"] * 100,
                                 table["p_gap"]], axis=1),
            hovertemplate="%{x}: %{y:+.1f}%<br>95% range %{customdata[1]:+.1f}% to %{customdata[2]:+.1f}%"
                          "<br>p = %{customdata[3]:.4f} · %{customdata[0]}<extra></extra>",
        ))
        fig.add_hline(y=0, line_dash="dash", line_color="black")
        fig.update_layout(
            title=title, yaxis=dict(title="Lift, Variant vs Control (95% range)", ticksuffix="%"),
            height=420, margin=dict(t=60, b=20), showlegend=False,
        )
        st.plotly_chart(fig, width="stretch")

    bar_text = "p < 0.05" if choice == "Overall" else "p < 0.004 (strict bar for 12 segment tests); 0.004–0.05 is a Hint"
    st.caption(
        f":green[●] Win · :red[●] Lose · :orange[●] Hint · :gray[●] Inconclusive. Beyond luck at {bar_text}."
        + ("" if choice == "Overall" else " Throughput by segment: see **2 · Segments**.")
    )

    per_click = lift(data, "Binds", "Clicks")
    product = (1 + overall.loc[["Quote Complete", "Bind Start", "Bind Complete"], "lift"]).prod()
    with st.expander("Caveats & evidence", icon=":material/info:"):
        st.markdown(
            "- **Provisional:** the split was uneven beyond luck (see 0 · Trust).\n"
            f"- **Inconclusive isn't \"no effect\":** the test could only reliably detect ~{mde(data):.0%}; "
            f"a real {pct(tp['lift'])} gain may be hidden.\n"
            "- **Bind Start is a signal, not a win:** we can't yet show it turns into more policies.\n"
            "- **Segments use a strict bar** (12 tests), and they're smaller, so their ranges are wider.\n"
            f"- **Side check, binds per click:** {pct(per_click['lift'])} "
            f"({pct(per_click['ci_low'])} to {pct(per_click['ci_high'])}), the same inconclusive story.\n"
            f"- **The steps add up:** the three step changes multiply back to the throughput change "
            f"({product:.4f} = 1 {pct(tp['lift'])})."
        )


def segments_tab(data: pd.DataFrame) -> None:
    st.subheader(
        "Device and channel drive the result: Mobile and Aggregator win, Desktop loses; tiers show no difference."
    )
    st.caption(
        "Q2: How did the test perform in terms of throughput broken out by marketing channel, state profitability "
        "tier, and device? Are there specific segments where the test performs significantly better or worse?"
    )

    seg = segment_table(data)
    inter = interaction_tests(seg)
    overall = lift(data)

    def lifts_text(dim: str) -> str:
        return " vs ".join(f"{name} {pct(seg.loc[name, 'lift'])}" for name in Q2_SEGMENTS[dim])

    cards = [
        ("Device", ":material/devices:", "Lift differs by device"),
        ("Channel", ":material/ads_click:", "Lift differs by channel"),
        ("Tier", ":material/map:", "Lift by profitability tier"),
    ]
    for col, (dim, icon, title) in zip(st.columns(3), cards):
        with col, st.container(border=True, height="stretch"):
            st.markdown(f"#### {icon} {title}")
            st.markdown(lifts_text(dim))
            badge(inter.loc[dim, "label"])
            st.caption(f"Is the gap between them luck? {p_text(inter.loc[dim, 'p'])}")

    col_a, col_b = st.columns(2)
    with col_a:
        order = [s for dim in Q2_SEGMENTS for s in Q2_SEGMENTS[dim]][::-1]  # top to bottom on the chart
        t = seg.loc[order]
        names = [f"{t.loc[s, 'dimension']}: {s}" for s in order]
        fig = go.Figure(go.Scatter(
            x=t["lift"] * 100, y=names, mode="markers",
            marker=dict(size=14, color=[COLORS[lab] for lab in t["label"]]),
            error_x=dict(type="data", symmetric=False, array=(t["ci_high"] - t["lift"]) * 100,
                         arrayminus=(t["lift"] - t["ci_low"]) * 100, thickness=2, width=8),
            customdata=np.stack([t["rate_c"] * 100, t["rate_v"] * 100, t["ci_low"] * 100,
                                 t["ci_high"] * 100, t["p"], t["label"]], axis=1),
            hovertemplate="<b>%{y}</b><br>Throughput %{customdata[0]:.2f}% → %{customdata[1]:.2f}%"
                          "<br>Lift %{x:+.1f}% (95% range %{customdata[2]:+.1f}% to %{customdata[3]:+.1f}%)"
                          "<br>p = %{customdata[4]:.5f} · %{customdata[5]}<extra></extra>",
        ))
        fig.add_vline(x=0, line_dash="dash", line_color="black")
        fig.add_vline(x=overall["lift"] * 100, line_dash="dot", line_color=COLORS["Variant"],
                      annotation_text=f"Overall {pct(overall['lift'])}", annotation_position="top")
        fig.update_layout(
            title="Mobile and Aggregator win, Desktop loses; no tier is clear",
            xaxis=dict(title="Throughput lift, Variant vs Control (95% range)", ticksuffix="%"),
            height=440, margin=dict(t=60, b=20), showlegend=False,
        )
        st.plotly_chart(fig, width="stretch")
        st.caption(
            ":green[●] Win · :red[●] Lose · :orange[●] Hint · :gray[●] Inconclusive. "
            "Beyond luck at p < 0.005 (strict bar for 10 tests); 0.005–0.05 is a Hint."
        )

    with col_b:
        cuts = {
            "Channel × Device": ("Channel", "Device"),
            "Tier × Device": ("Tier", "Device"),
            "Tier × Channel": ("Tier", "Channel"),
        }
        choice = st.segmented_control("Two-way cut", list(cuts), default="Channel × Device",
                                      key="segments_cut") or "Channel × Device"
        rows, cols = cuts[choice]
        cells = two_way(data, rows, cols)
        row_order = [r for r in Q2_SEGMENTS[rows]]
        col_order = [c for c in Q2_SEGMENTS[cols]]
        grid = cells.pivot(index=rows, columns=cols, values="lift").loc[row_order, col_order] * 100
        low = cells.pivot(index=rows, columns=cols, values="ci_low").loc[row_order, col_order] * 100
        high = cells.pivot(index=rows, columns=cols, values="ci_high").loc[row_order, col_order] * 100
        limit = float(np.abs(grid.to_numpy()).max())
        fig = go.Figure(go.Heatmap(
            z=grid.to_numpy(), x=col_order, y=row_order,
            colorscale=[[0, COLORS["Lose"]], [0.5, "#FFFFFF"], [1, COLORS["Win"]]],
            zmin=-limit, zmax=limit, showscale=False,
            text=[[pct(v / 100) for v in row] for row in grid.to_numpy()],
            texttemplate="%{text}", textfont=dict(size=18),
            customdata=np.stack([low.to_numpy(), high.to_numpy()], axis=-1),
            hovertemplate="%{y} × %{x}: %{text}<br>95% range %{customdata[0]:+.1f}% to "
                          "%{customdata[1]:+.1f}%<extra></extra>",
        ))
        best, worst = cells.loc[cells["lift"].idxmax()], cells.loc[cells["lift"].idxmin()]
        up = [c for c in col_order if (grid[c] > 0).all()]
        down = [c for c in col_order if (grid[c] < 0).all()]
        if rows == "Tier" and up and down:  # the same pattern repeats in every tier
            title = f"{up[0]} up and {down[0]} down in every tier"
        else:
            title = (f"Best {best[rows]} × {best[cols]} {pct(best['lift'])}, "
                     f"worst {worst[rows]} × {worst[cols]} {pct(worst['lift'])}")
        fig.update_layout(
            title=title, height=380, margin=dict(t=60, b=20),
            yaxis=dict(autorange="reversed"),
        )
        st.plotly_chart(fig, width="stretch")
        st.caption("Throughput lift per cell. Descriptive only: these cuts support the findings on the left "
                   "but aren't tested findings themselves (Q2-6).")

    gaps = tier_mix_gap(data)
    with st.expander("Caveats & evidence", icon=":material/info:"):
        st.markdown(
            "- **Provisional:** the split was uneven beyond luck (see 0 · Trust).\n"
            f"- **Tier mix is uneven:** the Variant got {gaps['Red']:+.1f} pts more Red-tier traffic and "
            f"{gaps['Yellow']:+.1f} pts Yellow. The effect looks small, because Control throughput is nearly equal "
            "across tiers, but it wasn't adjusted for.\n"
            "- **Channel mix is uneven inside tiers** (Green's Variant has +4.2 pts more Aggregator), "
            "which could pull Green's lift down by about 1.5%.\n"
            f"- **Segments are small:** they can only detect lifts of {segment_mdes(data).min():.0%}–"
            f"{segment_mdes(data).max():.0%}, so \"inconclusive\" means we can't tell, not \"no effect\". "
            "Green has only 2 states.\n"
            "- **Two-way cuts are descriptive only.**\n"
            "- **Disclosure:** these segments were analysed in earlier work before our rules were set, so the results "
            "need confirming in a new test before full deployment."
        )


# ---------------------------------------------------------------- tab 3 · National (Q3)
def national_chart(proj: dict, title: str) -> go.Figure:
    """Binds/month without and with the Variant, with the 95% range and a line at the baseline."""
    base = proj["baseline_binds"]
    fig = go.Figure(go.Bar(
        x=["Without the Variant", "With the Variant"],
        y=[base, base + proj["binds"]],
        marker_color=[COLORS["Control"], COLORS["Variant"]],
        error_y=dict(type="data", array=[0, proj["high"] - proj["binds"]],
                     arrayminus=[0, proj["binds"] - proj["low"]], thickness=2, width=14),
        text=[f"{base:,.0f}", f"{base + proj['binds']:,.0f}"],
        textposition="inside",
        customdata=[
            "Baseline: no change",
            f"{binds(proj['binds'])} binds/month<br>95% range {base + proj['low']:,.0f} to "
            f"{base + proj['high']:,.0f} ({binds(proj['low'])} to {binds(proj['high'])})",
        ],
        hovertemplate="%{x}: %{y:,.0f} binds/month<br>%{customdata}<extra></extra>",
    ))
    fig.add_hline(y=base, line_dash="dash", line_color="black",
                  annotation_text=f"Baseline {base:,.0f}", annotation_position="top left")
    top = base + proj["high"]
    fig.update_layout(
        title=title, yaxis_title="Binds per month (national)",
        yaxis=dict(range=[0, top * 1.08]), height=420, margin=dict(t=60, b=20), showlegend=False,
    )
    return fig


def national_cards(proj: dict) -> None:
    col1, col2, col3 = st.columns(3)
    with col1, st.container(border=True, height="stretch"):
        st.metric(":material/add_circle: Extra binds per month", binds(proj["binds"]))
        st.markdown(f"95% range **{binds(proj['low'])} to {binds(proj['high'])}**")
        badge("Hint", "Can't rule out zero")
    with col2, st.container(border=True, height="stretch"):
        st.metric(":material/calendar_month: Extra binds per year", binds(proj["binds"] * 12))
        st.markdown(f"95% range **{binds(proj['low'] * 12)} to {binds(proj['high'] * 12)}**")
        st.caption("Only if the effect holds all year (no novelty effect).")
    with col3, st.container(border=True, height="stretch"):
        st.metric(":material/percent: Throughput lift used", pct(proj["lift"]))
        st.markdown(f"Applied to **{proj['baseline_binds']:,.0f}** binds/month without the Variant.")
        st.caption("We apply the relative lift, because test traffic converts better than the national average.")


def national_tab(data: pd.DataFrame) -> None:
    proj = project_everyone(data)
    overall = lift(data)
    st.subheader(
        f"A national rollout would add about {binds(proj['binds'])} binds a month, but we can't rule out zero."
    )
    st.caption(
        "Q3: If we rolled this out nationally, what would be the expected incremental bind impact based on current "
        "results? Assume we get 500K quote starts countrywide per month and have an average throughput of 3%."
    )

    national_cards(proj)
    st.plotly_chart(
        national_chart(proj, f"{binds(proj['binds'])} binds/month expected, but the range crosses zero"),
        width="stretch",
    )
    st.caption(
        f"500K quote starts × 3% = {proj['baseline_binds']:,.0f} binds/month, × the test's {pct(proj['lift'])} "
        f"lift. Whisker = 95% range ({pct(overall['ci_low'])} to {pct(overall['ci_high'])}): it dips below the "
        f"baseline, so the gain might be zero. Test traffic converts at {overall['rate_c']:.2%} vs the national "
        "3%, so we project the relative lift, not the raw gap."
    )

    with st.expander("What if the national numbers differ?", icon=":material/tune:"):
        st.caption("The sliders change our assumptions about the country, not the test result: "
                   "the lift and its range always come from the test.")
        left, right = st.columns(2)
        quote_starts = left.slider("Quote starts per month", 100_000, 1_000_000, NATIONAL_QUOTE_STARTS,
                                   step=50_000, format="%d", key="national_qs")
        throughput = right.slider("Baseline throughput (%)", 1.0, 6.0, NATIONAL_THROUGHPUT * 100,
                                  step=0.1, format="%.1f%%", key="national_tp") / 100
        what_if = project_everyone(data, quote_starts, throughput)
        st.markdown(
            f"**{quote_starts:,.0f}** quote starts × **{throughput:.1%}** = "
            f"**{what_if['baseline_binds']:,.0f}** binds/month → **{binds(what_if['binds'])}** extra "
            f"(range {binds(what_if['low'])} to {binds(what_if['high'])}); "
            f"**{binds(what_if['binds'] * 12)}** a year if it holds."
        )
        st.plotly_chart(
            national_chart(what_if, f"What if: {binds(what_if['binds'])} binds/month, "
                                    f"range {binds(what_if['low'])} to {binds(what_if['high'])}"),
            width="stretch", key="national_what_if_chart",
        )

    seg = segment_table(data)
    gaps = tier_mix_gap(data)
    with st.expander("Caveats & evidence", icon=":material/info:"):
        st.markdown(
            f"- **Inconclusive:** the range includes zero. The test could detect a lift of about {mde(data):.0%}, "
            "so a real ~3% gain may be there but hidden.\n"
            f"- **Provisional:** the split was uneven beyond luck, and the Variant got {gaps['Red']:+.1f} pts more "
            "Red-tier traffic (see 0 · Trust). Neither was adjusted for.\n"
            "- **Test population ≠ country:** 10 higher-risk states, Aggregator and Search traffic only.\n"
            f"- **Mix matters:** the {pct(overall['lift'])} averages opposite effects (Mobile "
            f"{pct(seg.loc['Mobile', 'lift'])}, Desktop {pct(seg.loc['Desktop', 'lift'])}, Aggregator "
            f"{pct(seg.loc['Aggregator', 'lift'])}, Search {pct(seg.loc['Search', 'lift'])}). "
            "A different national mix gives a different lift.\n"
            "- **Assumptions:** the 500K quote starts are unaffected by the Variant; the lift is proportional to the "
            "baseline; the yearly figure assumes no novelty effect.\n"
            "- **What the range covers:** only chance in the test. It doesn't cover the country differing from these "
            "10 states, so the real uncertainty is wider.\n"
            "- **Rollout must be possible:** BW must be able to write policies in every state, and routing must be "
            "switchable by channel and device. Neither is confirmed."
        )


# ---------------------------------------------------------------- tab 4 · Scale or pull (Q4)
Q4_ALPHA = 0.05  # "clearly worse" = beyond luck at p < 0.05 (Q4-5)


def totals_by_arm(df: pd.DataFrame) -> pd.DataFrame:
    return df.groupby("Variant")[["Clicks", "Quote_Starts", "Binds", "Written_Premium", "Marketing Cost"]].sum()


def cost_premium(df: pd.DataFrame) -> dict:
    """CPP with its range (from bind uncertainty, cost a fixed bill), PPP, and why CPP moved (Q4, 4.2–4.4)."""
    t = totals_by_arm(df)
    c, v = t.loc["Control"], t.loc["Variant"]
    cpp_c, cpp_v = c["Marketing Cost"] / c["Binds"], v["Marketing Cost"] / v["Binds"]
    ratio = cpp_v / cpp_c
    se = np.sqrt(1 / c["Binds"] + 1 / v["Binds"])
    return {
        "cpp_c": cpp_c, "cpp_v": cpp_v, "cpp_change": ratio - 1,
        "cpp_low": ratio * np.exp(-1.96 * se) - 1, "cpp_high": ratio * np.exp(1.96 * se) - 1,
        "cpp_p": 2 * stats.norm.sf(abs(np.log(ratio)) / se),
        "ppp_c": c["Written_Premium"] / c["Binds"], "ppp_v": v["Written_Premium"] / v["Binds"],
        "ppp_change": (v["Written_Premium"] / v["Binds"]) / (c["Written_Premium"] / c["Binds"]) - 1,
        "cpc_c": c["Marketing Cost"] / c["Clicks"], "cpc_v": v["Marketing Cost"] / v["Clicks"],
        "cpc_change": (v["Marketing Cost"] / v["Clicks"]) / (c["Marketing Cost"] / c["Clicks"]) - 1,
        "bpc_change": (v["Binds"] / v["Clicks"]) / (c["Binds"] / c["Clicks"]) - 1,
        "clicks_change": v["Clicks"] / c["Clicks"] - 1,
    }


def ppp_by_group(df: pd.DataFrame) -> pd.DataFrame:
    """PPP change Variant vs Control inside each of the 40 State x Channel x Device groups."""
    g = df.pivot_table(index=["State", "Channel", "Device"], columns="Variant",
                       values=["Written_Premium", "Binds"], aggfunc="sum")
    ppp_c = g[("Written_Premium", "Control")] / g[("Binds", "Control")]
    ppp_v = g[("Written_Premium", "Variant")] / g[("Binds", "Variant")]
    return (ppp_v / ppp_c - 1).rename("change").reset_index()


def ppp_sign_test(df: pd.DataFrame) -> dict:
    """Sign test across the 40 groups: is Variant PPP higher about half the time? (Q4, 4.5)"""
    change = ppp_by_group(df)["change"]
    higher, lower = int((change > 0).sum()), int((change < 0).sum())
    return {"higher": higher, "lower": lower, "groups": len(change),
            "p": stats.binomtest(higher, higher + lower, 0.5).pvalue, "median": change.median()}


def ppp_by_channel_groups(df: pd.DataFrame) -> pd.DataFrame:
    """Inside each channel: groups, groups where the Variant's PPP is higher, median change (Q4, 4.6)."""
    g = ppp_by_group(df).groupby("Channel")["change"]
    return pd.DataFrame({"groups": g.size(), "higher": g.apply(lambda s: int((s > 0).sum())),
                         "median": g.median()})


def ppp_same_mix(df: pd.DataFrame) -> float:
    """Variant PPP change vs Control if the Variant's binds had Control's channel mix (Q4, 4.6)."""
    t = df.groupby(["Channel", "Variant"])[["Written_Premium", "Binds"]].sum()
    ppp_v = t.xs("Variant", level=1).eval("Written_Premium / Binds")
    share_c = t.xs("Control", level=1)["Binds"] / t.xs("Control", level=1)["Binds"].sum()
    return (ppp_v * share_c).sum() / cost_premium(df)["ppp_c"] - 1


def segment_efficiency(df: pd.DataFrame, segments: list[tuple[str, str]]) -> pd.DataFrame:
    """Throughput lift (with range), CPP and PPP for each segment, Control vs Variant (Q4, 4.6). Descriptive."""
    rows = []
    for dim, value in segments:
        part = df[df[dim] == value]
        tp, cp = lift(part), cost_premium(part)
        rows.append({"segment": value, "tp_c": tp["rate_c"], "tp_v": tp["rate_v"], "tp_change": tp["lift"],
                     "tp_low": tp["ci_low"], "tp_high": tp["ci_high"],
                     "cpp_c": cp["cpp_c"], "cpp_v": cp["cpp_v"], "cpp_change": cp["cpp_change"],
                     "ppp_c": cp["ppp_c"], "ppp_v": cp["ppp_v"], "ppp_change": cp["ppp_change"]})
    return pd.DataFrame(rows).set_index("segment")


def extra_premium(df: pd.DataFrame) -> dict:
    """Q3's extra binds/month x the Variant's PPP (Q4, 4.7). Premium, not profit."""
    proj, ppp_v = project_everyone(df), cost_premium(df)["ppp_v"]
    return {k: proj[k] * ppp_v for k in ["binds", "low", "high"]}


def scale_or_pull(df: pd.DataFrame) -> str:
    """The rule fixed before calculating (Q4-5): throughput decides; CPP and PPP can only veto."""
    tp, cp, sign = lift(df), cost_premium(df), ppp_sign_test(df)
    cpp_worse = cp["cpp_low"] > 0
    ppp_worse = sign["p"] < Q4_ALPHA and sign["lower"] > sign["higher"]
    tp_label = funnel_label(tp["p_gap"], tp["lift"], Q1_ALPHA)
    if tp_label == "Lose" or cpp_worse or ppp_worse:
        return "Pull"
    if tp_label == "Win":
        return "Scale"
    return "Don't scale nationally yet"


def money(x: float, digits: int = 0) -> str:
    return f"${x:,.{digits}f}"


def money_m(x: float, digits: int = 1) -> str:
    return f"{'+' if x >= 0 else '−'}${abs(x) / 1e6:,.{digits}f}M"


def scale_tab(data: pd.DataFrame) -> None:
    tp, cp, sign = lift(data), cost_premium(data), ppp_sign_test(data)
    verdict = scale_or_pull(data)
    st.subheader("Don't scale nationally yet, but don't pull it: the sales gain is unproven, "
                 "and cost and premium per policy are no worse.")
    st.caption(
        "Q4: Based on the data from above and marketing efficiency (Cost per Policy) and revenue efficiency "
        "(Premium per Policy), should we scale this test nationally or pull it?"
    )

    rows = [
        (":material/trending_up: **Throughput**", "decides",
         f"{tp['rate_c']:.2%} → {tp['rate_v']:.2%}, **{pct(tp['lift'])}**",
         f"95% range {pct(tp['ci_low'])} to {pct(tp['ci_high'])}",
         lambda: badge(funnel_label(tp["p_gap"], tp["lift"], Q1_ALPHA))),
        (":material/payments: **Cost per policy**", "can only veto",
         f"{money(cp['cpp_c'])} → {money(cp['cpp_v'])}, **{pct(cp['cpp_change'])}**",
         f"95% range {pct(cp['cpp_low'])} to {pct(cp['cpp_high'])}, p = {cp['cpp_p']:.3f}",
         lambda: badge("Hint", "Hint: cheaper · no veto") if cp["cpp_change"] < 0 and cp["cpp_low"] <= 0
         else badge("Lose", "Clearly worse · veto") if cp["cpp_low"] > 0 else badge("Inconclusive")),
        (":material/receipt_long: **Premium per policy**", "can only veto",
         f"{money(cp['ppp_c'])} → {money(cp['ppp_v'])}, **{pct(cp['ppp_change'])}**",
         f"Higher in {sign['higher']} of {sign['groups']} groups (p = {sign['p']:.2f}); "
         f"median group {pct(sign['median'])}",
         lambda: badge("No sign of change", "No sign of change · no veto") if sign["p"] >= Q4_ALPHA
         else badge("Lose", "Clearly worse · veto")),
    ]
    with st.container(border=True):
        header = st.columns([2.2, 2.4, 3, 2.2])
        for col, text in zip(header, ["Measure", "Control → Variant", "Could it be luck?", "Verdict"]):
            col.caption(f"**{text}**")
        for name, role, result, check, verdict_badge in rows:
            cols = st.columns([2.2, 2.4, 3, 2.2], vertical_alignment="center")
            cols[0].markdown(f"{name}  \n:gray[{role}]")
            cols[1].markdown(result)
            cols[2].markdown(check)
            with cols[3]:
                verdict_badge()
        st.divider()
        with st.container(horizontal=True, vertical_alignment="center"):
            st.markdown("**Decision:**")
            badge(verdict)
        st.caption(
            ":material/gavel: Rule fixed before calculating: **Scale** if throughput wins and nothing is clearly worse · "
            "**Pull** if throughput loses, or cost or premium per policy is clearly worse (p < 0.05) · "
            "otherwise **don't scale nationally yet** and look at where it works (5 · Deploy)."
        )

    premium = extra_premium(data)
    col1, col2 = st.columns(2)
    with col1, st.container(border=True, height="stretch"):
        st.metric(":material/ads_click: Cost per click, Control → Variant",
                  f"{money(cp['cpc_c'], 2)} → {money(cp['cpc_v'], 2)}", pct(cp["cpc_change"]),
                  delta_color="off")
        st.markdown(f"Same price for traffic, so the cheaper policy comes from **{pct(cp['bpc_change'])} binds "
                    "per click**, not cheaper clicks.")
    with col2, st.container(border=True, height="stretch"):
        st.metric(":material/attach_money: Extra premium per month, national", money_m(premium["binds"]))
        st.markdown(f"95% range **{money_m(premium['low'])} to {money_m(premium['high'])}**: Q3's "
                    f"{binds(project_everyone(data)['binds'])} binds × {money(cp['ppp_v'])} per policy.")
        st.caption("Premium, not profit: no claims data, and the routed customers are higher-risk.")

    st.space()
    segs = segment_efficiency(data, [("Channel", "Aggregator"), ("Channel", "Search"),
                                     ("Device", "Mobile"), ("Device", "Desktop")])
    views = {
        "Throughput": ("tp", "{:.2%}", 1),
        "Cost per policy": ("cpp", "${:,.0f}", -1),
        "Premium per policy": ("ppp", "${:,.0f}", 1),
    }
    choice = st.segmented_control("Measure", list(views), default="Throughput", key="scale_metric") or "Throughput"
    key, fmt, good = views[choice]
    change = segs[f"{key}_change"]
    colors = [COLORS["Win"] if v * good > 0 else COLORS["Lose"] for v in change]
    error = None
    if key == "tp":
        error = dict(type="data", array=(segs["tp_high"] - change) * 100,
                     arrayminus=(change - segs["tp_low"]) * 100, thickness=2, width=10)
    fig = go.Figure(go.Bar(
        x=segs.index, y=change * 100, marker_color=colors, error_y=error,
        text=[pct(v) for v in change], textposition="inside",
        customdata=[f"{fmt.format(c)} → {fmt.format(v)}" for c, v in zip(segs[f"{key}_c"], segs[f"{key}_v"])],
        hovertemplate="%{x}: %{text}<br>Control → Variant: %{customdata}<extra></extra>",
    ))
    fig.add_hline(y=0, line_dash="dash", line_color="black")
    channels = ppp_by_channel_groups(data)
    if key == "tp":
        up = [s for s in segs.index if segs.loc[s, "tp_change"] > 0]
        down = [s for s in segs.index if segs.loc[s, "tp_change"] < 0]
        title = f"{' and '.join(up)} sell more, {' and '.join(down)} less"
        note = "Throughput lift with 95% ranges (tested in 2 · Segments)."
    elif key == "cpp":
        cheaper = segs[segs["cpp_change"] < 0]["cpp_change"].sort_values()
        title = ("Policies are cheaper where the Variant sells more ("
                 + ", ".join(f"{s} {pct(v)}" for s, v in cheaper.items()) + ")")
        note = "Change in cost per policy; lower is better (green). Descriptive only, no ranges."
    else:
        title = (f"Premium per policy splits by channel: Aggregator {pct(segs.loc['Aggregator', 'ppp_change'])}, "
                 f"Search {pct(segs.loc['Search', 'ppp_change'])}")
        agg, srch = channels.loc["Aggregator"], channels.loc["Search"]
        note = (f"Change in premium per policy; higher is better (green). Descriptive only, no ranges. "
                f"Lower in {agg['groups'] - agg['higher']} of {agg['groups']} Aggregator groups, "
                f"higher in {srch['higher']} of {srch['groups']} Search groups.")
    fig.update_layout(title=title, yaxis_title=f"{choice}: change vs Control (%)", height=420,
                      margin=dict(t=60, b=20), showlegend=False)
    st.plotly_chart(fig, width="stretch")
    st.caption(note)

    with st.expander("Caveats & evidence", icon=":material/info:"):
        st.markdown(
            "- **Provisional:** the split was uneven beyond luck (see 0 · Trust).\n"
            f"- **Cost per policy is borderline:** p = {cp['cpp_p']:.3f}, right on the luck line, so it's a hint, "
            "not a win.\n"
            f"- **Part of the spend gap is the split:** the Variant got {pct(cp['clicks_change'])} clicks, "
            "a side effect of the uneven split, not something it earned.\n"
            f"- **The premium check is weak:** groups have only ~100 binds each, so a real 1–2% change would be "
            "hidden. \"No veto\" means no sign of a problem, not proven equal.\n"
            f"- **The overall {pct(cp['ppp_change'])} is mostly mix:** with Control's channel mix it would be "
            f"{pct(ppp_same_mix(data))}. The Variant sold more Aggregator policies, which carry lower premiums.\n"
            "- **The channel split in premium per policy is a signal, not a finding** (descriptive only).\n"
            "- **Premium isn't profit:** no claims data, and the routed customers are higher-risk.\n"
            "- **Test population ≠ country:** 10 higher-risk states, Aggregator and Search traffic only.\n"
            "- **Disclosure:** these segments were analysed in earlier work before our rules were set."
        )


# ---------------------------------------------------------------- tab 5 · Deploy (Q5)
ACTION_COLORS = {
    "Deploy in stages": COLORS["Win"],
    "Test further": COLORS["Hint"],
    "Keep Control: no proven benefit": COLORS["Inconclusive"],
    "Keep Control: harm": COLORS["Lose"],
}


def deploy_actions(df: pd.DataFrame) -> pd.DataFrame:
    """The Q5 rule per Channel x Device cell, from the Q2 labels (5.0, 5.1).

    Both channel and device Win -> deploy; neither Wins -> keep Control (harm);
    one Win -> test further if the cell lift is positive, else keep Control (no proven benefit).
    """
    labels = segment_table(df)["label"]
    total_qs = df["Quote_Starts"].sum()
    rows = []
    for (channel, device), part in df.groupby(["Channel", "Device"]):
        cell = lift(part)
        wins = (labels[channel] == "Win") + (labels[device] == "Win")
        if wins == 2:
            action = "Deploy in stages"
        elif wins == 0:
            action = "Keep Control: harm"
        elif cell["lift"] > 0:
            action = "Test further"
        else:
            action = "Keep Control: no proven benefit"
        rows.append({"Channel": channel, "Device": device, "action": action,
                     "share": part["Quote_Starts"].sum() / total_qs, **cell})
    return pd.DataFrame(rows).set_index(["Channel", "Device"])


def extra_binds(df: pd.DataFrame) -> dict:
    """Variant binds − Variant quote starts × Control throughput, with a range from the lift CI (5.2)."""
    r = lift(df)
    g = df.groupby("Variant")[["Binds", "Quote_Starts"]].sum()
    expected = g.loc["Variant", "Quote_Starts"] * r["rate_c"]
    return {"extra": g.loc["Variant", "Binds"] - expected, "low": expected * r["ci_low"],
            "high": expected * r["ci_high"], "expected": expected}


def target_money(df: pd.DataFrame) -> dict:
    """CPP, PPP, premium per quote start and net premium for a group, Control vs Variant (5.3). Descriptive."""
    t = df.groupby("Variant")[["Quote_Starts", "Binds", "Written_Premium", "Marketing Cost"]].sum()
    out = {}
    for arm, key in [("Control", "c"), ("Variant", "v")]:
        out[f"cpp_{key}"] = t.loc[arm, "Marketing Cost"] / t.loc[arm, "Binds"]
        out[f"ppp_{key}"] = t.loc[arm, "Written_Premium"] / t.loc[arm, "Binds"]
        out[f"pqs_{key}"] = t.loc[arm, "Written_Premium"] / t.loc[arm, "Quote_Starts"]
    for m in ["cpp", "ppp", "pqs"]:
        out[f"{m}_change"] = out[f"{m}_v"] / out[f"{m}_c"] - 1
    out["net_premium"] = (out["pqs_v"] - out["pqs_c"]) * t.loc["Variant", "Quote_Starts"]
    out["extra_policies_premium"] = extra_binds(df)["extra"] * out["ppp_v"]
    g = df.groupby(["State", "Variant"])[["Written_Premium", "Binds"]].sum()
    ppp_state = (g["Written_Premium"] / g["Binds"]).unstack()
    out["states_lower"] = int((ppp_state["Variant"] < ppp_state["Control"]).sum())
    out["states"] = len(ppp_state)
    return out


def action_grid(actions: pd.DataFrame) -> go.Figure:
    channels, devices = Q2_SEGMENTS["Channel"], Q2_SEGMENTS["Device"]
    fig = go.Figure()
    xs, ys, hover = [], [], []
    for i, channel in enumerate(channels):
        for j, device in enumerate(devices):
            cell = actions.loc[(channel, device)]
            fig.add_shape(type="rect", x0=j, x1=j + 1, y0=-i - 1, y1=-i, line=dict(color="white", width=4),
                          fillcolor=ACTION_COLORS[cell["action"]], opacity=0.85, layer="below")
            fig.add_annotation(
                x=j + 0.5, y=-i - 0.5, showarrow=False, font=dict(color="white", size=15),
                text=(f"<b>{cell['action'].replace(': ', ':<br>')}</b><br>"
                      f"<span style='font-size:22px'>{pct(cell['lift'])}</span><br>"
                      f"{cell['share']:.1%} of quote starts"),
            )
            xs.append(j + 0.5)
            ys.append(-i - 0.5)
            hover.append(f"{channel} × {device}: {cell['action']}<br>Throughput {cell['rate_c']:.2%} → "
                         f"{cell['rate_v']:.2%}, {pct(cell['lift'])}<br>95% range {pct(cell['ci_low'])} to "
                         f"{pct(cell['ci_high'])}")
    fig.add_trace(go.Scatter(x=xs, y=ys, mode="markers", marker=dict(size=120, opacity=0),
                             hovertext=hover, hoverinfo="text"))
    deploy = actions[actions["action"] == "Deploy in stages"].index.tolist()
    title = ("Only " + " and ".join(f"{c} × {d}" for c, d in deploy) + " passes the rule" if deploy
             else "No group passes the rule")
    fig.update_layout(
        title=title, height=440, margin=dict(t=60, b=20, l=20, r=20), showlegend=False,
        xaxis=dict(range=[0, 2], tickvals=[0.5, 1.5], ticktext=devices, side="top", showgrid=False, zeroline=False),
        yaxis=dict(range=[-2, 0], tickvals=[-0.5, -1.5], ticktext=channels, showgrid=False, zeroline=False),
        plot_bgcolor="white",
    )
    return fig


def deploy_tab(data: pd.DataFrame) -> None:
    actions = deploy_actions(data)
    target_rows = actions[actions["action"] == "Deploy in stages"]
    channel, device = target_rows.index[0]
    target = segment(data, channel, device)
    proj, everyone = project_targeted(data, channel, device), project_everyone(data)
    money_t = target_money(target)

    st.subheader(f"Deploy the Variant to {channel} × {device} only, in stages, with a holdout: "
                 "it roughly doubles the national gain.")
    st.caption("Q5: Based on your analysis, where would you recommend the Variant should be deployed?")

    col1, col2, col3, col4 = st.columns(4)
    with col1, st.container(border=True, height="stretch"):
        st.metric(":material/rocket_launch: Extra binds/month, targeted", binds(proj["binds"]))
        st.markdown(f"Range **{binds(proj['low'])} to {binds(proj['high'])}**, excludes zero. "
                    f"vs {binds(everyone['binds'])} for everyone.")
        st.caption(f"≈ {binds(round(proj['binds'] * 12, -2))}/year if it holds.")
    with col2, st.container(border=True, height="stretch"):
        st.metric(":material/payments: Cost per policy, targeted", pct(money_t["cpp_change"]))
        st.markdown(f"{money(money_t['cpp_c'])} → {money(money_t['cpp_v'])}: much cheaper to win.")
    with col3, st.container(border=True, height="stretch"):
        st.metric(":material/receipt_long: Premium per policy, targeted", pct(money_t["ppp_change"]))
        st.markdown(f"{money(money_t['ppp_c'])} → {money(money_t['ppp_v'])}, lower in "
                    f"{money_t['states_lower']} of {money_t['states']} states.")
        badge("Watch", "Smaller policies: watch")
    with col4, st.container(border=True, height="stretch"):
        st.metric(":material/attach_money: Net premium over the test", money_m(money_t["net_premium"], 2))
        st.markdown(f"Premium per quote start **{pct(money_t['pqs_change'])}**: more binds outweigh smaller "
                    f"policies. Extra policies alone: {money_m(money_t['extra_policies_premium'], 2)}.")

    left, right = st.columns(2)
    with left:
        st.plotly_chart(action_grid(actions), width="stretch")
        with st.container(horizontal=True):
            for action in ACTION_COLORS:
                badge(action)
        st.caption("Rule fixed before looking: deploy only where **both** channel and device won in 2 · Segments. "
                   "The cell lifts support the choice, they don't make it.")
    with right:
        order = [(channel, device)] + [i for i in actions.sort_values("lift", ascending=False).index
                                       if i != (channel, device)]
        cells = {i: extra_binds(segment(data, *i)) for i in order}
        total = sum(c["extra"] for c in cells.values())
        pooled = extra_binds(data)
        fig = go.Figure(go.Waterfall(
            x=[f"{c} × {d}" for c, d in order] + ["Sum of the four groups"],
            measure=["relative"] * len(order) + ["total"],
            y=[cells[i]["extra"] for i in order] + [0],
            text=[binds(cells[i]["extra"]) for i in order] + [binds(total)],
            textposition="outside",
            customdata=[f"95% range {binds(cells[i]['low'])} to {binds(cells[i]['high'])}" for i in order]
                       + [f"Whole test pooled: {binds(pooled['extra'])}"],
            hovertemplate="%{x}: %{text} binds<br>%{customdata}<extra></extra>",
            increasing=dict(marker_color=COLORS["Win"]), decreasing=dict(marker_color=COLORS["Lose"]),
            totals=dict(marker_color=COLORS["Variant"]), connector=dict(line=dict(color="#BBBBBB")),
        ))
        worst = min(order, key=lambda i: cells[i]["extra"])
        fig.update_layout(
            title=(f"Targeting keeps the {binds(cells[(channel, device)]['extra'])} and avoids the "
                   f"{binds(cells[worst]['extra'])}"),
            yaxis_title="Extra binds over the test (Variant arm)", height=440,
            margin=dict(t=60, b=20), showlegend=False,
        )
        st.plotly_chart(fig, width="stretch")
        st.caption(
            f"Extra binds = Variant binds − what Control's throughput would have given. "
            f"The whole test pooled gives {binds(pooled['extra'])} ({binds(pooled['low'])} to "
            f"{binds(pooled['high'])}); the {abs(pooled['extra'] - total):.0f}-bind gap from the sum is the "
            "uneven split."
        )

    st.markdown(
        ":material/stairs: **How we'd roll out:** start in the 10 test states, all tiers, with a holdout on Control; "
        "add other states in waves only if the holdout confirms the lift. Holdout size and success rule: "
        "6 · Next steps."
    )

    gaps = tier_mix_gap(data)
    tiers = two_way(data, "Tier", "Device").set_index(["Tier", "Device"])
    green = tiers.loc[("Green", device)]
    t_lift = actions.loc[(channel, device), "lift"]
    with st.expander("Caveats & evidence", icon=":material/info:"):
        st.markdown(
            f"- **Provisional:** the split was uneven beyond luck, and the Variant got {gaps['Red']:+.1f} pts more "
            "Red-tier traffic. Neither was adjusted for.\n"
            f"- **Winner's curse:** we picked the best group, so {pct(t_lift)} (and {binds(proj['binds'])}/month) "
            "is probably too high. Treat the projection as optimistic.\n"
            f"- **Two borrowed assumptions:** the national segment share ({proj['share']:.1%}) and its baseline "
            f"throughput ({proj['baseline_rate']:.2%}) both come from the test.\n"
            "- **Segments were analysed in earlier work** before our rules were set; the Channel × Device cells are "
            "descriptive only.\n"
            "- **Test population ≠ country:** 10 higher-risk states, Aggregator and Search only. The range covers "
            "chance in the test only.\n"
            f"- **Green tier looks weaker:** Green × {device} {pct(green['lift'])} (range {pct(green['ci_low'])} to "
            f"{pct(green['ci_high'])}, includes zero). No tier difference was found, so Green stays in, but watch it.\n"
            f"- **Smaller policies:** premium per policy {pct(money_t['ppp_change'])}. Outweighed by more binds, "
            "but premium isn't profit: no claims data, and the routed customers are higher-risk.\n"
            "- **4 · Scale or pull's dollar line overstates slightly:** extra binds × premium per policy misses the "
            "smaller premium on binds we'd have had anyway.\n"
            "- **Novelty effect:** the yearly number assumes the effect holds all year."
        )


# ---------------------------------------------------------------- tab 6 · Next steps (Q6)
HOLDOUT_SHARES = [0.10, 0.20, 0.30, 0.50]
HOLDOUT_CHOICE = 0.20  # chosen holdout (Q6-5)


def holdout_sizes(df: pd.DataFrame, channel: str = "Aggregator", device: str = "Mobile") -> dict:
    """Quote starts a holdout needs to confirm half the observed lift (Q6, 6.3).

    Same formula as the Step 0 MDE (80% power, 5% two-sided), solved for the total quote starts.
    """
    z = stats.norm.ppf(0.975) + stats.norm.ppf(0.80)
    group = segment(df, channel, device)
    r = lift(group)
    target = r["lift"] / 2  # half the observed lift: winner's curse (Q5-8)
    gap = r["rate_c"] * target
    test_size = group["Quote_Starts"].sum()
    rows = []
    for h in HOLDOUT_SHARES:
        needed = z ** 2 * r["rate_c"] * (1 - r["rate_c"]) * (1 / h + 1 / (1 - h)) / gap ** 2
        rows.append({"share": h, "needed": round(needed, -2), "on_control": round(h * needed, -2),
                     "times_test": round(needed / test_size, 1)})
    return {"rate_c": r["rate_c"], "observed": r["lift"], "target": target, "test_size": test_size,
            "table": pd.DataFrame(rows).set_index("share")}


def next_steps_tab(data: pd.DataFrame) -> None:
    clicks, starts = split_total(data, "Clicks"), split_total(data, "Quote_Starts")
    clicks_g, starts_g = split_groups(data, "Clicks"), split_groups(data, "Quote_Starts")
    desktop_bc = lift(data[data["Device"] == "Desktop"], "Binds", "Bind_Starts")
    search_mobile = lift(segment(data, "Search", "Mobile"))
    sizes = holdout_sizes(data)
    chosen = sizes["table"].loc[HOLDOUT_CHOICE]

    st.subheader("Three next steps, in order: find why the split was uneven, roll out to Aggregator × Mobile "
                 f"with a {HOLDOUT_CHOICE:.0%} holdout, and check the split daily in every test.")
    st.caption("Q6: What other recommendations would you make?")

    steps = [
        (":material/search:", "1 · Find the split cause and re-test",
         f"Clicks split {clicks['share']:.2%} with {int(clicks_g['uneven'].sum())} of {len(clicks_g)} groups "
         f"uneven; quote starts looked even ({starts['share']:.2%}) but {int(starts_g['uneven'].sum())} of "
         f"{len(starts_g)} groups were uneven, by up to {(starts_g['share'] - 0.5).abs().max() * 100:.1f} pts.",
         "Ask the test team where people were assigned, whether tracking matched in both versions, and how bots "
         f"were filtered. Then re-test with a clean split, checking Desktop Bind Complete "
         f"({pct(desktop_bc['lift'])}) and Search × Mobile ({pct(search_mobile['lift'])}).",
         "The split is even, on the totals and inside each group, and those two results are explained."),
        (":material/shield:", f"2 · {HOLDOUT_CHOICE:.0%} holdout on Aggregator × Mobile",
         f"We picked the best group, so its {pct(sizes['observed'])} is probably too high (winner's curse).",
         f"Keep {HOLDOUT_CHOICE:.0%} on Control, sized to confirm half the lift ({pct(sizes['target'])} on "
         f"{sizes['rate_c']:.2%} throughput): about {chosen['needed']:,.0f} quote starts, "
         f"{chosen['times_test']:.1f}× the test.",
         "The success rule below, fixed before the holdout starts."),
        (":material/monitoring:", "3 · Daily split check in every test",
         "This test's split problem was only found after it ended, so every result is provisional.",
         "Every day, check the split on clicks and quote starts, on the totals and inside each group "
         "(p < 0.001). Act on flags that repeat or hit many groups at once: 80 checks a day give about "
         "2 flags a month by luck.",
         "Split problems are caught within days, while they can still be fixed. First use: the holdout."),
    ]
    cols = st.columns(3)
    for col, (icon, title, why, what, know) in zip(cols, steps):
        with col, st.container(border=True, height="stretch"):
            st.markdown(f"#### {icon} {title}")
            st.markdown(f"**Why:** {why}")
            st.markdown(f"**What:** {what}")
            st.markdown(f"**How we'd know:** {know}")
    st.caption(":material/low_priority: Why this order: the holdout uses the same system that assigned people to "
               "Control or Variant, so we make sure it works first.")

    st.space()
    left, right = st.columns([3, 2])
    table = sizes["table"]
    with left:
        options = [f"{h:.0%}" for h in table.index]
        pick = st.segmented_control("Holdout share", options, default=f"{HOLDOUT_CHOICE:.0%}",
                                    key="holdout_share") or f"{HOLDOUT_CHOICE:.0%}"
        picked = table.index[options.index(pick)]
        fig = go.Figure(go.Bar(
            x=options, y=table["times_test"],
            marker_color=[COLORS["Variant"] if h == picked else COLORS["Control"] for h in table.index],
            text=[f"{v:.1f}×" for v in table["times_test"]], textposition="outside",
            customdata=np.stack([table["needed"], table["on_control"], 1 - table.index.to_numpy()], axis=-1),
            hovertemplate="%{x} holdout: %{customdata[0]:,.0f} quote starts (%{customdata[1]:,.0f} on Control)"
                          "<br>%{customdata[2]:.0%} get the Variant<extra></extra>",
        ))
        fig.add_hline(y=1, line_dash="dot", line_color="black", annotation_text="Length of the original test",
                      annotation_position="top right")
        row = table.loc[picked]
        fig.update_layout(
            title=f"{picked:.0%} holdout: {1 - picked:.0%} get the Variant, answer in ~{row['times_test']:.1f}× the test",
            xaxis_title="Share kept on Control", yaxis_title="× the original test's length",
            yaxis=dict(range=[0, table["times_test"].max() * 1.2]), height=400, margin=dict(t=60, b=20),
            showlegend=False,
        )
        st.plotly_chart(fig, width="stretch")
        st.caption(f"A smaller holdout gives more customers the Variant but takes longer to read. Sized to confirm "
                   f"{pct(sizes['target'])} with 80% power. No dates in the data, so length is relative to the test "
                   "(if traffic stays the same).")
    with right:
        with st.container(border=True):
            st.metric(f":material/shield: With a {picked:.0%} holdout", f"{row['needed']:,.0f} quote starts",
                      f"{row['times_test']:.1f}× the test", delta_color="off", delta_arrow="off")
            st.caption(f"{row['on_control']:,.0f} on Control · {1 - picked:.0%} of customers get the Variant")
        with st.container(border=True):
            st.markdown("##### :material/gavel: Success rule, fixed before the holdout runs")
            rules = [("Win", "Range above 0", "Expand in waves"),
                     ("Lose", "Range below 0", "Pull"),
                     ("Inconclusive", f"Range includes 0 at ~{chosen['needed']:,.0f} quote starts", "Pull")]
            for verdict, when, action in rules:
                c1, c2, c3 = st.columns([1.2, 1.8, 1.4], vertical_alignment="center")
                with c1:
                    badge(verdict)
                c2.markdown(when)
                with c3:
                    badge(action)
            st.caption(f"{pct(sizes['target'])} is for sizing, not the bar to pass: a Win only needs the range "
                       "above 0.")

    gaps = tier_mix_gap(data)
    with st.expander("Caveats & evidence", icon=":material/info:"):
        st.markdown(
            f"- **Provisional throughout:** the split was uneven beyond luck, and the Variant got {gaps['Red']:+.1f} "
            "pts more Red-tier traffic. Step 1 exists because of this.\n"
            "- **The data can't say why the split was uneven:** the three questions need the test team.\n"
            "- **No dates:** we can't say which day a daily check would have flagged this test, or how many weeks "
            f"the holdout needs; its length is given as {chosen['times_test']:.1f}× the original test.\n"
            f"- **Winner's curse:** {pct(sizes['observed'])} is probably too high, which is why the holdout is sized "
            "for half of it.\n"
            "- **Segments were analysed in earlier work** before our rules were set, so Search × Mobile is a lead "
            "for the re-test, not a finding.\n"
            "- **Test population ≠ country:** 10 higher-risk states, Aggregator and Search traffic only."
        )


# ---------------------------------------------------------------- page
def main() -> None:
    st.set_page_config(
        page_title="Routing Optimization A/B test",
        page_icon=":material/alt_route:",
        layout="wide",
    )
    data = load_data()

    st.title(":material/alt_route: Non-Standard Routing Optimization: A/B test readout")
    with st.container(horizontal=True, vertical_alignment="center"):
        st.caption("Auto · Aggregator & Search traffic · 10 states · Control vs Variant")
        st.badge(
            "Provisional results",
            color="orange",
            icon=":material/warning:",
            help="Control and Variant were split unevenly beyond luck (see 0 · Trust). "
                 "Every result carries this warning.",
        )

    st.space()
    tabs = st.tabs([
        ":material/summarize: Summary",
        ":material/verified: 0 · Trust",
        ":material/filter_alt: 1 · Funnel",
        ":material/donut_small: 2 · Segments",
        ":material/public: 3 · National",
        ":material/scale: 4 · Scale or pull",
        ":material/rocket_launch: 5 · Deploy",
        ":material/route: 6 · Next steps",
    ])
    with tabs[0]:
        summary_tab(data)
    with tabs[1]:
        trust_tab(data)
    with tabs[2]:
        funnel_tab(data)
    with tabs[3]:
        segments_tab(data)
    with tabs[4]:
        national_tab(data)
    with tabs[5]:
        scale_tab(data)
    with tabs[6]:
        deploy_tab(data)
    with tabs[7]:
        next_steps_tab(data)


if __name__ == "__main__":
    main()
