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
    "Inconclusive": "#9AA0A6",
}

# Verdict label -> (badge colour, material icon)
BADGE = {
    "Win": ("green", ":material/check_circle:"),
    "Lose": ("red", ":material/cancel:"),
    "Hint": ("orange", ":material/error:"),
    "Inconclusive": ("gray", ":material/help:"),
    "Provisional": ("orange", ":material/warning:"),
}


# ---------------------------------------------------------------- helpers
@st.cache_data
def load_data() -> pd.DataFrame:
    """The 80 test rows (40 groups x Control/Variant), with each state's profitability tier."""
    data = pd.read_excel(DATA_FILE, sheet_name="Dataset")
    tiers = pd.read_excel(DATA_FILE, sheet_name="State Profitability")
    return data.merge(tiers.rename(columns={"Profitability Tier": "Tier"}), on="State", how="left")


def lift(df: pd.DataFrame, num: str = "Binds", den: str = "Quote_Starts") -> dict:
    """Relative lift of num/den, Variant vs Control, with 95% CI and p-value (log of the ratio).

    Same method as throughput_lift in notebooks/q2_segments.ipynb. Counts are added up first.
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


def project_everyone(df: pd.DataFrame) -> dict:
    """Extra binds/month if everyone gets the Variant (notebook Q3, step 3.3).

    Baseline 500K x 3% = 15,000 binds, times the overall relative lift and its 95% CI.
    """
    result = lift(df)
    baseline = NATIONAL_QUOTE_STARTS * NATIONAL_THROUGHPUT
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
    for tab in tabs[1:]:
        with tab:
            st.info("Coming next.", icon=":material/construction:")


if __name__ == "__main__":
    main()
