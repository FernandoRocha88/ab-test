"""Check that the app's headline numbers match the notebook summaries.

Expected values are copied from the "Summary for the presentation" section of each
notebook (rounded as shown there). The app computes everything live, so a failure
means the app and the notebooks disagree.
Run: pytest
"""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import app  # noqa: E402


@pytest.fixture(scope="module")
def data():
    return app.load_data()


def pct(x: float, digits: int = 1) -> float:
    return round(x * 100, digits)


# ------------------------------------------------------------ data
def test_data_shape(data):
    """Step 0, 0.2: 80 rows, every state has a tier."""
    assert len(data) == 80
    assert data["Tier"].notna().all()


# ------------------------------------------------------------ Summary tab
def test_overall_throughput_lift(data):
    """Q1, 1.4: throughput 3.66% -> 3.77%, +3.0% (CI -1.2% to +7.4%)."""
    r = app.lift(data)
    assert pct(r["rate_c"], 2) == 3.66
    assert pct(r["rate_v"], 2) == 3.77
    assert pct(r["lift"]) == 3.0
    assert pct(r["ci_low"]) == -1.2
    assert pct(r["ci_high"]) == 7.4


def test_aggregator_mobile_lift(data):
    """Q5, 5.1: Aggregator x Mobile +22.7% (CI +13.8% to +32.4%)."""
    r = app.lift(app.segment(data, "Aggregator", "Mobile"))
    assert pct(r["lift"]) == 22.7
    assert pct(r["ci_low"]) == 13.8
    assert pct(r["ci_high"]) == 32.4


def test_variant_click_share(data):
    """Step 0, 0.3: Variant got 49.75% of clicks."""
    clicks = data.groupby("Variant")["Clicks"].sum()
    assert pct(clicks["Variant"] / clicks.sum(), 2) == 49.75


def test_project_everyone(data):
    """Q3, 3.3: +450 binds/month (-185 to +1,112) on a 15,000 baseline."""
    p = app.project_everyone(data)
    assert p["baseline_binds"] == 15_000
    assert round(p["binds"]) == 450
    assert round(p["low"]) == -185
    assert round(p["high"]) == 1112


def test_project_targeted(data):
    """Q5, 5.4: share 35.6%, baseline 2.41%, ~4,290 binds; +976/month (+593 to +1,389)."""
    p = app.project_targeted(data)
    assert pct(p["share"]) == 35.6
    assert pct(p["baseline_rate"], 2) == 2.41
    assert round(p["baseline_binds"], -1) == 4290
    assert round(p["binds"]) == 976
    assert round(p["low"]) == 593
    assert round(p["high"]) == 1389


# ------------------------------------------------------------ the page itself
def test_page_runs_and_shows_summary_numbers():
    """The app runs without errors and the Summary cards show the expected numbers."""
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    assert not at.exception
    shown = {m.label: m.value for m in at.metric}
    assert shown["Throughput lift, Variant vs Control"] == "+3.0%"
    assert shown["Throughput lift, Aggregator × Mobile"] == "+22.7%"
    assert shown["Variant share of clicks (should be 50%)"] == "49.75%"


# ------------------------------------------------------------ Step 0 tab
def test_data_checks_pass(data):
    """Step 0, 0.2: complete, possible, sensible, matching all pass."""
    assert all(app.data_checks(data).values())


def test_split_totals(data):
    """Step 0, 0.3: clicks 49.75% Variant (p ≈ 0.00005, uneven); quote starts 49.99% (p ≈ 0.91)."""
    clicks = app.split_total(data, "Clicks")
    starts = app.split_total(data, "Quote_Starts")
    assert pct(clicks["share"], 2) == 49.75
    assert clicks["p"] < app.SPLIT_ALPHA
    assert round(clicks["p"], 5) == 0.00005
    assert pct(starts["share"], 2) == 49.99
    assert round(starts["p"], 2) == 0.91


def test_split_inside_groups(data):
    """Step 0, 0.3b: 30/40 groups uneven on clicks, 21/40 on quote starts, biggest gap ≈ 6.3 pts."""
    clicks = app.split_groups(data, "Clicks")
    starts = app.split_groups(data, "Quote_Starts")
    assert len(clicks) == len(starts) == 40
    assert clicks["uneven"].sum() == 30
    assert starts["uneven"].sum() == 21
    assert round((starts["share"] - 0.5).abs().max() * 100, 1) == 6.3


def test_mix_gap(data):
    """Step 0, 0.4: largest mix gap 1.2 pts."""
    assert round(app.mix_gap(data), 1) == 1.2


def test_mde(data):
    """Step 0, 0.5: MDE ≈ 6% for the whole test, 8–14% for segments (Green worst)."""
    assert pct(app.mde(data), 0) == 6
    seg = app.segment_mdes(data)
    assert pct(seg.min(), 0) == 8
    assert pct(seg.max(), 0) == 14
    assert seg.idxmax() == "Tier: Green"


def test_page_shows_trust_numbers():
    """The Step 0 cards show the expected numbers."""
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    assert not at.exception
    shown = {m.label: m.value for m in at.metric}
    assert shown[":material/database: Data checks"] == "4 / 4 pass"
    assert shown[":material/ads_click: Variant share of clicks"] == "49.75%"
    assert shown[":material/request_quote: Variant share of quote starts"] == "49.99%"


# ------------------------------------------------------------ Q1 funnel tab
def test_funnel_overall(data):
    """Q1, 1.2–1.4: rates, lifts with CIs and p-values (pp gap) for the four metrics."""
    t = app.funnel_table(data)
    expected = {  # rate C %, rate V %, lift %, CI low %, CI high %, p
        "Quote Complete": (64.28, 64.02, -0.40, -1.02, 0.21, 0.1984),
        "Bind Start": (29.72, 30.83, 3.75, 2.14, 5.39, 0.0000),
        "Bind Complete": (19.18, 19.12, -0.32, -4.08, 3.59, 0.8693),
        "Throughput": (3.66, 3.77, 3.00, -1.23, 7.42, 0.1676),
    }
    for step, (rc, rv, lf, lo, hi, p) in expected.items():
        r = t.loc[step]
        assert (pct(r["rate_c"], 2), pct(r["rate_v"], 2)) == (rc, rv), step
        assert (pct(r["lift"], 2), pct(r["ci_low"], 2), pct(r["ci_high"], 2)) == (lf, lo, hi), step
        assert round(r["p_gap"], 4) == p, step


def test_funnel_overall_labels(data):
    """Q1, 1.6: throughput inconclusive; Bind Start the only real change."""
    t = app.funnel_table(data)
    labels = {s: app.funnel_label(r["p_gap"], r["lift"], app.Q1_ALPHA) for s, r in t.iterrows()}
    assert labels == {"Quote Complete": "Inconclusive", "Bind Start": "Win",
                      "Bind Complete": "Inconclusive", "Throughput": "Inconclusive"}


def test_funnel_steps_multiply_to_throughput(data):
    """Q1, 1.5: 0.9960 × 1.0375 × 0.9968 = 1.0300."""
    t = app.funnel_table(data)
    product = (1 + t.loc[["Quote Complete", "Bind Start", "Bind Complete"], "lift"]).prod()
    assert product == pytest.approx(1 + t.loc["Throughput", "lift"])
    assert round(product, 4) == 1.0300


def test_funnel_segments(data):
    """Q1, 1.8: the five results that clear the 0.05/12 bar."""
    findings = {}
    for dim in ["Device", "Channel"]:
        for seg, part in data.groupby(dim):
            t = app.funnel_table(part).drop("Throughput")
            for step, r in t.iterrows():
                label = app.funnel_label(r["p_gap"], r["lift"], app.Q1_SEGMENT_BAR)
                if label in ("Win", "Lose"):
                    findings[(seg, step)] = (pct(r["lift"], 2), label)
    assert findings == {
        ("Desktop", "Bind Complete"): (-11.37, "Lose"),
        ("Mobile", "Bind Start"): (5.55, "Win"),
        ("Mobile", "Bind Complete"): (12.11, "Win"),
        ("Aggregator", "Bind Start"): (6.71, "Win"),
        ("Search", "Quote Complete"): (-1.60, "Lose"),
    }
    search_qc = app.funnel_table(data[data["Channel"] == "Search"]).loc["Quote Complete"]
    assert round(search_qc["p_gap"], 4) == 0.0008


def test_binds_per_click(data):
    """Q1, 1.7: binds per click +3.98% (−0.34% to +8.50%), p ≈ 0.0717."""
    r = app.lift(data, "Binds", "Clicks")
    assert (pct(r["lift"], 2), pct(r["ci_low"], 2), pct(r["ci_high"], 2)) == (3.98, -0.34, 8.50)
    assert round(r["p_gap"], 4) == 0.0717


def test_page_shows_funnel_and_selector_works():
    """The Q1 cards show the expected values, and every segment view runs."""
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    assert not at.exception
    shown = {m.label: m.value for m in at.metric}
    assert shown[":material/conversion_path: Throughput (binds ÷ quote starts)"] == "3.77%"
    assert shown[":material/shopping_cart: Bind Start Rate"] == "30.8%"
    assert shown[":material/devices: Bind Complete Rate, by device"] == "Mobile +12.1% · Desktop −11.4%"
    for seg in ["Mobile", "Desktop", "Aggregator", "Search", "Overall"]:
        at.button_group(key="funnel_segment").set_value(seg).run()
        assert not at.exception, seg
