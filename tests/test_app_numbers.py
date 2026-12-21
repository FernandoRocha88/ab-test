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
    deltas = {m.label: m.delta for m in at.metric}
    assert deltas[":material/shopping_cart: Bind Start Rate"] == "+3.8% vs 29.7%"  # same rounding as the chart title
    assert shown[":material/devices: Bind Complete Rate, by device"] == "Mobile +12.1% · Desktop −11.4%"
    for seg in ["Mobile", "Desktop", "Aggregator", "Search", "Overall"]:
        at.button_group(key="funnel_segment").set_value(seg).run()
        assert not at.exception, seg


# ------------------------------------------------------------ Q2 segments tab
def test_segment_lifts_and_labels(data):
    """Q2, 2.3–2.4: lift, CI, p-value (log ratio) and label for the 7 segments."""
    seg = app.segment_table(data)
    expected = {  # lift %, CI low %, CI high %, p, label
        "Aggregator": (10.3, 4.3, 16.5, 0.00053, "Win"),
        "Search": (-6.5, -12.4, -0.3, 0.04087, "Hint down"),
        "Mobile": (18.4, 11.5, 25.7, 0.00000, "Win"),
        "Desktop": (-10.2, -15.4, -4.8, 0.00035, "Lose"),
        "Red": (6.0, -0.6, 13.0, 0.07419, "Inconclusive"),
        "Yellow": (3.0, -3.8, 10.3, 0.39312, "Inconclusive"),
        "Green": (-4.2, -13.2, 5.6, 0.38597, "Inconclusive"),
    }
    for name, (lf, lo, hi, p, label) in expected.items():
        r = seg.loc[name]
        assert (pct(r["lift"]), pct(r["ci_low"]), pct(r["ci_high"])) == (lf, lo, hi), name
        assert round(r["p"], 5) == p, name
        assert r["label"] == label, name


def test_interactions(data):
    """Q2, 2.5: lift differs by channel and device, not by tier."""
    inter = app.interaction_tests(app.segment_table(data))
    assert round(inter.loc["Channel", "stat"], 2) == 3.80
    assert round(inter.loc["Channel", "p"], 6) == 0.000142
    assert round(inter.loc["Device", "stat"], 2) == 6.45
    assert inter.loc["Device", "p"] == pytest.approx(1.2e-10, rel=0.05)
    assert round(inter.loc["Tier", "stat"], 2) == 2.89
    assert round(inter.loc["Tier", "p"], 2) == 0.24
    assert inter["label"].to_dict() == {"Channel": "Differs", "Device": "Differs",
                                        "Tier": "No evidence of difference"}


@pytest.mark.parametrize("rows, cols, expected", [
    ("Channel", "Device", {("Aggregator", "Desktop"): -2.80, ("Aggregator", "Mobile"): 22.75,
                           ("Search", "Desktop"): -17.99, ("Search", "Mobile"): 10.56}),
    ("Tier", "Device", {("Red", "Desktop"): -6.58, ("Red", "Mobile"): 21.30,
                        ("Yellow", "Desktop"): -11.18, ("Yellow", "Mobile"): 18.42,
                        ("Green", "Desktop"): -17.50, ("Green", "Mobile"): 11.79}),
    ("Tier", "Channel", {("Red", "Aggregator"): 12.62, ("Red", "Search"): -3.21,
                         ("Yellow", "Aggregator"): 9.18, ("Yellow", "Search"): -6.44,
                         ("Green", "Aggregator"): 6.29, ("Green", "Search"): -14.05}),
])
def test_two_way_cells(data, rows, cols, expected):
    """Q2, 2.6a and 2.6b: lift per cell of the three two-way cuts."""
    cells = app.two_way(data, rows, cols).set_index([rows, cols])
    assert {k: pct(v, 2) for k, v in cells["lift"].items()} == expected


def test_tier_mix_gap(data):
    """Q2, 2.1: Variant +3.4 pts Red, −2.8 Yellow, −0.6 Green."""
    assert app.tier_mix_gap(data).round(1).to_dict() == {"Green": -0.6, "Red": 3.4, "Yellow": -2.8}


def test_page_segments_cuts_run():
    """Every two-way cut renders without errors."""
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    assert not at.exception
    for cut in ["Tier × Device", "Tier × Channel", "Channel × Device"]:
        at.button_group(key="segments_cut").set_value(cut).run()
        assert not at.exception, cut


# ---------------------------------------------------------------- tab 3 · National (Q3)
def test_national_yearly(data):
    """Q3, 3.4: +5,400 binds/year (−2,222 to +13,349) if the effect holds."""
    proj = app.project_everyone(data)
    assert (round(proj["binds"] * 12), round(proj["low"] * 12), round(proj["high"] * 12)) == (5400, -2222, 13349)


def test_national_what_if(data):
    """The sliders scale the baseline; the lift and its range stay the test's."""
    base = app.project_everyone(data)
    double = app.project_everyone(data, quote_starts=1_000_000, throughput=0.03)
    assert double["baseline_binds"] == 30_000
    for key in ["binds", "low", "high"]:
        assert double[key] == pytest.approx(2 * base[key])
    assert app.project_everyone(data, quote_starts=500_000, throughput=0.06)["baseline_binds"] == 30_000
    assert double["lift"] == base["lift"]


def test_page_shows_national_numbers():
    """The Q3 cards show +450/month, +5,400/year and +3.0%, and the sliders run."""
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    assert not at.exception
    shown = {m.label: m.value for m in at.metric}
    assert shown[":material/add_circle: Extra binds per month"] == "+450"
    assert shown[":material/calendar_month: Extra binds per year"] == "+5,400"
    assert shown[":material/percent: Throughput lift used"] == "+3.0%"
    at.slider(key="national_qs").set_value(1_000_000).run()
    at.slider(key="national_tp").set_value(6.0).run()
    assert not at.exception
    assert any("+1,800" in m.value for m in at.markdown)


# ---------------------------------------------------------------- tab 4 · Scale or pull (Q4)
def test_cost_per_policy(data):
    """Q4, 4.2: CPP $1,213.34 → $1,162.58, −4.18% (−8.20% to +0.00%), p = 0.050."""
    cp = app.cost_premium(data)
    assert (round(cp["cpp_c"], 2), round(cp["cpp_v"], 2)) == (1213.34, 1162.58)
    assert (pct(cp["cpp_change"], 2), pct(cp["cpp_low"], 2), pct(cp["cpp_high"], 2)) == (-4.18, -8.20, 0.00)
    assert round(cp["cpp_p"], 3) == 0.050


def test_why_cpp_moved(data):
    """Q4, 4.3: cost per click $15.03 → $14.98 (−0.37%), binds per click +3.98%, clicks −1.00%."""
    cp = app.cost_premium(data)
    assert (round(cp["cpc_c"], 2), round(cp["cpc_v"], 2)) == (15.03, 14.98)
    assert (pct(cp["cpc_change"], 2), pct(cp["bpc_change"], 2), pct(cp["clicks_change"], 2)) == (-0.37, 3.98, -1.00)


def test_premium_per_policy(data):
    """Q4, 4.4–4.6: PPP −0.98%; sign test 21/19, p 0.875, median +2.32%; channel groups; −0.2% same mix."""
    cp = app.cost_premium(data)
    assert (round(cp["ppp_c"], 2), round(cp["ppp_v"], 2), pct(cp["ppp_change"], 2)) == (4906.43, 4858.58, -0.98)
    sign = app.ppp_sign_test(data)
    assert (sign["higher"], sign["lower"], round(sign["p"], 3), pct(sign["median"], 2)) == (21, 19, 0.875, 2.32)
    ch = app.ppp_by_channel_groups(data)
    assert ch.loc["Aggregator", ["groups", "higher"]].tolist() == [20, 1]
    assert ch.loc["Search", ["groups", "higher"]].tolist() == [20, 20]
    assert (pct(ch.loc["Aggregator", "median"]), pct(ch.loc["Search", "median"])) == (-6.1, 6.5)
    assert pct(app.ppp_same_mix(data)) == -0.2


def test_segment_efficiency(data):
    """Q4, 4.6: CPP and PPP change per segment."""
    segs = app.segment_efficiency(data, [("Channel", "Aggregator"), ("Channel", "Search"),
                                         ("Device", "Mobile"), ("Device", "Desktop")])
    assert {s: pct(v) for s, v in segs["cpp_change"].items()} == {
        "Aggregator": -10.6, "Search": 6.8, "Mobile": -14.3, "Desktop": 6.4}
    assert {s: pct(v) for s, v in segs["ppp_change"].items()} == {
        "Aggregator": -6.1, "Search": 6.8, "Mobile": -1.0, "Desktop": -0.8}


def test_extra_premium_and_verdict(data):
    """Q4, 4.7: +$2.19M premium/month (−$0.90M to +$5.40M); the rule gives "Don't scale nationally yet"."""
    prem = app.extra_premium(data)
    assert [round(prem[k] / 1e6, 2) for k in ["binds", "low", "high"]] == [2.19, -0.90, 5.40]
    assert app.scale_or_pull(data) == "Don't scale nationally yet"


def test_page_scale_views_run():
    """The Q4 cards show the numbers, and every chart view renders."""
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    assert not at.exception
    shown = {m.label: m.value for m in at.metric}
    assert shown[":material/ads_click: Cost per click, Control → Variant"] == "$15.03 → $14.98"
    assert shown[":material/attach_money: Extra premium per month, national"] == "+$2.2M"
    for view in ["Cost per policy", "Premium per policy", "Throughput"]:
        at.button_group(key="scale_metric").set_value(view).run()
        assert not at.exception, view


# ---------------------------------------------------------------- tab 5 · Deploy (Q5)
def test_deploy_actions(data):
    """Q5, 5.1: the rule per Channel x Device cell, with shares of quote starts."""
    a = app.deploy_actions(data)
    assert a["action"].to_dict() == {
        ("Aggregator", "Desktop"): "Keep Control: no proven benefit",
        ("Aggregator", "Mobile"): "Deploy in stages",
        ("Search", "Desktop"): "Keep Control: harm",
        ("Search", "Mobile"): "Test further",
    }
    assert {k: pct(v) for k, v in a["share"].items()} == {
        ("Aggregator", "Desktop"): 28.9, ("Aggregator", "Mobile"): 35.6,
        ("Search", "Desktop"): 19.9, ("Search", "Mobile"): 15.6}


def test_extra_binds_in_test(data):
    """Q5, 5.2: extra binds over the test, with ranges."""
    def r(df):
        e = app.extra_binds(df)
        return round(e["extra"]), round(e["low"]), round(e["high"])

    is_target = (data["Channel"] == "Aggregator") & (data["Device"] == "Mobile")
    assert r(data) == (124, -51, 307)
    assert r(data[is_target]) == (267, 162, 379)
    assert r(data[~is_target]) == (-150, -289, -4)
    assert r(app.segment(data, "Aggregator", "Desktop")) == (-32, -119, 62)
    assert r(app.segment(data, "Search", "Mobile")) == (78, 2, 162)
    assert r(app.segment(data, "Search", "Desktop")) == (-196, -270, -115)


def test_target_money(data):
    """Q5, 5.3: CPP −17.39%, PPP −5.88% (9 of 10 states), premium per quote start +15.53%, net $864,805."""
    t = app.target_money(app.segment(data, "Aggregator", "Mobile"))
    assert (round(t["cpp_c"], 2), round(t["cpp_v"], 2), pct(t["cpp_change"], 2)) == (1763.46, 1456.84, -17.39)
    assert (round(t["ppp_c"], 2), round(t["ppp_v"], 2), pct(t["ppp_change"], 2)) == (4749.42, 4470.27, -5.88)
    assert (round(t["pqs_c"], 2), round(t["pqs_v"], 2), pct(t["pqs_change"], 2)) == (139.81, 161.52, 15.53)
    assert (round(t["net_premium"]), round(t["extra_policies_premium"])) == (864805, 1192062)
    assert (t["states_lower"], t["states"]) == (9, 10)


def test_targeted_yearly(data):
    """Q5, 5.4: +11,710 binds/year (+7,116 to +16,666) if the effect holds."""
    proj = app.project_targeted(data)
    assert (round(proj["binds"] * 12), round(proj["low"] * 12), round(proj["high"] * 12)) == (11710, 7116, 16666)


def test_page_shows_deploy_numbers():
    """The Q5 cards show the targeted numbers."""
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    assert not at.exception
    shown = {m.label: m.value for m in at.metric}
    assert shown[":material/rocket_launch: Extra binds/month, targeted"] == "+976"
    assert shown[":material/payments: Cost per policy, targeted"] == "−17.4%"
    assert shown[":material/receipt_long: Premium per policy, targeted"] == "−5.9%"
    assert shown[":material/attach_money: Net premium over the test"] == "+$0.86M"


# ---------------------------------------------------------------- tab 6 · Next steps (Q6)
def test_holdout_sizes(data):
    """Q6, 6.3: Control 2.94%, target +11.4%; 10/20/30/50% holdouts need 222,300/125,000/95,300/80,000."""
    sizes = app.holdout_sizes(data)
    assert (pct(sizes["rate_c"], 2), pct(sizes["observed"]), pct(sizes["target"])) == (2.94, 22.7, 11.4)
    assert sizes["test_size"] == 80354
    t = sizes["table"]
    assert t["needed"].tolist() == [222300, 125000, 95300, 80000]
    assert t["on_control"].tolist() == [22200, 25000, 28600, 40000]
    assert t["times_test"].tolist() == [2.8, 1.6, 1.2, 1.0]


def test_next_steps_figures(data):
    """Q6, 6.2: the two re-test leads, Desktop Bind Complete −11.4% and Search × Mobile +10.6% (+0.3, +21.9)."""
    assert pct(app.lift(data[data["Device"] == "Desktop"], "Binds", "Bind_Starts")["lift"]) == -11.4
    sm = app.lift(app.segment(data, "Search", "Mobile"))
    assert (pct(sm["lift"]), pct(sm["ci_low"]), pct(sm["ci_high"])) == (10.6, 0.3, 21.9)


def test_page_holdout_selector():
    """The holdout card follows the selector; every tab is live (no placeholders)."""
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    assert not at.exception
    assert not at.info
    shown = {m.label: m.value for m in at.metric}
    assert shown[":material/shield: With a 20% holdout"] == "125,000 quote starts"
    for share, value in [("10%", "222,300"), ("30%", "95,300"), ("50%", "80,000")]:
        at.button_group(key="holdout_share").set_value(share).run()
        assert not at.exception, share
        shown = {m.label: m.value for m in at.metric}
        assert shown[f":material/shield: With a {share} holdout"] == f"{value} quote starts"
