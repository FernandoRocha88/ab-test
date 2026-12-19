"""Seam: the Q1 answer, run on the real workbook and on small made-up tests."""

from dataclasses import fields

import pandas as pd
import pytest

from abtest.data import load_dataset
from abtest.q1 import answer_q1

STEPS = ["Quote Complete Rate", "Bind Start Rate", "Bind Complete Rate"]


@pytest.fixture(scope="module")
def answer():
    return answer_q1(load_dataset())


def table(answer, name) -> pd.DataFrame:
    return answer.tables[name].data


def by_segment(answer, name) -> pd.DataFrame:
    return table(answer, name).set_index(["Segment", "Metric"])


def test_overall_throughput_matches_the_spec(answer):
    row = table(answer, "overall").set_index("Metric").loc["Throughput"]

    assert row["Role"] == "Primary"
    assert (row["Control"], row["Variant"]) == pytest.approx((0.03664, 0.03774), abs=1e-5)
    assert row["Difference (pts)"] == pytest.approx(0.110, abs=0.0005)
    assert row["Relative lift"] == pytest.approx(0.030, abs=0.0005)
    assert row["95% low"] == pytest.approx(-0.012, abs=0.0005)
    assert row["95% high"] == pytest.approx(0.074, abs=0.0005)
    assert row["p-value"] == pytest.approx(0.1676, abs=0.0001)
    assert pd.isna(row["Holm p"])  # the primary metric is not adjusted
    assert row["Verdict"] == "Inconclusive"


def test_step_rates_are_holm_adjusted_diagnostics(answer):
    overall = table(answer, "overall").set_index("Metric")

    assert overall.index.tolist() == ["Throughput", *STEPS]
    steps = overall.loc[STEPS]
    assert (steps["Role"] == "Diagnostic").all()
    # Worked out separately with statsmodels.
    assert steps["Relative lift"].tolist() == pytest.approx([-0.0040, 0.0375, -0.0032], abs=1e-4)
    assert steps["Holm p"].tolist() == pytest.approx([0.40, 1.2e-5, 0.87], abs=0.005)
    assert steps["Verdict"].tolist() == ["Inconclusive", "Better", "Inconclusive"]


def test_step_parts_add_up_to_the_throughput_change(answer):
    split = table(answer, "throughput_split").set_index("Segment")

    assert split.index.tolist() == [
        "All",
        "Mobile",
        "Desktop",
        "Aggregator",
        "Search",
        "Aggregator Mobile",
        "Aggregator Desktop",
        "Search Mobile",
        "Search Desktop",
    ]
    assert split[STEPS].sum(axis=1).tolist() == pytest.approx(split["Throughput"].tolist())
    assert split.loc["All"].tolist()[:4] == pytest.approx([-0.40, 3.68, -0.32, 2.96], abs=0.01)


def test_flat_final_step_hides_opposite_device_effects(answer):
    device = by_segment(answer, "funnel_by_device")

    mobile = device.loc[("Mobile", "Bind Complete Rate")]
    desktop = device.loc[("Desktop", "Bind Complete Rate")]
    assert (mobile["Relative lift"], mobile["Verdict"]) == (pytest.approx(0.121, abs=0.0005), "Better")
    assert (desktop["Relative lift"], desktop["Verdict"]) == (
        pytest.approx(-0.114, abs=0.0005),
        "Worse",
    )


def test_channel_is_shown_with_its_device_split(answer):
    assert by_segment(answer, "funnel_by_channel").index.unique(0).tolist() == ["Aggregator", "Search"]
    assert len(table(answer, "funnel_by_channel_device")) == 4 * 4
    assert "device" in answer.tables["funnel_by_channel"].note.lower()


def test_weaker_conclusion_wins_when_methods_disagree(answer):
    row = by_segment(answer, "funnel_by_channel").loc[("Search", "Quote Complete Rate")]

    assert row["Holm p"] < 0.05
    assert row["95% high"] < 0 < row["Resampled high"]
    assert row["Verdict"] == "Inconclusive"
    assert "methods disagree" in row["Note"]


def test_result_that_fails_adjustment_is_called_suggestive(answer):
    detail = by_segment(answer, "funnel_by_channel_device")
    row = detail.loc[("Aggregator Desktop", "Bind Complete Rate")]

    assert row["95% high"] < 0
    assert row["Verdict"] == "Inconclusive"
    assert row["Note"] == "suggestive, does not survive adjustment"


def test_segment_throughput_verdicts_are_left_to_q2(answer):
    for name in ["funnel_by_device", "funnel_by_channel", "funnel_by_channel_device"]:
        rows = table(answer, name)
        assert (rows.loc[rows["Metric"] == "Throughput", "Verdict"] == "See Q2").all()


@pytest.mark.parametrize(
    ("name", "segment", "lift"),
    [
        ("funnel_by_device", "Mobile", 0.184),
        ("funnel_by_device", "Desktop", -0.102),
        ("funnel_by_channel", "Aggregator", 0.103),
        ("funnel_by_channel", "Search", -0.065),
        ("funnel_by_channel_device", "Aggregator Mobile", 0.227),
        ("funnel_by_channel_device", "Search Mobile", 0.106),
        ("funnel_by_channel_device", "Aggregator Desktop", -0.028),
        ("funnel_by_channel_device", "Search Desktop", -0.180),
    ],
)
def test_segment_throughput_lift_matches_the_spec(answer, name, segment, lift):
    row = by_segment(answer, name).loc[(segment, "Throughput")]
    assert row["Relative lift"] == pytest.approx(lift, abs=0.0006)


def test_rationale_says_resampling_is_not_always_the_stricter_check(answer):
    assert "3.9 times as wide" in answer.rationale.assumptions
    assert "0.5 times as wide" in answer.rationale.assumptions
    assert "not always the stricter check" in answer.rationale.assumptions


def test_detectable_lift_is_called_a_best_case_in_every_table_that_shows_it(answer):
    for shown in answer.tables.values():
        if "Detectable lift" in shown.data:
            assert "best case" in shown.note


def test_reliability_shows_both_intervals_and_the_detectable_lift(answer):
    row = table(answer, "reliability").set_index("Metric").loc["Throughput"]

    assert row["Resampled low"] == pytest.approx(-0.012, abs=0.003)
    assert row["Resampled high"] == pytest.approx(0.077, abs=0.003)
    assert row["Detectable lift"] == pytest.approx(0.06, abs=0.001)

    quote = table(answer, "reliability").set_index("Metric").loc["Quote Complete Rate"]
    ratio = (quote["Resampled high"] - quote["Resampled low"]) / (quote["95% high"] - quote["95% low"])
    assert ratio == pytest.approx(4, abs=0.3)  # the spec: "about four times too small"


def test_every_inconclusive_segment_shows_its_detectable_lift(answer):
    for name in ["funnel_by_device", "funnel_by_channel", "funnel_by_channel_device"]:
        assert (table(answer, name)["Detectable lift"] > 0).all()


def test_borderline_resampled_interval_is_disclosed(answer):
    row = by_segment(answer, "funnel_by_channel_device").loc[("Search Desktop", "Quote Complete Rate")]

    assert row["Resampled high"] == pytest.approx(0, abs=0.0005)
    assert "borderline" in answer.tables["funnel_by_channel_device"].note


def test_conclusion_is_inconclusive_with_range_and_detectable_lift(answer):
    opening = f"{answer.headline} {answer.certainty}"

    assert "cannot call a winner" in answer.headline
    assert "-1.2% to +7.4%" in answer.headline
    assert "about 6%" in opening
    assert "Mobile" in answer.headline and "Desktop" in answer.headline
    assert "opposite directions" in answer.headline
    assert "+18.4% and -10.2%" in answer.headline  # throughput, verdicts left to Q2
    assert "assignment logs" in opening
    assert "no effect" not in str(answer).lower()


def test_every_rationale_item_is_filled(answer):
    for item in fields(answer.rationale):
        assert getattr(answer.rationale, item.name).strip(), item.name


def test_printed_answer_leads_with_conclusion_then_certainty(answer):
    text = str(answer)
    order = [answer.headline[:40], "How certain", "## Overall", "Logic and rationale"]
    positions = [text.index(part) for part in order]
    assert positions == sorted(positions)


def made_up_test(variant_bind_starts) -> pd.DataFrame:
    """Ten equal states. Only Variant's bind starts change; it takes (state number, device)."""
    rows = []
    for state in range(10):
        for channel in ["Aggregator", "Search"]:
            for device in ["Mobile", "Desktop"]:
                for arm in ["Control", "Variant"]:
                    starts = 400 if arm == "Control" else variant_bind_starts(state, device)
                    rows.append(
                        {
                            "State": f"S{state}",
                            "Channel": channel,
                            "Device": device,
                            "Arm": arm,
                            "Quote_Starts": 2000,
                            "Quote_Completes": 1200,
                            "Bind_Starts": starts,
                            "Binds": starts // 5,
                        }
                    )
    return pd.DataFrame(rows)


@pytest.mark.parametrize(
    ("variant_bind_starts", "verdict", "conclusion"),
    [(500, "Better", "Variant performs better"), (300, "Worse", "Variant performs worse")],
)
def test_clear_result_changes_the_conclusion(variant_bind_starts, verdict, conclusion):
    answer = answer_q1(made_up_test(lambda state, device: variant_bind_starts))

    assert table(answer, "overall").set_index("Metric").loc["Throughput", "Verdict"] == verdict
    assert conclusion in answer.headline
    assert "cannot call a winner" not in str(answer)
    assert "opposite directions" not in str(answer)


def test_win_from_a_single_state_is_inconclusive():
    # State 0 doubles and the rest dip slightly: significant in total, but not across states.
    answer = answer_q1(made_up_test(lambda state, device: 1000 if state == 0 else 390))

    row = table(answer, "overall").set_index("Metric").loc["Throughput"]
    assert row["p-value"] < 0.05
    assert row["Verdict"] == "Inconclusive"
    assert "cannot call a winner" in answer.headline
    assert "methods disagree" in answer.certainty
