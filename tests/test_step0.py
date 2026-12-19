"""Seam: the Step 0 answer, run on the real workbook and on damaged copies of it."""

from dataclasses import fields

import pandas as pd
import pytest

from abtest.data import load_dataset
from abtest.step0 import answer_step0


@pytest.fixture(scope="module")
def data():
    return load_dataset()


@pytest.fixture(scope="module")
def answer(data):
    return answer_step0(data)


def table(answer, name) -> pd.DataFrame:
    return answer.tables[name].data


def test_real_workbook_passes_every_data_check(answer):
    checks = table(answer, "data_checks")
    assert list(checks["Check"]) == [
        "Missing values",
        "Duplicate rows",
        "Missing combinations",
        "Funnel order",
        "State tiers",
    ]
    assert (checks["Result"] == "Pass").all()


def test_split_is_shown_overall_and_by_every_cut_at_both_stages(answer):
    split = table(answer, "traffic_split")
    # 1 overall + 2 channels + 2 devices + 3 tiers + 10 states, at two stages.
    assert split.groupby("Stage").size().to_dict() == {"Clicks": 18, "Quote starts": 18}

    overall = split[split["Cut"] == "Overall"].set_index("Stage")
    assert overall.loc["Quote starts", ["Control", "Variant"]].tolist() == [112912, 112856]
    assert not overall.loc["Quote starts", "Flagged"]
    assert overall.loc["Clicks", "Flagged"]
    assert overall.loc["Clicks", "Gap vs 50/50 (pts)"] == pytest.approx(-0.25, abs=0.005)


def test_40_group_split_matches_the_spec(answer):
    clicks, quotes = table(answer, "group_split_clicks"), table(answer, "group_split_quote_starts")
    assert (len(clicks), clicks["Flagged"].sum()) == (40, 31)
    assert (len(quotes), quotes["Flagged"].sum()) == (40, 24)


def test_joint_split_test_rejects_one_common_split(answer):
    joint = table(answer, "joint_split").set_index("Stage")
    assert joint.loc["Quote starts", "Chi-square"] == pytest.approx(919.07, abs=0.01)
    assert joint.loc["Clicks", "Chi-square"] == pytest.approx(2045.59, abs=0.01)
    assert (joint["Degrees of freedom"] == 39).all()
    assert (joint["p-value"] < 0.0001).all()


def test_simple_adjusted_and_per_click_lifts(answer):
    lifts = table(answer, "performance_gap").set_index("Measure")["Relative lift"]
    assert lifts["Throughput, simple"] == pytest.approx(0.030, abs=0.0005)
    assert lifts["Throughput, mix-adjusted"] == pytest.approx(0.0279, abs=0.0001)
    adjusted = table(answer, "performance_gap").set_index("Measure").loc["Throughput, mix-adjusted"]
    assert (adjusted["Control"], adjusted["Variant"]) == pytest.approx((0.03667, 0.03769), abs=1e-5)
    assert lifts["Binds per click"] == pytest.approx(0.040, abs=0.0005)


def test_cost_per_click_steps_by_a_dollar(answer):
    pattern = table(answer, "cost_pattern")
    california = pattern[(pattern["State"] == "CA") & (pattern["Channel"] == "Aggregator")].iloc[0]
    assert california[2:].astype(float).round().tolist() == [17, 18, 19, 20]

    differences = table(answer, "cost_differences")
    counts = differences.set_index(["Channel", "Variant minus Control ($)"])["Groups"]
    assert counts.to_dict() == {
        ("Aggregator", -6): 3,
        ("Aggregator", 1): 17,
        ("Search", -4): 4,
        ("Search", 1): 16,
    }


def test_cost_per_policy_parts_add_up_to_the_total(answer):
    parts = table(answer, "cost_per_policy").set_index("Measure")
    total = parts.loc["Cost per Policy ($)"]
    assert (total["Control"], total["Variant"]) == pytest.approx((1213.34, 1162.58), abs=0.01)

    drivers = parts.drop("Cost per Policy ($)")
    assert drivers["Share of change"].sum() == pytest.approx(1)
    assert drivers["Share of change"].idxmax() == "Throughput"
    assert drivers.loc["Cost per click ($)", "Share of change"] == pytest.approx(0.086, abs=0.001)


def test_premium_per_policy_range_is_shown_for_each_arm(answer):
    premium = table(answer, "premium_range").set_index("Arm")
    assert premium["Lowest group"].min() == pytest.approx(4277, abs=1)
    assert premium["Highest group"].max() == pytest.approx(5793, abs=1)


def test_cost_split_is_not_presented_as_proof_of_cause(answer):
    assert "not proof" in answer.tables["cost_per_policy"].note


def test_conclusion_is_provisional_until_assignment_logs_are_checked(answer):
    assert "provisional" in answer.headline.lower()
    assert "assignment logs must be checked before scaling" in answer.headline
    assert answer.certainty


def test_every_rationale_item_is_filled(answer):
    for item in fields(answer.rationale):
        assert getattr(answer.rationale, item.name).strip(), item.name


def missing_value(data):
    data.loc[3, "Marketing_Cost"] = None


def duplicate_row(data):
    data.loc[len(data)] = data.loc[0]


def missing_row(data):
    data.drop(index=5, inplace=True)


def missing_state(data):
    data.drop(index=data.index[data["State"] == "CA"], inplace=True)


def broken_funnel(data):
    data.loc[7, "Binds"] = data.loc[7, "Bind_Starts"] + 1


def unknown_tier(data):
    data.loc[data["State"] == "CA", "Tier"] = None


@pytest.mark.parametrize(
    ("damage", "failed_check"),
    [
        (missing_value, "Missing values"),
        (duplicate_row, "Duplicate rows"),
        (missing_row, "Missing combinations"),
        (missing_state, "Missing combinations"),
        (broken_funnel, "Funnel order"),
        (unknown_tier, "State tiers"),
    ],
)
def test_damaged_data_fails_its_check_and_changes_the_conclusion(data, damage, failed_check):
    damaged = data.copy()
    damage(damaged)

    answer = answer_step0(damaged)

    checks = table(answer, "data_checks").set_index("Check")["Result"]
    assert checks[checks == "Fail"].index.tolist() == [failed_check]
    assert "Do not use" in answer.headline
    assert failed_check.lower() in answer.headline
    assert "performance_gap" not in answer.tables


def test_even_split_is_not_reported_as_uneven(data):
    even = data.copy()
    # Give both arms of every group Control's traffic, keeping the funnel in order.
    counts = ["Clicks", "Quote_Starts", "Quote_Completes", "Bind_Starts"]
    pairs = even.groupby(["State", "Channel", "Device"])[counts]
    even[counts] = pairs.transform("max")

    answer = answer_step0(even)

    assert table(answer, "group_split_quote_starts")["Flagged"].sum() == 0
    assert "uneven" not in answer.headline
    assert "traffic is uneven" not in str(answer.rationale)
    assert "assignment logs must be checked before scaling" in answer.headline


def test_same_lopsided_split_everywhere_is_still_reported_as_uneven(data):
    # Variant gets half of Control's traffic in every group, so the joint test alone would pass.
    lopsided = data.copy()
    for column in ["Clicks", "Quote_Starts"]:
        control = lopsided.groupby(["State", "Channel", "Device"])[column].transform("first")
        is_variant = lopsided["Arm"] == "Variant"
        lopsided[column] = (control * 4).where(~is_variant, control * 2)

    answer = answer_step0(lopsided)

    assert (table(answer, "joint_split")["p-value"] > 0.99).all()
    assert "uneven inside 40 of 40" in answer.headline


def test_printed_answer_leads_with_conclusion_then_certainty(answer):
    text = str(answer)
    order = [answer.headline[:40], "How certain", "Data checks", "Logic and rationale"]
    positions = [text.index(part) for part in order]
    assert positions == sorted(positions)
