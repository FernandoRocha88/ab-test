"""Seam: the Q2 answer, run on the real workbook and on small made-up tests."""

from dataclasses import fields

import numpy as np
import pandas as pd
import pytest
from statsmodels.stats.contingency_tables import StratifiedTable
from statsmodels.stats.multitest import multipletests

from abtest.data import load_dataset
from abtest.q2 import answer_q2

SEGMENTS = ["Aggregator", "Search", "Red", "Yellow", "Green", "Mobile", "Desktop"]


@pytest.fixture(scope="module")
def answer():
    return answer_q2(load_dataset())


def rows(answer, name, index="Segment") -> pd.DataFrame:
    return answer.tables[name].data.set_index(index)


@pytest.mark.parametrize(
    ("segment", "lift", "holm_p", "verdict"),
    [
        ("Mobile", 0.184, 0.0000, "Better"),
        ("Desktop", -0.102, 0.0021, "Worse"),
        ("Aggregator", 0.103, 0.0027, "Better"),
        ("Search", -0.065, 0.163, "Inconclusive"),
        ("Red", 0.060, 0.222, "Inconclusive"),
        ("Yellow", 0.030, 0.772, "Inconclusive"),
        ("Green", -0.042, 0.772, "Inconclusive"),
    ],
)
def test_segment_matches_the_spec(answer, segment, lift, holm_p, verdict):
    row = rows(answer, "segments").loc[segment]

    assert row["Relative lift"] == pytest.approx(lift, abs=0.0006)
    assert row["Holm p"] == pytest.approx(holm_p, abs=0.0005)
    assert row["Verdict"] == verdict


def test_seven_segments_show_everything_and_form_one_family(answer):
    table = rows(answer, "segments")

    assert table.index.tolist() == SEGMENTS
    shown = ["Control", "Variant", "Relative lift", "95% low", "95% high", "p-value", "Holm p"]
    assert table[[*shown, "Detectable lift"]].notna().all(axis=None)
    expected = multipletests(table["p-value"].tolist(), method="holm")[1]
    assert table["Holm p"].tolist() == pytest.approx(expected)


def test_search_is_suggestive_but_does_not_survive_adjustment(answer):
    table = rows(answer, "segments")

    assert table.loc["Search", "95% high"] < 0
    assert table.loc["Search", "Note"] == "suggestive, does not survive adjustment"
    assert (table["Note"] != "").sum() == 1


def test_states_are_resampled_for_channel_and_device_but_not_tier(answer):
    table = rows(answer, "segments")

    assert table.loc[["Aggregator", "Search", "Mobile", "Desktop"], "Resampled low"].notna().all()
    assert table.loc[["Red", "Yellow", "Green"], "Resampled low"].isna().all()
    assert "too few states" in answer.tables["segments"].note


def test_lift_difference_tests_match_the_spec(answer):
    table = rows(answer, "lift_differences", "Dimension")

    assert table["Degrees of freedom"].to_dict() == {"Channel": 1, "Tier": 2, "Device": 1}
    assert table["p-value"].tolist() == pytest.approx([0.00014, 0.24, 0], abs=0.005)
    assert table.loc["Channel", "p-value"] == pytest.approx(0.00014, abs=0.000005)
    expected = multipletests(table["p-value"].tolist(), method="holm")[1]
    assert table["Holm p"].tolist() == pytest.approx(expected)
    assert table["Lifts differ"].tolist() == ["Yes", "Not detectably", "Yes"]


def test_each_lift_is_also_shown_adjusted_for_mix(answer):
    table = rows(answer, "mix_adjusted")

    assert table.index.tolist() == SEGMENTS
    data = load_dataset()
    for dimension, segment in zip(table["Dimension"], SEGMENTS):
        groups = data[data[dimension] == segment].groupby(["State", "Channel", "Device"])
        tables = []
        for _, group in groups:
            arms = group.set_index("Arm").loc[["Variant", "Control"]]
            tables.append(
                np.column_stack([arms["Binds"], arms["Quote_Starts"] - arms["Binds"]])
            )
        expected = StratifiedTable(tables).riskratio_pooled - 1
        assert table.loc[segment, "Mix-adjusted lift"] == pytest.approx(expected), segment


def test_tier_traffic_split_comes_right_after_the_segment_results(answer):
    assert list(answer.tables)[:2] == ["segments", "tier_split"]
    table = rows(answer, "tier_split")
    assert table.index.tolist() == ["Red", "Yellow", "Green"]
    assert table["Variant share"].tolist() == pytest.approx([0.5193, 0.4820, 0.4923], abs=0.0001)
    assert table["Flagged"].all()


def test_channel_is_shown_with_its_device_split_but_no_verdict(answer):
    table = rows(answer, "channel_by_device")

    assert table["Relative lift"].to_dict() == pytest.approx(
        {
            "Aggregator Mobile": 0.227,
            "Aggregator Desktop": -0.028,
            "Search Mobile": 0.106,
            "Search Desktop": -0.180,
        },
        abs=0.0006,
    )
    assert "Verdict" not in table
    assert "p-value" not in table
    assert "context" in answer.tables["channel_by_device"].note.lower()
    assert "+22.7% on Mobile (+13.8% to +32.4%)" in answer.headline
    assert "-18.0% on Desktop (-24.8% to -10.6%)" in answer.headline
    assert "context only" in answer.headline


def test_holm_explanation_covers_a_p_value_raised_to_match_a_stronger_result(answer):
    # Yellow's own p-value x 1 is 0.39, but it is shown as Green's 0.77.
    table = rows(answer, "segments")
    assert table.loc["Yellow", "Holm p"] == table.loc["Green", "Holm p"]
    assert "never lower than that of a stronger result" in answer.rationale.method_and_why


def test_opening_gives_the_conclusion_its_certainty_and_the_disclosure(answer):
    assert "better on Aggregator (+10.3%) and Mobile (+18.4%)" in answer.headline
    assert "worse on Desktop (-10.2%)" in answer.headline
    assert "Search (-6.5%; suggestive, does not survive adjustment)" in answer.headline
    assert "after seeing exploratory results" in answer.certainty
    assert "assignment logs" in answer.certainty
    assert "no effect" not in str(answer).lower()


def test_printed_answer_leads_with_conclusion_then_certainty(answer):
    text = str(answer)
    order = [answer.headline[:40], "How certain", "## Throughput by", "Logic and rationale"]
    positions = [text.index(part) for part in order]
    assert positions == sorted(positions)


def test_every_rationale_item_is_filled(answer):
    for item in fields(answer.rationale):
        assert getattr(answer.rationale, item.name).strip(), item.name


def made_up_test(variant_binds) -> pd.DataFrame:
    """Ten equal states. Only Variant's binds change; it takes (state number, channel, device)."""
    tiers = ["Red"] * 4 + ["Yellow"] * 4 + ["Green"] * 2
    out = []
    for state, tier in enumerate(tiers):
        for channel in ["Aggregator", "Search"]:
            for device in ["Mobile", "Desktop"]:
                for arm in ["Control", "Variant"]:
                    binds = 80 if arm == "Control" else variant_binds(state, channel, device)
                    out.append(
                        {
                            "State": f"S{state}",
                            "Tier": tier,
                            "Channel": channel,
                            "Device": device,
                            "Arm": arm,
                            "Quote_Starts": 2000,
                            "Binds": binds,
                        }
                    )
    return pd.DataFrame(out)


def test_same_win_everywhere_gives_no_difference_claim():
    answer = answer_q2(made_up_test(lambda state, channel, device: 110))

    assert (rows(answer, "segments")["Verdict"] == "Better").all()
    differ = rows(answer, "lift_differences", "Dimension")["Lifts differ"]
    assert (differ == "Not detectably").all()
    assert "worse on" not in answer.headline
    assert "no detectable difference" in answer.headline
    assert "Inconclusive" not in answer.headline


def test_no_clear_segment_is_said_plainly():
    answer = answer_q2(made_up_test(lambda state, channel, device: 81))

    assert (rows(answer, "segments")["Verdict"] == "Inconclusive").all()
    assert "No segment is clearly better or worse" in answer.headline


def test_win_from_a_single_state_is_inconclusive():
    answer = answer_q2(made_up_test(lambda state, channel, device: 320 if state == 0 else 78))

    row = rows(answer, "segments").loc["Mobile"]
    assert row["Holm p"] < 0.05
    assert row["Verdict"] == "Inconclusive"
    assert "methods disagree" in row["Note"]
