"""Seam: the short Q1 text and chart, built from the real answer."""

import pytest

from abtest.data import load_dataset
from abtest.q1 import answer_q1
from abtest.q1_view import brief, funnel_chart


@pytest.fixture(scope="module")
def answer():
    return answer_q1(load_dataset())


def test_brief_answers_both_parts_of_the_question_on_one_screen(answer):
    text = brief(answer)

    first, second = text.split("PART 2: WHERE IS THE LIFT OR DROP-OFF?")
    assert "HOW DID THE TEST PERFORM?" in first
    assert "No clear winner" in first
    assert "Control sold 36.6 policies and Variant 37.7" in first
    assert "-1.2% to +7.4%" in first
    table = {line[:27].strip(): line[27:].split() for line in second.splitlines()}
    assert table["Quote Complete Rate"] == ["-0.4%", "+0.3%", "+0.2%", "-0.7%", "-2.2%"]
    assert table["Bind Start Rate"] == ["+3.8%", "▲", "+7.2%", "▲", "+6.1%", "▲", "+2.4%", "-2.1%"]
    assert table["Bind Complete Rate"] == ["-0.3%", "+14.2%", "▲", "-8.5%", "+8.7%", "-14.3%", "▼"]
    assert "Drop-off: Bind Complete Rate (Search Desktop)." in second
    assert "+12.1% on all Mobile and -11.4% on all Desktop" in second
    assert "largest loss of shoppers is at Bind Complete Rate (81% Control, 81% Variant" in second
    assert "Provisional" in second
    assert len(text.splitlines()) <= 30
    assert max(map(len, text.splitlines())) <= 120


def test_chart_shows_overall_and_the_four_combinations(answer, tmp_path):
    chart = funnel_chart(answer)

    titles = [axis.get_title() for axis in chart.axes if axis.get_title()]
    assert titles == [
        "Overall",
        "Aggregator Mobile",
        "Aggregator Desktop",
        "Search Mobile",
        "Search Desktop",
    ]
    # The last funnel bar is throughput: 3.7% for Control and 3.8% for Variant.
    labels = [text.get_text() for text in chart.axes[0].texts]
    assert labels == ["100.0%", "64.3%", "19.1%", "3.7%", "100.0%", "64.0%", "19.7%", "3.8%"]
    chart.savefig(tmp_path / "chart.png")
