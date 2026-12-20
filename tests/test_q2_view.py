"""Seam: the short Q2 text and chart, built from the real answer."""

import pytest

from abtest.data import load_dataset
from abtest.q2 import answer_q2
from abtest.q2_view import brief, lift_chart

SEGMENTS = ["Aggregator", "Search", "Red", "Yellow", "Green", "Mobile", "Desktop"]


@pytest.fixture(scope="module")
def answer():
    return answer_q2(load_dataset())


def test_brief_answers_both_parts_of_the_question_on_one_screen(answer):
    text = brief(answer)

    first, second = text.split("PART 2: WHERE IS IT SIGNIFICANTLY BETTER OR WORSE?")
    lines = {line.split()[0]: line for line in first.splitlines() if line.strip()}
    assert "+18.4%" in lines["Mobile"] and "Better" in lines["Mobile"]
    assert "Worse" in lines["Desktop"]
    assert "suggestive, does not survive adjustment" in lines["Search"]
    assert "51.9%" in lines["Red"]  # the uneven split sits beside the tier result
    assert "Better:   Aggregator, Mobile." in second
    assert "Worse:    Desktop." in second
    assert "Aggregator is +22.7% on Mobile (+13.8% to +32.4%)" in second
    assert "context only" in second
    assert "Search 9%, Red 9%, Yellow 10%, Green 14%" in second  # smallest detectable changes
    assert "Provisional" in second
    assert "after seeing exploratory results" in second
    assert len(text.splitlines()) <= 30
    assert max(map(len, text.splitlines())) <= 120


def test_chart_shows_every_segment_with_its_lift(answer, tmp_path):
    chart = lift_chart(answer)

    axis = chart.axes[0]
    assert [label.get_text() for label in axis.get_yticklabels()] == SEGMENTS
    labels = " ".join(text.get_text() for text in axis.texts)
    for lift in ["+10.3%", "-6.5%", "+6.0%", "+3.0%", "-4.2%", "+18.4%", "-10.2%"]:
        assert lift in labels
    assert "Mobile +22.7%, Desktop -2.8%" in labels
    assert "Mobile +10.6%, Desktop -18.0%" in labels
    assert "Variant had 51.9% of traffic" in labels
    footer = chart.get_supxlabel()
    assert "after seeing exploratory results" in footer and "context only" in footer
    chart.savefig(tmp_path / "chart.png")
