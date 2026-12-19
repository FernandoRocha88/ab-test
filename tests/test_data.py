"""Seam: loading the workbook and summing counts into rates."""

import pandas as pd
import pytest

from abtest.data import load_dataset, summarise


def test_workbook_loads_as_80_rows_with_the_spec_tiers():
    data = load_dataset()

    assert len(data) == 80
    tiers = data.groupby("Tier")["State"].unique().map(sorted).to_dict()
    assert tiers == {
        "Red": ["FL", "GA", "NM", "TX"],
        "Yellow": ["CA", "MI", "TN", "VA"],
        "Green": ["CO", "PA"],
    }


def test_counts_are_summed_before_dividing():
    # Row throughputs are 50% and 1%. Averaging them gives 25.5%.
    # Summing first gives 15 binds / 1,010 quote starts = 1.485%.
    rows = pd.DataFrame(
        {
            "Arm": ["Control", "Control"],
            "Clicks": [20, 2000],
            "Quote_Starts": [10, 1000],
            "Quote_Completes": [8, 600],
            "Bind_Starts": [6, 100],
            "Binds": [5, 10],
            "Marketing_Cost": [200, 4000],
            "Written_Premium": [25000, 50000],
        }
    )

    result = summarise(rows, ["Arm"]).loc["Control"]

    assert result["Throughput"] == pytest.approx(0.0148515, abs=1e-6)
    assert result["Cost_per_Policy"] == pytest.approx(280.0)
