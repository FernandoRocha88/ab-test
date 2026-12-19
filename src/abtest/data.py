"""Load the workbook into one table, and turn counts into rates."""

from pathlib import Path

import pandas as pd

WORKBOOK = Path(__file__).resolve().parents[2] / "input" / "Marketing Analyst Case Exercise.xlsx"

CONTROL = "Control"
VARIANT = "Variant"
ARMS = [CONTROL, VARIANT]

# One test group is one state x channel x device combination, seen in both arms.
GROUP = ["State", "Channel", "Device"]
DEVICES, CHANNELS = ["Mobile", "Desktop"], ["Aggregator", "Search"]
TIERS = ["Red", "Yellow", "Green"]
PAIRS = [f"{channel} {device}" for channel in CHANNELS for device in DEVICES]
DIMENSIONS = {"Channel": CHANNELS, "Tier": TIERS, "Device": DEVICES}
FUNNEL = ["Clicks", "Quote_Starts", "Quote_Completes", "Bind_Starts", "Binds"]

# rate name -> (numerator, denominator)
RATES = {
    "Throughput": ("Binds", "Quote_Starts"),
    "Quote_Complete_Rate": ("Quote_Completes", "Quote_Starts"),
    "Bind_Start_Rate": ("Bind_Starts", "Quote_Completes"),
    "Bind_Complete_Rate": ("Binds", "Bind_Starts"),
    "Binds_per_Click": ("Binds", "Clicks"),
    "Quote_Starts_per_Click": ("Quote_Starts", "Clicks"),
    "Cost_per_Click": ("Marketing_Cost", "Clicks"),
    "Cost_per_Policy": ("Marketing_Cost", "Binds"),
    "Premium_per_Policy": ("Written_Premium", "Binds"),
}


def load_dataset(path: Path = WORKBOOK) -> pd.DataFrame:
    """Return the Dataset tab with each state's profitability tier.

    The workbook's `Variant` column is renamed `Arm`, because "Variant" is also
    one of its two values. A state with no tier keeps its row, with Tier empty,
    so that Step 0 can report it.
    """
    data = pd.read_excel(path, sheet_name="Dataset")
    tiers = pd.read_excel(path, sheet_name="State Profitability")
    data = data.rename(columns={"Variant": "Arm", "Marketing Cost": "Marketing_Cost"})
    tiers = tiers.rename(columns={"Profitability Tier": "Tier"})
    return data.merge(tiers, on="State", how="left", validate="many_to_one")


def summarise(data: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """Sum counts within each `by` group, then divide. Never averages row-level rates."""
    columns = sorted({column for pair in RATES.values() for column in pair})
    totals = data.groupby(by)[columns].sum()
    for name, (numerator, denominator) in RATES.items():
        totals[name] = totals[numerator] / totals[denominator]
    return totals


def segment_rows(data: pd.DataFrame, segment: str) -> pd.DataFrame:
    """Rows of one segment, such as "Mobile", "Red" or "Aggregator Mobile"."""
    for value in segment.split():
        dimension = next(name for name, values in DIMENSIONS.items() if value in values)
        data = data[data[dimension] == value]
    return data
