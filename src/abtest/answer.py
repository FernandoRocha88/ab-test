"""The common shape of an answer: conclusion, certainty, tables, rationale.

Scripts print it and the app displays it, so both always show the same results.
"""

from collections.abc import Callable
from dataclasses import dataclass, field, fields
from textwrap import fill

import pandas as pd

Formatter = str | Callable[[float], str]


def p_value_text(p: float) -> str:
    return "<0.0001" if p < 0.0001 else f"{p:.4f}"


@dataclass(frozen=True)
class Table:
    title: str
    data: pd.DataFrame
    note: str = ""
    formats: dict[str, Formatter] = field(default_factory=dict)

    def __str__(self) -> str:
        shown = self.data.astype(object)
        for column in shown.columns:
            style = self.formats.get(column, "{}")
            show = style.format if isinstance(style, str) else style
            shown[column] = [
                "-" if pd.isna(value) else show(value) for value in self.data[column]
            ]
        parts = [f"## {self.title}", fill(self.note, 100), shown.to_string(index=False)]
        return "\n".join(part for part in parts if part)


@dataclass(frozen=True)
class Rationale:
    """The spec's checklist. Every item is required, so none can be left out."""

    question: str
    metric_and_denominator: str
    method_and_why: str
    result_with_range: str
    what_it_does_not_show: str
    assumptions: str
    how_it_was_checked: str

    def __str__(self) -> str:
        sections = ["## Logic and rationale"]
        for item in fields(self):
            heading = item.name.replace("_", " ").capitalize()
            sections.append(f"{heading}\n{fill(getattr(self, item.name), 100)}")
        return "\n\n".join(sections)


@dataclass(frozen=True)
class Answer:
    title: str
    headline: str
    certainty: str
    tables: dict[str, Table]
    rationale: Rationale

    def __str__(self) -> str:
        return "\n\n".join(
            [
                f"# {self.title}",
                # Not wrapped: keeps the sentence searchable and copyable.
                self.headline,
                fill(f"How certain: {self.certainty}", 100),
                *(str(table) for table in self.tables.values()),
                str(self.rationale),
            ]
        )
