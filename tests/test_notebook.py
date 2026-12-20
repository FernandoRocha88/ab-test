"""The teaching notebook runs from top to bottom, including its check against the tested answers."""

from pathlib import Path

import nbformat
from nbclient import NotebookClient

NOTEBOOK = Path(__file__).resolve().parents[1] / "notebooks" / "q1_q2_explained.ipynb"


def test_notebook_runs_and_matches_the_tested_answers():
    notebook = nbformat.read(NOTEBOOK, as_version=4)
    NotebookClient(notebook, timeout=60).execute()

    assert "matches the tested answers" in notebook.cells[-1].outputs[0]["text"]
