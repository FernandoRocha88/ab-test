"""Answer Q1. Run from the repository root.

python analysis/q1.py          the short answer, and a chart saved in output/
python analysis/q1.py --full   every table and the "Logic and rationale" section
"""

import sys
from pathlib import Path

from abtest.data import load_dataset
from abtest.q1 import answer_q1
from abtest.q1_view import brief, funnel_chart

CHART = Path(__file__).resolve().parents[1] / "output" / "q1_funnel.png"

if __name__ == "__main__":
    answer = answer_q1(load_dataset())
    if "--full" in sys.argv[1:]:
        print(answer)
    else:
        CHART.parent.mkdir(exist_ok=True)
        funnel_chart(answer).savefig(CHART, dpi=130)
        print(brief(answer))
        print(f"\nChart: {CHART}\nAll tables and the rationale: python analysis/q1.py --full")
