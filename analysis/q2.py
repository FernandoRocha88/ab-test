"""Answer Q2. Run from the repository root.

python analysis/q2.py          the short answer, and a chart saved in output/
python analysis/q2.py --full   every table and the "Logic and rationale" section
"""

import sys
from pathlib import Path

from abtest.data import load_dataset
from abtest.q2 import answer_q2
from abtest.q2_view import brief, lift_chart

CHART = Path(__file__).resolve().parents[1] / "output" / "q2_segments.png"

if __name__ == "__main__":
    answer = answer_q2(load_dataset())
    if "--full" in sys.argv[1:]:
        print(answer)
    else:
        CHART.parent.mkdir(exist_ok=True)
        lift_chart(answer).savefig(CHART, dpi=130)
        print(brief(answer))
        print(f"\nChart: {CHART}\nAll tables and the rationale: python analysis/q2.py --full")
