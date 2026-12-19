"""Print Step 0. Run from the repository root: python analysis/step0.py"""

from abtest.data import load_dataset
from abtest.step0 import answer_step0

if __name__ == "__main__":
    print(answer_step0(load_dataset()))
