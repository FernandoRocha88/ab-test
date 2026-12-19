"""Print Q1. Run from the repository root: python analysis/q1.py"""

from abtest.data import load_dataset
from abtest.q1 import answer_q1

if __name__ == "__main__":
    print(answer_q1(load_dataset()))
