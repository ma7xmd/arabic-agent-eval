"""Check data/test_cases.jsonl and show how the cases are spread out.

Usage:  python validate_cases.py
"""
import sys
from dataclasses import asdict

import pandas as pd

from harness.cases import load_cases

# Planned share (%) of each value in the final 100-case set.
TARGETS = {
    "category": {"answer": 55, "handoff": 20, "out_of_scope": 12, "not_in_kb": 8, "privacy": 5},
    "dialect": {"msa": 40, "gulf": 40, "egyptian": 20},
    "difficulty": {"easy": 60, "hard": 40},
}


def main() -> None:
    try:
        cases = load_cases()
    except ValueError as error:
        print(error)
        sys.exit(1)
    if not cases:
        print("No cases found in the file.")
        sys.exit(1)

    df = pd.DataFrame([asdict(case) for case in cases])
    print(f"OK: {len(df)} valid cases\n")

    for column, targets in TARGETS.items():
        counts = df[column].value_counts()
        print(f"{column}:")
        for value, target in targets.items():
            have = counts.get(value, 0)
            share = 100 * have / len(df)
            print(f"  {value:<13} {have:>3} cases   {share:3.0f}% now, target {target}%")
        print()

    print("Cases per category and dialect:")
    print(pd.crosstab(df["category"], df["dialect"], margins=True, margins_name="total"))


if __name__ == "__main__":
    main()