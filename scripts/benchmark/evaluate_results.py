"""Compute target-level screening metrics for a saved results CSV."""

import argparse
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-csv", type=Path, required=True)
    parser.add_argument("--top-k", type=float, nargs="+", default=(0.5, 1.0, 5.0), help="EF cutoffs in percent")
    args = parser.parse_args()

    import pandas as pd

    from prosift.metrics import evaluate_screening_dataframe

    if any(not 0 < cutoff <= 100 for cutoff in args.top_k):
        parser.error("--top-k cutoffs must lie in (0, 100]")
    evaluate_screening_dataframe(pd.read_csv(args.results_csv, dtype={"Target_ID": str}), args.top_k)


if __name__ == "__main__":
    main()
