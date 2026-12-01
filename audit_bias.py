"""Command-line audit of precomputed binary toxicity predictions by group."""

import argparse
import json
from pathlib import Path

import pandas as pd

from src.evaluation.bias_metrics import audit_groups


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="CSV containing gold labels, predictions, and group columns")
    parser.add_argument("--label-col", default="label", help="Column containing gold binary labels (0/1)")
    parser.add_argument("--prediction-col", default="prediction", help="Column containing predicted binary labels (0/1)")
    parser.add_argument("--group-cols", nargs="+", required=True, help="One or more explicitly annotated group columns")
    parser.add_argument("--min-group-size", type=int, default=30, help="Minimum rows for a group to enter gap calculations")
    parser.add_argument("--output", default="results/bias_audit.json", help="Output JSON report path")
    args = parser.parse_args()

    frame = pd.read_csv(args.input)
    required = [args.label_col, args.prediction_col, *args.group_cols]
    missing = [column for column in required if column not in frame.columns]
    if missing:
        parser.error(f"CSV is missing required columns: {', '.join(missing)}")

    report = {
        "input": args.input,
        "label_column": args.label_col,
        "prediction_column": args.prediction_col,
        "audits": {
            column: audit_groups(
                frame[args.label_col], frame[args.prediction_col], frame[column], args.min_group_size
            )
            for column in args.group_cols
        },
    }
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"\nSaved audit report to {output_path}")


if __name__ == "__main__":
    main()
