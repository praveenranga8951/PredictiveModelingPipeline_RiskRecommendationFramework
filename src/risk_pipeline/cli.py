"""Command-line interface."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from .data_generation import save_synthetic_data
from .pipeline import run_pipeline, score_file
from .validation import validate_dataframe


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Predictive modeling and risk recommendation pipeline")
    subparsers = parser.add_subparsers(dest="command", required=True)

    run = subparsers.add_parser("run", help="Execute generation, validation, training, and reports")
    run.add_argument("--config", default="configs/config.yaml")
    run.add_argument("--no-regenerate", action="store_true")

    generate = subparsers.add_parser("generate", help="Generate privacy-safe synthetic data")
    generate.add_argument("--output", default="data/raw/synthetic_applications.csv")
    generate.add_argument("--rows", type=int, default=6000)
    generate.add_argument("--seed", type=int, default=42)

    validate = subparsers.add_parser("validate", help="Validate a CSV against quality gates")
    validate.add_argument("--input", required=True)
    validate.add_argument("--without-target", action="store_true")

    predict = subparsers.add_parser("predict", help="Score a CSV using the champion model")
    predict.add_argument("--input", required=True)
    predict.add_argument("--output", required=True)
    predict.add_argument("--model", default="models/champion_model.joblib")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.command == "run":
        metrics = run_pipeline(args.config, regenerate=not args.no_regenerate)
        champion = metrics["champion_model"]
        print(json.dumps({"champion": champion, **metrics["candidate_metrics"][champion]}, indent=2))
    elif args.command == "generate":
        frame = save_synthetic_data(args.output, args.rows, args.seed)
        print(f"Wrote {len(frame):,} rows to {Path(args.output)}")
    elif args.command == "validate":
        report = validate_dataframe(pd.read_csv(args.input), require_target=not args.without_target)
        print(json.dumps(report, indent=2))
        raise SystemExit(0 if report["status"] == "PASS" else 1)
    elif args.command == "predict":
        output = score_file(args.input, args.output, args.model)
        print(f"Wrote {len(output):,} recommendations to {args.output}")


if __name__ == "__main__":
    main()
