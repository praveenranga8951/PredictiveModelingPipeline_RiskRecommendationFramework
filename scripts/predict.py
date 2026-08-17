#!/usr/bin/env python3
"""Score new CSV records with the persisted champion model."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from risk_pipeline.pipeline import score_file  # noqa: E402

parser = argparse.ArgumentParser()
parser.add_argument("--input", required=True)
parser.add_argument("--output", default="outputs/reports/new_recommendations.csv")
parser.add_argument("--model", default=str(ROOT / "models" / "champion_model.joblib"))
args = parser.parse_args()
score_file(args.input, args.output, args.model)
print(f"Recommendations written to {args.output}")
