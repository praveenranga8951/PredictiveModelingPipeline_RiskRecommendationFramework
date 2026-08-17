#!/usr/bin/env python3
"""Repository-local entry point; works without installing the package."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from risk_pipeline.pipeline import run_pipeline  # noqa: E402

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "configs" / "config.yaml"))
    parser.add_argument("--no-regenerate", action="store_true")
    args = parser.parse_args()
    run_pipeline(args.config, regenerate=not args.no_regenerate)
    print("Pipeline completed. See outputs/reports and outputs/figures.")
