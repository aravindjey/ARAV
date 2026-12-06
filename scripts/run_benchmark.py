"""CLI runner for ARAV-Bench producing reproducible JSON and Markdown benchmark reports."""

from __future__ import annotations

import argparse
from pathlib import Path

from core.benchmarking.suite import run_arav_benchmark


def main() -> None:
    parser = argparse.ArgumentParser(description="Run ARAV-Bench evaluation suite.")
    parser.add_argument(
        "--split",
        choices=["train", "dev", "held_out_eval"],
        default="held_out_eval",
        help="Benchmark partition to evaluate.",
    )
    parser.add_argument("--seed-offset", type=int, default=0, help="Optional deterministic seed offset.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("datasets/benchmarks"),
        help="Directory to write benchmark JSON and Markdown reports.",
    )
    args = parser.parse_args()

    report = run_arav_benchmark(split=args.split, seed_offset=args.seed_offset)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.output_dir / f"{report.benchmark_run_id}.json"
    md_path = args.output_dir / f"{report.benchmark_run_id}.md"
    json_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    md_path.write_text(report.markdown_report, encoding="utf-8")
    print(report.markdown_report)
    print(f"\nSaved JSON report: {json_path}\nSaved Markdown report: {md_path}")


if __name__ == "__main__":
    main()
