from __future__ import annotations

import argparse
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from common.experiment_utils import (  # noqa: E402
    PROJECT_ROOT,
    flatten_summary,
    load_json,
    utc_now_iso,
    write_csv,
    write_json,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Aggregate RGB_V1 baseline summaries into a comparison report.")
    parser.add_argument(
        "--runs-root",
        type=Path,
        default=PROJECT_ROOT / "experiments" / "rgb_v1_baseline" / "runs",
        help="Root directory that contains experiment run folders.",
    )
    parser.add_argument(
        "--reports-root",
        type=Path,
        default=PROJECT_ROOT / "experiments" / "rgb_v1_baseline" / "reports",
        help="Output directory for aggregate reports.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary_paths = sorted(args.runs_root.rglob("summary.json"))
    summaries = [load_json(path) for path in summary_paths]
    flattened = [flatten_summary(summary) for summary in summaries]
    flattened.sort(key=lambda row: row.get("experiment_id") or "")

    args.reports_root.mkdir(parents=True, exist_ok=True)
    write_csv(args.reports_root / "baseline_comparison.csv", flattened)

    index_payload = {
        "schema_version": "rgb_v1_summary_index/v1",
        "generated_at": utc_now_iso(),
        "run_count": len(summaries),
        "runs": [
            {
                "experiment_id": summary.get("experiment", {}).get("id"),
                "status": summary.get("status"),
                "summary_path": str(path),
            }
            for path, summary in zip(summary_paths, summaries)
        ],
    }
    write_json(args.reports_root / "summary_index.json", index_payload)


if __name__ == "__main__":
    main()
