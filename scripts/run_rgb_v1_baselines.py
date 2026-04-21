from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path
from typing import List

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from common.experiment_utils import (  # noqa: E402
    PROJECT_ROOT,
    ensure_directory,
    list_experiments,
    load_experiment_table,
    utc_now_iso,
    write_json,
)


DEFAULT_EXPERIMENT_TABLE = PROJECT_ROOT / "configs" / "experiments" / "rgb_v1_baselines.yaml"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Batch runner for RGB_V1 baseline experiments.")
    parser.add_argument(
        "--experiment-table",
        type=Path,
        default=DEFAULT_EXPERIMENT_TABLE,
        help="Path to the RGB_V1 experiment table YAML.",
    )
    parser.add_argument("--experiment-ids", nargs="*", default=None, help="Explicit experiment ids to run.")
    parser.add_argument("--dataset-key", default=None, help="Optional dataset override for all runs.")
    parser.add_argument("--enabled-only", action="store_true", help="Only run experiments marked enabled in the table.")
    parser.add_argument("--skip-existing", action="store_true", help="Skip runs that already contain summary.json.")
    parser.add_argument("--dry-run", action="store_true", help="Print the commands without executing them.")
    parser.add_argument("--fail-fast", action="store_true", help="Stop immediately if one run fails.")
    parser.add_argument("--name-suffix", default=None, help="Optional suffix applied to every run name.")
    return parser.parse_args()


def build_command(experiment_id: str, args: argparse.Namespace) -> List[str]:
    command = [
        sys.executable,
        str(PROJECT_ROOT / "scripts" / "train_rgb_v1_baseline.py"),
        "--experiment-id",
        experiment_id,
        "--experiment-table",
        str(args.experiment_table),
    ]
    if args.dataset_key:
        command.extend(["--dataset-key", args.dataset_key])
    if args.name_suffix:
        command.extend(["--name-suffix", args.name_suffix])
    return command


def main() -> None:
    args = parse_args()
    table = load_experiment_table(args.experiment_table)
    experiments = list_experiments(table, enabled_only=args.enabled_only)
    if args.experiment_ids:
        allowed = set(args.experiment_ids)
        experiments = [experiment for experiment in experiments if experiment["id"] in allowed]

    reports_dir = ensure_directory(PROJECT_ROOT / "experiments" / "rgb_v1_baseline" / "reports")
    batch_report = {
        "schema_version": "rgb_v1_batch_report/v1",
        "started_at": utc_now_iso(),
        "commands": [],
        "results": [],
    }

    for experiment in experiments:
        experiment_id = experiment["id"]
        run_name = experiment_id if not args.name_suffix else f"{experiment_id}__{args.name_suffix}"
        summary_path = PROJECT_ROOT / experiment["project_subdir"] / run_name / "summary.json"
        if args.skip_existing and summary_path.exists():
            batch_report["results"].append(
                {
                    "experiment_id": experiment_id,
                    "status": "skipped_existing",
                    "summary_path": str(summary_path),
                }
            )
            continue

        command = build_command(experiment_id, args)
        batch_report["commands"].append({"experiment_id": experiment_id, "command": command})
        print(" ".join(command))

        if args.dry_run:
            batch_report["results"].append({"experiment_id": experiment_id, "status": "dry_run"})
            continue

        completed = subprocess.run(command, cwd=PROJECT_ROOT)
        result = {
            "experiment_id": experiment_id,
            "return_code": completed.returncode,
            "status": "completed" if completed.returncode == 0 else "failed",
        }
        batch_report["results"].append(result)
        if completed.returncode != 0 and args.fail_fast:
            break

    batch_report["finished_at"] = utc_now_iso()
    write_json(reports_dir / "last_batch_run.json", batch_report)

    if any(result.get("status") == "failed" for result in batch_report["results"]):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
