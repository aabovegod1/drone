from __future__ import annotations

import argparse
import platform
import sys
import traceback
from pathlib import Path
from typing import Any, Dict

import yaml
from ultralytics import YOLO, __version__ as ultralytics_version

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from common.experiment_utils import (  # noqa: E402
    PROJECT_ROOT,
    deep_merge,
    ensure_directory,
    get_dataset_entry,
    get_experiment_config,
    load_experiment_table,
    load_json,
    read_results_csv,
    remove_directory,
    resolve_path,
    summarize_results_rows,
    utc_now_iso,
    write_json,
    write_yaml,
)


DEFAULT_EXPERIMENT_TABLE = PROJECT_ROOT / "configs" / "experiments" / "rgb_v1_baselines.yaml"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a single RGB_V1 baseline experiment inside the existing project.")
    parser.add_argument("--experiment-id", required=True, help="Experiment id from the experiment table.")
    parser.add_argument(
        "--experiment-table",
        type=Path,
        default=DEFAULT_EXPERIMENT_TABLE,
        help="Path to the RGB_V1 experiment table YAML.",
    )
    parser.add_argument("--dataset-key", default=None, help="Override dataset registry key, for example rgb_v1_dryrun.")
    parser.add_argument("--model", default=None, help="Override model checkpoint path.")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--imgsz", type=int, default=None)
    parser.add_argument("--batch", type=int, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--fraction", type=float, default=None)
    parser.add_argument("--name-suffix", default=None, help="Optional suffix appended to the run directory name.")
    parser.add_argument("--overwrite", action="store_true", help="Delete any existing run directory before training.")
    parser.add_argument("--skip-test-val", action="store_true", help="Skip the explicit post-train test split evaluation.")
    parser.add_argument("--dry-run", action="store_true", help="Resolve config and exit without training.")
    return parser.parse_args()


def apply_cli_overrides(config: Dict[str, Any], args: argparse.Namespace) -> Dict[str, Any]:
    overrides = {}
    for key in ("dataset_key", "model", "epochs", "imgsz", "batch", "device", "workers", "fraction"):
        value = getattr(args, key)
        if value is not None:
            overrides[key] = value
    return deep_merge(config, overrides)


def normalize_metrics(raw_metrics: Any) -> Dict[str, float | None]:
    if raw_metrics is None:
        return {}

    results_dict = getattr(raw_metrics, "results_dict", None)
    if callable(results_dict):
        results_dict = results_dict()
    if results_dict is None:
        return {}

    return {
        "precision": _coerce_metric(results_dict.get("metrics/precision(B)")),
        "recall": _coerce_metric(results_dict.get("metrics/recall(B)")),
        "mAP50": _coerce_metric(results_dict.get("metrics/mAP50(B)")),
        "mAP50_95": _coerce_metric(results_dict.get("metrics/mAP50-95(B)")),
        "fitness": _coerce_metric(results_dict.get("fitness")),
    }


def _coerce_metric(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def build_train_kwargs(config: Dict[str, Any], dataset_entry: Dict[str, Any], run_root: Path) -> Dict[str, Any]:
    model_path = resolve_path(config["model"])
    if model_path is None or not model_path.exists():
        raise FileNotFoundError(f"Model checkpoint not found: {config['model']}")

    dataset_yaml = Path(dataset_entry["data_yaml"])
    if not dataset_yaml.exists():
        raise FileNotFoundError(f"Dataset YAML not found: {dataset_yaml}")

    return {
        "data": str(dataset_yaml),
        "epochs": int(config["epochs"]),
        "imgsz": int(config["imgsz"]),
        "batch": int(config["batch"]),
        "device": str(config["device"]),
        "workers": int(config["workers"]),
        "patience": int(config["patience"]),
        "seed": int(config["seed"]),
        "deterministic": bool(config["deterministic"]),
        "pretrained": bool(config["pretrained"]),
        "optimizer": config["optimizer"],
        "cos_lr": bool(config["cos_lr"]),
        "amp": bool(config["amp"]),
        "save": bool(config["save"]),
        "save_period": int(config["save_period"]),
        "val": bool(config["val"]),
        "plots": bool(config["plots"]),
        "exist_ok": bool(config["exist_ok"]),
        "fraction": float(config["fraction"]),
        "single_cls": bool(config["single_cls"]),
        "project": str(run_root.parent),
        "name": run_root.name,
    }


def evaluate_split(best_weights: Path, dataset_yaml: Path, split: str, config: Dict[str, Any]) -> Dict[str, float | None]:
    evaluator = YOLO(str(best_weights))
    metrics = evaluator.val(
        data=str(dataset_yaml),
        split=split,
        imgsz=int(config["imgsz"]),
        batch=int(config["batch"]),
        device=str(config["device"]),
        workers=int(config["workers"]),
        plots=False,
        save_json=False,
        verbose=True,
    )
    return normalize_metrics(metrics)


def write_summary_placeholder(run_dir: Path, summary: Dict[str, Any]) -> None:
    ensure_directory(run_dir)
    write_json(run_dir / "summary.json", summary)


def main() -> None:
    args = parse_args()
    table = load_experiment_table(args.experiment_table)
    config = get_experiment_config(table, args.experiment_id)
    config = apply_cli_overrides(config, args)

    experiment_id = config["id"]
    if args.name_suffix:
        experiment_id = f"{experiment_id}__{args.name_suffix}"

    dataset_entry = get_dataset_entry(config["dataset_key"])
    run_root = resolve_path(config["project_subdir"]) / experiment_id
    run_root = run_root.resolve()
    ensure_directory(run_root.parent)

    summary = {
        "schema_version": "rgb_v1_baseline_summary/v1",
        "status": "planned" if args.dry_run else "running",
        "started_at": utc_now_iso(),
        "finished_at": None,
        "experiment": {
            "id": experiment_id,
            "requested_id": experiment_id,
            "table_id": config["id"],
            "family": table.get("experiment_family"),
            "description": table.get("description"),
            "model": config["model"],
            "epochs": config["epochs"],
            "imgsz": config["imgsz"],
            "batch": config["batch"],
            "device": config["device"],
            "workers": config["workers"],
            "seed": config["seed"],
            "fraction": config["fraction"],
            "notes": config.get("notes"),
            "tags": config.get("tags", []),
        },
        "dataset": {
            "key": dataset_entry["key"],
            "data_yaml": dataset_entry["data_yaml"],
            "dataset_root": dataset_entry["dataset_root"],
            "stats_report": dataset_entry.get("stats_report"),
            "modality": dataset_entry.get("modality"),
            "split_strategy": dataset_entry.get("split_strategy"),
            "class_names": dataset_entry.get("class_names", {}),
            "stats": {},
        },
        "runtime": {
            "project_root": str(PROJECT_ROOT),
            "python_executable": sys.executable,
            "python_version": sys.version.split()[0],
            "platform": platform.platform(),
            "ultralytics_version": ultralytics_version,
        },
        "training": {
            "dry_run": bool(args.dry_run),
            "resolved_config_path": str(run_root / "resolved_experiment.yaml"),
            "results_csv": {},
        },
        "evaluation": {
            "val": {},
            "test": {},
        },
        "artifacts": {
            "requested_run_dir": str(run_root),
            "run_dir": str(run_root),
            "best_weights": None,
            "last_weights": None,
            "results_csv": None,
            "args_yaml": None,
        },
    }

    stats_report_path = dataset_entry.get("stats_report")
    if stats_report_path and Path(stats_report_path).exists():
        summary["dataset"]["stats"] = load_json(Path(stats_report_path))

    if args.overwrite and run_root.exists():
        remove_directory(run_root)

    if args.dry_run:
        write_yaml(run_root / "resolved_experiment.yaml", config)
        summary["status"] = "dry_run"
        summary["finished_at"] = utc_now_iso()
        write_json(run_root / "summary.json", summary)
        print(yaml.safe_dump(config, sort_keys=False, allow_unicode=False))
        return

    train_kwargs = build_train_kwargs(config, dataset_entry, run_root)
    model_path = resolve_path(config["model"])
    dataset_yaml = Path(dataset_entry["data_yaml"])

    try:
        trainer = YOLO(str(model_path))
        trainer.train(**train_kwargs)

        actual_run_dir = Path(trainer.trainer.save_dir).resolve()
        run_root = actual_run_dir
        summary["experiment"]["id"] = actual_run_dir.name
        summary["artifacts"]["run_dir"] = str(run_root)
        summary["artifacts"]["results_csv"] = str(run_root / "results.csv")
        summary["artifacts"]["args_yaml"] = str(run_root / "args.yaml")
        summary["training"]["resolved_config_path"] = str(run_root / "resolved_experiment.yaml")
        write_yaml(run_root / "resolved_experiment.yaml", config)

        best_weights = run_root / "weights" / "best.pt"
        last_weights = run_root / "weights" / "last.pt"
        summary["artifacts"]["best_weights"] = str(best_weights) if best_weights.exists() else None
        summary["artifacts"]["last_weights"] = str(last_weights) if last_weights.exists() else None

        results_rows = read_results_csv(run_root / "results.csv")
        summary["training"]["results_csv"] = summarize_results_rows(results_rows)

        if best_weights.exists():
            summary["evaluation"]["val"] = evaluate_split(best_weights, dataset_yaml, "val", config)
            if not args.skip_test_val:
                summary["evaluation"]["test"] = evaluate_split(best_weights, dataset_yaml, "test", config)

        summary["status"] = "completed"
    except Exception as exc:
        summary["status"] = "failed"
        summary["error"] = {
            "type": exc.__class__.__name__,
            "message": str(exc),
            "traceback": traceback.format_exc(),
        }
        raise
    finally:
        summary["finished_at"] = utc_now_iso()
        summary_output_dir = run_root if run_root.exists() else Path(summary["artifacts"]["requested_run_dir"])
        ensure_directory(summary_output_dir)
        if summary["artifacts"]["results_csv"] is None:
            summary["artifacts"]["results_csv"] = str(summary_output_dir / "results.csv")
        if summary["artifacts"]["args_yaml"] is None:
            summary["artifacts"]["args_yaml"] = str(summary_output_dir / "args.yaml")
        write_json(summary_output_dir / "summary.json", summary)


if __name__ == "__main__":
    main()
