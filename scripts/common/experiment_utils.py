from __future__ import annotations

import csv
import json
import shutil
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def load_yaml(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Expected mapping in YAML file: {path}")
    return data


def write_yaml(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(payload, handle, sort_keys=False, allow_unicode=False)


def load_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)


def ensure_directory(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def remove_directory(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path)


def resolve_path(path_value: str | None, *, base_dir: Path | None = None) -> Path | None:
    if path_value in (None, ""):
        return None
    candidate = Path(path_value)
    if candidate.is_absolute():
        return candidate
    root = base_dir if base_dir is not None else PROJECT_ROOT
    return (root / candidate).resolve()


def deep_merge(base: Dict[str, Any], overrides: Dict[str, Any]) -> Dict[str, Any]:
    merged = deepcopy(base)
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = deepcopy(value)
    return merged


def load_dataset_registry(registry_path: Path | None = None) -> Dict[str, Any]:
    path = registry_path or (PROJECT_ROOT / "datasets" / "registry.yaml")
    return load_yaml(path)


def get_dataset_entry(dataset_key: str, registry_path: Path | None = None) -> Dict[str, Any]:
    registry = load_dataset_registry(registry_path)
    datasets = registry.get("datasets", {})
    if dataset_key not in datasets:
        raise KeyError(f"Dataset key '{dataset_key}' not found in {registry_path or PROJECT_ROOT / 'datasets' / 'registry.yaml'}")

    entry = deepcopy(datasets[dataset_key])
    entry["key"] = dataset_key
    entry["data_yaml"] = str(resolve_path(entry["data_yaml"]))
    entry["dataset_root"] = str(resolve_path(entry["dataset_root"]))
    stats_report = resolve_path(entry.get("stats_report")) if entry.get("stats_report") else None
    entry["stats_report"] = str(stats_report) if stats_report else None
    return entry


def load_experiment_table(table_path: Path) -> Dict[str, Any]:
    table = load_yaml(table_path)
    table.setdefault("defaults", {})
    table.setdefault("experiments", [])
    return table


def get_experiment_config(table: Dict[str, Any], experiment_id: str) -> Dict[str, Any]:
    defaults = table.get("defaults", {})
    for experiment in table.get("experiments", []):
        if experiment.get("id") == experiment_id:
            return deep_merge(defaults, experiment)
    raise KeyError(f"Experiment id '{experiment_id}' not found in experiment table.")


def list_experiments(table: Dict[str, Any], *, enabled_only: bool = False) -> List[Dict[str, Any]]:
    defaults = table.get("defaults", {})
    resolved = []
    for experiment in table.get("experiments", []):
        config = deep_merge(defaults, experiment)
        if enabled_only and not config.get("enabled", False):
            continue
        resolved.append(config)
    return resolved


def read_results_csv(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []

    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            rows.append(row)
    return rows


def _safe_float(value: Any) -> float | None:
    if value in (None, "", "None"):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def summarize_results_rows(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    if not rows:
        return {
            "row_count": 0,
            "best_epoch": None,
            "best_metrics": {},
            "last_epoch": None,
            "last_metrics": {},
        }

    score_key = "metrics/mAP50-95(B)"
    ranked_rows = sorted(
        rows,
        key=lambda row: (_safe_float(row.get(score_key)) or -1.0),
        reverse=True,
    )
    best_row = ranked_rows[0]
    last_row = rows[-1]

    def collect_metrics(row: Dict[str, Any]) -> Dict[str, float | None]:
        return {
            "precision": _safe_float(row.get("metrics/precision(B)")),
            "recall": _safe_float(row.get("metrics/recall(B)")),
            "mAP50": _safe_float(row.get("metrics/mAP50(B)")),
            "mAP50_95": _safe_float(row.get("metrics/mAP50-95(B)")),
            "box_loss": _safe_float(row.get("train/box_loss")),
            "cls_loss": _safe_float(row.get("train/cls_loss")),
            "dfl_loss": _safe_float(row.get("train/dfl_loss")),
            "time": _safe_float(row.get("time")),
        }

    return {
        "row_count": len(rows),
        "best_epoch": int(float(best_row["epoch"])) if best_row.get("epoch") is not None else None,
        "best_metrics": collect_metrics(best_row),
        "last_epoch": int(float(last_row["epoch"])) if last_row.get("epoch") is not None else None,
        "last_metrics": collect_metrics(last_row),
    }


def flatten_summary(summary: Dict[str, Any]) -> Dict[str, Any]:
    record = {
        "experiment_id": summary.get("experiment", {}).get("id"),
        "status": summary.get("status"),
        "dataset_key": summary.get("dataset", {}).get("key"),
        "dataset_root": summary.get("dataset", {}).get("dataset_root"),
        "model": summary.get("experiment", {}).get("model"),
        "imgsz": summary.get("experiment", {}).get("imgsz"),
        "epochs": summary.get("experiment", {}).get("epochs"),
        "batch": summary.get("experiment", {}).get("batch"),
        "seed": summary.get("experiment", {}).get("seed"),
        "device": summary.get("experiment", {}).get("device"),
        "run_dir": summary.get("artifacts", {}).get("run_dir"),
        "best_weights": summary.get("artifacts", {}).get("best_weights"),
        "best_epoch": summary.get("training", {}).get("results_csv", {}).get("best_epoch"),
        "last_epoch": summary.get("training", {}).get("results_csv", {}).get("last_epoch"),
        "train_images": summary.get("dataset", {}).get("stats", {}).get("splits", {}).get("train", {}).get("images"),
        "val_images": summary.get("dataset", {}).get("stats", {}).get("splits", {}).get("val", {}).get("images"),
        "test_images": summary.get("dataset", {}).get("stats", {}).get("splits", {}).get("test", {}).get("images"),
    }

    for split in ("val", "test"):
        metrics = summary.get("evaluation", {}).get(split, {})
        record[f"{split}_precision"] = metrics.get("precision")
        record[f"{split}_recall"] = metrics.get("recall")
        record[f"{split}_mAP50"] = metrics.get("mAP50")
        record[f"{split}_mAP50_95"] = metrics.get("mAP50_95")
        record[f"{split}_fitness"] = metrics.get("fitness")

    return record


def write_csv(path: Path, rows: Iterable[Dict[str, Any]]) -> None:
    rows = list(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        with path.open("w", encoding="utf-8", newline="") as handle:
            handle.write("")
        return

    fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
