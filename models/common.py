"""Shared data loading, stored split validation, and evaluation helpers."""

from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from data.splitting import SPLIT_NAMES, split_summary


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
FEATURE_COLUMNS = [
    "Ligand_MW",
    "LogP",
    "LogD_MolLogP_proxy",
    "TPSA",
    "HBD",
    "HBA",
    "Rotatable_Bonds",
]


def _json_value(value: Any) -> Any:
    """Convert common estimator configuration values to JSON-safe values."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return _json_value(value.item())
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _json_value(item) for key, item in value.items()}
    if callable(value):
        return getattr(value, "__name__", type(value).__name__)
    if hasattr(value, "value"):
        return _json_value(value.value)
    return f"<{type(value).__module__}.{type(value).__name__}>"


def _describe_module(module: Any) -> dict[str, Any]:
    """Recursively capture a torch module tree and each layer's dimensions."""
    config = {}
    for name, value in vars(module).items():
        if name.startswith("_") or name == "training":
            continue
        if isinstance(value, (bool, int, float, str, tuple, list, dict, Path)):
            config[name] = _json_value(value)

    direct_parameters = list(module.parameters(recurse=False))
    children = [
        {"name": name, "layer": _describe_module(child)}
        for name, child in module.named_children()
    ]
    return {
        "class": type(module).__name__,
        "config": config,
        "parameters": sum(parameter.numel() for parameter in direct_parameters),
        "trainable_parameters": sum(
            parameter.numel()
            for parameter in direct_parameters
            if parameter.requires_grad
        ),
        "children": children,
    }


def describe_model_architecture(
    model: Any,
    input_metadata: dict[str, Any] | None = None,
    source_file: Path | None = None,
) -> dict[str, Any]:
    """Describe a fitted estimator or neural module for an immutable run record."""
    if callable(getattr(model, "named_children", None)) and callable(
        getattr(model, "parameters", None)
    ):
        module_tree = _describe_module(model)
        parameter_counts = {
            "total": sum(parameter.numel() for parameter in model.parameters()),
            "trainable": sum(
                parameter.numel()
                for parameter in model.parameters()
                if parameter.requires_grad
            ),
        }

        def count_modules(layer: dict[str, Any]) -> int:
            return 1 + sum(
                count_modules(child["layer"]) for child in layer["children"]
            )

        architecture = {
            "implementation": "torch.nn.Module",
            "model_class": type(model).__name__,
            "module_count": count_modules(module_tree),
            "parameter_counts": parameter_counts,
            "module_tree": module_tree,
        }
    else:
        get_params = getattr(model, "get_params", None)
        if not callable(get_params):
            raise TypeError(
                f"Cannot describe model architecture for {type(model).__name__}"
            )
        fitted_attributes = {
            name: _json_value(getattr(model, name))
            for name in ("n_features_in_", "n_outputs_", "best_iteration")
            if hasattr(model, name)
        }
        architecture = {
            "implementation": "estimator",
            "model_class": type(model).__name__,
            "hyperparameters": _json_value(get_params(deep=True)),
            "fitted_attributes": fitted_attributes,
        }

    if input_metadata:
        architecture["input"] = _json_value(input_metadata)
    if source_file is not None:
        resolved_source = source_file.resolve()
        architecture["source_code"] = {
            "path": resolved_source.relative_to(REPOSITORY_ROOT).as_posix(),
            "sha256": hashlib.sha256(resolved_source.read_bytes()).hexdigest(),
        }
    return architecture


def dataset_metadata(data: pd.DataFrame, path: Path) -> dict[str, Any]:
    """Identify exact input bytes and their registered dataset version."""
    resolved_path = path.resolve()
    versions = (
        data["dataset_version"].dropna().astype(str).unique().tolist()
        if "dataset_version" in data.columns
        else []
    )
    if len(versions) > 1:
        raise ValueError(f"{path} contains multiple dataset versions: {versions}")

    manifest_path = resolved_path.parent / "manifest.json"
    manifest = (
        json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest_path.is_file()
        else None
    )
    manifest_version = (
        manifest.get("dataset_version") if manifest is not None else None
    )
    if versions and manifest_version and versions[0] != manifest_version:
        raise ValueError(
            f"Dataset row version {versions[0]!r} does not match manifest "
            f"version {manifest_version!r}"
        )
    version = (
        versions[0]
        if versions
        else manifest_version or "legacy-unversioned"
    )
    data_hash = hashlib.sha256()
    with resolved_path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            data_hash.update(chunk)
    sha256 = data_hash.hexdigest()

    manifest_artifact = None
    if manifest is not None:
        artifact_name = resolved_path.name
        manifest_artifact = manifest.get("artifacts", {}).get(artifact_name)
        if manifest_version and manifest_artifact is None:
            raise ValueError(
                f"Dataset manifest does not register input artifact {artifact_name!r}"
            )
        if manifest_artifact and manifest_artifact.get("sha256") != sha256:
            raise ValueError(
                f"Dataset checksum mismatch for {resolved_path}; regenerate or "
                "create a new dataset version"
            )

    try:
        display_path = resolved_path.relative_to(REPOSITORY_ROOT).as_posix()
    except ValueError:
        display_path = str(resolved_path)
    result: dict[str, Any] = {
        "version": version,
        "path": display_path,
        "sha256": sha256,
        "record_count": int(len(data)),
        "unique_molecule_ids": (
            int(data["molecule_chembl_id"].nunique())
            if "molecule_chembl_id" in data.columns
            else None
        ),
        "unique_structures": (
            int(data["canonical_smiles"].nunique())
            if "canonical_smiles" in data.columns
            else None
        ),
    }
    if manifest is not None:
        result["manifest_path"] = (
            manifest_path.relative_to(REPOSITORY_ROOT).as_posix()
            if manifest_path.is_relative_to(REPOSITORY_ROOT)
            else str(manifest_path)
        )
        result["manifest_sha256"] = hashlib.sha256(
            manifest_path.read_bytes()
        ).hexdigest()
        result["curation"] = manifest.get("curation")
    else:
        result["curation"] = {
            "status": "unversioned legacy dataset; curation provenance unavailable"
        }
    return result


def load_data(path: Path, required_columns: set[str]) -> pd.DataFrame:
    """Load and validate a modeling CSV without silently dropping records."""
    data = pd.read_csv(path)
    required = required_columns | {
        "pIC50",
        "canonical_smiles",
        "molecule_chembl_id",
    }
    missing = required.difference(data.columns)
    if missing:
        raise ValueError(f"{path} is missing required columns: {sorted(missing)}")
    if data.empty:
        raise ValueError(f"{path} contains no records")
    if data["molecule_chembl_id"].isna().any():
        raise ValueError("molecule_chembl_id must be present for every record")
    if data["canonical_smiles"].isna().any():
        raise ValueError("canonical_smiles must be present for every record")

    labels = pd.to_numeric(data["pIC50"], errors="coerce")
    if labels.isna().any() or not np.isfinite(labels.to_numpy()).all():
        raise ValueError("pIC50 must contain only finite numeric values")
    data["pIC50"] = labels.astype(np.float32)
    return data


def load_dataset_splits(
    data: pd.DataFrame,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Load and validate precomputed partition labels from a modeling CSV."""
    split_manifest = split_summary(data)
    labels = data["split"].astype(str).to_numpy()
    splits = {
        name: np.flatnonzero(labels == name).astype(np.int64)
        for name in SPLIT_NAMES
    }
    return splits, split_manifest


def regression_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    """Calculate regression metrics on one held-out partition."""
    return {
        "rmse": math.sqrt(mean_squared_error(actual, predicted)),
        "mae": mean_absolute_error(actual, predicted),
        "r2": r2_score(actual, predicted),
    }


def write_run_metrics(
    output_dir: Path,
    model_name: str,
    split_manifest: dict[str, Any],
    validation_metrics: dict[str, float],
    test_metrics: dict[str, float],
    artifact_name: str,
    architecture: dict[str, Any],
    training_config: dict[str, Any],
    dataset: dict[str, Any],
) -> None:
    """Write a latest report and an immutable architecture-aware run history."""
    output_dir.mkdir(parents=True, exist_ok=True)
    history_dir = output_dir / "history"
    history_dir.mkdir(parents=True, exist_ok=True)
    recorded_at = datetime.now(timezone.utc)
    run_id = recorded_at.strftime("%Y%m%dT%H%M%S%fZ")
    report = {
        "run_id": run_id,
        "recorded_at_utc": recorded_at.isoformat(),
        "model": model_name,
        "artifact": artifact_name,
        "split": split_manifest,
        "dataset": dataset,
        "architecture": architecture,
        "training_config": training_config,
        "validation_metrics": validation_metrics,
        "test_metrics": test_metrics,
    }
    serialized_report = json.dumps(report, indent=2) + "\n"

    latest_path = output_dir / "metrics.json"
    if latest_path.exists():
        previous_report = json.loads(latest_path.read_text(encoding="utf-8"))
        if "run_id" not in previous_report:
            previous_time = datetime.fromtimestamp(
                latest_path.stat().st_mtime, timezone.utc
            )
            previous_report["run_id"] = (
                "legacy-" + previous_time.strftime("%Y%m%dT%H%M%S%fZ")
            )
            previous_report["recorded_at_utc"] = previous_time.isoformat()
            previous_report["history_note"] = (
                "Legacy report archived before architecture-aware reporting; "
                "its original training architecture was not recorded."
            )
            legacy_path = history_dir / f"{previous_report['run_id']}.json"
            legacy_path.write_text(
                json.dumps(previous_report, indent=2) + "\n", encoding="utf-8"
            )

    (history_dir / f"{run_id}.json").write_text(
        serialized_report, encoding="utf-8"
    )
    latest_path.write_text(serialized_report, encoding="utf-8")
