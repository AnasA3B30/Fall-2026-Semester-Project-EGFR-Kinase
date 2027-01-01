"""Shared data loading, scaffold splitting, and evaluation helpers."""

from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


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


def _scaffold_keys(data: pd.DataFrame) -> list[str]:
    """Return Murcko scaffold groups, isolating acyclic molecules by structure."""
    keys: list[str] = []
    molecule_scaffolds: dict[str, str] = {}
    for row_number, (molecule_id, smiles) in enumerate(
        zip(data["molecule_chembl_id"], data["canonical_smiles"]), start=1
    ):
        molecule = Chem.MolFromSmiles(str(smiles))
        if molecule is None:
            raise ValueError(f"Invalid canonical_smiles in row {row_number}")
        scaffold = MurckoScaffold.MurckoScaffoldSmiles(mol=molecule)
        if not scaffold:
            scaffold = f"ACYCLIC:{Chem.MolToSmiles(molecule, canonical=True)}"
        previous = molecule_scaffolds.setdefault(str(molecule_id), scaffold)
        if previous != scaffold:
            raise ValueError(
                f"Molecule {molecule_id} maps to multiple scaffold groups"
            )
        keys.append(scaffold)
    return keys


def scaffold_split(
    data: pd.DataFrame,
    validation_fraction: float = 0.15,
    test_fraction: float = 0.15,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Make deterministic row-balanced splits without separating scaffold groups."""
    if validation_fraction <= 0 or test_fraction <= 0:
        raise ValueError("Validation and test fractions must both be positive")
    if validation_fraction + test_fraction >= 1:
        raise ValueError("Validation and test fractions must sum to less than one")

    scaffold_keys = _scaffold_keys(data)
    group_rows: dict[str, list[int]] = {}
    for row_index, scaffold in enumerate(scaffold_keys):
        group_rows.setdefault(scaffold, []).append(row_index)

    names = ("train", "validation", "test")
    fractions = (
        1.0 - validation_fraction - test_fraction,
        validation_fraction,
        test_fraction,
    )
    targets = [len(data) * fraction for fraction in fractions]
    assigned = [0, 0, 0]
    rows_by_split: dict[str, list[int]] = {name: [] for name in names}

    # Largest groups are placed first; ties are broken by scaffold name.
    ordered_groups = sorted(group_rows.items(), key=lambda item: (-len(item[1]), item[0]))
    for scaffold, row_indices in ordered_groups:
        split_index = max(
            range(len(names)),
            key=lambda index: (targets[index] - assigned[index]) / targets[index],
        )
        rows_by_split[names[split_index]].extend(row_indices)
        assigned[split_index] += len(row_indices)

    splits = {
        name: np.asarray(sorted(rows_by_split[name]), dtype=np.int64)
        for name in names
    }
    if any(len(splits[name]) == 0 for name in names):
        raise ValueError(
            "The scaffold groups are too few to create non-empty train, "
            "validation, and test partitions"
        )

    scaffold_sets = {
        name: {scaffold_keys[index] for index in indices}
        for name, indices in splits.items()
    }
    for left, right in (("train", "validation"), ("train", "test"), ("validation", "test")):
        if scaffold_sets[left] & scaffold_sets[right]:
            raise RuntimeError(f"Scaffold leakage detected between {left} and {right}")

    molecule_sets = {
        name: set(data.iloc[indices]["molecule_chembl_id"].astype(str))
        for name, indices in splits.items()
    }
    for left, right in (("train", "validation"), ("train", "test"), ("validation", "test")):
        if molecule_sets[left] & molecule_sets[right]:
            raise RuntimeError(f"Molecule leakage detected between {left} and {right}")

    manifest = {
        "strategy": "deterministic Murcko scaffold holdout",
        "requested_fractions": dict(zip(names, fractions)),
        "partitions": {
            name: {
                "rows": int(len(indices)),
                "unique_molecules": int(len(molecule_sets[name])),
                "unique_scaffolds": int(len(scaffold_sets[name])),
            }
            for name, indices in splits.items()
        },
    }
    return splits, manifest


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
