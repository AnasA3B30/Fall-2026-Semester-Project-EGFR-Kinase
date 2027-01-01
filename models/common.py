"""Shared data loading, scaffold splitting, and evaluation helpers."""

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
) -> None:
    """Save reproducible evaluation metadata alongside the trained model."""
    output_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "model": model_name,
        "artifact": artifact_name,
        "split": split_manifest,
        "validation_metrics": validation_metrics,
        "test_metrics": test_metrics,
    }
    (output_dir / "metrics.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
