"""Create and validate deterministic scaffold-grouped dataset partitions."""

from collections import defaultdict
from typing import Any

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold


SPLIT_NAMES = ("train", "validation", "test")


def _scaffold_keys(data: pd.DataFrame) -> list[str]:
    required = {"molecule_chembl_id", "canonical_smiles"}
    missing = required.difference(data.columns)
    if missing:
        raise ValueError(f"Cannot split data; missing columns: {sorted(missing)}")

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


def split_summary(data: pd.DataFrame) -> dict[str, Any]:
    """Validate stored split labels and summarize their row/molecule/scaffold counts."""
    if "split" not in data.columns:
        raise ValueError(
            "Dataset is missing the precomputed 'split' column; create splits "
            "during dataset generation instead of training."
        )
    labels = data["split"]
    if labels.isna().any() or not set(labels.astype(str)).issubset(SPLIT_NAMES):
        raise ValueError("The 'split' column contains missing or unknown labels")
    if set(labels.astype(str)) != set(SPLIT_NAMES):
        raise ValueError("Train, validation, and test partitions must all be non-empty")

    scaffold_keys = _scaffold_keys(data)
    assigned_scaffolds: dict[str, str] = {}
    assigned_molecules: dict[str, str] = {}
    for row_number, (molecule_id, scaffold, split_name) in enumerate(
        zip(data["molecule_chembl_id"], scaffold_keys, labels.astype(str)), start=1
    ):
        for value, assignments, label in (
            (scaffold, assigned_scaffolds, "scaffold"),
            (str(molecule_id), assigned_molecules, "molecule"),
        ):
            previous = assignments.setdefault(value, split_name)
            if previous != split_name:
                raise ValueError(
                    f"{label.title()} {value!r} crosses split boundaries at row "
                    f"{row_number}"
                )

    partitions = {}
    for name in SPLIT_NAMES:
        row_indices = np.flatnonzero(labels.astype(str).to_numpy() == name)
        partitions[name] = {
            "rows": int(len(row_indices)),
            "unique_molecules": int(
                data.iloc[row_indices]["molecule_chembl_id"].nunique()
            ),
            "unique_scaffolds": int(
                len({scaffold_keys[index] for index in row_indices})
            ),
        }
    return {
        "strategy": "deterministic Murcko scaffold holdout",
        "source": "precomputed split column in modeling CSV",
        "partitions": partitions,
    }


def assign_scaffold_splits(
    data: pd.DataFrame,
    validation_fraction: float = 0.15,
    test_fraction: float = 0.15,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Add deterministic 70/15/15-style labels without separating scaffolds."""
    if "split" in data.columns:
        raise ValueError("Refusing to overwrite an existing 'split' column")
    if validation_fraction <= 0 or test_fraction <= 0:
        raise ValueError("Validation and test fractions must both be positive")
    if validation_fraction + test_fraction >= 1:
        raise ValueError("Validation and test fractions must sum to less than one")

    scaffold_keys = _scaffold_keys(data)
    group_rows: dict[str, list[int]] = defaultdict(list)
    for row_index, scaffold in enumerate(scaffold_keys):
        group_rows[scaffold].append(row_index)

    fractions = (
        1.0 - validation_fraction - test_fraction,
        validation_fraction,
        test_fraction,
    )
    targets = [len(data) * fraction for fraction in fractions]
    assigned = [0, 0, 0]
    rows_by_split: dict[str, list[int]] = {
        name: [] for name in SPLIT_NAMES
    }
    ordered_groups = sorted(
        group_rows.items(), key=lambda item: (-len(item[1]), item[0])
    )
    for _, row_indices in ordered_groups:
        split_index = max(
            range(len(SPLIT_NAMES)),
            key=lambda index: (targets[index] - assigned[index]) / targets[index],
        )
        rows_by_split[SPLIT_NAMES[split_index]].extend(row_indices)
        assigned[split_index] += len(row_indices)

    result = data.copy()
    split_labels = np.empty(len(data), dtype=object)
    for name, row_indices in rows_by_split.items():
        split_labels[row_indices] = name
    result["split"] = split_labels
    summary = split_summary(result)
    summary["requested_fractions"] = dict(zip(SPLIT_NAMES, fractions))
    return result, summary
