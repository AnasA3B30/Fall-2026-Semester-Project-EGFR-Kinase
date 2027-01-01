"""Curate versioned EGFR IC50 records into one row per desalted molecule."""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd
import rdkit
from rdkit import Chem
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.Chem.Scaffolds import MurckoScaffold

from splitting import assign_scaffold_splits
from versioning import sha256_file, validate_version, write_json


DATA_DIR = Path(__file__).resolve().parent
DEFAULT_RAW_INPUT = DATA_DIR / "legacy" / "EGFR_Kinase_IC50.csv"
DEFAULT_VERSIONS_DIR = DATA_DIR / "versions"
MUTATION_DESCRIPTION = re.compile(
    r"\b(?:mutant|mutants|mutation|mutations|mutagenesis|mutated|variant|variants)\b"
    r"|\b[A-Z]\d{2,4}[A-Z]\b"
    r"|\bexon\s*19\s*(?:deletion|del)\b",
    flags=re.IGNORECASE,
)

REQUIRED_COLUMNS = {
    "activity_id",
    "assay_chembl_id",
    "assay_description",
    "assay_type",
    "assay_variant_mutation",
    "canonical_smiles",
    "molecule_chembl_id",
    "potential_duplicate",
    "standard_relation",
    "standard_type",
    "standard_units",
    "standard_value",
}


def _text_is_present(value: object) -> bool:
    return not pd.isna(value) and bool(str(value).strip())


def _is_explicit_false(value: object) -> bool:
    if pd.isna(value):
        return False
    if isinstance(value, (bool, np.bool_)):
        return not bool(value)
    if isinstance(value, (int, float, np.integer, np.floating)):
        return float(value) == 0.0
    return str(value).strip().lower() in {"false", "0", "no", "n"}


def _standardize_desalt(smiles: object) -> tuple[str | None, Chem.Mol | None]:
    if not isinstance(smiles, str) or not smiles.strip():
        return None, None
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        return None, None
    try:
        cleaned = rdMolStandardize.Cleanup(molecule)
        parent = rdMolStandardize.FragmentParent(cleaned)
        parent = rdMolStandardize.Uncharger().uncharge(parent)
        Chem.SanitizeMol(parent)
    except (ValueError, RuntimeError):
        return None, None
    if parent.GetNumAtoms() == 0:
        return None, None
    return Chem.MolToSmiles(parent, canonical=True, isomericSmiles=True), parent


def _record_step(
    steps: list[dict[str, int | str]], name: str, before: int, after: int, rule: str
) -> None:
    steps.append(
        {
            "step": name,
            "rule": rule,
            "input_records": before,
            "retained_records": after,
            "excluded_records": before - after,
        }
    )


def _aggregate_unique_molecules(data: pd.DataFrame, version: str) -> pd.DataFrame:
    output_rows = []
    for smiles, group in data.groupby("canonical_smiles", sort=True):
        molecule_ids = sorted(group["molecule_chembl_id"].dropna().astype(str).unique())
        assay_ids = sorted(group["assay_chembl_id"].dropna().astype(str).unique())
        activity_ids = sorted(
            group["activity_id"].dropna().map(str).unique()
        )
        descriptions = sorted(
            group["assay_description"].dropna().astype(str).str.strip().unique()
        )
        pic50_values = pd.to_numeric(group["pIC50"], errors="raise").tolist()
        standard_values = pd.to_numeric(
            group["standard_value"], errors="raise"
        ).tolist()
        median_pic50 = float(np.median(pic50_values))

        output_rows.append(
            {
                "dataset_version": version,
                "dataset_label_aggregation": "median_pIC50_per_desalted_structure",
                "molecule_chembl_id": molecule_ids[0],
                "source_molecule_chembl_ids": json.dumps(molecule_ids),
                "canonical_smiles": smiles,
                "assay_type": "B",
                "standard_type": "IC50",
                "standard_units": "nM",
                "standard_relation": "=",
                "pIC50": median_pic50,
                "pIC50_min": float(min(pic50_values)),
                "pIC50_max": float(max(pic50_values)),
                "source_record_count": int(len(group)),
                "source_assay_chembl_ids": json.dumps(assay_ids),
                "source_activity_ids": json.dumps(activity_ids),
                "source_assay_descriptions": json.dumps(descriptions),
                "source_standard_values_nM": json.dumps(standard_values),
            }
        )
    return pd.DataFrame(output_rows)


def curate_records(
    raw: pd.DataFrame, version: str
) -> tuple[pd.DataFrame, list[dict[str, int | str]]]:
    validate_version(version)
    missing = REQUIRED_COLUMNS.difference(raw.columns)
    if missing:
        raise ValueError(
            "Raw input is missing curation metadata required by the checklist: "
            f"{sorted(missing)}. Re-download with data/download_data.py."
        )
    if raw.empty:
        raise ValueError("Raw activity input contains no records")

    steps: list[dict[str, int | str]] = []
    data = raw.copy()
    before = len(data)
    description = data["assay_description"].fillna("").astype(str)
    has_description = data["assay_description"].map(_text_is_present)
    data = data.loc[
        has_description & ~description.str.contains(MUTATION_DESCRIPTION, na=False)
    ].copy()
    _record_step(
        steps,
        "No mutants in description",
        before,
        len(data),
        "Exclude descriptions naming mutants, variants, mutation experiments, or common mutation notation",
    )

    before = len(data)
    has_identifiers = (
        data["molecule_chembl_id"].map(_text_is_present)
        & data["assay_chembl_id"].map(_text_is_present)
    )
    data = data.loc[has_identifiers].copy()
    _record_step(
        steps,
        "Valid molecule and assay IDs",
        before,
        len(data),
        "Require non-empty ChEMBL molecule and assay identifiers",
    )

    before = len(data)
    data = data.loc[data["assay_type"].fillna("").astype(str).str.upper() == "B"].copy()
    _record_step(steps, "Assay type B only", before, len(data), "assay_type == 'B'")

    before = len(data)
    data = data.loc[data["potential_duplicate"].map(_is_explicit_false)].copy()
    _record_step(
        steps,
        "No potential duplicates",
        before,
        len(data),
        "Retain only ChEMBL potential_duplicate == false",
    )

    before = len(data)
    data = data.loc[
        ~data["assay_variant_mutation"].map(_text_is_present)
    ].copy()
    _record_step(
        steps,
        "No assay variant mutations",
        before,
        len(data),
        "assay_variant_mutation is empty",
    )

    before = len(data)
    numeric_values = pd.to_numeric(data["standard_value"], errors="coerce")
    valid_measurements = (
        data["standard_type"].fillna("").astype(str).str.upper().eq("IC50")
        & data["standard_units"].fillna("").astype(str).str.lower().eq("nm")
        & data["standard_relation"].fillna("").astype(str).eq("=")
        & numeric_values.gt(0)
        & np.isfinite(numeric_values)
    )
    data = data.loc[valid_measurements].copy()
    data["standard_value"] = numeric_values.loc[valid_measurements].astype(float)
    data["pIC50"] = 9.0 - np.log10(data["standard_value"])
    _record_step(
        steps,
        "Valid exact IC50 in nM",
        before,
        len(data),
        "standard_type == IC50, standard_units == nM, standard_relation == '=', standard_value > 0",
    )

    before = len(data)
    standardized = [_standardize_desalt(value) for value in data["canonical_smiles"]]
    data["canonical_smiles"] = [value[0] for value in standardized]
    data["_molecule"] = [value[1] for value in standardized]
    data = data.loc[data["canonical_smiles"].notna()].copy()
    _record_step(
        steps,
        "Valid standardized desalted SMILES",
        before,
        len(data),
        "RDKit Cleanup, largest-fragment parent selection, uncharging, and canonical isomeric SMILES",
    )

    before = len(data)
    has_carbon = data["_molecule"].map(
        lambda molecule: any(
            atom.GetAtomicNum() == 6 for atom in molecule.GetAtoms()
        )
    )
    data = data.loc[has_carbon].copy()
    _record_step(
        steps,
        "Contains carbon atoms",
        before,
        len(data),
        "At least one atom has atomic number 6",
    )

    before = len(data)
    data = data.loc[(data["pIC50"] > 3.0) & (data["pIC50"] < 12.0)].copy()
    _record_step(
        steps,
        "pIC50 range",
        before,
        len(data),
        "Strict bounds: 3 < pIC50 < 12",
    )

    before = len(data)
    data["_murcko_scaffold"] = data["_molecule"].map(
        lambda molecule: MurckoScaffold.MurckoScaffoldSmiles(mol=molecule)
    )
    data = data.loc[data["_murcko_scaffold"].ne("")].copy()
    _record_step(
        steps,
        "At least one ring and valid scaffold",
        before,
        len(data),
        "Non-empty RDKit Bemis-Murcko scaffold",
    )

    before = len(data)
    curated = _aggregate_unique_molecules(data, version)
    _record_step(
        steps,
        "Final unique molecules",
        before,
        len(curated),
        "Group by desalted canonical isomeric SMILES and use median pIC50",
    )
    if curated.empty:
        raise ValueError("Curation removed every activity record")
    if curated["canonical_smiles"].duplicated().any():
        raise RuntimeError("Curation failed to make structures unique")
    if curated["molecule_chembl_id"].duplicated().any():
        raise RuntimeError("Curation failed to make molecule identifiers unique")
    return curated, steps


def create_version(
    input_path: Path, version: str, versions_dir: Path = DEFAULT_VERSIONS_DIR
) -> Path:
    validate_version(version)
    if not input_path.is_file():
        raise FileNotFoundError(input_path)
    version_dir = versions_dir / version
    if version_dir.exists():
        raise FileExistsError(
            f"Dataset version {version!r} already exists at {version_dir}. "
            "Choose a new version ID; existing dataset versions are immutable."
        )

    raw = pd.read_csv(input_path)
    curated, steps = curate_records(raw, version)
    curated, split_manifest = assign_scaffold_splits(curated)
    output_path = version_dir / "EGFR_Kinase_IC50_Curated.csv"
    version_dir.mkdir(parents=True)
    curated.to_csv(output_path, index=False)

    source_manifest_path = input_path.parent / "manifest.json"
    source_manifest = (
        json.loads(source_manifest_path.read_text(encoding="utf-8"))
        if source_manifest_path.is_file()
        else None
    )
    raw_versions = (
        raw["source_snapshot_version"].dropna().astype(str).unique().tolist()
        if "source_snapshot_version" in raw.columns
        else []
    )
    manifest = {
        "dataset_version": version,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source": {
            "path": str(input_path.resolve()),
            "sha256": sha256_file(input_path),
            "record_count": int(len(raw)),
            "raw_snapshot_version": raw_versions[0] if len(raw_versions) == 1 else None,
            "raw_snapshot_manifest": source_manifest,
        },
        "curation": {
            "steps": steps,
            "label_aggregation": (
                "Median pIC50 per desalted canonical structure; source values and "
                "activity, assay, and molecule IDs are retained as JSON columns."
            ),
        },
        "split": split_manifest,
        "result": {
            "record_count": int(len(curated)),
            "unique_molecules": int(curated["molecule_chembl_id"].nunique()),
            "unique_structures": int(curated["canonical_smiles"].nunique()),
            "pIC50_min": float(curated["pIC50"].min()),
            "pIC50_max": float(curated["pIC50"].max()),
        },
        "artifacts": {
            output_path.name: {
                "sha256": sha256_file(output_path),
                "row_count": int(len(curated)),
                "column_count": len(curated.columns),
            }
        },
        "software": {
            "python": sys.version.split()[0],
            "pandas": pd.__version__,
            "rdkit": rdkit.__version__,
        },
    }
    write_json(version_dir / "manifest.json", manifest)
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_RAW_INPUT)
    parser.add_argument("--version", required=True)
    parser.add_argument("--versions-dir", type=Path, default=DEFAULT_VERSIONS_DIR)
    args = parser.parse_args()
    output_path = create_version(args.input, args.version, args.versions_dir)
    print(f"Created immutable dataset version {args.version}: {output_path}")


if __name__ == "__main__":
    main()
