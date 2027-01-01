"""Version legacy model-ready CSVs as v1 and add reusable scaffold splits."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

import pandas as pd

from splitting import assign_scaffold_splits, split_summary
from versioning import sha256_file, validate_version, write_json


DATA_DIR = Path(__file__).resolve().parent
DEFAULT_LEGACY_DIR = DATA_DIR / "legacy"
DEFAULT_VERSIONS_DIR = DATA_DIR / "versions"
DEFAULT_VERSION = "v1.0.0"
FEATURES_NAME = "EGFR_Kinase_IC50_Features.csv"
CNN_GNN_NAME = "EGFR_Kinase_IC50_CNN_GNN.csv"


def _molecule_keys(data: pd.DataFrame, path: Path) -> list[tuple[str, str]]:
    required = {"molecule_chembl_id", "canonical_smiles", "pIC50"}
    missing = required.difference(data.columns)
    if missing:
        raise ValueError(f"{path} is missing required columns: {sorted(missing)}")
    if data["molecule_chembl_id"].isna().any() or data["canonical_smiles"].isna().any():
        raise ValueError(f"{path} contains missing molecule identifiers or structures")
    return list(
        zip(
            data["molecule_chembl_id"].astype(str),
            data["canonical_smiles"].astype(str),
        )
    )


def create_legacy_version(
    legacy_dir: Path = DEFAULT_LEGACY_DIR,
    versions_dir: Path = DEFAULT_VERSIONS_DIR,
    version: str = DEFAULT_VERSION,
) -> Path:
    validate_version(version)
    version_dir = versions_dir / version
    if version_dir.exists() and any(version_dir.iterdir()):
        raise FileExistsError(
            f"Dataset version {version!r} already contains files at {version_dir}"
        )

    feature_source = legacy_dir / FEATURES_NAME
    cnn_gnn_source = legacy_dir / CNN_GNN_NAME
    for path in (feature_source, cnn_gnn_source):
        if not path.is_file():
            raise FileNotFoundError(path)

    features = pd.read_csv(feature_source)
    cnn_gnn = pd.read_csv(cnn_gnn_source)
    feature_keys = _molecule_keys(features, feature_source)
    cnn_gnn_keys = _molecule_keys(cnn_gnn, cnn_gnn_source)
    if Counter(feature_keys) != Counter(cnn_gnn_keys):
        raise ValueError(
            "Legacy feature and CNN/GNN CSVs do not contain the same molecule "
            "rows; refusing to create inconsistent split assignments."
        )

    versioned_features, split_manifest = assign_scaffold_splits(features)
    split_by_molecule = dict(
        zip(
            zip(
                versioned_features["molecule_chembl_id"].astype(str),
                versioned_features["canonical_smiles"].astype(str),
            ),
            versioned_features["split"],
        )
    )
    versioned_cnn_gnn = cnn_gnn.copy()
    versioned_cnn_gnn["split"] = [
        split_by_molecule[key] for key in cnn_gnn_keys
    ]
    versioned_features.insert(0, "dataset_version", version)
    versioned_cnn_gnn.insert(0, "dataset_version", version)
    split_manifest = split_summary(versioned_features)
    split_manifest["requested_fractions"] = {
        "train": 0.7,
        "validation": 0.15,
        "test": 0.15,
    }

    version_dir.mkdir(parents=True, exist_ok=True)
    feature_output = version_dir / FEATURES_NAME
    cnn_gnn_output = version_dir / CNN_GNN_NAME
    versioned_features.to_csv(feature_output, index=False)
    versioned_cnn_gnn.to_csv(cnn_gnn_output, index=False)

    manifest = {
        "dataset_version": version,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source": {
            "type": "legacy prepared datasets",
            "files": {
                path.name: {
                    "path": str(path.resolve()),
                    "sha256": sha256_file(path),
                    "record_count": int(
                        len(features if path == feature_source else cnn_gnn)
                    ),
                }
                for path in (feature_source, cnn_gnn_source)
            },
        },
        "split": split_manifest,
        "artifacts": {
            output.name: {
                "sha256": sha256_file(output),
                "row_count": int(len(data)),
                "column_count": len(data.columns),
            }
            for output, data in (
                (feature_output, versioned_features),
                (cnn_gnn_output, versioned_cnn_gnn),
            )
        },
        "software": {"python": sys.version.split()[0], "pandas": pd.__version__},
    }
    write_json(version_dir / "manifest.json", manifest)
    return version_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--legacy-dir", type=Path, default=DEFAULT_LEGACY_DIR)
    parser.add_argument("--versions-dir", type=Path, default=DEFAULT_VERSIONS_DIR)
    parser.add_argument("--version", default=DEFAULT_VERSION)
    args = parser.parse_args()
    version_dir = create_legacy_version(
        args.legacy_dir, args.versions_dir, args.version
    )
    print(f"Created immutable legacy dataset version {args.version}: {version_dir}")


if __name__ == "__main__":
    main()
