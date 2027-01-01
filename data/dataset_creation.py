"""Add RDKit descriptors and Morgan fingerprints to a curated EGFR dataset."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors, Lipinski, rdFingerprintGenerator

from versioning import (
    ensure_new_versioned_artifact,
    record_versioned_artifact,
    validate_version,
    validate_versioned_unique_molecules,
)


DATA_DIR = Path(__file__).resolve().parent
DEFAULT_VERSIONS_DIR = DATA_DIR / "versions"
FINGERPRINT_RADIUS = 2
FINGERPRINT_BITS = 2048


def create_dataset(
    input_path: Path,
    output_path: Path,
    dataset_version: str,
    version_dir: Path,
) -> int:
    """Append descriptors and fingerprints to a versioned unique-molecule dataset."""
    validate_version(dataset_version)
    data = pd.read_csv(input_path)
    validate_versioned_unique_molecules(data, dataset_version)
    if output_path.exists():
        raise FileExistsError(
            f"{output_path} already exists. Create a new dataset version to "
            "preserve the existing artifact."
        )

    fingerprint_generator = rdFingerprintGenerator.GetMorganGenerator(
        radius=FINGERPRINT_RADIUS,
        fpSize=FINGERPRINT_BITS,
    )
    descriptor_rows = []
    fingerprints = np.zeros((len(data), FINGERPRINT_BITS), dtype=np.float32)

    for row_number, smiles in enumerate(data["canonical_smiles"]):
        molecule = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
        if molecule is None:
            raise ValueError(
                f"Versioned dataset has invalid SMILES in row {row_number + 1}"
            )

        logp = Descriptors.MolLogP(molecule)
        descriptor_rows.append(
            [
                Descriptors.MolWt(molecule),
                logp,
                logp,
                Descriptors.TPSA(molecule),
                Lipinski.NumHDonors(molecule),
                Lipinski.NumHAcceptors(molecule),
                Lipinski.NumRotatableBonds(molecule),
            ]
        )
        fingerprint = fingerprint_generator.GetFingerprint(molecule)
        fingerprints[row_number, list(fingerprint.GetOnBits())] = 1

    descriptor_columns = [
        "Ligand_MW",
        "LogP",
        "LogD_MolLogP_proxy",
        "TPSA",
        "HBD",
        "HBA",
        "Rotatable_Bonds",
    ]
    features = pd.DataFrame(
        descriptor_rows, columns=descriptor_columns, index=data.index
    )
    fingerprint_columns = [
        f"Morgan_{bit}" for bit in range(FINGERPRINT_BITS)
    ]
    fingerprint_data = pd.DataFrame(
        fingerprints,
        columns=fingerprint_columns,
        index=data.index,
    )
    result = pd.concat([data, features, fingerprint_data], axis=1)
    ensure_new_versioned_artifact(version_dir, output_path, dataset_version)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_path, index=False)
    record_versioned_artifact(
        version_dir,
        output_path,
        input_path,
        Path(__file__),
        len(result),
        list(result.columns),
    )
    print(f"Saved {len(result)} rows to {output_path}")
    return len(result)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build descriptors and Morgan fingerprints for one dataset version."
    )
    parser.add_argument("--version", required=True)
    parser.add_argument("--versions-dir", type=Path, default=DEFAULT_VERSIONS_DIR)
    parser.add_argument("--input", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    validate_version(args.version)
    version_dir = args.versions_dir / args.version
    input_path = args.input or version_dir / "EGFR_Kinase_IC50_Curated.csv"
    output_path = args.output or version_dir / "EGFR_Kinase_IC50_Features.csv"
    try:
        output_path.resolve().relative_to(version_dir.resolve())
    except ValueError as error:
        raise ValueError(
            "Versioned feature output must be written inside its version directory"
        ) from error
    create_dataset(input_path, output_path, args.version, version_dir)


if __name__ == "__main__":
    main()
