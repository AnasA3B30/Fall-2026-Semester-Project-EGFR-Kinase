"""Add RDKit molecular descriptors and Morgan fingerprints to the EGFR dataset."""
"""Used to create useful features using CAanonical Smiles from the downloaded csv data. These features will be fed to various models and ranked."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors, Lipinski, rdFingerprintGenerator


DEFAULT_INPUT = Path(__file__).with_name("EGFR_Kinase_IC50_Filtered.csv")
DEFAULT_OUTPUT = Path(__file__).with_name("EGFR_Kinase_IC50_Features.csv")
FINGERPRINT_RADIUS = 2
FINGERPRINT_BITS = 2048


def create_dataset(input_path: Path, output_path: Path) -> int:
    """Append molecular features to the input CSV and write the resulting dataset."""
    data = pd.read_csv(input_path)
    if "canonical_smiles" not in data.columns:
        raise ValueError(f"{input_path} must contain a 'canonical_smiles' column")

    fingerprint_generator = rdFingerprintGenerator.GetMorganGenerator(
        radius=FINGERPRINT_RADIUS,
        fpSize=FINGERPRINT_BITS,
    )
    descriptor_rows = []
    fingerprints = np.zeros((len(data), FINGERPRINT_BITS), dtype=np.float32)
    invalid_rows = []

    for row_number, smiles in enumerate(data["canonical_smiles"]):
        mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
        if mol is None:
            descriptor_rows.append([np.nan] * 7)
            fingerprints[row_number, :] = np.nan
            invalid_rows.append(row_number)
            continue

        logp = Descriptors.MolLogP(mol)
        descriptor_rows.append(
            [
                Descriptors.MolWt(mol),
                logp,
                logp,  # RDKit has no pH-dependent LogD descriptor; this is a proxy.
                Descriptors.TPSA(mol),
                Lipinski.NumHDonors(mol),
                Lipinski.NumHAcceptors(mol),
                Lipinski.NumRotatableBonds(mol),
            ]
        )
        fingerprint = fingerprint_generator.GetFingerprint(mol)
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
    features = pd.DataFrame(descriptor_rows, columns=descriptor_columns, index=data.index)
    fingerprint_columns = [
        f"Morgan_{bit}" for bit in range(FINGERPRINT_BITS)
    ]
    fingerprint_data = pd.DataFrame(
        fingerprints,
        columns=fingerprint_columns,
        index=data.index,
    )
    result = pd.concat([data, features, fingerprint_data], axis=1)
    result.to_csv(output_path, index=False)

    if invalid_rows:
        print(
            f"Warning: {len(invalid_rows)} row(s) had missing or invalid SMILES; "
            "their computed features were saved as missing values."
        )
    print(f"Saved {len(result)} rows to {output_path}")
    return len(invalid_rows)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Add RDKit descriptors and Morgan fingerprints to a CSV dataset."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    create_dataset(args.input, args.output)


if __name__ == "__main__":
    main()
