"""Prepare EGFR pIC50 records with CNN sequence and GNN graph inputs."""

import argparse
import json
import math
import re
from pathlib import Path

import pandas as pd
from rdkit import Chem
from rdkit.Chem import rdchem

from versioning import (
    ensure_new_versioned_artifact,
    record_versioned_artifact,
    validate_version,
    validate_versioned_unique_molecules,
)

DATA_DIR = Path(__file__).resolve().parent
DEFAULT_VERSIONS_DIR = DATA_DIR / "versions"

TARGET_ACCESSION = "P00533"
TARGET_SEQUENCE_SOURCE = "UniProtKB P00533, sequence version 2"
TARGET_DOMAIN = "Protein kinase"
TARGET_RESIDUE_START = 712
TARGET_RESIDUE_END = 979
TARGET_SEQUENCE = (
    "FKKIKVLGSGAFGTVYKGLWIPEGEKVKIPVAIKELREATSPKANKEILDEAYVMASVDNPHVCRLLGI"
    "CLTSTVQLITQLMPFGCLLDYVREHKDNIGSQYLLNWCVQIAKGMNYLEDRRLVHRDLAARNVLVKTP"
    "QHVKITDFGLAKLLGAEEKEYHAEGGKVPIKWMALESILHRIYTHQSDVWSYGVTVWELMTFGSKPYD"
    "GIPASEISSILEKGERLPQPPICTIDVYMIMVKCWMIDADSRPKFRELIIEFSKMARDPQRYL"
)

AMINO_ACID_VOCABULARY = "ACDEFGHIKLMNPQRSTVWY"
AMINO_ACID_TO_ID = {
    amino_acid: index + 1
    for index, amino_acid in enumerate(AMINO_ACID_VOCABULARY)
}
UNKNOWN_AMINO_ACID_ID = len(AMINO_ACID_VOCABULARY) + 1
SMILES_TOKEN_PATTERN = re.compile(
    r"\[[^\]]+\]|Br|Cl|[A-Z][a-z]?|[bcnops]|%\d{2}|[0-9]|[().=#\-+\\/@:$~*]"
)

ATOM_NUMBERS = [6, 7, 8, 9, 15, 16, 17, 35, 53]
ATOM_DEGREES = [0, 1, 2, 3, 4, 5]
FORMAL_CHARGES = [-2, -1, 0, 1, 2]
HYBRIDIZATIONS = [
    rdchem.HybridizationType.SP,
    rdchem.HybridizationType.SP2,
    rdchem.HybridizationType.SP3,
    rdchem.HybridizationType.SP3D,
    rdchem.HybridizationType.SP3D2,
]
HYBRIDIZATION_NAMES = ["SP", "SP2", "SP3", "SP3D", "SP3D2"]
HYDROGEN_COUNTS = [0, 1, 2, 3, 4]
CHIRAL_TAGS = [
    rdchem.ChiralType.CHI_UNSPECIFIED,
    rdchem.ChiralType.CHI_TETRAHEDRAL_CW,
    rdchem.ChiralType.CHI_TETRAHEDRAL_CCW,
]
BOND_TYPES = [
    rdchem.BondType.SINGLE,
    rdchem.BondType.DOUBLE,
    rdchem.BondType.TRIPLE,
    rdchem.BondType.AROMATIC,
]


def _one_hot_with_other(value: object, categories: list[object]) -> list[int]:
    return [int(value == category) for category in categories] + [
        int(value not in categories)
    ]


def _atom_feature_names() -> list[str]:
    return (
        [f"element_{number}" for number in ATOM_NUMBERS]
        + ["element_other"]
        + [f"degree_{degree}" for degree in ATOM_DEGREES]
        + ["degree_other"]
        + [f"formal_charge_{charge}" for charge in FORMAL_CHARGES]
        + ["formal_charge_other"]
        + [f"hybridization_{name}" for name in HYBRIDIZATION_NAMES]
        + ["hybridization_other", "aromatic"]
        + [f"total_hydrogens_{count}" for count in HYDROGEN_COUNTS]
        + ["total_hydrogens_other", "chiral_unspecified", "chiral_cw", "chiral_ccw"]
        + ["chiral_other"]
    )


def _atom_features(atom: rdchem.Atom) -> list[int]:
    features = (
        _one_hot_with_other(atom.GetAtomicNum(), ATOM_NUMBERS)
        + _one_hot_with_other(atom.GetTotalDegree(), ATOM_DEGREES)
        + _one_hot_with_other(atom.GetFormalCharge(), FORMAL_CHARGES)
        + _one_hot_with_other(atom.GetHybridization(), HYBRIDIZATIONS)
        + [int(atom.GetIsAromatic())]
        + _one_hot_with_other(
            atom.GetTotalNumHs(includeNeighbors=True), HYDROGEN_COUNTS
        )
        + _one_hot_with_other(atom.GetChiralTag(), CHIRAL_TAGS)
    )
    return features


def _bond_features(bond: rdchem.Bond) -> list[int]:
    return (
        _one_hot_with_other(bond.GetBondType(), BOND_TYPES)
        + [int(bond.GetIsConjugated()), int(bond.IsInRing())]
    )


def _tokenize_smiles(smiles: str, row_number: int) -> list[str]:
    tokens = SMILES_TOKEN_PATTERN.findall(smiles)
    if "".join(tokens) != smiles:
        raise ValueError(
            f"Could not tokenize all SMILES characters in input row {row_number}"
        )
    return tokens


def _molecular_graph(
    molecule: rdchem.Mol, row_number: int
) -> tuple[list[list[int]], list[list[int]], list[list[int]]]:
    atom_features = [_atom_features(atom) for atom in molecule.GetAtoms()]
    edge_index: list[list[int]] = [[], []]
    bond_features: list[list[int]] = []

    for bond in molecule.GetBonds():
        begin = bond.GetBeginAtomIdx()
        end = bond.GetEndAtomIdx()
        features = _bond_features(bond)
        for source, target in ((begin, end), (end, begin)):
            edge_index[0].append(source)
            edge_index[1].append(target)
            bond_features.append(features)

    expected_atom_feature_count = len(_atom_feature_names())
    if any(len(features) != expected_atom_feature_count for features in atom_features):
        raise RuntimeError(f"Incorrect atom feature width in input row {row_number}")
    return atom_features, edge_index, bond_features


def create_dataset(
    input_path: Path,
    output_path: Path,
    dataset_version: str,
    version_dir: Path,
) -> int:
    """Create CNN/GNN representations for a curated, versioned dataset."""
    validate_version(dataset_version)
    data = pd.read_csv(input_path)
    validate_versioned_unique_molecules(data, dataset_version)
    if output_path.exists():
        raise FileExistsError(
            f"{output_path} already exists. Create a new dataset version to "
            "preserve the existing artifact."
        )
    required_columns = {"canonical_smiles", "pIC50"}
    missing_columns = required_columns.difference(data.columns)
    if missing_columns:
        raise ValueError(f"Input CSV is missing required columns: {sorted(missing_columns)}")
    if len(TARGET_SEQUENCE) != TARGET_RESIDUE_END - TARGET_RESIDUE_START + 1:
        raise RuntimeError("The configured EGFR kinase-domain sequence has an invalid length")

    labels = pd.to_numeric(data["pIC50"], errors="coerce")
    if labels.isna().any() or not all(math.isfinite(value) for value in labels):
        raise ValueError("Every input row must have a finite numeric pIC50 label")

    if {"standard_value", "standard_units"}.issubset(data.columns):
        values = pd.to_numeric(data["standard_value"], errors="coerce")
        units = set(data["standard_units"].dropna().astype(str).str.lower())
        if values.isna().any() or (values <= 0).any() or units != {"nm"}:
            raise ValueError("Expected positive IC50 standard values recorded in nM")
        calculated_pic50 = -((values * 1e-9).map(math.log10))
        if not all(
            math.isclose(actual, expected, rel_tol=0.0, abs_tol=1e-8)
            for actual, expected in zip(labels, calculated_pic50)
        ):
            raise ValueError("The pIC50 column does not match -log10(IC50 in molar units)")
    if "source_standard_values_nM" in data.columns:
        for row_number, (encoded_values, label) in enumerate(
            zip(data["source_standard_values_nM"], labels), start=1
        ):
            try:
                values = json.loads(encoded_values)
            except (TypeError, json.JSONDecodeError) as error:
                raise ValueError(
                    f"Invalid source_standard_values_nM in row {row_number}"
                ) from error
            if not isinstance(values, list) or not values:
                raise ValueError(
                    f"source_standard_values_nM must be a non-empty list in row {row_number}"
                )
            numeric_values = [float(value) for value in values]
            if any(not math.isfinite(value) or value <= 0 for value in numeric_values):
                raise ValueError(
                    f"Source IC50 values must be finite and positive in row {row_number}"
                )
            source_pic50 = [9.0 - math.log10(value) for value in numeric_values]
            if not math.isclose(
                float(label),
                float(pd.Series(source_pic50).median()),
                rel_tol=0.0,
                abs_tol=1e-8,
            ):
                raise ValueError(
                    f"Aggregated pIC50 does not match source measurements in row {row_number}"
                )

    protein_token_ids = [
        AMINO_ACID_TO_ID.get(residue, UNKNOWN_AMINO_ACID_ID)
        for residue in TARGET_SEQUENCE
    ]
    protein_token_ids_json = json.dumps(protein_token_ids, separators=(",", ":"))
    atom_feature_names_json = json.dumps(_atom_feature_names(), separators=(",", ":"))
    prepared_rows = []

    for row_number, smiles in enumerate(data["canonical_smiles"], start=1):
        if not isinstance(smiles, str) or not smiles:
            raise ValueError(f"Missing canonical SMILES in input row {row_number}")
        molecule = Chem.MolFromSmiles(smiles)
        if molecule is None:
            raise ValueError(f"Invalid canonical SMILES in input row {row_number}")

        atom_features, edge_index, bond_features = _molecular_graph(
            molecule, row_number
        )
        prepared_rows.append(
            {
                "target_accession": TARGET_ACCESSION,
                "target_sequence_source": TARGET_SEQUENCE_SOURCE,
                "target_domain": TARGET_DOMAIN,
                "target_residue_start": TARGET_RESIDUE_START,
                "target_residue_end": TARGET_RESIDUE_END,
                "protein_sequence": TARGET_SEQUENCE,
                "cnn_protein_vocabulary": AMINO_ACID_VOCABULARY,
                "cnn_protein_token_ids": protein_token_ids_json,
                "cnn_smiles_tokens": json.dumps(
                    _tokenize_smiles(smiles, row_number), separators=(",", ":")
                ),
                "gnn_atom_feature_names": atom_feature_names_json,
                "gnn_atom_features": json.dumps(atom_features, separators=(",", ":")),
                "gnn_edge_index": json.dumps(edge_index, separators=(",", ":")),
                "gnn_bond_features": json.dumps(bond_features, separators=(",", ":")),
            }
        )

    prepared = pd.concat(
        [data.reset_index(drop=True), pd.DataFrame(prepared_rows)], axis=1
    )
    ensure_new_versioned_artifact(version_dir, output_path, dataset_version)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    prepared.to_csv(output_path, index=False)
    record_versioned_artifact(
        version_dir,
        output_path,
        input_path,
        Path(__file__),
        len(prepared),
        list(prepared.columns),
    )
    print(f"Saved {len(prepared)} rows to {output_path}")
    print(
        f"Target: EGFR {TARGET_DOMAIN}, residues "
        f"{TARGET_RESIDUE_START}-{TARGET_RESIDUE_END} "
        f"({len(TARGET_SEQUENCE)} amino acids)"
    )
    return len(prepared)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prepare a versioned, curated EGFR dataset for CNN and GNN models."
    )
    parser.add_argument("--version", required=True)
    parser.add_argument("--versions-dir", type=Path, default=DEFAULT_VERSIONS_DIR)
    parser.add_argument("--input", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    validate_version(args.version)
    version_dir = args.versions_dir / args.version
    input_path = args.input or version_dir / "EGFR_Kinase_IC50_Curated.csv"
    output_path = args.output or version_dir / "EGFR_Kinase_IC50_CNN_GNN.csv"
    try:
        output_path.resolve().relative_to(version_dir.resolve())
    except ValueError as error:
        raise ValueError(
            "Versioned CNN/GNN output must be written inside its version directory"
        ) from error
    create_dataset(input_path, output_path, args.version, version_dir)


if __name__ == "__main__":
    main()
