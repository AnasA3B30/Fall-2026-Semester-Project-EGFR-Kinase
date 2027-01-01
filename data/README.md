# Versioned EGFR activity data

The original flat CSV files are preserved unchanged under `data/legacy/`.
Those legacy prepared data are dataset **v1.0.0**; the v1 preparation step
creates versioned copies with precomputed scaffold splits. Newly downloaded
and curated data start at **v2.0.0**. Versions are immutable, and CSVs record
both `dataset_version` and `split` so every model consumes the same stored
partition assignments. Git LFS handles tracked CSVs under `data/`; storage and
bandwidth quotas apply.

## Create a dataset version

To prepare the preserved legacy data as v1, run once from the repository root:

```powershell
python .\data\prepare_legacy_v1.py
```

For new data, choose a new raw snapshot ID and dataset version for each release.
The first newly curated release is v2.0.0; an existing version is never
overwritten:

```powershell
python .\data\download_data.py --version raw-snapshot-1
python .\data\curate_dataset.py --input .\data\raw_versions\raw-snapshot-1\EGFR_Kinase_IC50_Raw.csv --version v2.0.0
python .\data\dataset_creation.py --version v2.0.0
python .\data\prepare_cnn_gnn_dataset.py --version v2.0.0
```

The downloaded snapshot is stored in
`data/raw_versions/<raw-version>/`. Curated data and derived files are stored
in `data/versions/<dataset-version>/`:

- `EGFR_Kinase_IC50_Curated.csv`: one row per standardized desalted structure;
- `EGFR_Kinase_IC50_Features.csv`: descriptors and Morgan fingerprints for
  FFN, random forest, and XGBoost;
- `EGFR_Kinase_IC50_CNN_GNN.csv`: tokenized SMILES and molecular graphs for
  CNN and GNN models;
- `manifest.json`: source/version lineage, curation counts, software versions,
  split counts, and SHA-256 checksums for every generated artifact.

The curated CSV is partitioned once after repeated measurements have been
aggregated to one row per desalted structure. Murcko scaffold groups are kept
whole across deterministic train/validation/test partitions (nominally
70/15/15). Feature and CNN/GNN generation preserves the `split` column. The
legacy v1 preparation uses the same assignment for both model-ready CSVs.

The raw download requests assay descriptions, assay types, assay variant
mutations, ChEMBL potential-duplicate flags, standardized activity values, and
molecule identifiers. Curation stops with an error if required metadata is
missing rather than interpreting unknown values as passing a filter.

## Curation rules

The curation manifest records input, retained, and excluded record counts for
each step. It applies the following rules:

1. Exclude assays whose description names a mutant, variant, or mutation.
2. Require non-empty molecule and assay ChEMBL identifiers.
3. Keep assay type `B` only.
4. Exclude ChEMBL potential duplicates and records with an assay variant
   mutation.
5. Require exact (`=`) IC50 measurements in nM with positive values.
6. Cleanup, desalt, and uncharge structures with RDKit; retain valid
   canonical isomeric SMILES containing carbon.
7. Calculate pIC50 and retain strict `3 < pIC50 < 12`.
8. Require a non-empty Bemis-Murcko scaffold.
9. Deduplicate by the standardized desalted structure and use the **median
   pIC50** for repeated measurements of that structure.

The curated record retains the contributing molecule IDs, assay IDs, activity
IDs, assay descriptions, original IC50 values, measurement count, and pIC50
range as JSON fields. Thus each model row represents one unique standardized
structure without discarding measurement provenance.

## Reproducibility and training

Never edit a generated version in place. If source data or curation changes,
create a new raw snapshot and dataset version. Feature and CNN/GNN generation
refuse to overwrite existing files in a version directory. Model metrics,
append-only run history, and saved model artifacts record the dataset version,
input-file SHA-256, row and unique-molecule counts, and manifest checksum.
Historical runs created before split/version metadata remain labeled
`legacy-unversioned`; new runs using the prepared v1.0.0 CSVs record v1.0.0
and their exact input checksums.

Training scripts default to the v1.0.0 model-ready CSVs. Use `--data` to
select another dataset version explicitly. Training validates and consumes the
CSV's stored split labels; it never creates or resamples a split. Scaffold
holdout is the primary estimate for generalization to new chemical series.
Assay holdout is a separate protocol-transfer question and should be created
before cross-assay aggregation if that deployment scenario is needed; see
[models/README.md](../models/README.md) for the split rationale and commands.

The prepared sequence/graph columns and their feature ordering are described in
[data_description.md](./data_description.md).
