explore.ipynb was used to explore the possibility of visualizing the 3D structures of drug molecules for a dashboard

exploratory_data_analysis.ipynb was used to prepare and filter downloaded dataset

`prepare_cnn_gnn_dataset.py` creates `EGFR_Kinase_IC50_CNN_GNN.csv`. It retains one
record per source assay measurement and the existing `pIC50` label, which is
`-log10(IC50 in molar units)`. The CSV includes EGFR (UniProt P00533) kinase-domain
sequence data for CNN inputs, tokenized SMILES, and JSON-serialized atom/bond graph
features for GNN inputs. Graph atom feature order is specified in the
`gnn_atom_feature_names` column; `gnn_edge_index` stores both directions for each
bond. Bond features are ordered as single, double, triple, aromatic, other,
conjugated, and in-ring. Sequence IDs use the `cnn_protein_vocabulary` column,
with 1-based IDs, 0 reserved for padding, and 21 for unknown amino acids.

Run from the repository root with:

```powershell
python .\data\prepare_cnn_gnn_dataset.py
```

The EGFR sequence is UniProt P00533 sequence version 2, protein kinase domain
residues 712-979. The script validates that source pIC50 values match the recorded
IC50 values in nM. Split train/validation/test data by molecular scaffold rather
than by row to reduce leakage from repeated compounds. The model training
scripts use a deterministic scaffold-held-out partition; see
[models/README.md](../models/README.md) for run commands and the assay-versus-
molecule split rationale.

