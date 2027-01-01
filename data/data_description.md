# EGFR pIC50 Dataset Description

## Purpose

This dataset prepares EGFR inhibitor activity records for regression models that
predict **pIC50** from a ligand representation and the EGFR kinase-domain
sequence. It provides two alternative ligand inputs:

- a tokenized SMILES sequence for a 1D CNN;
- an atom-and-bond graph for a graph neural network (GNN).

Both representations are paired with the same target sequence and pIC50 label.
The counts and flat-file paths below describe the preserved **legacy** prepared
file, [EGFR_Kinase_IC50_CNN_GNN.csv](./legacy/EGFR_Kinase_IC50_CNN_GNN.csv),
generated from
[EGFR_Kinase_IC50_Filtered.csv](./legacy/EGFR_Kinase_IC50_Filtered.csv). New
versioned datasets use the stricter curation workflow in
[README.md](./README.md) and contain one row per standardized desalted
structure.

## Dataset contents

The prepared CSV contains **19,626 assay records** and preserves the 13 columns
from the filtered source, then appends 13 target, sequence, and graph columns.
There are **10,834 unique molecule identifiers**: a molecule can appear more than
once because separate assay measurements are retained as separate records.

The source columns include:

| Column | Meaning |
| --- | --- |
| `assay_chembl_id` | Source assay identifier |
| `molecule_chembl_id` | ChEMBL molecule identifier |
| `canonical_smiles` | Canonical SMILES string used to build ligand inputs |
| `standard_type`, `standard_value`, `standard_units` | Standardized activity type, value, and units |
| `relation`, `standard_relation` | Activity comparison operators |
| `pIC50` | Continuous regression target |

Other source columns are retained for traceability. The generated columns are:

| Column | Contents |
| --- | --- |
| `target_accession` | UniProt accession `P00533` (human EGFR) |
| `target_sequence_source` | UniProt entry and sequence version |
| `target_domain` | `Protein kinase` |
| `target_residue_start`, `target_residue_end` | Inclusive UniProt residue coordinates: 712-979 |
| `protein_sequence` | The 268-amino-acid EGFR kinase-domain sequence |
| `cnn_protein_vocabulary` | Amino-acid token order used by the protein IDs |
| `cnn_protein_token_ids` | JSON array of 268 amino-acid token IDs |
| `cnn_smiles_tokens` | JSON array of tokens from the canonical SMILES |
| `gnn_atom_feature_names` | JSON array naming the atom-feature vector positions |
| `gnn_atom_features` | JSON matrix with one 40-value feature vector per atom |
| `gnn_edge_index` | JSON pair of arrays containing directed, zero-based atom indices |
| `gnn_bond_features` | JSON matrix with one 7-value vector per directed edge |

The target sequence is the reviewed human EGFR sequence, UniProt P00533 sequence
version 2. UniProt annotates residues 712-979 as the protein kinase domain:
[UniProt sequence](https://rest.uniprot.org/uniprotkb/P00533.fasta) and
[UniProt domain annotation](https://rest.uniprot.org/uniprotkb/P00533.json?fields=ft_domain).
That same reference sequence is assigned to every assay row. The CSV does not
include assay-specific EGFR mutations or construct sequences.

## Prediction target: pIC50

The prediction column is `pIC50`, defined as:

```text
pIC50 = -log10(IC50 in mol/L)
```

For IC50 values recorded in nM, the equivalent calculation is:

```text
pIC50 = 9 - log10(IC50 in nM)
```

For example, 41 nM corresponds to pIC50 approximately 7.387. Higher pIC50 means
lower IC50 and therefore greater measured potency; a one-unit increase represents
a tenfold decrease in IC50. pIC50 is a transformed assay measurement, not a
direct binding free energy or a guarantee of in-vivo efficacy.

The source contains IC50 measurements in nM with equality relations (`=`). The
preparation script checks that each pIC50 agrees with the recorded value before
writing the output. Assay-to-assay differences remain in the data; this
preparation does not average repeated measurements or normalize assay protocols.

## Why these data decisions were made

### Kinase-domain sequence

The kinase domain is the target region relevant to kinase inhibitors, so the
sequence is restricted to the annotated EGFR kinase domain rather than the
full-length receptor. The source records identify EGFR but do not provide a
different protein sequence for each assay, so a single documented reference
sequence is used consistently. This choice should be revisited if assay-specific
construct or mutation data become available.

### Legacy assay rows and versioned molecule labels

In the legacy prepared CSV, each measurement remains a separate row to preserve
its assay identifier, conditions as represented in the source, and measured
label. Repeated molecules are not collapsed, so rows are not necessarily
statistically independent. The legacy file lacks metadata required by the
curation checklist and is not considered to have passed that curation.

For versioned releases, the curation pipeline filters the source records,
standardizes and desalts structures, and aggregates repeated measurements by
median pIC50 per canonical desalted structure. Contributing source molecule,
assay, and activity IDs and original IC50 values remain in JSON columns. The
version manifest records the filter counts and hashes; see
[data/README.md](./README.md) for all filter rules and commands.

### CNN tokens and GNN graph

SMILES provides a compact sequence representation for CNNs and a structure from
which RDKit can build a molecular graph. Keeping both inputs in the same row
ensures that the CNN and GNN versions use the same molecule, target sequence, and
label. Graphs and sequences have variable lengths, so their arrays are stored as
JSON strings in the CSV rather than being padded to arbitrary lengths in the
dataset-generation step.

Categorical atom and bond properties have explicit feature positions and
`other` categories. This makes the graph inputs reproducible and lets uncommon
feature values be represented without changing vector width.

## CNN inputs

### Protein sequence

`cnn_protein_vocabulary` is `ACDEFGHIKLMNPQRSTVWY`. The corresponding
`cnn_protein_token_ids` JSON array uses 1-based positions in that string:

- `A` is 1, `C` is 2, and so on through `Y` as 20;
- 0 is reserved for padding;
- 21 is reserved for an unknown amino acid.

The current EGFR sequence has 268 residues and uses the standard amino acids.
The CSV stores its unpadded IDs; the model input pipeline can convert them to
integer tensors or one-hot vectors.

### Drug sequence

`cnn_smiles_tokens` is a JSON array of SMILES tokens. It preserves multi-character
atoms such as `Cl` and `Br`, bracketed atom expressions, ring markers, and bond
symbols as tokens rather than splitting the entire string into individual
characters. Tokenize the training partition to build the model's drug vocabulary,
map tokens to IDs, and pad or batch variable-length sequences in the data loader.

### Typical model flow

1. Parse the two JSON sequence columns.
2. Convert protein IDs and drug tokens to the chosen tensor representation.
3. Pad or batch the variable-length drug sequences; the protein sequence length
   is fixed for this dataset.
4. Encode protein and drug sequences with 1D convolutional layers.
5. Pool the encoded representations, combine them, and regress a scalar pIC50.

Because every record uses the same EGFR sequence, the protein encoder receives
the same sequence for every example. It identifies the prediction context as
EGFR, but cannot learn variation between target proteins from this dataset alone.

## GNN inputs

### Atom features

`gnn_atom_features` is shaped `[number_of_atoms, 40]`. Position meanings are
listed in `gnn_atom_feature_names`. The feature vector contains:

| Feature group | Width | Values represented |
| --- | ---: | --- |
| Atomic number | 10 | C, N, O, F, P, S, Cl, Br, I, other |
| Total degree | 7 | 0-5, other |
| Formal charge | 6 | -2, -1, 0, +1, +2, other |
| Hybridization | 6 | SP, SP2, SP3, SP3D, SP3D2, other |
| Aromaticity | 1 | Aromatic flag |
| Total hydrogens | 6 | 0-4, other |
| Chirality tag | 4 | Unspecified, tetrahedral CW, tetrahedral CCW, other |

These are categorical indicator features represented as integers (0 or 1).

### Edges and bond features

`gnn_edge_index` has shape `[2, number_of_directed_edges]`. Each chemical bond
appears twice, once in each direction, and atom indices are zero-based. The
`gnn_bond_features` rows align with those directed edges and have width 7, in
this order:

1. single bond;
2. double bond;
3. triple bond;
4. aromatic bond;
5. other bond type;
6. conjugated;
7. in ring.

### Typical model flow

1. Parse the three graph JSON columns.
2. Create a graph with atom features as node attributes and `gnn_edge_index` as
   connectivity; attach the matching bond feature to each directed edge.
3. Apply message-passing layers and pool atom embeddings to obtain one ligand
   representation.
4. Combine the ligand representation with an encoding of the EGFR sequence
   (or a learned fixed-target representation) and regress pIC50.

The CSV contains a **molecular ligand graph**, not a 3D protein structure or a
protein-residue graph. A GNN that models protein-ligand structural contacts would
need additional structural data and preprocessing.

## Loading and batching

The sequence and graph fields are JSON encoded. For example:

```python
import json

protein_ids = json.loads(row["cnn_protein_token_ids"])
drug_tokens = json.loads(row["cnn_smiles_tokens"])
atom_features = json.loads(row["gnn_atom_features"])
edge_index = json.loads(row["gnn_edge_index"])
bond_features = json.loads(row["gnn_bond_features"])
```

The decoded arrays are Python lists; convert them to the tensor types required by
the selected framework. Batch graphs with a graph-aware loader, or pad sequences
inside a CNN data loader. The CSV generator does not choose a framework, scale labels, or pad sequences.
It preserves the precomputed `split` column created during curation.

## Validation and modeling cautions

- The preparation script requires valid canonical SMILES and finite pIC50 labels;
  it raises an error rather than emitting a success-shaped row with missing
  molecular features.
- Use the CSV's **precomputed molecule/scaffold-grouped split**, not a random row
split. The same
  molecule can occur in multiple assay rows, and related chemical scaffolds can
  otherwise appear in both training and evaluation sets, inflating performance.
- Build learned token vocabularies and fit any feature scaling on the training
  partition only. Apply the fitted preprocessing to validation and test data.
- Report the split strategy and evaluation metrics. pIC50 prediction metrics
  reflect this dataset's assay records and do not by themselves establish
  performance on other targets, assay protocols, or chemical series.

To generate this input for a new dataset version, first download and curate the
source as described in [data/README.md](./README.md), then run from the
repository root:

```powershell
python .\data\prepare_cnn_gnn_dataset.py --version v2.0.0
```
