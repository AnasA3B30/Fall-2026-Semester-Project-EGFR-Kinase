# EGFR pIC50 model training

Each model folder contains a `train.py` entry point. Run commands from the
repository root:

```powershell
python .\models\1D-CNN\train.py
python .\models\CNN-Sequence\train.py
python .\models\GNN-Attention\train.py
python .\models\FFN-Bio\train.py
python .\models\RandomForest-Bio\train.py
python .\models\XGBoost-Bio\train.py
```

The sequence CNN uses ligand SMILES tokens from
`data/EGFR_Kinase_IC50_CNN_GNN.csv`. The protein sequence is not an input feature
because it is identical in every row (all records are EGFR). The FFN, random
forest, and XGBoost scripts use `data/EGFR_Kinase_IC50_Features.csv`; generate
that file from the filtered source with `python .\data\dataset_creation.py`.
The attention GNN uses the atom and bond graph columns in
`data/EGFR_Kinase_IC50_CNN_GNN.csv`. The CNN applies learned attention pooling
over encoded SMILES positions; the GNN uses bond-aware multi-head attention
between neighboring atoms. Both architectures expose attention weights for
later inspection, but this training workflow does not yet export attention-map
visualizations.
The separate `CNN-Sequence` trainer consumes both the ligand SMILES tokens and
the EGFR protein sequence tokens from that same CSV. The protein sequence is
constant across these records, so its branch represents the fixed target context
and cannot explain differences between compounds on its own.
Every script writes its model artifact and `metrics.json` under its model
folder's `artifacts` directory by default. Override input and output locations
with `--data` and `--output-dir`. Each report records the full module/layer
tree (including dimensions, activations, dropout, attention, and parameter
counts where applicable), input schema, training configuration, and trainer
source SHA-256. Every completed run is also saved as a separate JSON record in
`artifacts/history/`, so later architecture changes do not overwrite prior
run metadata. Existing model reports are annotated from their saved artifacts;
their reconstruction provenance is included because their original training
code hash was not recorded.

## Evaluation split

All scripts use the same deterministic 70/15/15 row-targeted
Murcko-scaffold-grouped train/validation/test partition. A whole scaffold
belongs to exactly one partition, so rows with the same Murcko scaffold or
molecule cannot cross the split. Token vocabularies and feature scaling are
fit on training data only. Validation metrics are for model selection; test
metrics are the held-out estimate. Metrics reported are RMSE, MAE, and R2 on
pIC50. The epoch-based neural trainers print per-epoch training MSE (`train_loss`)
alongside validation RMSE. The tree models do not use epochs.

The dataset has 19,626 assay records, 10,834 molecule IDs, and 2,042 assays.
4,049 molecules appear in multiple assays, including one molecule appearing in
262 assays. A row-random or assay-only holdout can therefore put measurements of
the same molecule in both training and evaluation. Scaffold holdout is the
primary choice for estimating performance on new chemical series. Assay holdout
would be a useful *separate* evaluation if the intended deployment is transfer
to unseen assay protocols; it answers a different question, may be unstable
because most assays have very few rows, and by itself does not ensure novel
molecules.
