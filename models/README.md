# EGFR pIC50 model training

Each model folder contains a `train.py` entry point. If the prepared legacy
v1.0.0 files are not present, create them with
`python .\data\prepare_legacy_v1.py`. New curated data are v2.0.0 onward; see
[data/README.md](../data/README.md). Run commands from the repository root:

```powershell
python .\models\1D-CNN\train.py
python .\models\CNN-Sequence\train.py
python .\models\GNN-Attention\train.py
python .\models\FFN-Bio\train.py
python .\models\RandomForest-Bio\train.py
python .\models\XGBoost-Bio\train.py
python .\models\Mean-Baseline\train.py
```

By default, the sequence CNN and attention GNN use
`data/versions/v1.0.0/EGFR_Kinase_IC50_CNN_GNN.csv`. The FFN, random forest, and
XGBoost use `data/versions/v1.0.0/EGFR_Kinase_IC50_Features.csv`. Override the
input version with `--data` and the output directory with `--output-dir`.

The sequence CNN uses ligand SMILES tokens; the protein sequence is not an
input because it is identical in every row (all records are EGFR). The
attention GNN uses atom and bond graph columns. The CNN applies learned
attention pooling over encoded SMILES positions; the GNN uses bond-aware
multi-head attention between neighboring atoms. Both architectures expose
attention weights for later inspection, but this training workflow does not
export attention-map visualizations.

The separate `CNN-Sequence` trainer consumes both ligand SMILES tokens and the
EGFR protein sequence tokens. The protein sequence is constant across these
records, so its branch represents the fixed target context and cannot explain
differences between compounds on its own.

Every new training run writes all model files beneath
`artifacts/<dataset-version>/<run-id>/`. This includes PyTorch `.pt` files and
associated preprocessing artifacts such as XGBoost's feature-column list. Each
run directory has a `manifest.json` with the dataset lineage and checksums for
every file; `metrics.json` and append-only history remain in the artifact root
and point to those versioned paths. Existing flat artifact files are retained
as historical outputs and are not overwritten.

Each newly trained model records up to 50 ranked input features in its run
manifest and saves a top-20 chart beside the model. The methods follow each
model's inputs: XGBoost uses split gain, random forest uses impurity importance,
and FFN, sequence CNN, and GNN use gradient-times-input attribution. Sequence
rankings are token-based; the dual-sequence CNN also reports EGFR residue
positions, whose scores describe the fixed target context. GNN rankings name
atom and bond input channels. The mean baseline has no molecular inputs and
records an empty ranking with a chart stating that no features are used.
Importance scores are model-specific and are not directly comparable or causal
attributions.
Chart generation requires Matplotlib (`python -m pip install matplotlib`).

Each report records the full
module/layer tree (including dimensions, activations, dropout, attention, and
parameter counts where applicable), input schema, training configuration, and
trainer source SHA-256. Every completed run is also saved as a separate JSON
record in `artifacts/history/`, so later architecture changes do not overwrite
prior run metadata. New reports, checkpoints, and model artifacts include the
dataset version, exact input-file SHA-256, row/molecule counts, and manifest
checksum. Versioned input hashes are verified against the dataset manifest.
The v1 preparation writes copies under `data/versions/v1.0.0/` and leaves the
original CSVs in `data/legacy/` unchanged. The copies are labeled v1.0.0 and
record their source checksums.

## Evaluation split

The dataset-creation pipeline assigns the same deterministic, nominal 70/15/15
Murcko-scaffold-grouped split to each model-ready CSV. A whole scaffold belongs
to exactly one partition, so rows with the same scaffold or molecule cannot
cross splits. Trainers validate and consume the stored `split` column and do
not resample it. Token vocabularies and feature scaling are fit on training
data only. Validation metrics are for model selection; test metrics are the
held-out estimate. Metrics reported are RMSE, MAE, and R2 on pIC50. The
epoch-based neural trainers print per-epoch training MSE (`train_loss`)
alongside validation RMSE. The tree models do not use epochs.

The mean baseline predicts the average pIC50 from the training partition for
every row and ignores molecular features. It uses the same stored split and
metrics/artifact reporting as the other trainers.

The legacy flat dataset had 19,626 assay records, 10,834 molecule IDs, and
2,042 assays. 4,049 molecules appeared in multiple assays, including one
molecule appearing in 262 assays. A row-random or assay-only holdout can
therefore put measurements of the same molecule in both training and
evaluation. Scaffold holdout is the primary choice for estimating performance
on new chemical series. Assay holdout would be a useful *separate* evaluation
if the intended deployment is transfer to unseen assay protocols; it answers a
different question, may be unstable because most assays have very few rows, and
by itself does not ensure novel molecules. Versioned curated datasets
aggregate repeats by median pIC50 per standardized desalted structure.
