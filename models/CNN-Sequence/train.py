"""Train a dual-sequence CNN on ligand SMILES and the EGFR protein sequence."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.common import (  # noqa: E402
    REPOSITORY_ROOT,
    create_versioned_artifact_dir,
    describe_model_architecture,
    dataset_metadata,
    load_data,
    load_dataset_splits,
    regression_metrics,
    save_feature_importance_artifacts,
    write_run_metrics,
)


class SequenceEncoder(nn.Module):
    def __init__(
        self, vocabulary_size: int, embedding_size: int = 64, hidden_size: int = 128
    ) -> None:
        super().__init__()
        self.embedding = nn.Embedding(
            vocabulary_size, embedding_size, padding_idx=0
        )
        self.convolutions = nn.Sequential(
            nn.Conv1d(embedding_size, hidden_size, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.Conv1d(hidden_size, hidden_size, kernel_size=5, padding=2),
            nn.ReLU(),
        )
        self.attention = nn.Linear(hidden_size, 1, bias=False)

    def forward_with_attention(
        self, token_ids: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        embedded = self.embedding(token_ids).transpose(1, 2)
        encoded = self.convolutions(embedded).transpose(1, 2)
        valid_positions = token_ids.ne(0)
        scores = self.attention(encoded).squeeze(-1)
        scores = scores.masked_fill(~valid_positions, torch.finfo(scores.dtype).min)
        weights = torch.softmax(scores, dim=1)
        pooled = torch.sum(encoded * weights.unsqueeze(-1), dim=1)
        return pooled, weights


class DualSequenceCNN(nn.Module):
    def __init__(
        self,
        smiles_vocabulary_size: int,
        protein_vocabulary_size: int,
        embedding_size: int = 64,
        hidden_size: int = 128,
    ) -> None:
        super().__init__()
        self.smiles_encoder = SequenceEncoder(
            smiles_vocabulary_size, embedding_size, hidden_size
        )
        self.protein_encoder = SequenceEncoder(
            protein_vocabulary_size, embedding_size, hidden_size
        )
        self.regressor = nn.Sequential(
            nn.Dropout(0.25),
            nn.Linear(hidden_size * 2, hidden_size),
            nn.ReLU(),
            nn.Dropout(0.25),
            nn.Linear(hidden_size, 1),
        )

    def forward_with_attention(
        self, smiles_ids: torch.Tensor, protein_ids: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        smiles_embedding, smiles_attention = (
            self.smiles_encoder.forward_with_attention(smiles_ids)
        )
        protein_embedding, protein_attention = (
            self.protein_encoder.forward_with_attention(protein_ids)
        )
        combined = torch.cat((smiles_embedding, protein_embedding), dim=1)
        predictions = self.regressor(combined).squeeze(-1)
        return predictions, smiles_attention, protein_attention

    def forward(
        self, smiles_ids: torch.Tensor, protein_ids: torch.Tensor
    ) -> torch.Tensor:
        predictions, _, _ = self.forward_with_attention(smiles_ids, protein_ids)
        return predictions


def _read_sequences(data) -> tuple[list[list[str]], list[list[int]], str]:
    smiles_sequences: list[list[str]] = []
    protein_sequences: list[list[int]] = []
    for row_number, (smiles_json, protein_json) in enumerate(
        zip(data["cnn_smiles_tokens"], data["cnn_protein_token_ids"]), start=1
    ):
        try:
            smiles = json.loads(smiles_json)
            protein = json.loads(protein_json)
        except (TypeError, json.JSONDecodeError) as error:
            raise ValueError(f"Invalid sequence JSON in row {row_number}") from error
        if not isinstance(smiles, list) or not smiles or not all(
            isinstance(token, str) for token in smiles
        ):
            raise ValueError(
                f"cnn_smiles_tokens must be a non-empty string list in row {row_number}"
            )
        if not isinstance(protein, list) or not protein or not all(
            isinstance(token_id, int) and not isinstance(token_id, bool)
            for token_id in protein
        ):
            raise ValueError(
                "cnn_protein_token_ids must be a non-empty integer list "
                f"in row {row_number}"
            )
        smiles_sequences.append(smiles)
        protein_sequences.append(protein)

    vocabularies = data["cnn_protein_vocabulary"].dropna().astype(str).unique()
    if len(vocabularies) != 1:
        raise ValueError("Expected exactly one cnn_protein_vocabulary in the dataset")
    protein_vocabulary = vocabularies[0]
    largest_protein_id = len(protein_vocabulary) + 1
    if any(
        token_id < 0 or token_id > largest_protein_id
        for sequence in protein_sequences
        for token_id in sequence
    ):
        raise ValueError("Protein token ID falls outside the declared vocabulary")
    return smiles_sequences, protein_sequences, protein_vocabulary


def _encode(
    sequences: list[list[int]], vocabulary_size: int, max_length: int
) -> np.ndarray:
    encoded = np.zeros((len(sequences), max_length), dtype=np.int64)
    for row_index, sequence in enumerate(sequences):
        if any(token_id < 0 or token_id >= vocabulary_size for token_id in sequence):
            raise ValueError(f"Token ID outside model vocabulary in row {row_index + 1}")
        token_ids = sequence[:max_length]
        encoded[row_index, : len(token_ids)] = token_ids
    return encoded


def _encode_smiles(
    sequences: list[list[str]],
    vocabulary: dict[str, int],
    max_length: int,
) -> np.ndarray:
    encoded = np.zeros((len(sequences), max_length), dtype=np.int64)
    for row_index, sequence in enumerate(sequences):
        token_ids = [vocabulary.get(token, 1) for token in sequence[:max_length]]
        encoded[row_index, : len(token_ids)] = token_ids
    return encoded


def _predict(
    model: nn.Module,
    smiles_ids: np.ndarray,
    protein_ids: np.ndarray,
    indices: np.ndarray,
    batch_size: int,
    device: torch.device,
) -> np.ndarray:
    model.eval()
    predictions = []
    with torch.no_grad():
        for start in range(0, len(indices), batch_size):
            batch_indices = indices[start : start + batch_size]
            smiles_batch = torch.from_numpy(smiles_ids[batch_indices]).to(device)
            protein_batch = torch.from_numpy(protein_ids[batch_indices]).to(device)
            predictions.append(model(smiles_batch, protein_batch).cpu().numpy())
    return np.concatenate(predictions)


def _sequence_importance(
    model: DualSequenceCNN,
    smiles_ids: np.ndarray,
    protein_ids: np.ndarray,
    indices: np.ndarray,
    smiles_vocabulary: dict[str, int],
    protein_vocabulary: str,
    batch_size: int,
    device: torch.device,
) -> list[tuple[str, float]]:
    model.eval()
    smiles_embeddings = []
    protein_embeddings = []
    smiles_totals = torch.zeros(len(smiles_vocabulary), device=device)
    smiles_counts = torch.zeros(len(smiles_vocabulary), device=device)
    protein_totals = torch.zeros(protein_ids.shape[1], device=device)
    protein_counts = torch.zeros(protein_ids.shape[1], device=device)

    def capture_smiles(_module, _inputs, output) -> None:
        smiles_embeddings.append(output)

    def capture_protein(_module, _inputs, output) -> None:
        protein_embeddings.append(output)

    smiles_hook = model.smiles_encoder.embedding.register_forward_hook(
        capture_smiles
    )
    protein_hook = model.protein_encoder.embedding.register_forward_hook(
        capture_protein
    )
    try:
        with torch.enable_grad():
            for start in range(0, len(indices), batch_size):
                batch_indices = indices[start : start + batch_size]
                smiles_batch = torch.from_numpy(smiles_ids[batch_indices]).to(device)
                protein_batch = torch.from_numpy(protein_ids[batch_indices]).to(device)
                smiles_embeddings.clear()
                protein_embeddings.clear()
                predictions = model(smiles_batch, protein_batch)
                smiles_embedded = smiles_embeddings[0]
                protein_embedded = protein_embeddings[0]
                smiles_gradient, protein_gradient = torch.autograd.grad(
                    predictions.sum(), (smiles_embedded, protein_embedded)
                )
                smiles_attributions = (
                    smiles_embedded.detach() * smiles_gradient.detach()
                ).abs().sum(dim=-1)
                protein_attributions = (
                    protein_embedded.detach() * protein_gradient.detach()
                ).abs().sum(dim=-1)
                valid_smiles = smiles_batch.ne(0)
                smile_token_indices = smiles_batch[valid_smiles]
                smiles_totals.index_add_(
                    0, smile_token_indices, smiles_attributions[valid_smiles]
                )
                smiles_counts.index_add_(
                    0,
                    smile_token_indices,
                    torch.ones_like(smile_token_indices, dtype=torch.float),
                )
                valid_protein = protein_batch.ne(0)
                protein_totals += (
                    protein_attributions * valid_protein
                ).sum(dim=0)
                protein_counts += valid_protein.sum(dim=0)
    finally:
        smiles_hook.remove()
        protein_hook.remove()

    scores = []
    for token, token_id in smiles_vocabulary.items():
        count = float(smiles_counts[token_id].item())
        if count:
            scores.append(
                (
                    f"SMILES token {token}",
                    float(smiles_totals[token_id].item() / count),
                )
            )
    for position, token_id in enumerate(protein_ids[indices[0]]):
        count = float(protein_counts[position].item())
        if not count:
            continue
        residue = (
            protein_vocabulary[token_id - 1]
            if 1 <= token_id <= len(protein_vocabulary)
            else "<UNK>"
        )
        scores.append(
            (
                f"EGFR residue {residue} at position {712 + position}",
                float(protein_totals[position].item() / count),
            )
        )
    return scores


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data",
        type=Path,
        default=REPOSITORY_ROOT
        / "data"
        / "versions"
        / "v1.0.0"
        / "EGFR_Kinase_IC50_CNN_GNN.csv",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "artifacts",
    )
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--max-smiles-length", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    args = parser.parse_args()
    if (
        args.epochs < 1
        or args.batch_size < 1
        or args.patience < 1
        or args.max_smiles_length < 1
    ):
        parser.error("Epochs, batch size, patience, and sequence length must be positive")
    if args.learning_rate <= 0:
        parser.error("--learning-rate must be positive")

    data = load_data(
        args.data,
        {
            "cnn_smiles_tokens",
            "cnn_protein_token_ids",
            "cnn_protein_vocabulary",
        },
    )
    dataset_info = dataset_metadata(data, args.data)
    smiles_sequences, protein_sequences, protein_vocabulary = _read_sequences(data)
    splits, manifest = load_dataset_splits(data)
    training_tokens = {
        token
        for index in splits["train"]
        for token in smiles_sequences[index]
    }
    smiles_vocabulary = {"<PAD>": 0, "<UNK>": 1}
    smiles_vocabulary.update(
        {token: index + 2 for index, token in enumerate(sorted(training_tokens))}
    )

    max_smiles_length = min(
        args.max_smiles_length,
        max(len(smiles_sequences[index]) for index in splits["train"]),
    )
    max_protein_length = max(len(sequence) for sequence in protein_sequences)
    smiles_ids = _encode_smiles(
        smiles_sequences, smiles_vocabulary, max_smiles_length
    )
    protein_ids = _encode(
        protein_sequences, len(protein_vocabulary) + 2, max_protein_length
    )
    labels = data["pIC50"].to_numpy(dtype=np.float32)
    train_indices = splits["train"]
    validation_indices = splits["validation"]
    training_data = TensorDataset(
        torch.from_numpy(smiles_ids[train_indices]),
        torch.from_numpy(protein_ids[train_indices]),
        torch.from_numpy(labels[train_indices]),
    )
    generator = torch.Generator().manual_seed(42)
    loader = DataLoader(
        training_data,
        batch_size=args.batch_size,
        shuffle=True,
        generator=generator,
    )

    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = DualSequenceCNN(
        len(smiles_vocabulary), len(protein_vocabulary) + 2
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    loss_function = nn.MSELoss()

    best_loss = float("inf")
    best_state = None
    epochs_without_improvement = 0
    for epoch in range(args.epochs):
        model.train()
        train_loss_total = 0.0
        train_example_count = 0
        for batch_smiles, batch_protein, batch_labels in loader:
            batch_smiles = batch_smiles.to(device)
            batch_protein = batch_protein.to(device)
            batch_labels = batch_labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_function(model(batch_smiles, batch_protein), batch_labels)
            loss.backward()
            optimizer.step()
            train_loss_total += loss.item() * len(batch_labels)
            train_example_count += len(batch_labels)

        validation_predictions = _predict(
            model,
            smiles_ids,
            protein_ids,
            validation_indices,
            args.batch_size,
            device,
        )
        validation_loss = float(
            np.mean((labels[validation_indices] - validation_predictions) ** 2)
        )
        train_loss = train_loss_total / train_example_count
        print(
            f"epoch={epoch + 1} train_loss={train_loss:.4f} "
            f"validation_rmse={validation_loss ** 0.5:.4f}"
        )
        if validation_loss < best_loss:
            best_loss = validation_loss
            best_state = {
                name: tensor.detach().cpu().clone()
                for name, tensor in model.state_dict().items()
            }
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= args.patience:
                break

    if best_state is None:
        raise RuntimeError("Training did not produce a validation checkpoint")
    model.load_state_dict(best_state)
    validation_metrics = regression_metrics(
        labels[validation_indices],
        _predict(
            model,
            smiles_ids,
            protein_ids,
            validation_indices,
            args.batch_size,
            device,
        ),
    )
    test_metrics = regression_metrics(
        labels[splits["test"]],
        _predict(
            model,
            smiles_ids,
            protein_ids,
            splits["test"],
            args.batch_size,
            device,
        ),
    )
    feature_scores = _sequence_importance(
        model,
        smiles_ids,
        protein_ids,
        validation_indices,
        smiles_vocabulary,
        protein_vocabulary,
        args.batch_size,
        device,
    )

    artifact_name = "dual_sequence_cnn.pt"
    run_id, run_artifact_dir = create_versioned_artifact_dir(
        args.output_dir, dataset_info["version"]
    )
    artifact_path = run_artifact_dir / artifact_name
    artifact_reference = artifact_path.relative_to(args.output_dir).as_posix()
    torch.save(
        {
            "state_dict": model.state_dict(),
            "dataset": dataset_info,
            "smiles_vocabulary": smiles_vocabulary,
            "protein_vocabulary": protein_vocabulary,
            "max_smiles_length": max_smiles_length,
            "max_protein_length": max_protein_length,
            "embedding_size": 64,
            "hidden_size": 128,
        },
        artifact_path,
    )
    feature_importance, feature_importance_chart_path = (
        save_feature_importance_artifacts(
            run_artifact_dir,
            "CNN-Sequence",
            dataset_info["version"],
            run_id,
            feature_scores,
            "embedding_gradient_times_input",
            "Mean absolute gradient-times-embedding attribution",
            "EGFR residue scores describe the fixed target context.",
        )
    )
    write_run_metrics(
        args.output_dir,
        "CNN-Sequence",
        manifest,
        validation_metrics,
        test_metrics,
        artifact_reference,
        architecture=describe_model_architecture(
            model,
            {
                "smiles_vocabulary_size": len(smiles_vocabulary),
                "protein_vocabulary_size": len(protein_vocabulary) + 2,
                "smiles_sequence_length": max_smiles_length,
                "protein_sequence_length": max_protein_length,
                "padding_id": 0,
                "smiles_unknown_id": 1,
                "protein_unknown_id": len(protein_vocabulary) + 1,
                "forward_flow": [
                    "parallel SMILES and protein token encoders",
                    "two Conv1d/ReLU layers per encoder",
                    "separate learned attention pooling",
                    "concatenation",
                    "regression MLP",
                ],
            },
            source_file=Path(__file__),
        ),
        training_config={
            "optimizer": "AdamW",
            "learning_rate": args.learning_rate,
            "loss": "MSELoss",
            "max_epochs": args.epochs,
            "early_stopping_patience": args.patience,
            "batch_size": args.batch_size,
            "seed": 42,
            "device": str(device),
        },
        dataset=dataset_info,
        run_id=run_id,
        additional_artifacts=[
            feature_importance_chart_path.relative_to(args.output_dir).as_posix()
        ],
        artifact_manifest_metadata={
            "feature_importance": {
                "method": "embedding_gradient_times_input",
                "score_label": (
                    "Mean absolute gradient-times-embedding attribution on "
                    "validation data"
                ),
                "note": "EGFR residue scores describe the fixed target context; the protein sequence is constant across this dataset.",
                "features": feature_importance,
            }
        },
    )
    print(f"Test metrics: {test_metrics}")
    print(f"Saved artifacts to {run_artifact_dir} (device: {device})")


if __name__ == "__main__":
    main()
