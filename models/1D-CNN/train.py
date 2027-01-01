"""Train a 1D CNN pIC50 regressor on tokenized ligand SMILES."""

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


class SmilesCNN(nn.Module):
    def __init__(self, vocabulary_size: int, embedding_size: int = 64) -> None:
        super().__init__()
        self.embedding = nn.Embedding(
            vocabulary_size, embedding_size, padding_idx=0
        )
        self.convolutions = nn.Sequential(
            nn.Conv1d(embedding_size, 128, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.Conv1d(128, 128, kernel_size=5, padding=2),
            nn.ReLU(),
        )
        self.attention = nn.Linear(128, 1, bias=False)
        self.regressor = nn.Sequential(
            nn.Dropout(0.25),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.25),
            nn.Linear(64, 1),
        )

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        predictions, _ = self.forward_with_attention(token_ids)
        return predictions

    def forward_with_attention(
        self, token_ids: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return predictions and token attention weights for later analysis."""
        embedded = self.embedding(token_ids).transpose(1, 2)
        encoded = self.convolutions(embedded).transpose(1, 2)
        valid_positions = token_ids.ne(0)
        scores = self.attention(encoded).squeeze(-1)
        scores = scores.masked_fill(~valid_positions, torch.finfo(scores.dtype).min)
        weights = torch.softmax(scores, dim=1)
        pooled = torch.sum(encoded * weights.unsqueeze(-1), dim=1)
        return self.regressor(pooled).squeeze(-1), weights


def _read_token_rows(data) -> list[list[str]]:
    token_rows: list[list[str]] = []
    for row_number, encoded in enumerate(data["cnn_smiles_tokens"], start=1):
        try:
            tokens = json.loads(encoded)
        except (TypeError, json.JSONDecodeError) as error:
            raise ValueError(f"Invalid cnn_smiles_tokens in row {row_number}") from error
        if not isinstance(tokens, list) or not tokens or not all(
            isinstance(token, str) for token in tokens
        ):
            raise ValueError(
                f"cnn_smiles_tokens must be a non-empty string list in row {row_number}"
            )
        token_rows.append(tokens)
    return token_rows


def _encode(
    token_rows: list[list[str]],
    vocabulary: dict[str, int],
    max_length: int,
) -> np.ndarray:
    encoded = np.zeros((len(token_rows), max_length), dtype=np.int64)
    for row_index, tokens in enumerate(token_rows):
        token_ids = [vocabulary.get(token, 1) for token in tokens[:max_length]]
        encoded[row_index, : len(token_ids)] = token_ids
    return encoded


def _predict(
    model: nn.Module, token_ids: np.ndarray, device: torch.device
) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        return model(torch.from_numpy(token_ids).to(device)).cpu().numpy()


def _token_importance(
    model: SmilesCNN,
    token_ids: np.ndarray,
    vocabulary: dict[str, int],
    batch_size: int,
    device: torch.device,
) -> list[tuple[str, float]]:
    model.eval()
    embedding_outputs = []
    token_totals = torch.zeros(len(vocabulary), device=device)
    token_counts = torch.zeros(len(vocabulary), device=device)

    def capture_embedding(_module, _inputs, output) -> None:
        embedding_outputs.append(output)

    hook = model.embedding.register_forward_hook(capture_embedding)
    try:
        with torch.enable_grad():
            for start in range(0, len(token_ids), batch_size):
                batch = torch.from_numpy(token_ids[start : start + batch_size]).to(
                    device
                )
                embedding_outputs.clear()
                predictions = model(batch)
                embedded = embedding_outputs[0]
                gradients = torch.autograd.grad(predictions.sum(), embedded)[0]
                attributions = (
                    embedded.detach() * gradients.detach()
                ).abs().sum(dim=-1)
                valid_tokens = batch.ne(0)
                token_indices = batch[valid_tokens]
                token_totals.index_add_(
                    0, token_indices, attributions[valid_tokens]
                )
                token_counts.index_add_(
                    0, token_indices, torch.ones_like(token_indices, dtype=torch.float)
                )
    finally:
        hook.remove()

    scores = []
    for token, token_id in vocabulary.items():
        count = float(token_counts[token_id].item())
        if count:
            scores.append(
                (
                    f"SMILES token {token}",
                    float(token_totals[token_id].item() / count),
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
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    args = parser.parse_args()
    if (
        args.epochs < 1
        or args.batch_size < 1
        or args.patience < 1
        or args.max_length < 1
    ):
        parser.error("Epochs, batch size, patience, and max length must be positive")

    data = load_data(args.data, {"cnn_smiles_tokens"})
    dataset_info = dataset_metadata(data, args.data)
    token_rows = _read_token_rows(data)
    splits, manifest = load_dataset_splits(data)
    training_tokens = {
        token
        for index in splits["train"]
        for token in token_rows[index]
    }
    vocabulary = {"<PAD>": 0, "<UNK>": 1}
    vocabulary.update(
        {token: index + 2 for index, token in enumerate(sorted(training_tokens))}
    )
    max_length = min(
        args.max_length,
        max(len(token_rows[index]) for index in splits["train"]),
    )
    token_ids = _encode(token_rows, vocabulary, max_length)
    labels = data["pIC50"].to_numpy(dtype=np.float32)
    train_indices = splits["train"]
    validation_indices = splits["validation"]
    x_train = token_ids[train_indices]
    y_train = labels[train_indices]

    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SmilesCNN(len(vocabulary)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    loss_function = nn.MSELoss()
    loader = DataLoader(
        TensorDataset(torch.from_numpy(x_train), torch.from_numpy(y_train)),
        batch_size=args.batch_size,
        shuffle=True,
    )

    best_loss = float("inf")
    best_state = None
    epochs_without_improvement = 0
    for epoch in range(args.epochs):
        model.train()
        train_loss_total = 0.0
        train_example_count = 0
        for batch_tokens, batch_labels in loader:
            batch_tokens = batch_tokens.to(device)
            batch_labels = batch_labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_function(model(batch_tokens), batch_labels)
            loss.backward()
            optimizer.step()
            train_loss_total += loss.item() * len(batch_labels)
            train_example_count += len(batch_labels)

        validation_predictions = _predict(model, token_ids[validation_indices], device)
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
        _predict(model, token_ids[validation_indices], device),
    )
    test_metrics = regression_metrics(
        labels[splits["test"]], _predict(model, token_ids[splits["test"]], device)
    )
    feature_scores = _token_importance(
        model,
        token_ids[validation_indices],
        vocabulary,
        args.batch_size,
        device,
    )

    artifact_name = "smiles_cnn.pt"
    run_id, run_artifact_dir = create_versioned_artifact_dir(
        args.output_dir, dataset_info["version"]
    )
    artifact_path = run_artifact_dir / artifact_name
    artifact_reference = artifact_path.relative_to(args.output_dir).as_posix()
    torch.save(
        {
            "state_dict": model.state_dict(),
            "dataset": dataset_info,
            "vocabulary": vocabulary,
            "max_length": max_length,
            "embedding_size": 64,
        },
        artifact_path,
    )
    feature_importance, feature_importance_chart_path = (
        save_feature_importance_artifacts(
            run_artifact_dir,
            "1D-CNN",
            dataset_info["version"],
            run_id,
            feature_scores,
            "embedding_gradient_times_input",
            "Mean absolute gradient-times-embedding attribution",
        )
    )
    write_run_metrics(
        args.output_dir,
        "1D-CNN",
        manifest,
        validation_metrics,
        test_metrics,
        artifact_reference,
        architecture=describe_model_architecture(
            model,
            {
                "smiles_vocabulary_size": len(vocabulary),
                "max_sequence_length": max_length,
                "padding_id": 0,
                "unknown_id": 1,
                "forward_flow": [
                    "token embedding",
                    "two Conv1d/ReLU layers",
                    "learned attention and softmax pooling",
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
                "features": feature_importance,
            }
        },
    )
    print(f"Test metrics: {test_metrics}")
    print(f"Saved artifacts to {run_artifact_dir} (device: {device})")


if __name__ == "__main__":
    main()
