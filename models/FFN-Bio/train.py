"""Train a feed-forward pIC50 regressor on descriptors and Morgan fingerprints."""

import argparse
from pathlib import Path
import sys

import numpy as np
import torch
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.common import (  # noqa: E402
    FEATURE_COLUMNS,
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


class FeedForwardRegressor(nn.Module):
    def __init__(self, input_size: int, dropout: float) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(input_size, 512),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(512, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 1),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.layers(features).squeeze(-1)


def _feature_columns(data) -> list[str]:
    fingerprint_columns = sorted(
        (column for column in data.columns if column.startswith("Morgan_")),
        key=lambda column: int(column.removeprefix("Morgan_")),
    )
    if not fingerprint_columns:
        raise ValueError("No Morgan fingerprint columns were found")
    return FEATURE_COLUMNS + fingerprint_columns


def _predict(
    model: nn.Module, features: np.ndarray, device: torch.device
) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        tensor = torch.from_numpy(features).to(device)
        return model(tensor).cpu().numpy()


def _feature_importance(
    model: nn.Module,
    features: np.ndarray,
    feature_columns: list[str],
    batch_size: int,
    device: torch.device,
) -> list[tuple[str, float]]:
    model.eval()
    totals = np.zeros(len(feature_columns), dtype=np.float64)
    for start in range(0, len(features), batch_size):
        batch = torch.from_numpy(features[start : start + batch_size]).to(device)
        batch.requires_grad_()
        predictions = model(batch)
        gradients = torch.autograd.grad(predictions.sum(), batch)[0]
        totals += (batch * gradients).abs().sum(dim=0).detach().cpu().numpy()
    return list(zip(feature_columns, (totals / len(features)).tolist()))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data",
        type=Path,
        default=REPOSITORY_ROOT
        / "data"
        / "versions"
        / "v1.0.0"
        / "EGFR_Kinase_IC50_Features.csv",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "artifacts",
    )
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--dropout", type=float, default=0.25)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.patience < 1:
        parser.error("--epochs, --batch-size, and --patience must be positive")

    data = load_data(args.data, set(FEATURE_COLUMNS))
    dataset_info = dataset_metadata(data, args.data)
    features = _feature_columns(data)
    matrix = data[features].to_numpy(dtype=np.float32)
    if not np.isfinite(matrix).all():
        raise ValueError("Descriptor and fingerprint features must be finite")
    labels = data["pIC50"].to_numpy(dtype=np.float32)
    splits, manifest = load_dataset_splits(data)

    scaler = StandardScaler()
    train_indices = splits["train"]
    x_train = scaler.fit_transform(matrix[train_indices]).astype(np.float32)
    x_validation = scaler.transform(matrix[splits["validation"]]).astype(np.float32)
    x_test = scaler.transform(matrix[splits["test"]]).astype(np.float32)
    y_train = labels[train_indices]

    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = FeedForwardRegressor(matrix.shape[1], args.dropout).to(device)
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
        for batch_features, batch_labels in loader:
            batch_features = batch_features.to(device)
            batch_labels = batch_labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_function(model(batch_features), batch_labels)
            loss.backward()
            optimizer.step()
            train_loss_total += loss.item() * len(batch_labels)
            train_example_count += len(batch_labels)

        validation_predictions = _predict(model, x_validation, device)
        validation_loss = float(
            mean_squared_error(labels[splits["validation"]], validation_predictions)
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
        labels[splits["validation"]], _predict(model, x_validation, device)
    )
    test_metrics = regression_metrics(
        labels[splits["test"]], _predict(model, x_test, device)
    )
    feature_scores = _feature_importance(
        model, x_validation, features, args.batch_size, device
    )

    artifact_name = "ffn_model.pt"
    run_id, run_artifact_dir = create_versioned_artifact_dir(
        args.output_dir, dataset_info["version"]
    )
    artifact_path = run_artifact_dir / artifact_name
    artifact_reference = artifact_path.relative_to(args.output_dir).as_posix()
    torch.save(
        {
            "state_dict": model.state_dict(),
            "dataset": dataset_info,
            "input_size": matrix.shape[1],
            "dropout": args.dropout,
            "feature_columns": features,
            "scaler_mean": scaler.mean_.tolist(),
            "scaler_scale": scaler.scale_.tolist(),
        },
        artifact_path,
    )
    feature_importance, feature_importance_chart_path = (
        save_feature_importance_artifacts(
            run_artifact_dir,
            "FFN",
            dataset_info["version"],
            run_id,
            feature_scores,
            "gradient_times_input",
            "Mean absolute gradient-times-input attribution",
        )
    )
    write_run_metrics(
        args.output_dir,
        "FFN-Bio",
        manifest,
        validation_metrics,
        test_metrics,
        artifact_reference,
        architecture=describe_model_architecture(
            model,
            {
                "feature_count": len(features),
                "feature_columns": features,
                "preprocessing": "StandardScaler fit on training partition",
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
            "dropout": args.dropout,
            "device": str(device),
        },
        dataset=dataset_info,
        run_id=run_id,
        additional_artifacts=[
            feature_importance_chart_path.relative_to(args.output_dir).as_posix()
        ],
        artifact_manifest_metadata={
            "feature_importance": {
                "method": "gradient_times_input",
                "score_label": (
                    "Mean absolute gradient-times-input attribution on "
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
