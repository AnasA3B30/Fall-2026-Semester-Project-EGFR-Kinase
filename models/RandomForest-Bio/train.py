"""Train a random-forest pIC50 regressor on descriptors and Morgan fingerprints."""

import argparse
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestRegressor

import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.common import (  # noqa: E402
    FEATURE_COLUMNS,
    REPOSITORY_ROOT,
    describe_model_architecture,
    dataset_metadata,
    load_data,
    regression_metrics,
    load_dataset_splits,
    write_run_metrics,
)


def _feature_columns(data) -> list[str]:
    fingerprint_columns = sorted(
        (column for column in data.columns if column.startswith("Morgan_")),
        key=lambda column: int(column.removeprefix("Morgan_")),
    )
    if not fingerprint_columns:
        raise ValueError("No Morgan fingerprint columns were found")
    return FEATURE_COLUMNS + fingerprint_columns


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
    parser.add_argument("--n-estimators", type=int, default=400)
    parser.add_argument("--max-depth", type=int, default=None)
    parser.add_argument("--min-samples-leaf", type=int, default=2)
    args = parser.parse_args()
    if args.n_estimators < 1 or args.min_samples_leaf < 1:
        parser.error("--n-estimators and --min-samples-leaf must be positive")

    data = load_data(args.data, set(FEATURE_COLUMNS))
    dataset_info = dataset_metadata(data, args.data)
    features = _feature_columns(data)
    matrix = data[features].to_numpy(dtype=np.float32)
    if not np.isfinite(matrix).all():
        raise ValueError("Descriptor and fingerprint features must be finite")
    labels = data["pIC50"].to_numpy(dtype=np.float32)
    splits, manifest = load_dataset_splits(data)

    model = RandomForestRegressor(
        n_estimators=args.n_estimators,
        max_depth=args.max_depth,
        min_samples_leaf=args.min_samples_leaf,
        max_features=0.5,
        n_jobs=-1,
        random_state=42,
    )
    train_indices = splits["train"]
    model.fit(matrix[train_indices], labels[train_indices])
    validation_metrics = regression_metrics(
        labels[splits["validation"]],
        model.predict(matrix[splits["validation"]]),
    )
    test_metrics = regression_metrics(
        labels[splits["test"]], model.predict(matrix[splits["test"]])
    )

    artifact_name = "random_forest.joblib"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {"model": model, "feature_columns": features, "dataset": dataset_info},
        args.output_dir / artifact_name,
    )
    write_run_metrics(
        args.output_dir,
        "RandomForest-Bio",
        manifest,
        validation_metrics,
        test_metrics,
        artifact_name,
        architecture=describe_model_architecture(
            model,
            {
                "feature_count": len(features),
                "feature_columns": features,
            },
            source_file=Path(__file__),
        ),
        training_config={"seed": 42},
        dataset=dataset_info,
    )
    print(f"Test metrics: {test_metrics}")
    print(f"Saved artifacts to {args.output_dir}")


if __name__ == "__main__":
    main()
