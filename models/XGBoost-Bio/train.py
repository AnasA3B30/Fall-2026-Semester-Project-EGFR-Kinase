"""Train an XGBoost pIC50 regressor on descriptors and Morgan fingerprints."""

import argparse
import json
from pathlib import Path
import sys

import joblib
import numpy as np
from xgboost import XGBRegressor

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
    parser.add_argument("--n-estimators", type=int, default=1500)
    parser.add_argument("--max-depth", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=0.03)
    parser.add_argument("--early-stopping-rounds", type=int, default=60)
    args = parser.parse_args()
    if args.n_estimators < 1 or args.max_depth < 1 or args.early_stopping_rounds < 1:
        parser.error("Estimator count, depth, and early stopping rounds must be positive")
    if args.learning_rate <= 0:
        parser.error("--learning-rate must be positive")

    data = load_data(args.data, set(FEATURE_COLUMNS))
    dataset_info = dataset_metadata(data, args.data)
    features = _feature_columns(data)
    matrix = data[features].to_numpy(dtype=np.float32)
    if not np.isfinite(matrix).all():
        raise ValueError("Descriptor and fingerprint features must be finite")
    labels = data["pIC50"].to_numpy(dtype=np.float32)
    splits, manifest = load_dataset_splits(data)

    model = XGBRegressor(
        objective="reg:squarederror",
        eval_metric="rmse",
        n_estimators=args.n_estimators,
        max_depth=args.max_depth,
        learning_rate=args.learning_rate,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=5.0,
        n_jobs=-1,
        random_state=42,
        early_stopping_rounds=args.early_stopping_rounds,
    )
    train_indices = splits["train"]
    validation_indices = splits["validation"]
    model.fit(
        matrix[train_indices],
        labels[train_indices],
        eval_set=[(matrix[validation_indices], labels[validation_indices])],
        verbose=False,
    )
    validation_metrics = regression_metrics(
        labels[validation_indices], model.predict(matrix[validation_indices])
    )
    test_metrics = regression_metrics(
        labels[splits["test"]], model.predict(matrix[splits["test"]])
    )

    artifact_name = "xgboost.json"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    model.get_booster().set_attr(
        dataset_version=dataset_info["version"],
        dataset_sha256=dataset_info["sha256"],
        dataset_metadata=json.dumps(dataset_info, sort_keys=True),
    )
    model.save_model(args.output_dir / artifact_name)
    joblib.dump(features, args.output_dir / "feature_columns.joblib")
    write_run_metrics(
        args.output_dir,
        "XGBoost-Bio",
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
        training_config={
            "early_stopping_rounds": args.early_stopping_rounds,
            "best_iteration": int(model.best_iteration),
            "seed": 42,
        },
        dataset=dataset_info,
    )
    print(f"Best iteration: {model.best_iteration}")
    print(f"Test metrics: {test_metrics}")
    print(f"Saved artifacts to {args.output_dir}")


if __name__ == "__main__":
    main()
