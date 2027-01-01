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
    create_versioned_artifact_dir,
    describe_model_architecture,
    dataset_metadata,
    load_data,
    load_dataset_splits,
    regression_metrics,
    save_feature_importance_artifacts,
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
    run_id, run_artifact_dir = create_versioned_artifact_dir(
        args.output_dir, dataset_info["version"]
    )
    artifact_path = run_artifact_dir / artifact_name
    artifact_reference = artifact_path.relative_to(args.output_dir).as_posix()
    feature_columns_name = "feature_columns.joblib"
    feature_columns_path = run_artifact_dir / feature_columns_name
    model.get_booster().set_attr(
        dataset_version=dataset_info["version"],
        dataset_sha256=dataset_info["sha256"],
        dataset_metadata=json.dumps(dataset_info, sort_keys=True),
    )
    model.save_model(artifact_path)
    joblib.dump(features, feature_columns_path)
    booster = model.get_booster()
    if len(features) != booster.num_features():
        raise ValueError("Feature-column count does not match the XGBoost model")
    feature_scores = [
        (features[int(feature_name.removeprefix("f"))], float(gain))
        for feature_name, gain in booster.get_score(importance_type="gain").items()
    ]
    feature_importance, feature_importance_chart_path = (
        save_feature_importance_artifacts(
            run_artifact_dir,
            "XGBoost",
            dataset_info["version"],
            run_id,
            feature_scores,
            "xgboost_gain",
            "Mean gain per split",
        )
    )
    write_run_metrics(
        args.output_dir,
        "XGBoost-Bio",
        manifest,
        validation_metrics,
        test_metrics,
        artifact_reference,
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
        run_id=run_id,
        additional_artifacts=[
            feature_columns_path.relative_to(args.output_dir).as_posix(),
            feature_importance_chart_path.relative_to(args.output_dir).as_posix(),
        ],
        artifact_manifest_metadata={
            "feature_importance": {
                "method": "xgboost_gain",
                "score_label": "Mean gain per split",
                "features": feature_importance,
            }
        },
    )
    print(f"Best iteration: {model.best_iteration}")
    print(f"Test metrics: {test_metrics}")
    print(f"Saved artifacts to {run_artifact_dir}")


if __name__ == "__main__":
    main()
