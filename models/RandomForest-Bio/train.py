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
    run_id, run_artifact_dir = create_versioned_artifact_dir(
        args.output_dir, dataset_info["version"]
    )
    artifact_path = run_artifact_dir / artifact_name
    artifact_reference = artifact_path.relative_to(args.output_dir).as_posix()
    joblib.dump(
        {"model": model, "feature_columns": features, "dataset": dataset_info},
        artifact_path,
    )
    feature_importance, feature_importance_chart_path = (
        save_feature_importance_artifacts(
            run_artifact_dir,
            "Random Forest",
            dataset_info["version"],
            run_id,
            list(zip(features, model.feature_importances_.tolist())),
            "random_forest_impurity",
            "Mean decrease in impurity",
        )
    )
    write_run_metrics(
        args.output_dir,
        "RandomForest-Bio",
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
        training_config={"seed": 42},
        dataset=dataset_info,
        run_id=run_id,
        additional_artifacts=[
            feature_importance_chart_path.relative_to(args.output_dir).as_posix()
        ],
        artifact_manifest_metadata={
            "feature_importance": {
                "method": "random_forest_impurity",
                "score_label": "Mean decrease in impurity",
                "features": feature_importance,
            }
        },
    )
    print(f"Test metrics: {test_metrics}")
    print(f"Saved artifacts to {run_artifact_dir}")


if __name__ == "__main__":
    main()
