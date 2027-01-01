"""Evaluate a training-target-mean pIC50 baseline on the stored data splits."""

import argparse
from pathlib import Path
import sys

import joblib
import numpy as np
from sklearn.dummy import DummyRegressor

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.common import (  # noqa: E402
    REPOSITORY_ROOT,
    create_versioned_artifact_dir,
    dataset_metadata,
    describe_model_architecture,
    load_data,
    load_dataset_splits,
    regression_metrics,
    save_feature_importance_artifacts,
    write_run_metrics,
)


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
    args = parser.parse_args()

    data = load_data(args.data, set())
    dataset_info = dataset_metadata(data, args.data)
    splits, manifest = load_dataset_splits(data)
    labels = data["pIC50"].to_numpy(dtype=np.float32)
    train_indices = splits["train"]

    model = DummyRegressor(strategy="mean")
    model.fit(
        np.zeros((len(train_indices), 1), dtype=np.float32),
        labels[train_indices],
    )
    validation_indices = splits["validation"]
    test_indices = splits["test"]
    validation_metrics = regression_metrics(
        labels[validation_indices],
        model.predict(np.zeros((len(validation_indices), 1), dtype=np.float32)),
    )
    test_metrics = regression_metrics(
        labels[test_indices],
        model.predict(np.zeros((len(test_indices), 1), dtype=np.float32)),
    )

    artifact_name = "mean_baseline.joblib"
    run_id, run_artifact_dir = create_versioned_artifact_dir(
        args.output_dir, dataset_info["version"]
    )
    artifact_path = run_artifact_dir / artifact_name
    artifact_reference = artifact_path.relative_to(args.output_dir).as_posix()
    joblib.dump(
        {
            "model": model,
            "target": "pIC50",
            "training_target_mean": float(model.constant_[0]),
            "dataset": dataset_info,
        },
        artifact_path,
    )
    feature_importance, feature_importance_chart_path = (
        save_feature_importance_artifacts(
            run_artifact_dir,
            "Mean Baseline",
            dataset_info["version"],
            run_id,
            [],
            "no_input_features",
            "No feature importance score",
            empty_message="Mean baseline does not use molecular input features.",
        )
    )
    write_run_metrics(
        args.output_dir,
        "Mean-Baseline",
        manifest,
        validation_metrics,
        test_metrics,
        artifact_reference,
        architecture=describe_model_architecture(
            model,
            {"input": "no molecular features; constant training-label predictor"},
            source_file=Path(__file__),
        ),
        training_config={
            "strategy": "mean",
            "training_sample_count": int(len(train_indices)),
            "training_target_mean": float(model.constant_[0]),
        },
        dataset=dataset_info,
        run_id=run_id,
        additional_artifacts=[
            feature_importance_chart_path.relative_to(args.output_dir).as_posix()
        ],
        artifact_manifest_metadata={
            "feature_importance": {
                "method": "no_input_features",
                "score_label": "No molecular input features",
                "features": feature_importance,
            }
        },
    )
    print(f"Training target mean: {float(model.constant_[0]):.6f}")
    print(f"Validation metrics: {validation_metrics}")
    print(f"Test metrics: {test_metrics}")
    print(f"Saved artifacts to {run_artifact_dir}")


if __name__ == "__main__":
    main()
