"""Helpers for immutable, versioned dataset artifacts."""

import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


VERSION_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


def validate_version(version: str) -> str:
    if not VERSION_PATTERN.fullmatch(version):
        raise ValueError(
            "Version IDs may contain only letters, numbers, dots, underscores, "
            "and hyphens, and must start with a letter or number"
        )
    return version


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def ensure_new_versioned_artifact(
    version_dir: Path, artifact_path: Path, version: str
) -> None:
    manifest_path = version_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Missing dataset manifest for version {version}: {manifest_path}"
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("dataset_version") != version or version_dir.name != version:
        raise ValueError(
            f"Dataset manifest and directory must both match version {version!r}"
        )
    artifact_name = artifact_path.resolve().relative_to(version_dir.resolve()).as_posix()
    if artifact_path.exists() or artifact_name in manifest.get("artifacts", {}):
        raise FileExistsError(
            f"Refusing to overwrite {artifact_name} in immutable dataset version "
            f"{version}; create a new dataset version"
        )


def record_versioned_artifact(
    version_dir: Path,
    artifact_path: Path,
    input_path: Path,
    generator_path: Path,
    row_count: int,
    columns: list[str],
) -> None:
    manifest_path = version_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Missing dataset manifest for version {version_dir.name}: {manifest_path}"
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    validate_version(str(manifest.get("dataset_version", "")))
    if manifest["dataset_version"] != version_dir.name:
        raise ValueError(
            f"Manifest version {manifest['dataset_version']} does not match "
            f"directory {version_dir.name}"
        )

    relative_artifact = artifact_path.resolve().relative_to(version_dir.resolve())
    artifact_name = relative_artifact.as_posix()
    artifacts = manifest.setdefault("artifacts", {})
    if artifact_name in artifacts:
        raise FileExistsError(
            f"{artifact_name} is already recorded in dataset version "
            f"{manifest['dataset_version']}; create a new dataset version"
        )
    relative_generator = generator_path.resolve().relative_to(
        generator_path.resolve().parents[1]
    )
    artifacts[artifact_name] = {
        "sha256": sha256_file(artifact_path),
        "row_count": row_count,
        "column_count": len(columns),
        "input_path": str(input_path.resolve()),
        "input_sha256": sha256_file(input_path),
        "generator": relative_generator.as_posix(),
        "generator_sha256": sha256_file(generator_path),
    }
    manifest["updated_at_utc"] = datetime.now(timezone.utc).isoformat()
    write_json(manifest_path, manifest)


def validate_versioned_unique_molecules(data, version: str) -> None:
    validate_version(version)
    if "dataset_version" not in data.columns:
        raise ValueError(
            "Input is not versioned: expected a dataset_version column. "
            "Run data/curate_dataset.py first."
        )
    versions = data["dataset_version"].dropna().astype(str).unique()
    if len(versions) != 1 or versions[0] != version:
        raise ValueError(
            f"Requested dataset version {version!r}, but input contains {versions.tolist()}"
        )
    for column in ("canonical_smiles", "molecule_chembl_id"):
        if column not in data.columns:
            raise ValueError(f"Versioned molecule data is missing {column!r}")
        if data[column].isna().any() or data[column].duplicated().any():
            raise ValueError(
                f"Version {version} must have one non-missing row per {column}"
            )
