"""Download versioned ChEMBL EGFR IC50 activity records and assay metadata."""

import argparse
from datetime import datetime, timezone
import time
from pathlib import Path

import pandas as pd
from chembl_webresource_client.settings import Settings

from versioning import sha256_file, validate_version, write_json


DATA_DIR = Path(__file__).resolve().parent
RAW_VERSIONS_DIR = DATA_DIR / "raw_versions"
ACTIVITY_FIELDS = [
    "activity_id",
    "assay_chembl_id",
    "assay_description",
    "assay_type",
    "assay_variant_accession",
    "assay_variant_mutation",
    "canonical_smiles",
    "molecule_chembl_id",
    "potential_duplicate",
    "standard_relation",
    "standard_type",
    "standard_units",
    "standard_value",
    "target_chembl_id",
]


def download_records(version: str, output_root: Path = RAW_VERSIONS_DIR) -> Path:
    validate_version(version)
    output_dir = output_root / version
    if output_dir.exists():
        raise FileExistsError(
            f"Raw snapshot {version!r} already exists at {output_dir}; "
            "choose a new version ID to preserve prior downloads."
        )

    Settings.Instance().MAX_LIMIT = 1000
    from chembl_webresource_client.new_client import new_client

    query = (
        new_client.activity.filter(
            target_chembl_id="CHEMBL203",
            standard_type="IC50",
        )
        .only(ACTIVITY_FIELDS)
    )
    results = []
    batch_size = 1000
    offset = 0
    max_attempts = 5

    while True:
        batch = None
        for attempt in range(1, max_attempts + 1):
            try:
                batch = list(query[offset : offset + batch_size])
                break
            except Exception as error:
                print(
                    f"Request failed at offset {offset} "
                    f"(attempt {attempt}/{max_attempts}): "
                    f"{type(error).__name__}: {str(error)[:160]}",
                    flush=True,
                )
                time.sleep(5 * attempt)

        if batch is None:
            raise RuntimeError(
                f"Could not fetch records at offset {offset} after {max_attempts} attempts"
            )
        if not batch:
            break

        results.extend(batch)
        offset += len(batch)
        print(f"Fetched {len(results)} records", flush=True)
        if len(batch) < batch_size:
            break

    if not results:
        raise RuntimeError("ChEMBL returned no EGFR IC50 activity records")
    data = pd.DataFrame(results)
    missing = set(ACTIVITY_FIELDS).difference(data.columns)
    if missing:
        raise RuntimeError(
            "ChEMBL response did not include required activity/assay fields: "
            f"{sorted(missing)}"
        )
    data["source_snapshot_version"] = version

    output_dir.mkdir(parents=True)
    output_path = output_dir / "EGFR_Kinase_IC50_Raw.csv"
    data.to_csv(output_path, index=False)
    manifest = {
        "snapshot_version": version,
        "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
        "source": "ChEMBL webresource activity endpoint",
        "query": {
            "target_chembl_id": "CHEMBL203",
            "standard_type": "IC50",
        },
        "requested_fields": ACTIVITY_FIELDS,
        "record_count": int(len(data)),
        "columns": list(data.columns),
        "artifact": {
            "path": output_path.name,
            "sha256": sha256_file(output_path),
        },
    }
    write_json(output_dir / "manifest.json", manifest)
    return output_path


def main() -> None:
    default_version = "raw-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", default=default_version)
    parser.add_argument("--output-root", type=Path, default=RAW_VERSIONS_DIR)
    args = parser.parse_args()
    output_path = download_records(args.version, args.output_root)
    print(f"Saved immutable raw snapshot {args.version} to {output_path}")


if __name__ == "__main__":
    main()
