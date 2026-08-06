"""
ingest_pipeline.py

Offline batch/micro-batch ingestion pipeline for the telco churn training table.

USAGE:
    python ingest_pipeline.py --input-dir incoming/ --archive

WHAT IT DOES:
  1. Scans an "incoming" directory for new daily CSV file(s) not yet ingested
     (tracked via a manifest so re-running is idempotent).
  2. Reads each file, validates required columns exist.
  3. Cleans raw fields (e.g. blank TotalCharges) and computes engineered
     features using feature_lib.compute_all_features() -- the SAME module
     that would back a real-time serving endpoint, to keep offline and
     online feature logic in sync (see feature_lib.py docstrings).
  4. Merges (upserts) the featurized rows into the master training table,
     keyed by customerID -- a customer appearing in multiple daily drops
     gets their latest record kept, not duplicated.
  5. Appends a structured line to the ingestion log: timestamp, source file,
     rows read, rows valid, rows rejected, rows new vs. updated in the
     master table, and the resulting master table size.
  6. Optionally archives ingested source files so they aren't reprocessed.

This script is the OFFLINE half of the system. Its output (training_data.csv)
is what a model-training job would read. The online counterpart -- a serving
service doing per-request lookups/computation -- is a separate process that
imports the same feature_lib.py but is out of scope for this script.
"""

import argparse
import csv
import json
import os
import shutil
from datetime import datetime, timezone

from feature_lib import compute_all_features

REQUIRED_COLUMNS = [
    "customerID", "tenure", "MonthlyCharges", "TotalCharges",
    "Contract", "PaymentMethod",
] + ["OnlineSecurity", "OnlineBackup", "DeviceProtection",
     "TechSupport", "StreamingTV", "StreamingMovies"]

MASTER_TABLE_PATH = "data/training_data.csv"
MANIFEST_PATH = "data/ingested_files_manifest.json"
LOG_PATH = "data/ingestion_log.csv"


def load_manifest() -> set:
    """Set of source filenames already ingested, so re-running is idempotent."""
    if not os.path.exists(MANIFEST_PATH):
        return set()
    with open(MANIFEST_PATH) as f:
        return set(json.load(f))


def save_manifest(manifest: set) -> None:
    os.makedirs(os.path.dirname(MANIFEST_PATH), exist_ok=True)
    with open(MANIFEST_PATH, "w") as f:
        json.dump(sorted(manifest), f, indent=2)


def load_master_table() -> dict:
    """Returns {customerID: row_dict} for the existing master training table."""
    if not os.path.exists(MASTER_TABLE_PATH):
        return {}
    with open(MASTER_TABLE_PATH, newline="") as f:
        reader = csv.DictReader(f)
        return {row["customerID"]: row for row in reader}


def save_master_table(master: dict) -> None:
    os.makedirs(os.path.dirname(MASTER_TABLE_PATH), exist_ok=True)
    if not master:
        return
    fieldnames = list(next(iter(master.values())).keys())
    with open(MASTER_TABLE_PATH, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in master.values():
            writer.writerow(row)


def log_ingestion(entry: dict) -> None:
    os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
    file_exists = os.path.exists(LOG_PATH)
    with open(LOG_PATH, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(entry.keys()))
        if not file_exists:
            writer.writeheader()
        writer.writerow(entry)


def process_file(filepath: str, master: dict, ingested_at: str) -> dict:
    """
    Reads one raw CSV file, validates + featurizes each row, and upserts it
    into the in-memory master table dict. Returns stats for this file.
    """
    rows_read = 0
    rows_valid = 0
    rows_rejected = 0
    rows_new = 0
    rows_updated = 0

    with open(filepath, newline="") as f:
        reader = csv.DictReader(f)

        missing_cols = [c for c in REQUIRED_COLUMNS if c not in reader.fieldnames]
        if missing_cols:
            raise ValueError(f"{filepath} is missing required columns: {missing_cols}")

        for row in reader:
            rows_read += 1
            try:
                features = compute_all_features(row)
            except (ValueError, TypeError, KeyError) as e:
                rows_rejected += 1
                print(f"  [reject] {row.get('customerID', '<unknown>')}: {e}")
                continue

            record = {**row, **features, "_ingested_at": ingested_at, "_source_file": os.path.basename(filepath)}
            rows_valid += 1

            cust_id = row["customerID"]
            if cust_id in master:
                rows_updated += 1
            else:
                rows_new += 1
            master[cust_id] = record

    return {
        "rows_read": rows_read,
        "rows_valid": rows_valid,
        "rows_rejected": rows_rejected,
        "rows_new": rows_new,
        "rows_updated": rows_updated,
    }


def main():
    parser = argparse.ArgumentParser(description="Ingest new daily CSV(s) into the training table.")
    parser.add_argument("--input-dir", default="incoming", help="Directory containing new daily CSV files")
    parser.add_argument("--archive", action="store_true", help="Move ingested files to incoming/_archived/")
    args = parser.parse_args()

    manifest = load_manifest()
    master = load_master_table()

    candidate_files = sorted(
        f for f in os.listdir(args.input_dir)
        if f.endswith(".csv") and f not in manifest
    )

    if not candidate_files:
        print("No new files to ingest.")
        return

    ingested_at = datetime.now(timezone.utc).isoformat()

    for fname in candidate_files:
        filepath = os.path.join(args.input_dir, fname)
        print(f"Ingesting {filepath} ...")
        stats = process_file(filepath, master, ingested_at)

        manifest.add(fname)

        log_entry = {
            "ingested_at": ingested_at,
            "source_file": fname,
            **stats,
            "master_table_size_after": len(master),
        }
        log_ingestion(log_entry)

        print(
            f"  read={stats['rows_read']} valid={stats['rows_valid']} "
            f"rejected={stats['rows_rejected']} new={stats['rows_new']} "
            f"updated={stats['rows_updated']} -> master table now "
            f"{len(master)} rows"
        )

        if args.archive:
            archive_dir = os.path.join(args.input_dir, "_archived")
            os.makedirs(archive_dir, exist_ok=True)
            shutil.move(filepath, os.path.join(archive_dir, fname))

    save_master_table(master)
    save_manifest(manifest)
    print(f"\nDone. Master table: {MASTER_TABLE_PATH} ({len(master)} rows)")
    print(f"Ingestion log: {LOG_PATH}")


if __name__ == "__main__":
    main()
