# data/
* `raw/`       original datasets (`FATURA/`, `receipt_dataset/`, `cheques/`, `contracts/`). Read only: never edit these files.
* `interim/`   intermediate conversions created during dataset preparation (safe to delete).
* `processed/` prepared YOLO datasets (`*_yolo/`) and TrOCR line crops (`ocr_crops/`).
* `scans/`     the original pictures / PDFs of every reading, one folder per account (`scans/<user id>/<history id>.<ext>`). The history itself is in PostgreSQL.
* `monitoring/` append-only non-PII inference telemetry (`inference_telemetry.jsonl`).
* `documind.db` legacy SQLite database (accounts + history), temporarily retained until PostgreSQL migration is verified (`python -m scripts.migrate_sqlite_to_postgres`).

> **Relocating large datasets outside the repo:** `raw/` and `processed/` are only needed for dataset preparation and training (not live inference or tests). Set `DOCUMIND_RAW_DIR` and `DOCUMIND_PROCESSED_DIR` in `.env` if you move them to another folder or drive.
