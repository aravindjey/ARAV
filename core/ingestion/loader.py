"""Untrusted dataset ingestion, validation, SHA-256 fingerprinting, and streaming Parquet conversion."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
import uuid
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd
import polars as pl

from core.config import AravSettings, get_settings
from core.schemas.models import DatasetMetadata

ALLOWED_EXTENSIONS = {".csv", ".parquet", ".xlsx", ".xls"}
SAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9._-]+")


class IngestionError(ValueError):
    """Raised when uploaded or ingested files violate security or schema constraints."""


def sanitize_filename(filename: str) -> str:
    base = Path(filename).name
    cleaned = SAFE_FILENAME_RE.sub("_", base).strip("._")
    if not cleaned:
        cleaned = "dataset.csv"
    return cleaned[:128]


def compute_file_fingerprint(
    file_path: Path, settings: AravSettings | None = None
) -> tuple[str, int, str]:
    """Compute SHA-256 hash & byte size via Rust streaming kernel with Python fallback."""
    cfg = settings or get_settings()
    kernel = cfg.rust_kernel_path
    if kernel.exists() and kernel.is_file():
        try:
            proc = subprocess.run(
                [str(kernel), "sha256", str(file_path)],
                capture_output=True,
                text=True,
                timeout=30,
                check=True,
            )
            data = json.loads(proc.stdout.strip())
            return str(data["sha256"]), int(data["bytes"]), str(data["engine"])
        except (OSError, subprocess.SubprocessError, ValueError, KeyError):
            pass

    hasher = hashlib.sha256()
    total_bytes = 0
    with file_path.open("rb") as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
            total_bytes += len(chunk)
    return hasher.hexdigest(), total_bytes, "python_hashlib"


def _normalize_column_names(columns: list[str]) -> list[str]:
    seen: dict[str, int] = {}
    normalized: list[str] = []
    for i, col in enumerate(columns):
        clean = re.sub(r"\s+", "_", str(col).strip())
        clean = re.sub(r"[^A-Za-z0-9_]", "", clean)
        if not clean:
            clean = f"col_{i}"
        if clean[0].isdigit():
            clean = f"c_{clean}"
        count = seen.get(clean, 0)
        seen[clean] = count + 1
        normalized.append(clean if count == 0 else f"{clean}_{count}")
    return normalized


def _convert_to_parquet(raw_path: Path, ext: str, parquet_path: Path) -> tuple[int, int]:
    """Streamingly convert CSV/Parquet/Excel to ZSTD-compressed Parquet and return (rows, cols)."""
    if ext == ".csv":
        # Lazy streaming CSV scan -> sink_parquet avoids materializing arbitrarily large CSVs.
        lf = pl.scan_csv(
            raw_path,
            infer_schema_length=10_000,
            try_parse_dates=True,
            ignore_errors=False,
            null_values=["", "NA", "N/A", "null", "NULL", "None", "nan", "NaN"],
        )
        orig_cols = lf.collect_schema().names()
        if not orig_cols:
            raise IngestionError("Uploaded CSV contains no columns.")
        clean_cols = _normalize_column_names(orig_cols)
        rename_map = {o: n for o, n in zip(orig_cols, clean_cols, strict=True) if o != n}
        if rename_map:
            lf = lf.rename(rename_map)
        lf.sink_parquet(parquet_path, compression="zstd")
    elif ext == ".parquet":
        lf = pl.scan_parquet(raw_path)
        orig_cols = lf.collect_schema().names()
        if not orig_cols:
            raise IngestionError("Uploaded Parquet file contains no columns.")
        clean_cols = _normalize_column_names(orig_cols)
        rename_map = {o: n for o, n in zip(orig_cols, clean_cols, strict=True) if o != n}
        if rename_map:
            lf = lf.rename(rename_map)
        lf.sink_parquet(parquet_path, compression="zstd")
    elif ext in {".xlsx", ".xls"}:
        # Safe openpyxl read (values only, no macro execution)
        pdf = pd.read_excel(raw_path, engine="openpyxl" if ext == ".xlsx" else None)
        if pdf.empty or len(pdf.columns) == 0:
            raise IngestionError("Uploaded Excel sheet is empty.")
        pdf.columns = _normalize_column_names([str(c) for c in pdf.columns])
        pl.from_pandas(pdf).write_parquet(parquet_path, compression="zstd")
    else:
        raise IngestionError(f"Unsupported file format: {ext}")

    # Verify non-empty and read row/column count lazily
    out_lf = pl.scan_parquet(parquet_path)
    col_count = len(out_lf.collect_schema().names())
    row_count = int(out_lf.select(pl.len()).collect().item())
    if row_count == 0:
        raise IngestionError("Dataset contains zero rows after ingestion.")
    return row_count, col_count


def ingest_dataset_file(
    source_path: Path,
    original_filename: str | None = None,
    name: str | None = None,
    description: str | None = None,
    settings: AravSettings | None = None,
) -> DatasetMetadata:
    """Validate, isolate, fingerprint, and convert a local/uploaded file into ARAV Parquet storage."""
    cfg = settings or get_settings()
    cfg.ensure_directories()

    if not source_path.exists() or not source_path.is_file():
        raise IngestionError(f"Source file not found: {source_path}")

    orig_name = sanitize_filename(original_filename or source_path.name)
    ext = Path(orig_name).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise IngestionError(
            f"Unsupported file extension '{ext}'. Allowed formats: {sorted(ALLOWED_EXTENSIONS)}"
        )

    size_bytes = source_path.stat().st_size
    max_bytes = cfg.max_upload_mb * 1024 * 1024
    if size_bytes == 0:
        raise IngestionError("Uploaded file is empty (0 bytes).")
    if size_bytes > max_bytes:
        raise IngestionError(
            f"File exceeds maximum allowed size of {cfg.max_upload_mb} MB ({size_bytes} bytes)."
        )

    dataset_id = f"ds_{uuid.uuid4().hex[:12]}"
    isolated_dir = cfg.uploads_dir / dataset_id
    isolated_dir.mkdir(parents=True, exist_ok=True)
    isolated_raw_path = isolated_dir / orig_name
    shutil.copy2(source_path, isolated_raw_path)

    sha256, verified_bytes, fp_engine = compute_file_fingerprint(isolated_raw_path, cfg)
    parquet_path = cfg.parquet_dir / f"{dataset_id}.parquet"

    try:
        row_count, col_count = _convert_to_parquet(isolated_raw_path, ext, parquet_path)
    except IngestionError:
        shutil.rmtree(isolated_dir, ignore_errors=True)
        parquet_path.unlink(missing_ok=True)
        raise
    except Exception as exc:
        shutil.rmtree(isolated_dir, ignore_errors=True)
        parquet_path.unlink(missing_ok=True)
        raise IngestionError(f"Failed to parse dataset '{orig_name}': {exc}") from exc

    display_name = (name or Path(orig_name).stem.replace("_", " ").title()).strip()
    return DatasetMetadata(
        dataset_id=dataset_id,
        name=display_name,
        original_filename=orig_name,
        file_format=ext.lstrip("."),
        file_size_bytes=verified_bytes,
        sha256=sha256,
        fingerprint_engine=fp_engine,
        parquet_path=str(parquet_path.resolve()),
        row_count=row_count,
        column_count=col_count,
        description=description,
    )


def ingest_uploaded_bytes(
    content: bytes,
    original_filename: str,
    name: str | None = None,
    description: str | None = None,
    settings: AravSettings | None = None,
) -> DatasetMetadata:
    """Safely ingest raw uploaded bytes with size enforcement before writing."""
    cfg = settings or get_settings()
    cfg.ensure_directories()

    max_bytes = cfg.max_upload_mb * 1024 * 1024
    if len(content) == 0:
        raise IngestionError("Uploaded file is empty.")
    if len(content) > max_bytes:
        raise IngestionError(f"Upload exceeds limit of {cfg.max_upload_mb} MB.")

    orig_name = sanitize_filename(original_filename)
    ext = Path(orig_name).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise IngestionError(
            f"Unsupported file extension '{ext}'. Allowed formats: {sorted(ALLOWED_EXTENSIONS)}"
        )

    tmp_dir = cfg.uploads_dir / f"staging_{uuid.uuid4().hex[:10]}"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    tmp_file = tmp_dir / orig_name
    try:
        tmp_file.write_bytes(content)
        return ingest_dataset_file(
            tmp_file,
            original_filename=orig_name,
            name=name,
            description=description,
            settings=cfg,
        )
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def preview_parquet_rows(parquet_path: str | Path, limit: int = 25, offset: int = 0) -> dict[str, Any]:
    """Read a bounded slice of rows lazily from Parquet without loading the full table."""
    safe_limit = max(1, min(limit, 200))
    safe_offset = max(0, offset)
    lf = pl.scan_parquet(parquet_path)
    total_rows = int(lf.select(pl.len()).collect().item())
    chunk = lf.slice(safe_offset, safe_limit).collect()
    # Convert temporal types cleanly to JSON-serializable Python values
    records = chunk.to_dicts()
    serializable: list[dict[str, Any]] = []
    for row in records:
        clean_row: dict[str, Any] = {}
        for k, v in row.items():
            if hasattr(v, "isoformat"):
                clean_row[k] = v.isoformat()
            elif isinstance(v, float) and (v != v):  # NaN check
                clean_row[k] = None
            else:
                clean_row[k] = v
        serializable.append(clean_row)
    return {
        "columns": chunk.columns,
        "total_rows": total_rows,
        "offset": safe_offset,
        "limit": safe_limit,
        "rows": serializable,
    }


def load_bounded_pandas(
    parquet_path: str | Path,
    max_rows: int = 50_000,
    seed: int = 42,
    columns: list[str] | None = None,
) -> tuple[pd.DataFrame, int, bool]:
    """Load an exact DataFrame if <= max_rows, else a deterministic DuckDB reservoir sample."""
    path_str = str(Path(parquet_path).resolve())
    lf = pl.scan_parquet(path_str)
    total_rows = int(lf.select(pl.len()).collect().item())

    if columns:
        available = set(lf.collect_schema().names())
        selected = [c for c in columns if c in available]
        lf = lf.select(selected)

    if total_rows <= max_rows:
        return lf.collect().to_pandas(), total_rows, False

    # Out-of-core deterministic reservoir sampling via DuckDB
    con = duckdb.connect(":memory:")
    try:
        cols_sql = ", ".join(f'"{c}"' for c in columns) if columns else "*"
        query = (
            f"SELECT {cols_sql} FROM read_parquet(?) "
            f"USING SAMPLE reservoir({int(max_rows)} ROWS) REPEATABLE ({int(seed)})"
        )
        pdf = con.execute(query, [path_str]).fetchdf()
        return pdf, total_rows, True
    finally:
        con.close()
