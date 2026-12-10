"""Dataset loading, validation, cleaning, and text formatting for DatasetGPT."""

from __future__ import annotations

import io
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, BinaryIO, Union

import pandas as pd

REQUIRED_COLUMNS = ("Question", "Answer")
OPTIONAL_COLUMNS = ("ID", "Category")
SUPPORTED_EXTENSIONS = (".csv", ".json")


class DatasetValidationError(ValueError):
    """Raised when an uploaded or supplied dataset cannot be parsed or lacks required columns."""


@dataclass(frozen=True)
class FAQRecord:
    """Represents a single cleaned dataset record with source traceability."""

    record_id: str
    category: str
    question: str
    answer: str
    source_row: int
    searchable_text: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize the record to a plain dictionary."""
        return {
            "id": self.record_id,
            "category": self.category,
            "question": self.question,
            "answer": self.answer,
            "source_row": self.source_row,
            "searchable_text": self.searchable_text,
        }


@dataclass
class DatasetLoadResult:
    """Structured output from loading and cleaning a dataset."""

    dataset_name: str
    dataframe: pd.DataFrame
    records: list[FAQRecord] = field(default_factory=list)
    raw_count: int = 0
    valid_count: int = 0
    missing_removed: int = 0
    duplicates_removed: int = 0
    categories: list[str] = field(default_factory=list)


def _clean_text(value: Any) -> str:
    """Normalize cell values into clean single-line/trimmed strings."""
    if value is None or pd.isna(value):
        return ""
    text = str(value).strip()
    if text.lower() in {"nan", "none", "null", "na"}:
        return ""
    return " ".join(text.split())


def _extract_file_bytes_and_name(
    source: Union[str, Path, BinaryIO], file_name: str | None = None
) -> tuple[bytes, str]:
    """Read raw bytes and infer a filename from a path or file-like object."""
    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.exists():
            raise DatasetValidationError(f"Dataset file not found: {path}")
        resolved_name = file_name or path.name
        return path.read_bytes(), resolved_name

    resolved_name = file_name or getattr(source, "name", None) or "uploaded_dataset.csv"
    if hasattr(source, "seek"):
        source.seek(0)
    raw_data = source.read()
    if isinstance(raw_data, str):
        raw_data = raw_data.encode("utf-8")
    return raw_data, resolved_name


def _parse_csv(raw_bytes: bytes) -> pd.DataFrame:
    """Parse CSV bytes into a Pandas DataFrame with UTF-8/Latin-1 fallback."""
    if not raw_bytes.strip():
        raise DatasetValidationError("The uploaded CSV file is empty.")

    for encoding in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            return pd.read_csv(io.BytesIO(raw_bytes), encoding=encoding, dtype=str)
        except UnicodeDecodeError:
            continue
        except pd.errors.EmptyDataError as exc:
            raise DatasetValidationError("The uploaded CSV file contains no data.") from exc
        except pd.errors.ParserError as exc:
            raise DatasetValidationError(f"Invalid CSV format: {exc}") from exc

    raise DatasetValidationError("Unable to decode CSV file using UTF-8 or Latin-1 encoding.")


def _parse_json(raw_bytes: bytes) -> pd.DataFrame:
    """Parse JSON bytes (array of records, wrapped dict, or JSON lines) into a DataFrame."""
    text = raw_bytes.decode("utf-8-sig", errors="replace").strip()
    if not text:
        raise DatasetValidationError("The uploaded JSON file is empty.")

    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        try:
            return pd.read_json(io.StringIO(text), lines=True, dtype=str)
        except ValueError as exc:
            raise DatasetValidationError(f"Invalid JSON format: {exc}") from exc

    if isinstance(parsed, list):
        return pd.DataFrame(parsed)

    if isinstance(parsed, dict):
        for key in ("records", "data", "items", "faqs", "rows"):
            if key in parsed and isinstance(parsed[key], list):
                return pd.DataFrame(parsed[key])
        if all(isinstance(v, (list, dict)) for v in parsed.values()):
            return pd.DataFrame(parsed)
        return pd.DataFrame([parsed])

    raise DatasetValidationError(
        "JSON dataset must be an array of record objects or an object containing a records list."
    )


def _normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Map case-insensitive column headers to canonical schema names."""
    canonical_map = {
        "id": "ID",
        "category": "Category",
        "question": "Question",
        "answer": "Answer",
    }
    rename_map: dict[str, str] = {}
    seen_targets: set[str] = set()

    for col in df.columns:
        normalized = str(col).strip().lower()
        if normalized in canonical_map:
            target = canonical_map[normalized]
            if target not in seen_targets:
                rename_map[col] = target
                seen_targets.add(target)

    df = df.rename(columns=rename_map)

    missing_required = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing_required:
        found = ", ".join(str(c) for c in df.columns) or "(none)"
        raise DatasetValidationError(
            f"Missing required column(s): {', '.join(missing_required)}. "
            f"Required columns are: {', '.join(REQUIRED_COLUMNS)}. "
            f"Found columns: {found}."
        )
    return df


def format_searchable_text(category: str, question: str, answer: str) -> str:
    """Convert a structured FAQ record into a unified searchable string."""
    return f"Category: {category}\nQuestion: {question}\nAnswer: {answer}"


def load_dataset(
    source: Union[str, Path, BinaryIO], file_name: str | None = None
) -> DatasetLoadResult:
    """Load, validate, and clean a CSV or JSON dataset for RAG indexing.

    Args:
        source: File path or binary file-like object (e.g., Streamlit UploadedFile).
        file_name: Optional original filename used to detect extension when passing streams.

    Returns:
        DatasetLoadResult containing cleaned DataFrame, FAQRecord objects, and statistics.
    """
    raw_bytes, resolved_name = _extract_file_bytes_and_name(source, file_name=file_name)
    suffix = Path(resolved_name).suffix.lower()

    if suffix not in SUPPORTED_EXTENSIONS:
        raise DatasetValidationError(
            f"Unsupported file type '{suffix or 'unknown'}'. Please upload a .csv or .json file."
        )

    df = _parse_csv(raw_bytes) if suffix == ".csv" else _parse_json(raw_bytes)
    df = _normalize_columns(df)

    raw_count = len(df)
    if raw_count == 0:
        empty_df = pd.DataFrame(columns=["ID", "Category", "Question", "Answer", "source_row"])
        return DatasetLoadResult(
            dataset_name=resolved_name,
            dataframe=empty_df,
            records=[],
            raw_count=0,
            valid_count=0,
            missing_removed=0,
            duplicates_removed=0,
            categories=[],
        )

    working = df.copy()
    # Preserve 1-based source row numbering before dropping or deduplicating rows.
    working["source_row"] = range(1, raw_count + 1)

    working["Question"] = working["Question"].apply(_clean_text)
    working["Answer"] = working["Answer"].apply(_clean_text)

    if "Category" in working.columns:
        working["Category"] = working["Category"].apply(_clean_text)
        working["Category"] = working["Category"].replace("", "General")
    else:
        working["Category"] = "General"

    if "ID" in working.columns:
        working["ID"] = working["ID"].apply(_clean_text)
    else:
        working["ID"] = ""

    # Drop records missing either Question or Answer.
    valid_mask = (working["Question"] != "") & (working["Answer"] != "")
    missing_removed = int((~valid_mask).sum())
    working = working[valid_mask].copy()

    # Deduplicate using case-insensitive normalized Question + Answer pairs.
    working["_dedup_q"] = working["Question"].str.lower()
    working["_dedup_a"] = working["Answer"].str.lower()
    before_dedup = len(working)
    working = working.drop_duplicates(subset=["_dedup_q", "_dedup_a"], keep="first").copy()
    duplicates_removed = before_dedup - len(working)
    working = working.drop(columns=["_dedup_q", "_dedup_a"]).reset_index(drop=True)

    # Fill any blank IDs deterministically using source row numbers.
    missing_id_mask = working["ID"] == ""
    if missing_id_mask.any():
        working.loc[missing_id_mask, "ID"] = working.loc[missing_id_mask, "source_row"].apply(
            lambda row_num: f"REC-{int(row_num):03d}"
        )

    records: list[FAQRecord] = []
    for row in working.itertuples(index=False):
        searchable = format_searchable_text(
            category=row.Category,
            question=row.Question,
            answer=row.Answer,
        )
        records.append(
            FAQRecord(
                record_id=str(row.ID),
                category=str(row.Category),
                question=str(row.Question),
                answer=str(row.Answer),
                source_row=int(row.source_row),
                searchable_text=searchable,
            )
        )

    categories = sorted({rec.category for rec in records})
    clean_df = working[["ID", "Category", "Question", "Answer", "source_row"]].copy()

    return DatasetLoadResult(
        dataset_name=resolved_name,
        dataframe=clean_df,
        records=records,
        raw_count=raw_count,
        valid_count=len(records),
        missing_removed=missing_removed,
        duplicates_removed=duplicates_removed,
        categories=categories,
    )
