"""CSV/TSV ingestion (BOOK §6, §10.2).

Reads raw bytes into a string-typed DataFrame so that validation sees
exactly what the file contains (no silent NaN coercion or dropping).
"""

from __future__ import annotations

import hashlib
import io

import pandas as pd


def input_sha256(file_bytes: bytes) -> str:
    """SHA-256 hex digest of the raw input bytes (manifest anchor)."""
    return hashlib.sha256(file_bytes).hexdigest()


def load_table(file_bytes: bytes, delimiter: str | None = None) -> pd.DataFrame:
    """Load CSV/TSV bytes as a string-typed DataFrame.

    The delimiter is sniffed from the header line when not given
    (tab if present, else comma). Column names are stripped of
    surrounding whitespace. Raises ValueError("EMPTY_INPUT") when the
    input has no header row.
    """
    if not file_bytes or not file_bytes.strip():
        raise ValueError("EMPTY_INPUT")
    text = file_bytes.decode("utf-8-sig")
    lines = text.splitlines()
    if not lines or not lines[0].strip():
        raise ValueError("EMPTY_INPUT")
    sep = delimiter if delimiter is not None else ("\t" if "\t" in lines[0] else ",")
    df = pd.read_csv(io.StringIO(text), sep=sep, dtype=str, keep_default_na=False)
    df.columns = [str(c).strip() for c in df.columns]
    return df
