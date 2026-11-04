import hashlib
import re

import pandas as pd

DATASET_FILE = "AMPSorter&BioToxiPept dataset.xlsx"

SHEETS = ["AMP_data split"]
SEQUENCE_COLUMN = "Sequence"

LABEL_COLUMN = "Dataset"
KEEP_LABELS = None

STANDARD_ONLY = True
MIN_LENGTH = 4
MAX_LENGTH = 1000

ID_PREFIX = "test"

ID_HASH_LENGTH = 10

SEQUENCE_COLUMN_HINTS = ("sequence", "seq", "peptide")
AMINO_ACID_PATTERN = re.compile(r"^[A-Za-z]+$")
STANDARD_PATTERN = re.compile(r"^[ACDEFGHIKLMNPQRSTVWY]+$")


def clean_sequence(sequence):
    return re.sub("[^A-Z]", "", str(sequence).upper())


def get_hash(text):
    return hashlib.sha1(text.encode()).hexdigest()


def sequence_id(sequence):
    return f"{ID_PREFIX}_{get_hash(sequence)[:ID_HASH_LENGTH]}"


def _looks_like_sequences(series):
    values = series.dropna().astype(str).str.strip()
    if len(values) == 0:
        return 0.0
    return float(values.map(lambda v: bool(AMINO_ACID_PATTERN.match(v)) and len(v) >= 2).mean())


def _header_is_a_sequence(column_name):
    name = str(column_name)
    has_hint = any(hint in name.lower() for hint in SEQUENCE_COLUMN_HINTS)
    return (not has_hint) and len(name) >= 6 and bool(AMINO_ACID_PATTERN.match(name))


def find_sequence_column(df, sequence_column=None):
    if sequence_column is not None:
        if sequence_column not in df.columns:
            raise KeyError(f"Column {sequence_column!r} not found. Columns: {list(df.columns)}")
        return sequence_column

    for hint in SEQUENCE_COLUMN_HINTS:
        for column in df.columns:
            if hint in str(column).lower():
                return column

    best, best_score = None, 0.0
    for column in df.columns:
        if df[column].dtype != object and not pd.api.types.is_string_dtype(df[column]):
            continue
        score = _looks_like_sequences(df[column])
        if score > best_score:
            best, best_score = column, score
    return best if best_score >= 0.9 else None


def read_sheets(path=DATASET_FILE, sheets=None):
    excel = pd.ExcelFile(path)
    names = list(excel.sheet_names) if sheets is None else list(sheets)
    missing = [name for name in names if name not in excel.sheet_names]
    if missing:
        raise KeyError(f"Sheets not found: {missing}. Available: {excel.sheet_names}")

    result = {}
    for name in names:
        df = excel.parse(name)
        column = find_sequence_column(df)
        if column is None or _header_is_a_sequence(column):
            headerless = excel.parse(name, header=None)
            if find_sequence_column(headerless) is not None:
                df = headerless
        result[name] = df
    return result


def load_sequences(
    path=DATASET_FILE,
    sheets=SHEETS,
    sequence_column=SEQUENCE_COLUMN,
    label_column=LABEL_COLUMN,
    keep_labels=KEEP_LABELS,
    standard_only=STANDARD_ONLY,
    min_length=MIN_LENGTH,
    max_length=MAX_LENGTH,
):
    records = []
    seen = set()
    dropped = {"no_column": 0, "empty": 0, "nonstandard": 0, "length": 0, "label": 0, "duplicate": 0}

    for sheet_name, df in read_sheets(path, sheets).items():
        column = find_sequence_column(df, sequence_column)
        if column is None:
            print(f"Sheet {sheet_name!r}: no sequence column found, skipping.")
            dropped["no_column"] += 1
            continue

        for _, row in df.iterrows():
            raw = row[column]
            if pd.isna(raw):
                continue
            if standard_only and not STANDARD_PATTERN.match(str(raw).strip()):
                dropped["nonstandard"] += 1
                continue
            sequence = clean_sequence(raw)
            label = row[label_column] if label_column in df.columns else None

            if not sequence:
                dropped["empty"] += 1
                continue
            if not (min_length <= len(sequence) <= max_length):
                dropped["length"] += 1
                continue
            if keep_labels is not None and label not in keep_labels:
                dropped["label"] += 1
                continue
            if sequence in seen:
                dropped["duplicate"] += 1
                continue

            seen.add(sequence)
            records.append(
                {
                    "id": sequence_id(sequence),
                    "sequence": sequence,
                    "sheet": sheet_name,
                    "label": label,
                }
            )

    ids = [record["id"] for record in records]
    if len(ids) != len(set(ids)):
        raise RuntimeError("Hash collision between different sequences. Increase ID_HASH_LENGTH.")

    print(f"Loaded {len(records):,} unique peptides from {path} (dropped: {dropped})")
    return records


if __name__ == "__main__":
    for name, frame in read_sheets().items():
        column = find_sequence_column(frame)
        print(f"\nSheet {name!r}: {len(frame):,} rows, columns = {list(frame.columns)}")
        print(f"  detected sequence column: {column!r}")
        if column is not None:
            lengths = frame[column].dropna().astype(str).map(len)
            print(f"  length min/median/max: {lengths.min()}/{int(lengths.median())}/{lengths.max()}")
    print()
    load_sequences()
