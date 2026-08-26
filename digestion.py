from __future__ import annotations

import io
import re
from dataclasses import dataclass

import pandas as pd


AA = set("ACDEFGHIKLMNPQRSTVWY")
PROTEIN_COLUMNS = ["protein_id", "sequence", "length"]
PEPTIDE_COLUMNS = [
    "sequence_id",
    "protein_id",
    "enzyme_path",
    "peptide",
    "length",
    "start",
    "end",
    "missed_cleavages",
]

PROTEIN_TEMPLATE = """>protein_example_1
MKWVTFISLLFLFSSAYSRGVFRRDTHKSEIAHRFKDLGE
>protein_example_2
MNEKLLDEYKQAVKELKDDDFESVRKFLAKEG
"""


@dataclass(frozen=True)
class EnzymeRule:
    name: str
    summary: str
    note: str


DIGESTION_ENZYMES: dict[str, EnzymeRule] = {
    "Trypsin": EnzymeRule(
        "Trypsin",
        "C-terminal cleavage after K/R, except before P.",
        "Common gastrointestinal and proteomics rule.",
    ),
    "Chymotrypsin high specificity": EnzymeRule(
        "Chymotrypsin high specificity",
        "C-terminal cleavage after F/W/Y, except before P.",
        "High-specificity aromatic cleavage rule.",
    ),
    "Pepsin-like broad rule": EnzymeRule(
        "Pepsin-like broad rule",
        "C-terminal cleavage after F/L/W/Y, except before P.",
        "Simplified screening rule for acidic pepsin-like digestion.",
    ),
    "Glu-C": EnzymeRule(
        "Glu-C",
        "C-terminal cleavage after E.",
        "Simplified V8 protease rule.",
    ),
    "Lys-C": EnzymeRule(
        "Lys-C",
        "C-terminal cleavage after K.",
        "Common lysine-specific endoproteinase rule.",
    ),
    "Arg-C": EnzymeRule(
        "Arg-C",
        "C-terminal cleavage after R.",
        "Common arginine-specific rule.",
    ),
    "Asp-N": EnzymeRule(
        "Asp-N",
        "N-terminal cleavage before D.",
        "Common aspartate N-terminal rule.",
    ),
    "Thermolysin-like": EnzymeRule(
        "Thermolysin-like",
        "N-terminal cleavage before A/F/I/L/M/V.",
        "Simplified hydrophobic-residue rule.",
    ),
    "CNBr": EnzymeRule(
        "CNBr",
        "Chemical cleavage after M.",
        "Cyanogen bromide chemical cleavage rule.",
    ),
}


def normalize_protein_sequence(raw: object) -> str:
    if pd.isna(raw):
        return ""
    return re.sub(r"\s+", "", str(raw or "")).upper()


def clean_protein_id(raw: object, fallback: str) -> str:
    if pd.isna(raw):
        return fallback
    value = str(raw or "").strip()
    value = re.sub(r"[^A-Za-z0-9_.-]+", "_", value)
    return value or fallback


def empty_protein_frame() -> pd.DataFrame:
    return pd.DataFrame(columns=PROTEIN_COLUMNS)


def make_protein_ids_unique(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return empty_protein_frame()
    df = df.copy()
    df["sequence"] = df["sequence"].map(normalize_protein_sequence)
    df["length"] = df["sequence"].str.len()

    used = set()
    protein_ids = []
    for idx, value in enumerate(df["protein_id"], 1):
        base = clean_protein_id(value, f"PROTEIN{idx:04d}")
        candidate = base
        suffix = 2
        while candidate in used:
            candidate = f"{base}_{suffix}"
            suffix += 1
        used.add(candidate)
        protein_ids.append(candidate)
    df["protein_id"] = protein_ids
    return df[PROTEIN_COLUMNS]


def parse_proteins(raw: str) -> pd.DataFrame:
    lines = [line.strip() for line in raw.splitlines() if line.strip()]
    if not lines:
        return empty_protein_frame()

    if any(line.startswith(">") for line in lines):
        rows = []
        current_id = None
        current_parts: list[str] = []
        for line in lines:
            if line.startswith(">"):
                if current_id is not None:
                    seq = normalize_protein_sequence("".join(current_parts))
                    rows.append({"protein_id": current_id, "sequence": seq, "length": len(seq)})
                fallback = f"PROTEIN{len(rows) + 1:04d}"
                header = line[1:].strip()
                current_id = clean_protein_id(header.split()[0] if header else "", fallback)
                current_parts = []
            else:
                current_parts.append(line)
        if current_id is not None:
            seq = normalize_protein_sequence("".join(current_parts))
            rows.append({"protein_id": current_id, "sequence": seq, "length": len(seq)})
        return make_protein_ids_unique(pd.DataFrame(rows)) if rows else empty_protein_frame()

    seq = normalize_protein_sequence("".join(lines))
    if not seq:
        return empty_protein_frame()
    return make_protein_ids_unique(pd.DataFrame([{"protein_id": "PROTEIN0001", "sequence": seq, "length": len(seq)}]))


def parse_uploaded_proteins(uploaded_file) -> pd.DataFrame:
    if uploaded_file is None:
        return empty_protein_frame()
    raw_bytes = uploaded_file.getvalue()
    try:
        text = raw_bytes.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw_bytes.decode("latin-1")

    if uploaded_file.name.lower().endswith(".csv"):
        try:
            table = pd.read_csv(io.StringIO(text))
        except pd.errors.EmptyDataError:
            return empty_protein_frame()
        if table.empty or len(table.columns) == 0:
            return empty_protein_frame()
        normalized_cols = {str(col).strip().lower(): col for col in table.columns}
        seq_col = None
        for candidate in ("sequence", "protein_sequence", "protein", "seq"):
            if candidate in normalized_cols:
                seq_col = normalized_cols[candidate]
                break
        if seq_col is None:
            seq_col = table.columns[0]
        id_col = None
        for candidate in ("protein_id", "id", "name", "accession"):
            if candidate in normalized_cols:
                id_col = normalized_cols[candidate]
                break
        rows = []
        for idx, row in table.iterrows():
            fallback = f"PROTEIN{idx + 1:04d}"
            seq = normalize_protein_sequence(row[seq_col])
            protein_id = clean_protein_id(row[id_col], fallback) if id_col is not None else fallback
            if seq:
                rows.append({"protein_id": protein_id, "sequence": seq, "length": len(seq)})
        return make_protein_ids_unique(pd.DataFrame(rows)) if rows else empty_protein_frame()

    return parse_proteins(text)


def validate_proteins(df: pd.DataFrame, max_proteins: int, max_total_aa: int) -> list[str]:
    errors = []
    if df.empty:
        errors.append("Please paste or upload at least one protein sequence.")
        return errors
    if len(df) > max_proteins:
        errors.append(f"Please submit no more than {max_proteins} proteins per digestion run.")
    total_aa = int(df["length"].sum())
    if total_aa > max_total_aa:
        errors.append(f"Please submit no more than {max_total_aa:,} total amino acids per digestion run.")
    for _, row in df.iterrows():
        seq = row["sequence"]
        if not seq:
            errors.append(f"{row['protein_id']} is empty.")
        invalid = "".join(sorted(set(seq) - AA))
        if invalid:
            errors.append(f"{row['protein_id']} contains unsupported residue(s): {invalid}")
    return errors


def cleavage_sites(seq: str, enzyme: str) -> list[int]:
    n = len(seq)
    sites: set[int] = set()
    if n < 2:
        return []

    def add_after(index: int) -> None:
        if 0 < index + 1 < n:
            sites.add(index + 1)

    def add_before(index: int) -> None:
        if 0 < index < n:
            sites.add(index)

    if enzyme == "Trypsin":
        for i, aa in enumerate(seq):
            if aa in "KR" and (i + 1 == n or seq[i + 1] != "P"):
                add_after(i)
    elif enzyme == "Chymotrypsin high specificity":
        for i, aa in enumerate(seq):
            if aa in "FWY" and (i + 1 == n or seq[i + 1] != "P"):
                add_after(i)
    elif enzyme == "Pepsin-like broad rule":
        for i, aa in enumerate(seq):
            if aa in "FLWY" and (i + 1 == n or seq[i + 1] != "P"):
                add_after(i)
    elif enzyme == "Glu-C":
        for i, aa in enumerate(seq):
            if aa == "E":
                add_after(i)
    elif enzyme == "Lys-C":
        for i, aa in enumerate(seq):
            if aa == "K":
                add_after(i)
    elif enzyme == "Arg-C":
        for i, aa in enumerate(seq):
            if aa == "R":
                add_after(i)
    elif enzyme == "Asp-N":
        for i, aa in enumerate(seq):
            if aa == "D":
                add_before(i)
    elif enzyme == "Thermolysin-like":
        for i, aa in enumerate(seq):
            if aa in "AFILMV":
                add_before(i)
    elif enzyme == "CNBr":
        for i, aa in enumerate(seq):
            if aa == "M":
                add_after(i)
    else:
        raise ValueError(f"Unsupported enzyme: {enzyme}")

    return sorted(sites)


def digest_segment(record: dict, enzyme: str, missed_cleavages: int) -> list[dict]:
    seq = record["peptide"]
    boundaries = [0, *cleavage_sites(seq, enzyme), len(seq)]
    out = []
    for left_idx in range(len(boundaries) - 1):
        for missed in range(missed_cleavages + 1):
            right_idx = left_idx + missed + 1
            if right_idx >= len(boundaries):
                continue
            rel_start = boundaries[left_idx]
            rel_end = boundaries[right_idx]
            peptide = seq[rel_start:rel_end]
            if not peptide:
                continue
            start = record["start0"] + rel_start
            end = record["start0"] + rel_end
            previous_path = record.get("enzyme_path", "")
            enzyme_path = f"{previous_path} > {enzyme}" if previous_path else enzyme
            out.append(
                {
                    "protein_id": record["protein_id"],
                    "enzyme_path": enzyme_path,
                    "peptide": peptide,
                    "length": len(peptide),
                    "start0": start,
                    "end0": end,
                    "missed_cleavages": record.get("missed_cleavages", 0) + missed,
                }
            )
    return out


def digest_proteins(
    proteins: pd.DataFrame,
    enzymes: list[str],
    missed_cleavages: int,
    min_length: int,
    max_length: int,
    mode: str,
    unique_only: bool,
    max_output_peptides: int,
) -> pd.DataFrame:
    if proteins.empty or not enzymes:
        return pd.DataFrame(columns=PEPTIDE_COLUMNS)

    base_records = [
        {
            "protein_id": row["protein_id"],
            "enzyme_path": "",
            "peptide": row["sequence"],
            "length": int(row["length"]),
            "start0": 0,
            "end0": int(row["length"]),
            "missed_cleavages": 0,
        }
        for _, row in proteins.iterrows()
    ]

    records = []
    if mode == "Sequential digestion":
        current = base_records
        for enzyme in enzymes:
            next_records = []
            for record in current:
                next_records.extend(digest_segment(record, enzyme, missed_cleavages))
            current = next_records
        records = current
    else:
        for enzyme in enzymes:
            for record in base_records:
                records.extend(digest_segment(record, enzyme, missed_cleavages))

    filtered = [
        record
        for record in records
        if min_length <= record["length"] <= max_length
    ]
    if not filtered:
        return pd.DataFrame(columns=PEPTIDE_COLUMNS)

    df = pd.DataFrame(filtered)
    df["start"] = df["start0"] + 1
    df["end"] = df["end0"]
    df = df.drop(columns=["start0", "end0"])

    sort_cols = ["peptide", "length", "protein_id", "start", "end", "enzyme_path"]
    df = df.sort_values(sort_cols).reset_index(drop=True)
    if unique_only:
        df = (
            df.groupby("peptide", as_index=False)
            .agg(
                protein_id=("protein_id", lambda x: ";".join(sorted(set(map(str, x)))[:8])),
                enzyme_path=("enzyme_path", lambda x: ";".join(sorted(set(map(str, x)))[:4])),
                length=("length", "first"),
                start=("start", "min"),
                end=("end", "max"),
                missed_cleavages=("missed_cleavages", "min"),
                occurrences=("peptide", "size"),
            )
            .sort_values(["length", "peptide"])
            .reset_index(drop=True)
        )
    else:
        df["occurrences"] = 1
        df = df.sort_values(["length", "peptide", "protein_id", "start"]).reset_index(drop=True)

    df = df.head(max_output_peptides).copy()
    df.insert(0, "sequence_id", [f"DIGEST{i:05d}" for i in range(1, len(df) + 1)])
    return df
