from __future__ import annotations

import io
import re
from dataclasses import dataclass

import pandas as pd
from pyteomics import parser as pyteomics_parser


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
    rule: str
    source: str
    summary: str
    note: str
    exception: str | None = None


EXPASY_SOURCE = "ExPASy PeptideCutter-derived"
PSIMS_SOURCE = "PSI-MS"
FOOD_INDUSTRIAL_SOURCE = "Food/industrial proteases"
CUSTOM_SOURCE = "SaltyMeta custom"

DISPLAY_NAME_OVERRIDES = {
    "arg-c": "Arg-C",
    "asp-n": "Asp-N",
    "bnps-skatole": "BNPS-skatole",
    "chymotrypsin high specificity": "Chymotrypsin high specificity",
    "chymotrypsin low specificity": "Chymotrypsin low specificity",
    "clostripain": "Clostripain",
    "cnbr": "CNBr",
    "enterokinase": "Enterokinase",
    "factor xa": "Factor Xa",
    "formic acid": "Formic acid",
    "granzyme b": "Granzyme B",
    "glutamyl endopeptidase": "Glutamyl endopeptidase / Glu-C",
    "hydroxylamine": "Hydroxylamine",
    "iodosobenzoic acid": "Iodosobenzoic acid",
    "lysc": "Lys-C",
    "ntcb": "NTCB",
    "pepsin ph1.3": "Pepsin pH 1.3",
    "pepsin ph2.0": "Pepsin pH 2.0",
    "proteinase k": "Proteinase K",
    "proline endopeptidase": "Proline endopeptidase",
    "staphylococcal peptidase i": "Staphylococcal peptidase I",
    "thermolysin": "Thermolysin",
    "thrombin": "Thrombin",
    "trypsin": "Trypsin",
}

HUMAN_SUMMARIES = {
    "arg-c": "C-terminal cleavage at arginine residues.",
    "asp-n": "N-terminal cleavage before aspartate residues.",
    "bnps-skatole": "Chemical cleavage at tryptophan residues.",
    "cnbr": "Chemical cleavage at methionine residues.",
    "chymotrypsin high specificity": "High-specificity aromatic cleavage, mainly F/Y/W.",
    "chymotrypsin low specificity": "Broader chymotrypsin rule including aromatic and selected hydrophobic residues.",
    "enterokinase": "Cleavage after the canonical acidic enterokinase recognition motif.",
    "factor xa": "Cleavage after the canonical Factor Xa recognition motif.",
    "formic acid": "Chemical cleavage around aspartate residues.",
    "glutamyl endopeptidase": "Glu-C-like cleavage at glutamate residues.",
    "granzyme b": "Granzyme B cleavage after IEPD-like motifs.",
    "hydroxylamine": "Chemical cleavage at N-G motifs.",
    "iodosobenzoic acid": "Chemical cleavage at tryptophan residues.",
    "lysc": "C-terminal cleavage at lysine residues.",
    "ntcb": "Chemical cleavage before cysteine residues.",
    "pepsin ph1.3": "Acidic pepsin cleavage rule for pH 1.3.",
    "pepsin ph2.0": "Acidic pepsin cleavage rule for pH 2.0.",
    "proline endopeptidase": "Cleavage at proline-containing recognition sites.",
    "proteinase k": "Broad cleavage rule for Proteinase K.",
    "staphylococcal peptidase i": "Glu-C-like cleavage rule with staphylococcal peptidase I specificity.",
    "thermolysin": "N-terminal cleavage before selected hydrophobic residues.",
    "thrombin": "Motif-specific thrombin cleavage rule.",
    "trypsin": "C-terminal cleavage after K/R with curated exceptions.",
}


def pretty_rule_name(raw_name: str) -> str:
    if raw_name in DISPLAY_NAME_OVERRIDES:
        return DISPLAY_NAME_OVERRIDES[raw_name]
    if raw_name.startswith("caspase "):
        return raw_name.replace("caspase", "Caspase")
    return " ".join(part.upper() if part in {"xa"} else part.capitalize() for part in raw_name.split())


def rule_note(source: str, pattern: str) -> str:
    return f"{source} regular-expression rule: {pattern}"


def add_enzyme_rule(enzymes: dict[str, EnzymeRule], rule: EnzymeRule) -> None:
    key = rule.name
    if key in enzymes:
        key = f"{rule.name} ({rule.source})"
    enzymes[key] = rule


FOOD_INDUSTRIAL_RULES = [
    EnzymeRule(
        name="Papain (RPG broad)",
        rule="(?<=[AVILFYW])[RK](?=[^V])",
        source=FOOD_INDUSTRIAL_SOURCE,
        summary="Papain screening rule: cleaves after R/K when P2 is A/V/I/L/F/Y/W, excluding P1' V.",
        note="RPG-style plant cysteine protease rule; best interpreted as candidate generation, not kinetic specificity.",
    ),
    EnzymeRule(
        name="Bromelain (RPG broad)",
        rule="[KAY]",
        source=FOOD_INDUSTRIAL_SOURCE,
        summary="Bromelain screening rule: preferential cleavage after K, A, or Y.",
        note="RPG-style pineapple cysteine protease rule for broad food-protein screening.",
    ),
    EnzymeRule(
        name="Ficin (RPG broad)",
        rule="(?<=[AVILFYW])[GSEY]",
        source=FOOD_INDUSTRIAL_SOURCE,
        summary="Ficin screening rule: cleaves after G/S/E/Y when P2 is A/V/I/L/F/Y/W.",
        note="RPG-style fig latex cysteine protease rule.",
    ),
    EnzymeRule(
        name="ProAlanase (RPG)",
        rule="[AP]",
        source=FOOD_INDUSTRIAL_SOURCE,
        summary="ProAlanase rule: preferential cleavage after A or P.",
        note="RPG-style sequencing-grade protease rule.",
    ),
    EnzymeRule(
        name="Elastase (RPG broad)",
        rule="[AVSGLI]",
        source=FOOD_INDUSTRIAL_SOURCE,
        summary="Elastase screening rule: preferential cleavage after A, V, S, G, L, or I.",
        note="RPG-style broad elastase rule.",
    ),
    EnzymeRule(
        name="Alpha-lytic protease / aLP (RPG)",
        rule="[TASV]",
        source=FOOD_INDUSTRIAL_SOURCE,
        summary="Alpha-lytic protease rule: preferential cleavage after T, A, S, or V.",
        note="RPG-style aLP rule.",
    ),
    EnzymeRule(
        name="Fruit bromelain (R-PeptideCutter)",
        rule="(?<=FV)R",
        source=FOOD_INDUSTRIAL_SOURCE,
        summary="Fruit bromelain motif rule: cleavage after R in the F-V-R motif.",
        note="R-PeptideCutter-inspired motif rule.",
    ),
    EnzymeRule(
        name="Stem bromelain (R-PeptideCutter)",
        rule="(?<=R)R",
        source=FOOD_INDUSTRIAL_SOURCE,
        summary="Stem bromelain motif rule: cleavage after the second R in R-R.",
        note="R-PeptideCutter-inspired motif rule; BIOPEP-UWM lists stem bromelain among selectable enzymes.",
    ),
    EnzymeRule(
        name="Ananain (R-PeptideCutter)",
        rule="(?<=FV)R",
        source=FOOD_INDUSTRIAL_SOURCE,
        summary="Ananain motif rule: cleavage after R in the F-V-R motif.",
        note="R-PeptideCutter-inspired pineapple cysteine protease rule.",
    ),
    EnzymeRule(
        name="Papaya proteinase IV (R-PeptideCutter)",
        rule="G",
        source=FOOD_INDUSTRIAL_SOURCE,
        summary="Papaya proteinase motif rule: cleavage after G.",
        note="R-PeptideCutter-inspired papaya protease rule.",
    ),
    EnzymeRule(
        name="Chymopapain (R-PeptideCutter)",
        rule="(?<=[AVLIFW])[RL]",
        source=FOOD_INDUSTRIAL_SOURCE,
        summary="Chymopapain motif rule: cleaves after R/L when P2 is A/V/L/I/F/W.",
        note="R-PeptideCutter-inspired papaya protease rule.",
    ),
    EnzymeRule(
        name="Caricain (R-PeptideCutter)",
        rule="(?<=[AVLIFYW])[RL]",
        source=FOOD_INDUSTRIAL_SOURCE,
        summary="Caricain motif rule: cleaves after R/L when P2 is A/V/L/I/F/Y/W.",
        note="R-PeptideCutter-inspired papaya protease rule.",
    ),
    EnzymeRule(
        name="Chymosin (R-PeptideCutter)",
        rule="[SF](?=[MA])",
        source=FOOD_INDUSTRIAL_SOURCE,
        summary="Chymosin motif rule: cleavage after S/F when followed by M or A.",
        note="R-PeptideCutter-inspired dairy protease rule; use as a simplified screening approximation.",
    ),
    EnzymeRule(
        name="Gastricsin (R-PeptideCutter)",
        rule="Y",
        source=FOOD_INDUSTRIAL_SOURCE,
        summary="Gastricsin motif rule: cleavage after Y.",
        note="R-PeptideCutter-inspired gastric aspartic protease rule.",
    ),
    EnzymeRule(
        name="Chymotrypsinogen B1 (R-PeptideCutter)",
        rule="[FLWY]",
        source=FOOD_INDUSTRIAL_SOURCE,
        summary="Chymotrypsinogen B1 motif rule: cleavage after F, L, W, or Y.",
        note="R-PeptideCutter-inspired rule.",
    ),
    EnzymeRule(
        name="Chymotrypsinogen C (R-PeptideCutter)",
        rule="[FMLWYNQ]",
        source=FOOD_INDUSTRIAL_SOURCE,
        summary="Chymotrypsinogen C motif rule: cleavage after F, M, L, W, Y, N, or Q.",
        note="R-PeptideCutter-inspired rule.",
    ),
    EnzymeRule(
        name="Pancreatic enteropeptidase E (R-PeptideCutter)",
        rule="A",
        source=FOOD_INDUSTRIAL_SOURCE,
        summary="Pancreatic enteropeptidase E motif rule: cleavage after A.",
        note="R-PeptideCutter-inspired rule.",
    ),
    EnzymeRule(
        name="Enteropeptidase E (R-PeptideCutter)",
        rule="K(?=I)",
        source=FOOD_INDUSTRIAL_SOURCE,
        summary="Enteropeptidase E motif rule: cleavage after K when followed by I.",
        note="R-PeptideCutter-inspired motif rule.",
    ),
    EnzymeRule(
        name="Prostasin (R-PeptideCutter)",
        rule="(?<=RKR)K(?=ISGK)",
        source=FOOD_INDUSTRIAL_SOURCE,
        summary="Prostasin high-specificity motif rule: cleavage after K in R-K-R-K-I-S-G-K.",
        note="R-PeptideCutter-inspired high-specificity motif rule.",
    ),
    EnzymeRule(
        name="Elastase 1 (R-PeptideCutter)",
        rule="A",
        source=FOOD_INDUSTRIAL_SOURCE,
        summary="Elastase 1 motif rule: cleavage after A.",
        note="R-PeptideCutter-inspired rule.",
    ),
    EnzymeRule(
        name="Elastase 2 / neutrophil elastase (R-PeptideCutter)",
        rule="[AV]",
        source=FOOD_INDUSTRIAL_SOURCE,
        summary="Elastase 2 motif rule: cleavage after A or V.",
        note="R-PeptideCutter-inspired rule.",
    ),
    EnzymeRule(
        name="Alcalase / alkaline protease (broad food rule)",
        rule="[AEFILMVWY]",
        source=FOOD_INDUSTRIAL_SOURCE,
        summary="Alcalase-like broad screening rule: cleavage after selected small, hydrophobic, aromatic, and E residues.",
        note="Food-industry alkaline proteases are broad-specificity enzymes; this rule is for hypothesis generation.",
    ),
    EnzymeRule(
        name="Alkaline protease (E/M/L screening rule)",
        rule="[EML]",
        source=FOOD_INDUSTRIAL_SOURCE,
        summary="Alkaline protease screening rule emphasizing reported E, M, and L target residues.",
        note="Use together with the broad Alcalase-like rule when prioritizing candidate hydrolysate peptides.",
    ),
    EnzymeRule(
        name="Subtilisin-like alkaline protease",
        rule="[AFILMVWY]",
        source=FOOD_INDUSTRIAL_SOURCE,
        summary="Subtilisin-like screening rule: cleavage after hydrophobic/aromatic residues plus A.",
        note="Approximate rule for industrial alkaline serine protease candidate generation.",
    ),
    EnzymeRule(
        name="Actinase E-like protease",
        rule="[DE]",
        source=FOOD_INDUSTRIAL_SOURCE,
        summary="Actinase E-like screening rule: cleavage after D or E.",
        note="Food/bioprocess protease screening approximation.",
    ),
]


def build_digestion_enzymes() -> dict[str, EnzymeRule]:
    enzymes: dict[str, EnzymeRule] = {}
    for raw_name, pattern in pyteomics_parser.expasy_rules.items():
        if raw_name.endswith("_exception"):
            continue
        display_name = pretty_rule_name(raw_name)
        enzymes[display_name] = EnzymeRule(
            name=display_name,
            rule=pattern,
            source=EXPASY_SOURCE,
            summary=HUMAN_SUMMARIES.get(raw_name, f"Curated {display_name} cleavage rule."),
            note=rule_note(EXPASY_SOURCE, pattern),
            exception=pyteomics_parser.expasy_rules.get(f"{raw_name}_exception"),
        )

    for raw_name, pattern in pyteomics_parser.psims_rules.items():
        display_name = raw_name
        label = f"PSI-MS: {display_name}" if display_name in enzymes else f"{display_name} (PSI-MS)"
        enzymes[label] = EnzymeRule(
            name=display_name,
            rule=pattern,
            source=PSIMS_SOURCE,
            summary=f"PSI-MS controlled-vocabulary cleavage rule for {display_name}.",
            note=rule_note(PSIMS_SOURCE, pattern),
        )

    enzymes["Pepsin-like broad rule (SaltyMeta)"] = EnzymeRule(
        name="Pepsin-like broad rule",
        rule="([FLWY](?=[^P]))",
        source=CUSTOM_SOURCE,
        summary="Simplified broad pepsin-like cleavage after F/L/W/Y, except before P.",
        note="SaltyMeta screening rule retained for food-protein candidate generation.",
    )
    for rule in FOOD_INDUSTRIAL_RULES:
        add_enzyme_rule(enzymes, rule)
    return dict(sorted(enzymes.items(), key=lambda item: (item[1].source, item[0].lower())))


DIGESTION_ENZYMES: dict[str, EnzymeRule] = build_digestion_enzymes()
DIGESTION_SOURCES = sorted({rule.source for rule in DIGESTION_ENZYMES.values()})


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
    if enzyme not in DIGESTION_ENZYMES:
        raise ValueError(f"Unsupported enzyme: {enzyme}")
    seq = normalize_protein_sequence(seq)
    n = len(seq)
    if n < 2:
        return []
    rule = DIGESTION_ENZYMES[enzyme]
    fragments = pyteomics_parser.icleave(
        seq,
        rule.rule,
        missed_cleavages=0,
        min_length=1,
        max_length=n,
        exception=rule.exception,
        regex=True,
    )
    sites = {start + len(peptide) for start, peptide in fragments}
    return sorted(site for site in sites if 0 < site < n)


def digest_segment(record: dict, enzyme: str, missed_cleavages: int) -> list[dict]:
    if enzyme not in DIGESTION_ENZYMES:
        raise ValueError(f"Unsupported enzyme: {enzyme}")
    seq = record["peptide"]
    rule = DIGESTION_ENZYMES[enzyme]
    sites = cleavage_sites(seq, enzyme)
    out = []
    fragments = pyteomics_parser.icleave(
        seq,
        rule.rule,
        missed_cleavages=missed_cleavages,
        min_length=1,
        max_length=len(seq),
        exception=rule.exception,
        regex=True,
    )
    for rel_start, peptide in fragments:
        if not peptide:
            continue
        rel_end = rel_start + len(peptide)
        missed = sum(rel_start < site < rel_end for site in sites)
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
