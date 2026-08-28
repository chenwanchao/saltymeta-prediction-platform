from __future__ import annotations

import base64
import importlib
import io
import json
import re
from pathlib import Path

import digestion as digestion_module
import joblib
import numpy as np
import pandas as pd
import streamlit as st

from features import AA, build_feature_matrix
from properties import PROPERTY_TOOL_CATEGORIES, compute_property_table


digestion_module = importlib.reload(digestion_module)
DIGESTION_ENZYMES = digestion_module.DIGESTION_ENZYMES
DIGESTION_SOURCES = digestion_module.DIGESTION_SOURCES
PROTEIN_TEMPLATE = digestion_module.PROTEIN_TEMPLATE
digest_proteins = digestion_module.digest_proteins
parse_proteins = digestion_module.parse_proteins
parse_uploaded_proteins = digestion_module.parse_uploaded_proteins
validate_proteins = digestion_module.validate_proteins

APP_DIR = Path(__file__).resolve().parent
MODEL_DIR = APP_DIR / "model"
MODEL_FILE = MODEL_DIR / "salty_peptide_advanced_optimized_model.joblib"
MODEL_CARD_FILE = MODEL_DIR / "advanced_optimized_model_card.json"
ASSET_DIR = APP_DIR / "assets"
SAAS_LOGO_FILE = ASSET_DIR / "saas_logo.png"
SIEF_LOGO_FILE = ASSET_DIR / "sief_logo.jpg"
AA_RE = re.compile(r"^[ACDEFGHIKLMNPQRSTVWY]+$")
MAX_PUBLIC_SEQUENCES = 200
MAX_PUBLIC_PROTEINS = 20
MAX_PUBLIC_PROTEIN_AA = 100_000
MAX_DIGESTION_OUTPUT = 50_000
SEQUENCE_COLUMNS = ["sequence_id", "sequence", "length"]
CSV_TEMPLATE = """sequence_id,sequence
QUERY0001,EEE
QUERY0002,AVFDDKVR
QUERY0003,GPGG
"""
TXT_TEMPLATE = """>QUERY0001
EEE
>QUERY0002
AVFDDKVR
>QUERY0003
GPGG
"""
PROTEIN_CSV_TEMPLATE = """protein_id,sequence
protein_example_1,MKWVTFISLLFLFSSAYSRGVFRRDTHKSEIAHRFKDLGE
protein_example_2,MNEKLLDEYKQAVKELKDDDFESVRKFLAKEG
"""


st.set_page_config(page_title="SaltyMeta prediction platform", layout="wide")

st.markdown(
    """
    <style>
    .stApp {
        background:
            linear-gradient(180deg, #f4f8f6 0%, #f7f8fb 42%, #ffffff 100%);
    }
    .block-container {
        padding-top: 1.8rem;
        padding-bottom: 3rem;
    }
    .brand-shell {
        background: linear-gradient(135deg, #0b3b2b 0%, #1f6e69 52%, #c9832e 100%);
        color: white;
        border-radius: 8px;
        padding: 24px 28px;
        margin-bottom: 20px;
        box-shadow: 0 14px 36px rgba(17, 57, 48, 0.18);
    }
    .brand-row {
        display: flex;
        align-items: center;
        gap: 22px;
    }
    .logo-stack {
        display: flex;
        align-items: center;
        gap: 12px;
        flex: 0 0 auto;
    }
    .logo-medallion {
        width: 74px;
        height: 74px;
        border-radius: 50%;
        background: rgba(255, 255, 255, 0.96);
        border: 1px solid rgba(255, 255, 255, 0.72);
        box-shadow: 0 8px 20px rgba(0, 0, 0, 0.16);
        display: flex;
        align-items: center;
        justify-content: center;
        overflow: hidden;
    }
    .logo-medallion img {
        width: 66px;
        height: 66px;
        object-fit: contain;
        display: block;
    }
    .brand-copy h1 {
        font-size: 44px;
        line-height: 1.05;
        margin: 0 0 8px 0;
        letter-spacing: 0;
    }
    .brand-copy p {
        font-size: 16px;
        opacity: 0.94;
        margin: 0;
        max-width: 920px;
    }
    .brand-kicker {
        font-size: 13px;
        font-weight: 700;
        color: #e8f4ef;
        margin-bottom: 8px;
        text-transform: uppercase;
        letter-spacing: 0;
    }
    .section-panel {
        background: #ffffff;
        border: 1px solid #dbe3ea;
        border-radius: 8px;
        padding: 18px 20px 20px;
        box-shadow: 0 4px 18px rgba(34, 48, 74, 0.07);
    }
    .input-focus {
        border: 2px solid #0f7a5f;
        box-shadow: 0 9px 28px rgba(15, 122, 95, 0.11);
    }
    .step-heading {
        display: flex;
        align-items: center;
        gap: 12px;
        margin-bottom: 12px;
    }
    .step-pill {
        width: 34px;
        height: 34px;
        border-radius: 50%;
        background: #0f7a5f;
        color: #ffffff;
        font-weight: 800;
        display: inline-flex;
        align-items: center;
        justify-content: center;
        flex: 0 0 auto;
    }
    .step-title {
        font-size: 27px;
        font-weight: 800;
        color: #12312a;
        line-height: 1.15;
    }
    .step-subtitle {
        color: #5c6c65;
        font-size: 14px;
        margin-top: 2px;
    }
    .ready-strip {
        border: 1px solid #b9ded3;
        background: #effaf6;
        color: #0f5d49;
        border-radius: 8px;
        padding: 10px 12px;
        font-weight: 700;
        margin: 12px 0;
    }
    .template-note {
        color: #5e6b78;
        font-size: 13px;
        line-height: 1.5;
        margin-top: 4px;
    }
    .tool-note {
        color: #5e6b78;
        font-size: 13px;
        line-height: 1.5;
        margin: 2px 0 14px;
    }
    .rule-card {
        border: 1px solid #dbe3ea;
        border-radius: 8px;
        background: #ffffff;
        padding: 12px 14px;
        min-height: 108px;
    }
    .rule-card strong {
        color: #12312a;
    }
    .rule-source {
        color: #0f7a5f;
        display: block;
        font-size: 12px;
        font-weight: 800;
        margin-bottom: 6px;
    }
    .rule-card span {
        color: #5e6b78;
        display: block;
        font-size: 13px;
        line-height: 1.45;
        margin-top: 6px;
    }
    .external-tool-card {
        border: 1px solid #dbe3ea;
        border-radius: 8px;
        background: #ffffff;
        padding: 14px 15px;
        min-height: 176px;
        box-shadow: 0 4px 18px rgba(34, 48, 74, 0.06);
    }
    .external-tool-card a {
        color: #0f7a5f;
        font-size: 17px;
        font-weight: 800;
        text-decoration: none;
    }
    .external-tool-card a:hover {
        color: #0b604b;
        text-decoration: underline;
    }
    .external-tool-purpose {
        color: #253d36;
        font-size: 13px;
        line-height: 1.45;
        margin: 9px 0;
    }
    .external-tool-meta {
        border-top: 1px solid #edf1f5;
        color: #63716c;
        font-size: 12px;
        line-height: 1.4;
        padding-top: 9px;
    }
    .property-hint {
        background: #f7fbf9;
        border-left: 4px solid #0f7a5f;
        color: #29443c;
        font-size: 13px;
        line-height: 1.5;
        padding: 10px 0 10px 13px;
    }
    .model-panel h2 {
        color: #12312a;
        font-size: 26px;
        line-height: 1.15;
        margin: 0 0 18px 0;
        letter-spacing: 0;
    }
    .model-metrics {
        display: grid;
        grid-template-columns: repeat(3, minmax(0, 1fr));
        gap: 16px;
        margin-bottom: 18px;
    }
    .model-label {
        color: #5e6b78;
        font-size: 13px;
        margin-bottom: 6px;
    }
    .model-value {
        color: #12312a;
        font-size: 34px;
        font-weight: 750;
        line-height: 1;
    }
    .metric-card {
        background: #ffffff;
        border: 1px solid #dbe3ea;
        border-radius: 8px;
        padding: 18px 20px;
        min-height: 124px;
        box-shadow: 0 4px 18px rgba(34, 48, 74, 0.07);
    }
    .metric-label {
        color: #5e6b78;
        font-size: 13px;
        margin-bottom: 8px;
    }
    .score {
        color: #12312a;
        font-size: 46px;
        font-weight: 750;
        line-height: 1;
    }
    .band {
        display: inline-block;
        border-radius: 999px;
        padding: 6px 12px;
        font-size: 13px;
        font-weight: 700;
        margin-top: 10px;
    }
    .band-high { background: #e4f5ef; color: #0d684f; }
    .band-mid { background: #fff4df; color: #8a5a00; }
    .band-low { background: #edf1f5; color: #46515c; }
    .small-muted {
        color: #5e6b78;
        font-size: 13px;
        line-height: 1.5;
    }
    div[data-testid="stMetricValue"] {
        color: #12312a;
    }
    div.stButton > button[kind="primary"] {
        background: #0f7a5f;
        border-color: #0f7a5f;
        min-height: 48px;
        font-weight: 800;
    }
    div.stButton > button[kind="primary"]:hover {
        background: #0b604b;
        border-color: #0b604b;
    }
    textarea {
        font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, "Liberation Mono", monospace;
    }
    div[data-testid="stTextArea"] label p,
    div[data-testid="stFileUploader"] label p {
        color: #12312a;
        font-size: 1.08rem;
        font-weight: 800;
    }
    div[data-testid="stTextArea"] textarea {
        border: 2px solid #0f7a5f;
        border-radius: 8px;
        background: #fbfffd;
    }
    div[data-testid="stRadio"] {
        background: #f7fbf9;
        border: 1px solid #cfe6dd;
        border-radius: 8px;
        padding: 10px 12px;
    }
    @media (max-width: 760px) {
        .brand-row {
            align-items: flex-start;
            flex-direction: column;
        }
        .brand-copy h1 {
            font-size: 36px;
        }
        .logo-medallion {
            width: 62px;
            height: 62px;
        }
        .logo-medallion img {
            width: 54px;
            height: 54px;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner=False)
def load_model_package() -> dict:
    return joblib.load(MODEL_FILE)


@st.cache_data(show_spinner=False)
def load_model_card() -> dict:
    return json.loads(MODEL_CARD_FILE.read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def image_data_uri(path: Path) -> str:
    if not path.exists():
        return ""
    mime = "image/png" if path.suffix.lower() == ".png" else "image/jpeg"
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{encoded}"


@st.cache_resource(show_spinner=False)
def load_esm2_8m():
    import esm
    import torch

    model, alphabet = esm.pretrained.esm2_t6_8M_UR50D()
    model.eval()
    model.to("cpu")
    return model, alphabet, torch


@st.cache_data(show_spinner=False)
def embed_sequences(sequence_ids: tuple[str, ...], sequences: tuple[str, ...]) -> pd.DataFrame:
    model, alphabet, torch = load_esm2_8m()
    batch_converter = alphabet.get_batch_converter()
    data = list(zip(sequence_ids, sequences))
    labels, seqs, toks = batch_converter(data)
    vectors = []
    with torch.no_grad():
        output = model(toks, repr_layers=[6], return_contacts=False)
        reps = output["representations"][6].detach().cpu()
        for i, seq in enumerate(seqs):
            vectors.append(reps[i, 1 : len(seq) + 1].mean(0).numpy())
    arr = np.vstack(vectors)
    columns = [f"esm2_t6_8M_UR50D_e{i:04d}" for i in range(arr.shape[1])]
    return pd.DataFrame(arr, index=list(sequence_ids), columns=columns)


def normalize_sequence(raw: object) -> str:
    if pd.isna(raw):
        return ""
    return re.sub(r"\s+", "", str(raw or "")).upper()


def clean_sequence_id(raw: object, fallback: str) -> str:
    if pd.isna(raw):
        return fallback
    value = str(raw or "").strip()
    value = re.sub(r"[^A-Za-z0-9_.-]+", "_", value)
    return value or fallback


def empty_sequence_frame() -> pd.DataFrame:
    return pd.DataFrame(columns=SEQUENCE_COLUMNS)


def make_sequence_ids_unique(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return empty_sequence_frame()
    df = df.copy()
    df["sequence"] = df["sequence"].map(normalize_sequence)
    df["length"] = df["sequence"].str.len()

    used = set()
    sequence_ids = []
    for idx, value in enumerate(df["sequence_id"], 1):
        base = clean_sequence_id(value, f"QUERY{idx:04d}")
        candidate = base
        suffix = 2
        while candidate in used:
            candidate = f"{base}_{suffix}"
            suffix += 1
        used.add(candidate)
        sequence_ids.append(candidate)
    df["sequence_id"] = sequence_ids
    return df[SEQUENCE_COLUMNS]


def parse_sequences(raw: str) -> pd.DataFrame:
    chunks = [part.strip() for part in re.split(r"[\n,;]+", raw) if part.strip()]
    rows = []
    for idx, chunk in enumerate(chunks, 1):
        seq = normalize_sequence(chunk)
        rows.append({"sequence_id": f"QUERY{idx:04d}", "sequence": seq, "length": len(seq)})
    return make_sequence_ids_unique(pd.DataFrame(rows)) if rows else empty_sequence_frame()


def parse_fasta_or_text(raw: str) -> pd.DataFrame:
    lines = [line.strip() for line in raw.splitlines() if line.strip()]
    if not lines:
        return empty_sequence_frame()
    if any(line.startswith(">") for line in lines):
        rows = []
        current_id = None
        current_parts: list[str] = []
        for line in lines:
            if line.startswith(">"):
                if current_id is not None:
                    seq = normalize_sequence("".join(current_parts))
                    rows.append({"sequence_id": current_id, "sequence": seq, "length": len(seq)})
                fallback = f"QUERY{len(rows) + 1:04d}"
                header = line[1:].strip()
                current_id = clean_sequence_id(header.split()[0] if header else "", fallback)
                current_parts = []
            else:
                current_parts.append(line)
        if current_id is not None:
            seq = normalize_sequence("".join(current_parts))
            rows.append({"sequence_id": current_id, "sequence": seq, "length": len(seq)})
        return make_sequence_ids_unique(pd.DataFrame(rows)) if rows else empty_sequence_frame()
    return parse_sequences(raw)


def parse_uploaded_sequences(uploaded_file) -> pd.DataFrame:
    if uploaded_file is None:
        return empty_sequence_frame()
    raw_bytes = uploaded_file.getvalue()
    try:
        text = raw_bytes.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw_bytes.decode("latin-1")

    if uploaded_file.name.lower().endswith(".csv"):
        try:
            table = pd.read_csv(io.StringIO(text))
        except pd.errors.EmptyDataError:
            return empty_sequence_frame()
        if table.empty or len(table.columns) == 0:
            return empty_sequence_frame()
        normalized_cols = {str(col).strip().lower(): col for col in table.columns}
        seq_col = None
        for candidate in ("sequence", "peptide_sequence", "peptide", "seq"):
            if candidate in normalized_cols:
                seq_col = normalized_cols[candidate]
                break
        if seq_col is None:
            seq_col = table.columns[0]
        id_col = None
        for candidate in ("sequence_id", "id", "name", "peptide_id"):
            if candidate in normalized_cols:
                id_col = normalized_cols[candidate]
                break
        rows = []
        for idx, row in table.iterrows():
            fallback = f"QUERY{idx + 1:04d}"
            seq = normalize_sequence(row[seq_col])
            sequence_id = clean_sequence_id(row[id_col], fallback) if id_col is not None else fallback
            if seq:
                rows.append({"sequence_id": sequence_id, "sequence": seq, "length": len(seq)})
        return make_sequence_ids_unique(pd.DataFrame(rows)) if rows else empty_sequence_frame()

    return parse_fasta_or_text(text)


def validate_queries(df: pd.DataFrame) -> list[str]:
    errors = []
    for _, row in df.iterrows():
        seq = row["sequence"]
        if not seq:
            errors.append("Empty sequence detected.")
        elif not AA_RE.fullmatch(seq):
            invalid = "".join(sorted(set(seq) - set(AA)))
            errors.append(f"{row['sequence_id']} contains unsupported residue(s): {invalid}")
    if len(df) > MAX_PUBLIC_SEQUENCES:
        errors.append(f"Please submit no more than {MAX_PUBLIC_SEQUENCES} sequences per run on the public demo.")
    return errors


def prediction_band(score: float, threshold: float) -> tuple[str, str]:
    if score >= 0.75:
        return "High-priority candidate", "band-high"
    if score >= threshold:
        return "Positive or borderline candidate", "band-mid"
    return "Lower-priority candidate", "band-low"


def predict(df: pd.DataFrame, threshold: float) -> pd.DataFrame:
    package = load_model_package()
    traditional = build_feature_matrix(df)
    for col in package["traditional_columns"]:
        if col not in traditional.columns:
            traditional[col] = 0.0
    traditional = traditional[package["traditional_columns"]].reset_index(drop=True)

    embeddings = embed_sequences(tuple(df["sequence_id"]), tuple(df["sequence"]))
    embeddings = embeddings.loc[df["sequence_id"], package["plm_columns"]]
    pcs = package["plm_pca"].transform(package["plm_scaler"].transform(embeddings))
    pc_df = pd.DataFrame(pcs, columns=package["pca_columns"])
    x = pd.concat([traditional, pc_df], axis=1)
    x = x[package["selected_features"]]
    scores = package["model"].predict_proba(x)[:, 1]

    out = df.copy()
    out["salty_prediction_score"] = scores
    out["predicted_label"] = (scores >= threshold).astype(int)
    out["priority_band"] = [prediction_band(float(s), threshold)[0] for s in scores]
    out["prediction_threshold"] = threshold
    return out.sort_values("salty_prediction_score", ascending=False).reset_index(drop=True)


def render_enzyme_rule_cards(selected_enzymes: list[str]) -> None:
    if not selected_enzymes:
        return
    st.markdown("#### Selected cleavage rules")
    columns = st.columns(min(3, len(selected_enzymes)))
    for idx, enzyme in enumerate(selected_enzymes):
        rule = DIGESTION_ENZYMES[enzyme]
        with columns[idx % len(columns)]:
            st.markdown(
                f"""
                <div class="rule-card">
                  <span class="rule-source">{rule.source}</span>
                  <strong>{rule.name}</strong>
                  <span>{rule.summary}</span>
                  <span>{rule.note}</span>
                </div>
                """,
                unsafe_allow_html=True,
            )


def saltymeta_ready_frame(peptides: pd.DataFrame) -> pd.DataFrame:
    if peptides.empty:
        return empty_sequence_frame()
    ready = peptides[["sequence_id", "peptide", "length"]].copy()
    ready = ready.rename(columns={"peptide": "sequence"})
    ready["sequence_id"] = [f"DIGEST{i:05d}" for i in range(1, len(ready) + 1)]
    return ready[SEQUENCE_COLUMNS]


def render_digestion_result(result: pd.DataFrame, protein_count: int) -> None:
    model_range = result[(result["length"] >= 2) & (result["length"] <= 15)].copy()
    st.markdown("### Digestion result")
    st.caption("Latest digestion result. Re-run virtual digestion after changing protein input or digestion settings.")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Proteins", str(protein_count))
    m2.metric("Peptides", f"{len(result):,}")
    m3.metric("2-15 aa candidates", f"{len(model_range):,}")
    m4.metric("Output cap", f"{MAX_DIGESTION_OUTPUT:,}")

    display_cols = [
        "sequence_id",
        "peptide",
        "length",
        "protein_id",
        "enzyme_path",
        "start",
        "end",
        "missed_cleavages",
        "occurrences",
    ]
    st.dataframe(result[display_cols].head(200), width="stretch", hide_index=True)
    st.caption("The preview shows the first 200 rows. Download the CSV for the full filtered result.")

    d1, d2 = st.columns(2)
    with d1:
        st.download_button(
            "Download digestion CSV",
            data=result.to_csv(index=False).encode("utf-8"),
            file_name="saltymeta_virtual_digest_peptides.csv",
            mime="text/csv",
            width="stretch",
        )
    with d2:
        ready = saltymeta_ready_frame(model_range.drop_duplicates("peptide").head(MAX_PUBLIC_SEQUENCES))
        st.download_button(
            "Download SaltyMeta-ready CSV",
            data=ready.to_csv(index=False).encode("utf-8"),
            file_name="saltymeta_ready_digest_peptides.csv",
            mime="text/csv",
            width="stretch",
            disabled=ready.empty,
        )

    if st.button(
        f"Copy first {min(MAX_PUBLIC_SEQUENCES, len(model_range))} model-range peptides to prediction input",
        width="stretch",
        disabled=model_range.empty,
    ):
        ready = saltymeta_ready_frame(model_range.drop_duplicates("peptide").head(MAX_PUBLIC_SEQUENCES))
        st.session_state["sequence_text"] = "\n".join(ready["sequence"].tolist())
        st.success("Candidate peptides were copied into the SaltyMeta prediction input. Switch back to Peptide prediction to run scoring.")


def render_digestion_tool() -> None:
    st.markdown(
        """
        <div class="section-panel input-focus">
          <div class="step-heading">
            <span class="step-pill">1</span>
            <div>
              <div class="step-title">Virtual enzymatic digestion</div>
              <div class="step-subtitle">Digest protein sequences into candidate peptides, then export or copy model-range peptides into SaltyMeta prediction.</div>
            </div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    left, right = st.columns([1.18, 0.82], gap="large")
    with left:
        source = st.radio(
            "Protein source",
            ["Paste FASTA/protein sequence", "Upload protein file"],
            horizontal=True,
            label_visibility="collapsed",
        )
        if source == "Paste FASTA/protein sequence":
            protein_text = st.text_area(
                "Protein sequences",
                value=st.session_state.get("protein_text", PROTEIN_TEMPLATE),
                height=230,
                placeholder=">protein_1\nMKWVTFISLLFLFSSAYSRGVFRRDTHKSEIAHRFKDLGE",
                help="FASTA input is recommended for multiple proteins. Standard 20 amino acid residues are supported.",
            )
            proteins = parse_proteins(protein_text)
        else:
            t1, t2 = st.columns(2)
            with t1:
                st.download_button(
                    "Download FASTA template",
                    data=PROTEIN_TEMPLATE.encode("utf-8"),
                    file_name="saltymeta_protein_digest_template.fasta",
                    mime="text/plain",
                    width="stretch",
                )
            with t2:
                st.download_button(
                    "Download protein CSV template",
                    data=PROTEIN_CSV_TEMPLATE.encode("utf-8"),
                    file_name="saltymeta_protein_digest_template.csv",
                    mime="text/csv",
                    width="stretch",
                )
            st.markdown(
                '<div class="template-note">CSV template columns: <b>protein_id</b> and <b>sequence</b>. FASTA, TXT, FA, and CSV files are accepted.</div>',
                unsafe_allow_html=True,
            )
            uploaded_protein = st.file_uploader(
                "Upload protein sequence file",
                type=["fasta", "fa", "txt", "csv"],
                accept_multiple_files=False,
            )
            proteins = parse_uploaded_proteins(uploaded_protein)

        if not proteins.empty:
            st.markdown(
                f'<div class="ready-strip">{len(proteins)} protein(s), {int(proteins["length"].sum()):,} total amino acids loaded</div>',
                unsafe_allow_html=True,
            )
            st.dataframe(proteins.head(8), width="stretch", hide_index=True)
        else:
            st.info("No protein sequences loaded yet.")

    with right:
        st.markdown(
            f"""
            <div class="section-panel model-panel">
              <h2>Digestion setup</h2>
              <p class="small-muted">
              This module applies {len(DIGESTION_ENZYMES)} curated cleavage rules from Pyteomics
              ExPASy/PSI-MS definitions plus expanded plant, papaya, pineapple, and industrial food-protease screening rules.
              </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown("### Public digestion limit")
        st.caption(f"Up to {MAX_PUBLIC_PROTEINS} proteins and {MAX_PUBLIC_PROTEIN_AA:,} total amino acids per run.")
        st.markdown("### SaltyMeta model range")
        st.caption("The downstream prediction model was trained on short peptides from 2 to 15 amino acids.")

    st.markdown("### 2. Select digestion conditions")
    c1, c2 = st.columns([1.25, 0.75], gap="large")
    with c1:
        selected_sources = st.multiselect(
            "Rule source(s)",
            options=DIGESTION_SOURCES,
            default=[source for source in DIGESTION_SOURCES if source != "PSI-MS"],
            help="ExPASy-derived and food/industrial protease rules are shown by default. Add PSI-MS for additional controlled-vocabulary definitions.",
        )
        enzyme_options = [
            name for name, rule in DIGESTION_ENZYMES.items()
            if rule.source in selected_sources
        ]
        default_enzymes = ["Trypsin"] if "Trypsin" in enzyme_options else enzyme_options[:1]
        enzymes = st.multiselect(
            "Enzyme(s)",
            options=enzyme_options,
            default=default_enzymes,
            help=f"Select one or multiple digestion rules. {len(enzyme_options)} rule(s) are available under the selected source filter.",
        )
        st.caption("Food-protein screening shortcuts: search papain, bromelain, ficin, Alcalase, alkaline protease, chymopapain, or caricain.")
        digestion_mode = st.radio(
            "Digestion mode",
            ["Parallel digestion", "Sequential digestion"],
            horizontal=True,
            help="Parallel mode digests the original protein with each enzyme independently. Sequential mode applies enzymes in the selected order.",
        )
    with c2:
        missed_cleavages = st.slider("Missed cleavages", 0, 3, 0, 1)
        length_range = st.slider("Peptide length filter", 1, 50, (2, 15), 1)
        unique_only = st.checkbox("Collapse duplicate peptide sequences", value=True)

    render_enzyme_rule_cards(enzymes)
    run_digest = st.button("Run virtual digestion", type="primary", width="stretch")

    if run_digest:
        errors = validate_proteins(proteins, MAX_PUBLIC_PROTEINS, MAX_PUBLIC_PROTEIN_AA)
        if not enzymes:
            errors.append("Please select at least one enzyme.")
        if length_range[0] > length_range[1]:
            errors.append("Minimum peptide length cannot exceed maximum peptide length.")
        if errors:
            for error in errors:
                st.error(error)
            return

        result = digest_proteins(
            proteins=proteins,
            enzymes=enzymes,
            missed_cleavages=missed_cleavages,
            min_length=length_range[0],
            max_length=length_range[1],
            mode=digestion_mode,
            unique_only=unique_only,
            max_output_peptides=MAX_DIGESTION_OUTPUT,
        )
        if result.empty:
            st.warning("No peptides matched the selected digestion and length settings.")
            st.session_state.pop("digestion_result", None)
            return

        st.session_state["digestion_result"] = result
        st.session_state["digestion_protein_count"] = len(proteins)

    latest_result = st.session_state.get("digestion_result")
    if isinstance(latest_result, pd.DataFrame) and not latest_result.empty:
        render_digestion_result(
            latest_result,
            int(st.session_state.get("digestion_protein_count", len(proteins))),
        )

    with st.expander("Scope of the virtual digestion module", expanded=False):
        st.write(
            "This implementation uses deterministic regular-expression cleavage rules to support candidate generation and platform usability. "
            "The expanded food/industrial protease panel covers common plant and processing enzymes such as papain, bromelain, ficin, chymopapain, caricain, and Alcalase-like alkaline proteases. "
            "For a manuscript, describe it as an in silico screening utility rather than a replacement for curated digestion engines such as BIOPEP-UWM or ExPASy PeptideCutter."
        )
        st.write("Recommended downstream use: digest protein sequences, keep 2-15 aa peptides, export the candidate list, and prioritize them with SaltyMeta before experimental validation.")


def render_external_tool_cards(tools: list[dict[str, str]]) -> None:
    columns = st.columns(3)
    for idx, tool in enumerate(tools):
        with columns[idx % 3]:
            st.markdown(
                f"""
                <div class="external-tool-card">
                  <a href="{tool['url']}" target="_blank" rel="noopener noreferrer">{tool['name']}</a>
                  <div class="external-tool-purpose">{tool['purpose']}</div>
                  <div class="external-tool-meta"><strong>Input:</strong> {tool['input']}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def render_property_result(result: pd.DataFrame, ph: float) -> None:
    st.markdown("### Property calculation result")
    charge_col = f"net_charge_ph_{ph:.1f}"
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Sequences", f"{len(result):,}")
    m2.metric("Median pI", f"{result['isoelectric_point_pi'].median():.2f}")
    m3.metric("Median GRAVY", f"{result['gravy'].median():.2f}")
    m4.metric("Hydrophobicity watch", str((result["solubility_screening_hint"] == "Hydrophobicity watch").sum()))

    display_cols = [
        "sequence_id",
        "sequence",
        "length",
        "molecular_weight_da",
        "isoelectric_point_pi",
        charge_col,
        "gravy",
        "hydrophobic_fraction",
        "polar_fraction",
        "acidic_fraction",
        "basic_fraction",
        "aromaticity",
        "aliphatic_index",
        "extinction_coefficient_280_reduced",
        "solubility_screening_hint",
    ]
    st.dataframe(result[display_cols], width="stretch", hide_index=True)
    st.download_button(
        "Download property CSV",
        data=result.to_csv(index=False).encode("utf-8"),
        file_name="saltymeta_peptide_properties.csv",
        mime="text/csv",
        width="stretch",
    )


def render_property_toolkit() -> None:
    st.markdown(
        """
        <div class="section-panel input-focus">
          <div class="step-heading">
            <span class="step-pill">1</span>
            <div>
              <div class="step-title">Peptide property toolkit</div>
              <div class="step-subtitle">Calculate core peptide properties locally, then open specialized tools for solubility, safety, and ADME-related checks.</div>
            </div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    left, right = st.columns([1.18, 0.82], gap="large")
    with left:
        input_source = st.radio(
            "Property input source",
            ["Paste sequences", "Upload file"],
            horizontal=True,
            label_visibility="collapsed",
            key="property_input_source",
        )
        default_sequence = st.session_state.get("sequence_text", "EEE\nAVFDDKVR\nGPGG")
        if input_source == "Paste sequences":
            sequence_text = st.text_area(
                "Peptide sequences for property calculation",
                value=default_sequence,
                height=190,
                placeholder="EEE\nAVFDDKVR\n>candidate_3\nGPGG",
                help="Accepted residues: A, C, D, E, F, G, H, I, K, L, M, N, P, Q, R, S, T, V, W, Y.",
                key="property_sequence_text",
            )
            queries = parse_fasta_or_text(sequence_text)
        else:
            t1, t2 = st.columns(2)
            with t1:
                st.download_button(
                    "Download property CSV template",
                    data=CSV_TEMPLATE.encode("utf-8"),
                    file_name="saltymeta_property_template.csv",
                    mime="text/csv",
                    width="stretch",
                    key="property_csv_template",
                )
            with t2:
                st.download_button(
                    "Download property TXT/FASTA template",
                    data=TXT_TEMPLATE.encode("utf-8"),
                    file_name="saltymeta_property_template.txt",
                    mime="text/plain",
                    width="stretch",
                    key="property_txt_template",
                )
            st.markdown(
                '<div class="template-note">CSV template columns: <b>sequence_id</b> and <b>sequence</b>. TXT/FASTA accepts one sequence per line or FASTA records.</div>',
                unsafe_allow_html=True,
            )
            uploaded_file = st.file_uploader(
                "Upload peptide file for property calculation",
                type=["csv", "txt", "fasta", "fa"],
                accept_multiple_files=False,
                key="property_file_upload",
            )
            queries = parse_uploaded_sequences(uploaded_file)

        if not queries.empty:
            st.markdown(
                f'<div class="ready-strip">{len(queries)} sequence(s) ready for property calculation</div>',
                unsafe_allow_html=True,
            )
            st.dataframe(queries.head(8), width="stretch", hide_index=True)
        else:
            st.info("No sequences loaded yet.")

        ph = st.slider("Charge calculation pH", 0.0, 14.0, 7.0, 0.1)
        calculate_clicked = st.button("Calculate peptide properties", type="primary", width="stretch")

    with right:
        st.markdown(
            """
            <div class="section-panel model-panel">
              <h2>Integrated outputs</h2>
              <p class="small-muted">
              The internal calculator reports molecular weight, pI, net charge at the selected pH,
              GRAVY, charge density, hydrophobic/polar/acidic/basic fractions, aromaticity,
              aliphatic index, reduced 280-nm extinction coefficient, and a simple solubility screening hint.
              </p>
              <div class="property-hint">
                External predictors are linked for endpoints that require dedicated models:
                water solubility, toxicity, allergenicity, absorption or bioavailability proxies, and hemolysis.
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown("### Calculation scope")
        st.caption("The direct calculator supports standard unmodified amino-acid sequences. Use structure-based tools when termini, salts, or chemical modifications must be represented explicitly.")
        st.markdown("### Public demo limit")
        st.caption(f"Up to {MAX_PUBLIC_SEQUENCES} sequences per property run.")

    if calculate_clicked:
        errors = validate_queries(queries)
        if queries.empty:
            errors.append("Please paste sequences or upload a sequence file first.")
        if errors:
            for error in errors:
                st.error(error)
        else:
            result = compute_property_table(queries, ph)
            st.session_state["property_result"] = result
            st.session_state["property_ph"] = ph

    latest_property_result = st.session_state.get("property_result")
    if isinstance(latest_property_result, pd.DataFrame) and not latest_property_result.empty:
        latest_ph = float(st.session_state.get("property_ph", ph))
        render_property_result(latest_property_result, latest_ph)

    st.markdown("### External specialized predictors")
    st.caption("These links are provided as free research-oriented resources or publicly accessible web tools. Availability and input limits are controlled by each external site.")
    tabs = st.tabs(list(PROPERTY_TOOL_CATEGORIES.keys()))
    for tab, tools in zip(tabs, PROPERTY_TOOL_CATEGORIES.values()):
        with tab:
            render_external_tool_cards(tools)

    with st.expander("How to interpret this module", expanded=False):
        st.write(
            "Directly calculated properties are deterministic descriptors and are useful for comparing candidate peptides before synthesis or sensory validation. "
            "Specialized endpoints such as toxicity, allergenicity, hemolysis, and ADME-related behavior depend on model-specific training sets and should be reported as screening evidence rather than experimental confirmation."
        )
        st.write(
            "For manuscript use, describe this module as a companion candidate-characterization and external-safety-screening gateway integrated into the public SaltyMeta platform."
        )


model_card = load_model_card()
metrics = model_card["metrics"]
saas_logo = image_data_uri(SAAS_LOGO_FILE)
sief_logo = image_data_uri(SIEF_LOGO_FILE)

st.markdown(
    f"""
    <div class="brand-shell">
      <div class="brand-row">
        <div class="logo-stack">
          <div class="logo-medallion"><img src="{saas_logo}" alt="Shanghai Academy of Agricultural Sciences logo"></div>
          <div class="logo-medallion"><img src="{sief_logo}" alt="SIEF logo"></div>
        </div>
        <div class="brand-copy">
          <div class="brand-kicker">Shanghai Academy of Agricultural Sciences · SIEF</div>
          <h1>SaltyMeta</h1>
          <p>AI-guided discovery of saltiness-related peptides with potential to enable sodium reduction while preserving sensory saltiness.</p>
        </div>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

tool_mode = st.radio(
    "SaltyMeta tool",
    ["Peptide prediction", "Virtual digestion", "Property toolkit"],
    horizontal=True,
    label_visibility="collapsed",
)
st.markdown(
    '<div class="tool-note">Freely accessible for research-use candidate prioritization. Use <b>Peptide prediction</b> for direct salty peptide scoring, <b>Virtual digestion</b> to generate candidate peptides from protein sequences, or <b>Property toolkit</b> for core peptide descriptors and links to specialized property predictors.</div>',
    unsafe_allow_html=True,
)

if tool_mode == "Virtual digestion":
    render_digestion_tool()
    st.stop()

if tool_mode == "Property toolkit":
    render_property_toolkit()
    st.stop()

left, right = st.columns([1.18, 0.82], gap="large")

with left:
    st.markdown(
        """
        <div class="section-panel input-focus">
          <div class="step-heading">
            <span class="step-pill">1</span>
            <div>
              <div class="step-title">Enter peptide sequences</div>
              <div class="step-subtitle">Paste sequences or upload a CSV/TXT/FASTA file for batch prediction.</div>
            </div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    input_source = st.radio(
        "Sequence source",
        ["Paste sequences", "Upload file"],
        horizontal=True,
        label_visibility="collapsed",
    )
    default_sequence = st.session_state.get("sequence_text", "EEE\nAVFDDKVR\nGPGG")
    uploaded_file = None
    if input_source == "Paste sequences":
        sequence_text = st.text_area(
            "Peptide sequences",
            value=default_sequence,
            height=190,
            placeholder="EEE\nAVFDDKVR\n>candidate_3\nGPGG",
            help="Accepted residues: A, C, D, E, F, G, H, I, K, L, M, N, P, Q, R, S, T, V, W, Y.",
        )
        queries = parse_fasta_or_text(sequence_text)
    else:
        t1, t2 = st.columns(2)
        with t1:
            st.download_button(
                "Download CSV template",
                data=CSV_TEMPLATE.encode("utf-8"),
                file_name="saltymeta_sequence_template.csv",
                mime="text/csv",
                width="stretch",
            )
        with t2:
            st.download_button(
                "Download TXT/FASTA template",
                data=TXT_TEMPLATE.encode("utf-8"),
                file_name="saltymeta_sequence_template.txt",
                mime="text/plain",
                width="stretch",
            )
        st.markdown(
            '<div class="template-note">CSV template columns: <b>sequence_id</b> and <b>sequence</b>. TXT/FASTA accepts one sequence per line or FASTA records.</div>',
            unsafe_allow_html=True,
        )
        uploaded_file = st.file_uploader(
            "Upload peptide sequence file",
            type=["csv", "txt", "fasta", "fa"],
            accept_multiple_files=False,
        )
        queries = parse_uploaded_sequences(uploaded_file)

    if not queries.empty:
        st.markdown(
            f'<div class="ready-strip">{len(queries)} sequence(s) ready for prediction</div>',
            unsafe_allow_html=True,
        )
        st.dataframe(queries.head(8), width="stretch", hide_index=True)
    else:
        st.info("No sequences loaded yet.")

    threshold = st.slider("Classification threshold", 0.10, 0.90, 0.50, 0.05)
    predict_clicked = st.button("Run SaltyMeta prediction", type="primary", width="stretch")

with right:
    st.markdown(
        f"""
        <div class="section-panel model-panel">
          <h2>Model summary</h2>
          <div class="model-metrics">
            <div>
              <div class="model-label">Test ROC-AUC</div>
              <div class="model-value">{metrics['test_roc_auc']:.3f}</div>
            </div>
            <div>
              <div class="model-label">Test PR-AUC</div>
              <div class="model-value">{metrics['test_pr_auc']:.3f}</div>
            </div>
            <div>
              <div class="model-label">Features</div>
              <div class="model-value">{model_card["n_selected_features"]}</div>
            </div>
          </div>
          <p class="small-muted">
          Advanced optimized model: traditional descriptors + frozen ESM2-8M embeddings,
          PCA95 dimensionality reduction, top-300 ExtraTrees feature filtering, and ExtraTrees classification.
          </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("### Accepted input")
    st.caption("Short peptides using standard one-letter amino acid codes.")
    st.code("A C D E F G H I K L M N P Q R S T V W Y", language="text")
    st.markdown("### Public demo limit")
    st.caption(f"Up to {MAX_PUBLIC_SEQUENCES} sequences per prediction run.")

if predict_clicked:
    errors = validate_queries(queries)
    if queries.empty:
        errors.append("Please paste sequences or upload a sequence file first.")
    if errors:
        for error in errors:
            st.error(error)
    else:
        outside_range = queries[(queries["length"] < 2) | (queries["length"] > 15)]
        if not outside_range.empty:
            st.warning("One or more sequences are outside the 2-15 aa training length range; interpret scores as extrapolations.")
        with st.spinner("Loading ESM2-8M and calculating prediction scores..."):
            result = predict(queries, threshold)

        top = result.iloc[0]
        score = float(top["salty_prediction_score"])
        band, band_class = prediction_band(score, threshold)
        st.markdown("### Prediction result")
        a, b, c = st.columns([1.0, 1.0, 1.0], gap="large")
        with a:
            st.markdown(
                f"""
                <div class="metric-card">
                  <div class="metric-label">Salty prediction score</div>
                  <div class="score">{score:.3f}</div>
                  <span class="band {band_class}">{band}</span>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with b:
            st.markdown(
                f"""
                <div class="metric-card">
                  <div class="metric-label">Predicted class at threshold {threshold:.2f}</div>
                  <div class="score">{'Positive' if int(top['predicted_label']) else 'Negative'}</div>
                  <p class="small-muted">Higher scores indicate stronger model-assigned salty or saltiness-enhancing potential.</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with c:
            st.markdown(
                f"""
                <div class="metric-card">
                  <div class="metric-label">Sequence and length</div>
                  <div class="score" style="font-size: 30px;">{top['sequence']}</div>
                  <p class="small-muted">{int(top['length'])} amino acids</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        st.progress(int(round(min(max(score, 0.0), 1.0) * 100)))

        st.dataframe(
            result[[
                "sequence_id",
                "sequence",
                "length",
                "salty_prediction_score",
                "predicted_label",
                "priority_band",
            ]],
            width="stretch",
            hide_index=True,
        )
        st.download_button(
            "Download prediction CSV",
            data=result.to_csv(index=False).encode("utf-8"),
            file_name="saltymeta_predictions.csv",
            mime="text/csv",
            width="stretch",
        )

st.markdown("---")
info_left, info_right = st.columns([1, 1], gap="large")
with info_left:
    with st.expander("Scope and interpretation", expanded=False):
        st.write(
            "The score is a model-derived prioritization value from 0 to 1. It should be used to rank candidate peptides before experimental validation, not as proof of sensory activity."
        )
        st.write("The benchmark used 580 short peptides, with 280 positive and 300 negative examples.")
with info_right:
    with st.expander("Input constraints", expanded=False):
        st.write("Accepted residues: A, C, D, E, F, G, H, I, K, L, M, N, P, Q, R, S, T, V, W, Y.")
        st.write("The training data covered short peptides from 2 to 15 amino acids.")
