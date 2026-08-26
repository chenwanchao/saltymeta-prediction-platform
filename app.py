from __future__ import annotations

import base64
import io
import json
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from features import AA, build_feature_matrix


APP_DIR = Path(__file__).resolve().parent
MODEL_DIR = APP_DIR / "model"
MODEL_FILE = MODEL_DIR / "salty_peptide_advanced_optimized_model.joblib"
MODEL_CARD_FILE = MODEL_DIR / "advanced_optimized_model_card.json"
ASSET_DIR = APP_DIR / "assets"
SAAS_LOGO_FILE = ASSET_DIR / "saas_logo.png"
SIEF_LOGO_FILE = ASSET_DIR / "sief_logo.jpg"
AA_RE = re.compile(r"^[ACDEFGHIKLMNPQRSTVWY]+$")
MAX_PUBLIC_SEQUENCES = 200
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
          <p>Freely accessible salty and saltiness-enhancing peptide prediction for research-use candidate prioritization.</p>
        </div>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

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
                use_container_width=True,
            )
        with t2:
            st.download_button(
                "Download TXT/FASTA template",
                data=TXT_TEMPLATE.encode("utf-8"),
                file_name="saltymeta_sequence_template.txt",
                mime="text/plain",
                use_container_width=True,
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
        st.dataframe(queries.head(8), use_container_width=True, hide_index=True)
    else:
        st.info("No sequences loaded yet.")

    threshold = st.slider("Classification threshold", 0.10, 0.90, 0.50, 0.05)
    predict_clicked = st.button("Run SaltyMeta prediction", type="primary", use_container_width=True)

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
            use_container_width=True,
            hide_index=True,
        )
        st.download_button(
            "Download prediction CSV",
            data=result.to_csv(index=False).encode("utf-8"),
            file_name="saltymeta_predictions.csv",
            mime="text/csv",
            use_container_width=True,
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
