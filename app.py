from __future__ import annotations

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
AA_RE = re.compile(r"^[ACDEFGHIKLMNPQRSTVWY]+$")


st.set_page_config(page_title="SaltyMeta prediction platform", layout="wide")

st.markdown(
    """
    <style>
    .stApp {
        background: #f6f8fb;
    }
    .hero {
        background: linear-gradient(135deg, #0f3557 0%, #1e6b72 48%, #d9822b 100%);
        color: white;
        border-radius: 8px;
        padding: 28px 32px;
        margin-bottom: 20px;
        box-shadow: 0 12px 30px rgba(31, 54, 84, 0.16);
    }
    .hero h1 {
        font-size: 42px;
        line-height: 1.05;
        margin: 0 0 8px 0;
        letter-spacing: 0;
    }
    .hero p {
        font-size: 16px;
        opacity: 0.94;
        margin: 0;
        max-width: 920px;
    }
    .soft-card {
        background: #ffffff;
        border: 1px solid #dbe3ea;
        border-radius: 8px;
        padding: 18px 20px;
        box-shadow: 0 4px 18px rgba(34, 48, 74, 0.07);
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
        color: #0f3557;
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
        color: #0f3557;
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


def parse_sequences(raw: str) -> pd.DataFrame:
    chunks = [part.strip() for part in re.split(r"[\n,;]+", raw) if part.strip()]
    rows = []
    for idx, chunk in enumerate(chunks, 1):
        seq = re.sub(r"\s+", "", chunk).upper()
        rows.append({"sequence_id": f"QUERY{idx:04d}", "sequence": seq, "length": len(seq)})
    return pd.DataFrame(rows)


def validate_queries(df: pd.DataFrame) -> list[str]:
    errors = []
    for _, row in df.iterrows():
        seq = row["sequence"]
        if not seq:
            errors.append("Empty sequence detected.")
        elif not AA_RE.fullmatch(seq):
            invalid = "".join(sorted(set(seq) - set(AA)))
            errors.append(f"{row['sequence_id']} contains unsupported residue(s): {invalid}")
    if len(df) > 20:
        errors.append("Please submit no more than 20 sequences per run on the public demo.")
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

st.markdown(
    """
    <div class="hero">
      <h1>SaltyMeta</h1>
      <p>Freely accessible salty and saltiness-enhancing peptide prediction for research-use candidate prioritization.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

left, right = st.columns([1.1, 0.9], gap="large")

with left:
    st.markdown('<div class="soft-card">', unsafe_allow_html=True)
    st.subheader("Peptide input")
    default_sequence = st.session_state.get("sequence_text", "EEE")
    sequence_text = st.text_area(
        "Standard one-letter amino acid sequence",
        value=default_sequence,
        height=110,
        placeholder="Example: EEE",
        help="Use standard 20 amino acid one-letter codes. Separate multiple sequences with new lines if needed.",
    )
    threshold = st.slider("Classification threshold", 0.10, 0.90, 0.50, 0.05)
    predict_clicked = st.button("Predict salty potential", type="primary", use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)

with right:
    st.markdown('<div class="soft-card">', unsafe_allow_html=True)
    st.subheader("Model summary")
    m1, m2, m3 = st.columns(3)
    m1.metric("Test ROC-AUC", f"{metrics['test_roc_auc']:.3f}")
    m2.metric("Test PR-AUC", f"{metrics['test_pr_auc']:.3f}")
    m3.metric("Features", str(model_card["n_selected_features"]))
    st.markdown(
        """
        <p class="small-muted">
        Advanced optimized model: traditional descriptors + frozen ESM2-8M embeddings,
        PCA95 dimensionality reduction, top-300 ExtraTrees feature filtering, and ExtraTrees classification.
        </p>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("</div>", unsafe_allow_html=True)

if predict_clicked:
    queries = parse_sequences(sequence_text)
    errors = validate_queries(queries)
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
