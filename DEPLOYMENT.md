# SaltyMeta deployment record

Date: 2026-08-26

## Public resources

- Streamlit app: https://saltymeta-peptide-predictor.streamlit.app/
- GitHub repository: https://github.com/chenwanchao/saltymeta-prediction-platform

## Deployed model

- Model package: `model/salty_peptide_advanced_optimized_model.joblib`
- Feature strategy: traditional peptide descriptors plus frozen ESM2-8M mean-pooled embeddings.
- Dimensionality reduction: PCA retaining 95% training variance.
- Feature filtering: top-300 ExtraTrees importance-selected features.
- Classifier: ExtraTrees.

## Cloud smoke test

The Streamlit Community Cloud app was deployed from branch `main` with entry point `app.py`.
After fixing the cloud dependency environment to use a Python 3.14-compatible CPU PyTorch wheel, the app rendered successfully and a smoke-test peptide, `EEE`, returned a visible positive prediction with a salty prediction score of approximately `0.887`.

The score is reported as a model-derived prioritization value from 0 to 1, not as a fully calibrated biochemical probability.
