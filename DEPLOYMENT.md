# SaltyMeta deployment record

Date: 2026-08-27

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

## Interface and batch-prediction update

The deployed app was upgraded after user testing to improve practical usability for laboratory members:

- A prominent `Enter peptide sequences` panel now marks the main prediction entry point.
- Users can paste sequences or upload `.csv`, `.txt`, `.fasta`, and `.fa` files.
- Built-in CSV and TXT/FASTA templates are available for download from the app.
- The public demo limit was increased to 200 sequences per prediction run.
- Shanghai Academy of Agricultural Sciences and SIEF logos were added to the top brand area.
- The PyTorch requirement was adjusted from `torch==2.13.0+cpu` to `torch==2.13.0` after dry-run dependency resolution confirmed the local-version `+cpu` spec was not available for the Python 3.12 runtime.

The batch output remains exportable as `saltymeta_predictions.csv`, with sequence ID, sequence, length, model score, predicted class, and priority band.

## Virtual digestion update

The app was further upgraded to include an integrated virtual enzymatic digestion utility in the same Streamlit application rather than linking to a separate app. This keeps the workflow under one public URL:

`protein sequence -> virtual digestion -> candidate peptide export/copy -> SaltyMeta prediction`

The digestion module supports FASTA/TXT/CSV protein input, parallel or sequential enzyme simulation, missed cleavage settings, peptide length filtering, duplicate peptide collapsing, and CSV export. The enzyme-rule set was expanded to 78 curated rules using Pyteomics ExPASy PeptideCutter-derived definitions, PSI-MS controlled-vocabulary definitions, one SaltyMeta pepsin-like screening rule, and 25 food/industrial protease rules inspired by BIOPEP-UWM, RPG, and R-PeptideCutter-style coverage. The expanded panel includes papain, fruit/stem bromelain, broad bromelain, ananain, ficin, chymopapain, caricain, papaya proteinase IV, Alcalase/alkaline protease, subtilisin-like alkaline protease, elastase variants, alpha-lytic protease, chymosin, gastricsin, enteropeptidase E, and prostasin motif rules.

The module is documented as a deterministic screening utility for candidate generation, not as a replacement for curated bioactive peptide resources such as BIOPEP-UWM.

## Peptide property toolkit update

The app was upgraded with a third integrated mode, `Property toolkit`, in the same public Streamlit interface. This keeps the platform workflow under one URL while extending SaltyMeta from salty-peptide prioritization to candidate characterization:

`peptide sequence -> direct physicochemical descriptors -> optional external solubility/safety/ADME-related screening`

The internal calculator reports molecular weight, theoretical pI, net charge at user-selected pH, charge density, GRAVY, hydrophobic/polar/acidic/basic fractions, aromaticity, aliphatic index, reduced 280-nm extinction coefficient, and a simple solubility screening hint. It accepts pasted sequences or CSV/TXT/FASTA uploads and exports a property table as CSV.

The property page also provides curated public links for water solubility, toxicity, allergenicity, absorption/bioavailability-related screening, hemolysis, and general peptide calculators. These external tools are presented as optional screening resources because their endpoint definitions, training sets, input requirements, and availability are controlled by the respective sites.
