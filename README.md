# SaltyMeta prediction platform

Mission: AI-guided discovery of saltiness-related peptides with potential to enable sodium reduction while preserving sensory saltiness.

SaltyMeta is a free Streamlit web interface for salty and saltiness-enhancing peptide candidate prioritization.

## Online app

- Streamlit app: https://saltymeta-peptide-predictor.streamlit.app/
- GitHub repository: https://github.com/chenwanchao/saltymeta-prediction-platform

## Model

- Representation: traditional peptide descriptors plus frozen ESM2-8M mean-pooled embeddings.
- Optimization: PCA retaining 95% training variance, top-300 feature filtering, ExtraTrees classifier.
- Output: `salty_prediction_score` from 0 to 1. Higher values indicate stronger model-assigned salty or saltiness-enhancing potential.
- Intended use: research screening before electronic tongue, sensory evaluation, or mechanistic validation.

## Input

Submit standard one-letter amino acid sequences using the 20 canonical residues:

`A C D E F G H I K L M N P Q R S T V W Y`

The app supports both single-sequence and batch prediction:

- Paste one or more peptide sequences directly into the highlighted input area.
- Upload a `.csv`, `.txt`, `.fasta`, or `.fa` file.
- Use `sequence_template.csv` or `sequence_template.txt` as the batch input examples.

The training benchmark covered short peptides from 2 to 15 amino acids. Scores for longer sequences should be interpreted as extrapolations.

The public demo accepts up to 200 sequences per run. Uploaded CSV files can use a `sequence` column and optionally a `sequence_id` column.

## Virtual digestion

The app includes an integrated virtual digestion utility for generating candidate peptides from protein sequences before SaltyMeta scoring.

- Input: pasted FASTA/protein sequence or uploaded `.fasta`, `.fa`, `.txt`, or `.csv` protein file.
- Enzymes: 78 curated cleavage rules, including Pyteomics ExPASy PeptideCutter-derived rules, PSI-MS controlled-vocabulary rules, a SaltyMeta pepsin-like food-protein screening rule, and 25 expanded food/industrial protease rules inspired by BIOPEP-UWM, RPG, and R-PeptideCutter-style coverage.
- Food/industrial panel: includes papain, fruit/stem bromelain, broad bromelain, ananain, ficin, chymopapain, caricain, papaya proteinase IV, Alcalase/alkaline protease, subtilisin-like alkaline protease, elastase variants, alpha-lytic protease, chymosin, gastricsin, and selected enteropeptidase/prostasin motif rules.
- Modes: parallel digestion of the original protein or sequential digestion in the selected enzyme order.
- Options: missed cleavages, peptide length filter, duplicate peptide collapsing, CSV export.
- Bridge: copy model-range digestion products directly into the SaltyMeta peptide prediction input.

The virtual digestion module uses deterministic cleavage regular-expression rules for research screening. It should be described as an in silico candidate-generation utility built on curated Pyteomics/ExPASy/PSI-MS-style rules plus food/industrial protease screening rules, not as a full replacement for curated bioactive peptide resources such as BIOPEP-UWM.

## Property toolkit

The app also includes a companion peptide property toolkit.

- Direct calculations: molecular weight, theoretical pI, net charge at user-selected pH, charge density, GRAVY, hydrophobic/polar/acidic/basic fractions, aromaticity, aliphatic index, reduced 280-nm extinction coefficient, and a simple solubility screening hint.
- Input: pasted peptide sequences or uploaded `.csv`, `.txt`, `.fasta`, or `.fa` peptide files.
- Output: interactive table preview and downloadable CSV.
- External links: curated public tools for water solubility, toxicity, allergenicity, absorption/bioavailability-related screening, hemolysis, and general peptide calculations.

The direct calculator is intended for standard unmodified amino-acid sequences. Specialized endpoints should be interpreted as screening evidence and, where relevant, confirmed experimentally.

## Interface update

The current Streamlit interface includes a three-way tool switch among peptide prediction, virtual digestion, and peptide property calculation, prominent sequence-entry panels, batch template downloads, result-table export, external property-predictor links, and Shanghai Academy of Agricultural Sciences / SIEF logos in the top brand area.

## Local run

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Streamlit Community Cloud deployment

1. Create a public GitHub repository containing this folder.
2. In Streamlit Community Cloud, create a new app from the repository.
3. Set the main file path to `app.py`.
4. Deploy the app as a public free app.

The first prediction may take longer because the frozen ESM2-8M model has to be downloaded and cached.
