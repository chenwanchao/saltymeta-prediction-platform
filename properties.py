from __future__ import annotations

import numpy as np
import pandas as pd


RESIDUE_MASS_AVG = {
    "A": 71.0788,
    "C": 103.1388,
    "D": 115.0886,
    "E": 129.1155,
    "F": 147.1766,
    "G": 57.0519,
    "H": 137.1411,
    "I": 113.1594,
    "K": 128.1741,
    "L": 113.1594,
    "M": 131.1926,
    "N": 114.1038,
    "P": 97.1167,
    "Q": 128.1307,
    "R": 156.1875,
    "S": 87.0782,
    "T": 101.1051,
    "V": 99.1326,
    "W": 186.2132,
    "Y": 163.1760,
}
WATER_MASS = 18.01528

KYTE_DOOLITTLE = {
    "A": 1.8,
    "C": 2.5,
    "D": -3.5,
    "E": -3.5,
    "F": 2.8,
    "G": -0.4,
    "H": -3.2,
    "I": 4.5,
    "K": -3.9,
    "L": 3.8,
    "M": 1.9,
    "N": -3.5,
    "P": -1.6,
    "Q": -3.5,
    "R": -4.5,
    "S": -0.8,
    "T": -0.7,
    "V": 4.2,
    "W": -0.9,
    "Y": -1.3,
}

PKA_SIDE = {"D": 3.86, "E": 4.25, "C": 8.33, "Y": 10.07, "H": 6.00, "K": 10.53, "R": 12.48}
PKA_N_TERM = 9.69
PKA_C_TERM = 2.34

HYDROPHOBIC = set("AILMFWV")
POLAR = set("STNQCY")
ACIDIC = set("DE")
BASIC = set("KRH")
AROMATIC = set("FWY")

PROPERTY_TOOL_CATEGORIES = {
    "Water solubility": [
        {
            "name": "BioLMSol",
            "url": "https://biolm.ai/models/biolmsol/",
            "purpose": "Sequence-based protein and peptide solubility scoring.",
            "input": "Amino acid sequence; batch limits may apply.",
        },
        {
            "name": "CamSol",
            "url": "https://www-vendruscolo.ch.cam.ac.uk/camsolmethod.html",
            "purpose": "Intrinsic solubility estimation from sequence-derived physicochemical features.",
            "input": "Academic web server access; best for solubility screening context.",
        },
    ],
    "Toxicity": [
        {
            "name": "ToxinPred3.0",
            "url": "https://webs.iiitd.edu.in/raghava/toxinpred3/",
            "purpose": "Peptide toxicity / non-toxicity prediction and scanning.",
            "input": "Peptide sequence or FASTA upload.",
        },
        {
            "name": "ToxinPred",
            "url": "https://crdd.osdd.net/raghava/toxinpred/",
            "purpose": "Legacy peptide toxicity prediction server.",
            "input": "Peptide sequence input.",
        },
    ],
    "Allergenicity": [
        {
            "name": "AllerTOP v2.1",
            "url": "https://www.ddg-pharmfac.net/allertop_v2/",
            "purpose": "Alignment-free allergenicity prediction.",
            "input": "Protein or peptide sequence.",
        },
        {
            "name": "AlgPred 2.0",
            "url": "https://webs.iiitd.edu.in/raghava/algpred2/",
            "purpose": "Allergen prediction and IgE epitope mapping.",
            "input": "Protein/peptide FASTA; useful for allergen screening.",
        },
        {
            "name": "AllerCatPro 2.0",
            "url": "https://allercatpro.bii.a-star.edu.sg/",
            "purpose": "Protein allergenicity potential and cross-reactivity assessment.",
            "input": "More protein-oriented; interpret short peptides carefully.",
        },
    ],
    "Absorption and bioavailability": [
        {
            "name": "CellPPD",
            "url": "https://crdd.osdd.net/raghava/cellppd/",
            "purpose": "Cell-penetrating peptide prediction and design.",
            "input": "Short peptide sequence; useful as an uptake-related proxy.",
        },
        {
            "name": "SwissADME",
            "url": "https://www.swissadme.ch/",
            "purpose": "Small-molecule ADME, GI absorption, and bioavailability radar.",
            "input": "Requires SMILES; use when a peptide structure/SMILES is available.",
        },
        {
            "name": "ADMETlab 3.0",
            "url": "https://admetlab3.scbdd.com/",
            "purpose": "Comprehensive compound ADMET prediction, including absorption endpoints.",
            "input": "Requires molecular structure/SMILES; best for peptide-like compounds with structures.",
        },
    ],
    "Hemolysis": [
        {
            "name": "HemoPI2",
            "url": "https://webs.iiitd.edu.in/raghava/hemopi2/",
            "purpose": "Hemolytic peptide classification and HC50 estimation.",
            "input": "Peptide sequence or FASTA; natural amino acids supported.",
        },
        {
            "name": "HemoPI",
            "url": "https://bio.tools/hemopi",
            "purpose": "Legacy hemolytic peptide prediction resource record.",
            "input": "Use HemoPI2 when available for current predictions.",
        },
    ],
    "General peptide calculators": [
        {
            "name": "PepCalc",
            "url": "https://pepcalc.com/",
            "purpose": "Peptide physicochemical calculations and hydropathy plots.",
            "input": "Peptide sequence.",
        },
        {
            "name": "Bachem Peptide Calculator",
            "url": "https://www.bachem.com/knowledge-center/peptide-calculator/",
            "purpose": "Molecular weight, hydrophobicity, net charge, pI, and hydrophilicity ratio.",
            "input": "Peptide sequence.",
        },
        {
            "name": "Biosynth Peptide Calculator",
            "url": "https://www.biosynth.com/peptide-calculator",
            "purpose": "Formula, weight, GRAVY, pI, and net charge.",
            "input": "Peptide sequence.",
        },
    ],
}


def molecular_weight(seq: str) -> float:
    if not seq:
        return 0.0
    return float(sum(RESIDUE_MASS_AVG[aa] for aa in seq) + WATER_MASS)


def net_charge(seq: str, ph: float) -> float:
    if not seq:
        return 0.0
    charge = 1 / (1 + 10 ** (ph - PKA_N_TERM))
    charge -= 1 / (1 + 10 ** (PKA_C_TERM - ph))
    for aa in seq:
        if aa in "KRH":
            charge += 1 / (1 + 10 ** (ph - PKA_SIDE[aa]))
        elif aa in "DECY":
            charge -= 1 / (1 + 10 ** (PKA_SIDE[aa] - ph))
    return float(charge)


def isoelectric_point(seq: str) -> float:
    if not seq:
        return float("nan")
    low, high = 0.0, 14.0
    for _ in range(60):
        mid = (low + high) / 2
        if net_charge(seq, mid) > 0:
            low = mid
        else:
            high = mid
    return float((low + high) / 2)


def gravy(seq: str) -> float:
    if not seq:
        return float("nan")
    return float(np.mean([KYTE_DOOLITTLE[aa] for aa in seq]))


def aliphatic_index(seq: str) -> float:
    if not seq:
        return 0.0
    n = len(seq)
    return float(100 * ((seq.count("A") / n) + 2.9 * (seq.count("V") / n) + 3.9 * ((seq.count("I") + seq.count("L")) / n)))


def extinction_coefficient_reduced(seq: str) -> int:
    return int(5500 * seq.count("W") + 1490 * seq.count("Y"))


def solubility_screening_hint(seq: str, ph: float) -> str:
    if not seq:
        return "NA"
    n = len(seq)
    charge_abs = abs(net_charge(seq, ph))
    charged_fraction = sum(seq.count(aa) for aa in "DEKRH") / n
    hydrophobic_fraction = sum(seq.count(aa) for aa in HYDROPHOBIC) / n
    g = gravy(seq)
    if charge_abs >= 2 or (charged_fraction >= 0.30 and g <= 0):
        return "More soluble-like"
    if g >= 0.8 or (hydrophobic_fraction >= 0.55 and charge_abs < 1):
        return "Hydrophobicity watch"
    return "Intermediate"


def compute_property_table(df: pd.DataFrame, ph: float) -> pd.DataFrame:
    rows = []
    for _, row in df.iterrows():
        seq = row["sequence"]
        n = len(seq)
        counts = {aa: seq.count(aa) for aa in RESIDUE_MASS_AVG}
        rows.append(
            {
                "sequence_id": row["sequence_id"],
                "sequence": seq,
                "length": n,
                "molecular_weight_da": round(molecular_weight(seq), 3),
                "isoelectric_point_pi": round(isoelectric_point(seq), 3),
                f"net_charge_ph_{ph:.1f}": round(net_charge(seq, ph), 3),
                "charge_density": round(net_charge(seq, ph) / n if n else 0.0, 3),
                "gravy": round(gravy(seq), 3),
                "hydrophobic_fraction": round(sum(counts[aa] for aa in HYDROPHOBIC) / n if n else 0.0, 3),
                "polar_fraction": round(sum(counts[aa] for aa in POLAR) / n if n else 0.0, 3),
                "acidic_fraction": round(sum(counts[aa] for aa in ACIDIC) / n if n else 0.0, 3),
                "basic_fraction": round(sum(counts[aa] for aa in BASIC) / n if n else 0.0, 3),
                "aromaticity": round(sum(counts[aa] for aa in AROMATIC) / n if n else 0.0, 3),
                "aliphatic_index": round(aliphatic_index(seq), 3),
                "extinction_coefficient_280_reduced": extinction_coefficient_reduced(seq),
                "solubility_screening_hint": solubility_screening_hint(seq, ph),
            }
        )
    return pd.DataFrame(rows)
