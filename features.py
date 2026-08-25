from __future__ import annotations

import math
from collections import Counter

import numpy as np
import pandas as pd


AA = list("ACDEFGHIKLMNPQRSTVWY")

AA_MASS = {
    "A": 89.09,
    "C": 121.16,
    "D": 133.10,
    "E": 147.13,
    "F": 165.19,
    "G": 75.07,
    "H": 155.16,
    "I": 131.18,
    "K": 146.19,
    "L": 131.18,
    "M": 149.21,
    "N": 132.12,
    "P": 115.13,
    "Q": 146.15,
    "R": 174.20,
    "S": 105.09,
    "T": 119.12,
    "V": 117.15,
    "W": 204.23,
    "Y": 181.19,
}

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

HOPP_WOODS = {
    "A": -0.5,
    "C": -1.0,
    "D": 3.0,
    "E": 3.0,
    "F": -2.5,
    "G": 0.0,
    "H": -0.5,
    "I": -1.8,
    "K": 3.0,
    "L": -1.8,
    "M": -1.3,
    "N": 0.2,
    "P": 0.0,
    "Q": 0.2,
    "R": 3.0,
    "S": 0.3,
    "T": -0.4,
    "V": -1.5,
    "W": -3.4,
    "Y": -2.3,
}

PK_SIDE = {"D": 3.9, "E": 4.1, "C": 8.3, "Y": 10.1, "H": 6.0, "K": 10.5, "R": 12.5}

GROUPS = {
    "hydrophobic": set("AILMFWV"),
    "polar": set("STNQCY"),
    "acidic": set("DE"),
    "basic": set("KRH"),
    "aromatic": set("FWY"),
    "small": set("AGST"),
    "proline": set("P"),
    "sulfur": set("CM"),
}

CTD_GROUPS = {
    "hydrophobicity": (set("RKEDQN"), set("GASTPHY"), set("CLVIMFW")),
    "charge": (set("KRH"), set("ANCQGILMFPSTWYV"), set("DE")),
    "polarity": (set("LIFWCMVY"), set("PATGS"), set("HQRKNED")),
    "size": (set("GASCTPD"), set("NVEQIL"), set("MHKFRYW")),
}


def charge_at_ph(seq: str, ph: float = 7.0) -> float:
    charge = 1 / (1 + 10 ** (ph - 9.69))
    charge -= 1 / (1 + 10 ** (2.34 - ph))
    for aa in seq:
        if aa in "KRH":
            charge += 1 / (1 + 10 ** (ph - PK_SIDE[aa]))
        elif aa in "DECY":
            charge -= 1 / (1 + 10 ** (PK_SIDE[aa] - ph))
    return float(charge)


def avg_prop(seq: str, table: dict[str, float]) -> float:
    return float(np.mean([table[a] for a in seq]))


def ctd_features(seq: str) -> dict[str, float]:
    feats = {}
    for prop, groups in CTD_GROUPS.items():
        group_ids = []
        for aa in seq:
            for idx, group in enumerate(groups, 1):
                if aa in group:
                    group_ids.append(idx)
                    break
        n = len(group_ids)
        for idx in (1, 2, 3):
            feats[f"ctd_{prop}_composition_g{idx}"] = group_ids.count(idx) / n
        transitions = {(1, 2): 0, (1, 3): 0, (2, 3): 0}
        for a, b in zip(group_ids, group_ids[1:]):
            pair = tuple(sorted((a, b)))
            if pair in transitions:
                transitions[pair] += 1
        denom = max(n - 1, 1)
        for pair, value in transitions.items():
            feats[f"ctd_{prop}_transition_g{pair[0]}g{pair[1]}"] = value / denom
        for idx in (1, 2, 3):
            positions = [i + 1 for i, group_id in enumerate(group_ids) if group_id == idx]
            if not positions:
                for q in (0, 25, 50, 75, 100):
                    feats[f"ctd_{prop}_distribution_g{idx}_p{q}"] = 0.0
            else:
                for q in (0, 25, 50, 75, 100):
                    rank = int(math.ceil((q / 100) * len(positions))) - 1 if q else 0
                    rank = max(0, min(rank, len(positions) - 1))
                    feats[f"ctd_{prop}_distribution_g{idx}_p{q}"] = positions[rank] / n
    return feats


def sequence_features(seq: str) -> dict[str, float]:
    n = len(seq)
    counts = Counter(seq)
    feats: dict[str, float] = {}
    feats["length"] = n
    feats["mass_sum"] = sum(AA_MASS[a] for a in seq)
    feats["mass_mean"] = feats["mass_sum"] / n
    feats["kd_hydrophobicity_mean"] = avg_prop(seq, KYTE_DOOLITTLE)
    feats["kd_hydrophobicity_min"] = min(KYTE_DOOLITTLE[a] for a in seq)
    feats["kd_hydrophobicity_max"] = max(KYTE_DOOLITTLE[a] for a in seq)
    feats["hopp_woods_hydrophilicity_mean"] = avg_prop(seq, HOPP_WOODS)
    feats["net_charge_ph7"] = charge_at_ph(seq, 7.0)
    feats["abs_net_charge_ph7"] = abs(feats["net_charge_ph7"])
    feats["charge_density_ph7"] = feats["net_charge_ph7"] / n
    feats["aromaticity"] = sum(counts[a] for a in "FWY") / n
    feats["aliphatic_index_simple"] = (counts["A"] + 2.9 * counts["V"] + 3.9 * (counts["I"] + counts["L"])) / n
    feats["terminal_n_basic"] = 1.0 if seq[0] in GROUPS["basic"] else 0.0
    feats["terminal_c_basic"] = 1.0 if seq[-1] in GROUPS["basic"] else 0.0
    feats["terminal_n_acidic"] = 1.0 if seq[0] in GROUPS["acidic"] else 0.0
    feats["terminal_c_acidic"] = 1.0 if seq[-1] in GROUPS["acidic"] else 0.0
    for aa in AA:
        feats[f"aac_{aa}"] = counts[aa] / n
        feats[f"count_{aa}"] = counts[aa]
    for name, group in GROUPS.items():
        feats[f"group_frac_{name}"] = sum(counts[a] for a in group) / n
    dpc_total = max(n - 1, 1)
    dpc_counts = Counter(seq[i : i + 2] for i in range(n - 1))
    for a in AA:
        for b in AA:
            feats[f"dpc_{a}{b}"] = dpc_counts[a + b] / dpc_total
    feats.update(ctd_features(seq))
    return feats


def build_feature_matrix(df: pd.DataFrame) -> pd.DataFrame:
    records = [sequence_features(seq) for seq in df["sequence"]]
    matrix = pd.DataFrame.from_records(records, index=df["sequence_id"])
    return matrix.fillna(0.0)
