from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple, TypedDict, Union

import numpy as np
import torch
import torch.nn.functional as F

TFH_ICS_CHANNEL_MAP: Dict[str, str] = {
    "BUV737-A": "CD3",
    "UV_740/35-A": "CD3",
    "BUV496-A": "CD4",
    "UV_515/30-A": "CD4",
    "BUV395-A": "CD8",
    "UV_379/28-A": "CD8",
    "BUV563-A": "CXCR5",
    "YG_586/15-A": "CD154",
    "PE-A": "CD154",
    "R_780/60-A": "Viability",
    "APC-Cy7-A": "",
    "B_780/60-A": "",
    "PE-Cy7-A": "IFNg",
    "YG_780/60-A": "IFNg",
    "APC-A": "TNFa",
    "R_670/30-A": "TNFa",
    "FITC-A": "PRF1",
    "B_530/30-A": "PRF1",
    "BV711-A": "IL2",
    "V_710/50-A": "IL2",
    "BV421-A": "GZMB",
    "V_450/50-A": "GZMB",
}


N_CANONICAL_V11: int = 54
N_CANONICAL_V12: int = 128
N_HASH_BUCKETS_V12: int = 32
V12_VOCAB_SIZE: int = N_CANONICAL_V12 + N_HASH_BUCKETS_V12
PAD_TOKEN_ID_V12: int = V12_VOCAB_SIZE
PAD_MARKER_ID_V12: int = PAD_TOKEN_ID_V12
K_MAX_V12: int = 48

CANONICAL_9_MARKERS: List[str] = [
    "cd45",
    "viab",
    "cd3",
    "cd4",
    "cd8",
    "cd14",
    "cd19_20",
    "cd56",
    "hladr",
]

CANONICAL_ANTIGENS_V12: Dict[int, str] = {
    0: "cd45",        1: "viab",        2: "cd3",         3: "cd4",
    4: "cd8",         5: "cd14",        6: "cd19",        7: "cd56",
    8: "hladr",       9: "cd20",        10: "cd16",       11: "cd66b_15",
    12: "cd11b",      13: "cd11c",      14: "cd123",      15: "cd1c",
    16: "cd141",      17: "cd303_304",  18: "cd33",       19: "cd34",
    20: "cd235a",     21: "cd45ra",     22: "cd45ro",     23: "ccr7",
    24: "cd27",       25: "cd28",       26: "cd25",       27: "cd127",
    28: "foxp3",      29: "tcrgd",      30: "cd38",       31: "igd",
    32: "igm",        33: "cd24",       34: "cxcr5",      35: "cxcr3",
    36: "ccr6",       37: "ccr5",       38: "pd1",        39: "cd57",
    40: "cd69",       41: "cd103",      42: "cd137",      43: "cd86",
    44: "cd107a",     45: "ifng",       46: "il17a",      47: "ki67",
    48: "tnfa",       49: "il2",        50: "gzmb",       51: "prf1",
    52: "cd154",      53: "cd161",

    54: "siglec8",    55: "ccr3",       56: "fcer1a",     57: "cd117",
    58: "crth2",      59: "cd10",       60: "cd13",       61: "cd64",
    62: "cd32",       63: "cd163",      64: "cd206",      65: "cd169",
    66: "cd80",       67: "cd40",       68: "cd11a",      69: "cd18",

    70: "tigit",      71: "tim3",       72: "lag3",       73: "ctla4",
    74: "icos",       75: "ox40",       76: "cd39",       77: "cd73",
    78: "cd95",       79: "klrg1",      80: "cd2",        81: "cd5",
    82: "cd7",        83: "cd160",      84: "cd244",      85: "cd226",

    86: "tcf1",       87: "tox",        88: "eomes",      89: "tbet",
    90: "gata3",      91: "rorgt",      92: "helios",     93: "bcl6",
    94: "il4",        95: "il10",       96: "il21",       97: "gmcsf",

    98: "ccr4",       99: "ccr10",      100: "cxcr6",     101: "cx3cr1",
    102: "cla",       103: "itgb7",     104: "cd49a",     105: "cd49d",
    106: "tcr_va7_2", 107: "tcr_va24",  108: "tcr_vd1",   109: "tcr_vd2",
    110: "nkg2a",     111: "nkg2c",     112: "nkg2d",     113: "nkp46",
    114: "nkp30",     115: "kir2dl",

    116: "cd138",     117: "bcma",      118: "cd21",      119: "cd23",
    120: "cd1d",      121: "cd90",      122: "flt3",      123: "cd71",
    124: "cd41",      125: "cd61",      126: "st2",       127: "nkp44",
}

V12_CANONICAL_MARKERS: List[str] = [CANONICAL_ANTIGENS_V12[i] for i in range(N_CANONICAL_V12)]
assert len(V12_CANONICAL_MARKERS) == N_CANONICAL_V12, "Must define all 128 canonical v12 antigens."

KEY_TO_ANTIGEN_ID_V12: Dict[str, int] = {v: k for k, v in CANONICAL_ANTIGENS_V12.items()}
MARKER_TO_ID_V12: Dict[str, int] = KEY_TO_ANTIGEN_ID_V12
ID_TO_MARKER_V12: Dict[int, str] = dict(CANONICAL_ANTIGENS_V12)
for _h in range(N_HASH_BUCKETS_V12):
    ID_TO_MARKER_V12[N_CANONICAL_V12 + _h] = f"openvocab_{_h:02d}"


TIER1_QC_NAMES: Dict[int, str] = {
    0: "Debris_Dead",
    1: "Doublet",
    2: "Singlet_Live",
}

TIER2_LINEAGE_NAMES: Dict[int, str] = {
    0: "Lymphocyte",
    1: "Monocyte",
    2: "Granulocyte",
}

TIER2_5PART_NAMES: Dict[int, str] = {
    0: "Lymphocyte",
    1: "Monocyte",
    2: "Neutrophil",
    3: "Eosinophil",
    4: "Basophil",
}

TIER3_MERGED_NAMES: Dict[int, str] = {
    0: "T Cell",
    1: "B Cell",
    2: "NK Cell",
    3: "Monocyte",
    4: "Granulocyte",
}

TIER3_FINE_NAMES: Dict[int, str] = {
    0: "CD4+ T",
    1: "CD8+ T",
    2: "B Cell",
    3: "NK Cell",
    4: "Monocyte",
    5: "Granulocyte",
}

TIER4_EXTENDED_NAMES: Dict[int, str] = {
    0: "CD4+ Naive T",
    1: "CD4+ Central Memory T",
    2: "CD4+ Effector Memory T",
    3: "CD4+ Regulatory T (Treg)",
    4: "CD8+ Naive T",
    5: "CD8+ Memory T",
    6: "CD8+ TEMRA / Effector",
    7: "NKT / gd T Cell",
    8: "Naive / Mature B Cell",
    9: "Memory B / Plasmablast",
    10: "Cytotoxic NK (CD56dim)",
    11: "Cytokine NK (CD56bright)",
    12: "Classical Monocyte",
    13: "Intermediate / Non-Classical (CD16+) Monocyte",
    14: "Dendritic Cell (mDC/pDC)",
    15: "Neutrophil",
    16: "Eosinophil",
    17: "Basophil",
}
TIER4_18_NAMES: Dict[int, str] = TIER4_EXTENDED_NAMES


class Tier5SubsetSpec(TypedDict):
    id: int
    name: str
    tier4_parent: int
    tier3_parent: int
    tier2_5part_parent: int
    tier2_lineage_parent: int
    all_of: Tuple[str, ...]
    any_of_groups: Tuple[Tuple[str, ...], ...]


TIER5_50_TAXONOMY_TREE: Tuple[Tier5SubsetSpec, ...] = (
    {"id": 0,  "name": "CD4+ Naive T",
     "tier4_parent": 0, "tier3_parent": 0, "tier2_5part_parent": 0, "tier2_lineage_parent": 0,
     "all_of": ("cd3", "cd4"), "any_of_groups": (("cd45ra", "cd45ro"), ("ccr7", "cd27", "cd62l"))},
    {"id": 1,  "name": "CD4+ Central Memory T (Tcm)",
     "tier4_parent": 1, "tier3_parent": 0, "tier2_5part_parent": 0, "tier2_lineage_parent": 0,
     "all_of": ("cd3", "cd4"), "any_of_groups": (("cd45ra", "cd45ro"), ("ccr7", "cd27"))},
    {"id": 2,  "name": "CD4+ Early Effector Memory T (Tem)",
     "tier4_parent": 2, "tier3_parent": 0, "tier2_5part_parent": 0, "tier2_lineage_parent": 0,
     "all_of": ("cd3", "cd4"), "any_of_groups": (("cd45ra", "cd45ro"), ("ccr7", "cd27"))},
    {"id": 3,  "name": "CD4+ Terminal Senescent / TEMRA",
     "tier4_parent": 2, "tier3_parent": 0, "tier2_5part_parent": 0, "tier2_lineage_parent": 0,
     "all_of": ("cd3", "cd4", "cd45ra"), "any_of_groups": (("ccr7", "cd27", "cd28"), ("cd57", "klrg1", "cd28"))},
    {"id": 4,  "name": "Circulating Follicular Helper T (cTfh)",
     "tier4_parent": 2, "tier3_parent": 0, "tier2_5part_parent": 0, "tier2_lineage_parent": 0,
     "all_of": ("cd3", "cd4", "cxcr5"), "any_of_groups": ()},
    {"id": 5,  "name": "Th1 Polarized Helper T",
     "tier4_parent": 2, "tier3_parent": 0, "tier2_5part_parent": 0, "tier2_lineage_parent": 0,
     "all_of": ("cd3", "cd4"), "any_of_groups": (("cxcr3", "tbet", "ifng"),)},
    {"id": 6,  "name": "Th17 Polarized Helper T",
     "tier4_parent": 2, "tier3_parent": 0, "tier2_5part_parent": 0, "tier2_lineage_parent": 0,
     "all_of": ("cd3", "cd4"), "any_of_groups": (("ccr6", "rorgt", "il17a"),)},
    {"id": 7,  "name": "Th2 Polarized Helper T",
     "tier4_parent": 2, "tier3_parent": 0, "tier2_5part_parent": 0, "tier2_lineage_parent": 0,
     "all_of": ("cd3", "cd4"), "any_of_groups": (("ccr4", "crth2", "gata3", "il4"),)},
    {"id": 8,  "name": "CD4+ Naive / Resting Treg",
     "tier4_parent": 3, "tier3_parent": 0, "tier2_5part_parent": 0, "tier2_lineage_parent": 0,
     "all_of": ("cd3", "cd4"), "any_of_groups": (("foxp3", "cd25"), ("cd45ra", "cd45ro"))},
    {"id": 9,  "name": "CD4+ Effector / Activated Treg",
     "tier4_parent": 3, "tier3_parent": 0, "tier2_5part_parent": 0, "tier2_lineage_parent": 0,
     "all_of": ("cd3", "cd4"), "any_of_groups": (("foxp3", "cd25"), ("cd45ra", "cd45ro", "cd39", "helios"))},

    {"id": 10, "name": "CD8+ Naive T",
     "tier4_parent": 4, "tier3_parent": 1, "tier2_5part_parent": 0, "tier2_lineage_parent": 0,
     "all_of": ("cd3", "cd8"), "any_of_groups": (("cd45ra", "cd45ro"), ("ccr7", "cd27", "cd28"))},
    {"id": 11, "name": "CD8+ Central Memory T (Tcm)",
     "tier4_parent": 5, "tier3_parent": 1, "tier2_5part_parent": 0, "tier2_lineage_parent": 0,
     "all_of": ("cd3", "cd8"), "any_of_groups": (("cd45ra", "cd45ro"), ("ccr7", "cd27"))},
    {"id": 12, "name": "CD8+ Early Effector Memory T (Tem1)",
     "tier4_parent": 5, "tier3_parent": 1, "tier2_5part_parent": 0, "tier2_lineage_parent": 0,
     "all_of": ("cd3", "cd8"), "any_of_groups": (("cd45ra", "cd45ro"), ("ccr7", "cd27"), ("cd28", "cd27"))},
    {"id": 13, "name": "CD8+ Late Effector Memory T (Tem2)",
     "tier4_parent": 5, "tier3_parent": 1, "tier2_5part_parent": 0, "tier2_lineage_parent": 0,
     "all_of": ("cd3", "cd8"), "any_of_groups": (("cd45ra", "cd45ro"), ("cd28", "cd57", "klrg1"))},
    {"id": 14, "name": "CD8+ Tissue-Resident Memory T (Trm)",
     "tier4_parent": 5, "tier3_parent": 1, "tier2_5part_parent": 0, "tier2_lineage_parent": 0,
     "all_of": ("cd3", "cd8", "cd69", "cd103"), "any_of_groups": ()},
    {"id": 15, "name": "CD8+ Progenitor Exhausted T (Tpex)",
     "tier4_parent": 5, "tier3_parent": 1, "tier2_5part_parent": 0, "tier2_lineage_parent": 0,
     "all_of": ("cd3", "cd8", "pd1"), "any_of_groups": (("tcf1", "cxcr5"),)},
    {"id": 16, "name": "CD8+ Terminally Exhausted T (Tex)",
     "tier4_parent": 5, "tier3_parent": 1, "tier2_5part_parent": 0, "tier2_lineage_parent": 0,
     "all_of": ("cd3", "cd8", "pd1"), "any_of_groups": (("tim3", "tigit", "lag3", "tox", "cd39"),)},
    {"id": 17, "name": "CD8+ Senescent TEMRA",
     "tier4_parent": 6, "tier3_parent": 1, "tier2_5part_parent": 0, "tier2_lineage_parent": 0,
     "all_of": ("cd3", "cd8", "cd45ra"), "any_of_groups": (("ccr7", "cd27", "cd28", "cd57"),)},

    {"id": 18, "name": "Gamma-Delta T Cell (Vd2+)",
     "tier4_parent": 7, "tier3_parent": 1, "tier2_5part_parent": 0, "tier2_lineage_parent": 0,
     "all_of": ("cd3",), "any_of_groups": (("tcrgd", "tcr_vd2"),)},
    {"id": 19, "name": "Gamma-Delta T Cell (Vd1+)",
     "tier4_parent": 7, "tier3_parent": 1, "tier2_5part_parent": 0, "tier2_lineage_parent": 0,
     "all_of": ("cd3", "tcr_vd1"), "any_of_groups": ()},
    {"id": 20, "name": "CD3+CD56+ NKT-Like Cell",
     "tier4_parent": 7, "tier3_parent": 1, "tier2_5part_parent": 0, "tier2_lineage_parent": 0,
     "all_of": ("cd3", "cd56"), "any_of_groups": ()},
    {"id": 21, "name": "Mucosal-Associated Invariant T (MAIT)",
     "tier4_parent": 7, "tier3_parent": 1, "tier2_5part_parent": 0, "tier2_lineage_parent": 0,
     "all_of": ("cd3", "cd161"), "any_of_groups": (("tcr_va7_2", "cd8", "cd26"),)},
    {"id": 22, "name": "Invariant NKT (iNKT)",
     "tier4_parent": 7, "tier3_parent": 1, "tier2_5part_parent": 0, "tier2_lineage_parent": 0,
     "all_of": ("cd3", "tcr_va24"), "any_of_groups": ()},

    {"id": 23, "name": "Transitional B Cell",
     "tier4_parent": 8, "tier3_parent": 2, "tier2_5part_parent": 0, "tier2_lineage_parent": 0,
     "all_of": ("cd24", "cd38"), "any_of_groups": (("cd19", "cd20"),)},
    {"id": 24, "name": "Naive Unswitched B Cell",
     "tier4_parent": 8, "tier3_parent": 2, "tier2_5part_parent": 0, "tier2_lineage_parent": 0,
     "all_of": ("igd", "cd27"), "any_of_groups": (("cd19", "cd20"),)},
    {"id": 25, "name": "Marginal-Zone / IgM+ Memory B Cell",
     "tier4_parent": 8, "tier3_parent": 2, "tier2_5part_parent": 0, "tier2_lineage_parent": 0,
     "all_of": ("igm", "cd27"), "any_of_groups": (("cd19", "cd20"),)},
    {"id": 26, "name": "Unswitched IgD+CD27+ Memory B Cell",
     "tier4_parent": 9, "tier3_parent": 2, "tier2_5part_parent": 0, "tier2_lineage_parent": 0,
     "all_of": ("igd", "cd27"), "any_of_groups": (("cd19", "cd20"),)},
    {"id": 27, "name": "Class-Switched IgD-CD27+ Memory B Cell",
     "tier4_parent": 9, "tier3_parent": 2, "tier2_5part_parent": 0, "tier2_lineage_parent": 0,
     "all_of": ("igd", "cd27"), "any_of_groups": (("cd19", "cd20"),)},
    {"id": 28, "name": "Double-Negative IgD-CD27- Atypical B Cell",
     "tier4_parent": 9, "tier3_parent": 2, "tier2_5part_parent": 0, "tier2_lineage_parent": 0,
     "all_of": ("igd", "cd27"), "any_of_groups": (("cd19", "cd20"),)},
    {"id": 29, "name": "Antibody-Secreting Plasmablast / Plasma Cell",
     "tier4_parent": 9, "tier3_parent": 2, "tier2_5part_parent": 0, "tier2_lineage_parent": 0,
     "all_of": ("cd38", "cd27"), "any_of_groups": (("cd19", "cd20", "cd138", "bcma"),)},

    {"id": 30, "name": "Mature Cytotoxic CD56dimCD16+ NK",
     "tier4_parent": 10, "tier3_parent": 3, "tier2_5part_parent": 0, "tier2_lineage_parent": 0,
     "all_of": ("cd56", "cd16"), "any_of_groups": ()},
    {"id": 31, "name": "Adaptive / Terminal CD57+NKG2C+ NK",
     "tier4_parent": 10, "tier3_parent": 3, "tier2_5part_parent": 0, "tier2_lineage_parent": 0,
     "all_of": ("cd56",), "any_of_groups": (("cd57", "nkg2c"),)},
    {"id": 32, "name": "CD56-CD16+ Unconventional NK",
     "tier4_parent": 10, "tier3_parent": 3, "tier2_5part_parent": 0, "tier2_lineage_parent": 0,
     "all_of": ("cd3", "cd14", "cd19", "cd56", "cd16"), "any_of_groups": ()},
    {"id": 33, "name": "Immature Cytokine CD56brightCD16- NK",
     "tier4_parent": 11, "tier3_parent": 3, "tier2_5part_parent": 0, "tier2_lineage_parent": 0,
     "all_of": ("cd56", "cd16"), "any_of_groups": ()},
    {"id": 34, "name": "Transitional CD56brightCD16dim NK",
     "tier4_parent": 11, "tier3_parent": 3, "tier2_5part_parent": 0, "tier2_lineage_parent": 0,
     "all_of": ("cd56", "cd16"), "any_of_groups": ()},
    {"id": 35, "name": "Tissue-Homing / Activated CD56brightCD69+ NK",
     "tier4_parent": 11, "tier3_parent": 3, "tier2_5part_parent": 0, "tier2_lineage_parent": 0,
     "all_of": ("cd56", "cd16", "cd69"), "any_of_groups": ()},

    {"id": 36, "name": "Classical CD14++CD16- Monocyte",
     "tier4_parent": 12, "tier3_parent": 4, "tier2_5part_parent": 1, "tier2_lineage_parent": 1,
     "all_of": ("cd14",), "any_of_groups": ()},
    {"id": 37, "name": "HLA-DRlo/neg MDSC-Like Monocyte",
     "tier4_parent": 12, "tier3_parent": 4, "tier2_5part_parent": 1, "tier2_lineage_parent": 1,
     "all_of": ("cd14", "hladr"), "any_of_groups": (("cd11b", "cd33", "cd16"),)},
    {"id": 38, "name": "Intermediate CD14++CD16+ Monocyte",
     "tier4_parent": 13, "tier3_parent": 4, "tier2_5part_parent": 1, "tier2_lineage_parent": 1,
     "all_of": ("cd14", "cd16"), "any_of_groups": ()},
    {"id": 39, "name": "Non-Classical CD14loCD16++ Patrolling Monocyte",
     "tier4_parent": 13, "tier3_parent": 4, "tier2_5part_parent": 1, "tier2_lineage_parent": 1,
     "all_of": ("cd14", "cd16"), "any_of_groups": ()},

    {"id": 40, "name": "Type-1 Conventional Myeloid DC (cDC1)",
     "tier4_parent": 14, "tier3_parent": 4, "tier2_5part_parent": 1, "tier2_lineage_parent": 1,
     "all_of": ("hladr", "cd141"), "any_of_groups": (("cd11c", "cd14"),)},
    {"id": 41, "name": "Type-2 Conventional Myeloid DC (cDC2)",
     "tier4_parent": 14, "tier3_parent": 4, "tier2_5part_parent": 1, "tier2_lineage_parent": 1,
     "all_of": ("hladr", "cd1c"), "any_of_groups": (("cd11c", "cd14"),)},
    {"id": 42, "name": "Plasmacytoid Dendritic Cell (pDC)",
     "tier4_parent": 14, "tier3_parent": 4, "tier2_5part_parent": 1, "tier2_lineage_parent": 1,
     "all_of": ("hladr",), "any_of_groups": (("cd123", "cd303_304"),)},
    {"id": 43, "name": "CD16+CD14- Inflammatory Myeloid DC",
     "tier4_parent": 14, "tier3_parent": 4, "tier2_5part_parent": 1, "tier2_lineage_parent": 1,
     "all_of": ("hladr", "cd11c", "cd16", "cd14"), "any_of_groups": ()},

    {"id": 44, "name": "Mature Polymorphonuclear Neutrophil",
     "tier4_parent": 15, "tier3_parent": 5, "tier2_5part_parent": 2, "tier2_lineage_parent": 2,
     "all_of": (), "any_of_groups": (("cd66b_15", "cd16", "cd11b", "cd45"),)},
    {"id": 45, "name": "Immature / Low-Density CD16loCD10- Neutrophil",
     "tier4_parent": 15, "tier3_parent": 5, "tier2_5part_parent": 2, "tier2_lineage_parent": 2,
     "all_of": ("cd66b_15", "cd16"), "any_of_groups": (("cd10", "cd33", "cd11b"),)},
    {"id": 46, "name": "Eosinophil",
     "tier4_parent": 16, "tier3_parent": 5, "tier2_5part_parent": 3, "tier2_lineage_parent": 2,
     "all_of": (), "any_of_groups": (("siglec8", "ccr3", "cd66b_15", "cd16"),)},
    {"id": 47, "name": "Basophil / FcER1a+ Granulocyte",
     "tier4_parent": 17, "tier3_parent": 5, "tier2_5part_parent": 4, "tier2_lineage_parent": 2,
     "all_of": (), "any_of_groups": (("cd123", "fcer1a", "ccr3"),)},

    {"id": 48, "name": "CD5+ Mature B Cell",
     "tier4_parent": 8,  "tier3_parent": 2, "tier2_5part_parent": 0, "tier2_lineage_parent": 0,
     "all_of": ("igd", "cd5"), "any_of_groups": (("cd19", "cd20"),)},
    {"id": 49, "name": "Activated CD64++CD86+ Classical Monocyte",
     "tier4_parent": 12, "tier3_parent": 4, "tier2_5part_parent": 1, "tier2_lineage_parent": 1,
     "all_of": ("cd14", "hladr"), "any_of_groups": (("cd64", "cd86"),)},
)

ONTOLOGY_SCHEMA_VERSION_V12: str = "12.1.0-mature-leukocyte-r1"

TIER5_CHECKPOINT_VERSION_NOTES_V12: Dict[int, str] = {
    35: "Reassigned from helper ILC to CD56brightCD69+ NK under Parent 11; 0 held-out test cells (not evaluated unless head_tier5_granular is retrained on CD69+ NK labels).",
    48: "Reassigned from CD34+ HSPC to conservative phenotype 'CD5+ Mature B Cell' under Parent 8 (avoiding human B1a lineage assertion); 0 held-out test cells (not evaluated).",
    49: "Reassigned from CD33+CD34- myeloid precursor to Activated CD64++CD86+ Classical Monocyte under Parent 12; 0 held-out test cells (not evaluated).",
}

TIER5_MUTUALLY_EXCLUSIVE_PARTITION_RULES_V12: Dict[int, str] = {
    2: "Priority partition on non-Treg CD4+ effector/TEMRA: CD45RA+CCR7-CD57+ -> 3 (CD4+ TEMRA); else on CD45RA-CCR7- memory: CXCR5+ -> 4 (cTfh), else CCR6+/RORgt+ -> 6 (Th17), else CXCR3+/T-bet+ -> 5 (Th1), else CCR4+/CRTH2+ -> 7 (Th2), else unpolarized -> 2 (CD4+ Early/Unpolarized Tem).",
    3: "Disjoint CD45RA partition on CD25+CD127lo/FoxP3+ Tregs: CD45RA+ -> 8 (Naive/Resting Treg); CD45RA- -> 9 (Effector/Activated Treg).",
    5: "Priority partition on non-Naive/non-TEMRA CD8+ memory: CD69+CD103+ -> 14 (Trm), else PD-1+TIM-3+/TOX+ -> 16 (Tex), else PD-1+TCF1+/CXCR5+ -> 15 (Tpex), else CCR7+CD45RA- -> 11 (CD8+ Tcm), else CD28-KLRG1+/CD57+ -> 13 (Tem2), else -> 12 (Tem1).",
    7: "Priority partition on CD3+ unconventional T: TCR-Va24+ -> 22 (iNKT), else TCR-Vd1+ -> 19 (Vd1 gdT), else TCRgd+/Vd2+ -> 18 (Vd2 gdT), else CD161++TCR-Va7.2+ -> 21 (MAIT), else CD3+CD56+ -> 20 (NKT-like).",
    8: "Priority partition on IgD+CD27-/non-memory mature B: CD24++CD38++ -> 23 (Transitional B), else IgD+CD5+ -> 48 (CD5+ Mature B), else IgM++CD27int -> 25 (MZ/IgM+ B), else IgD+CD27-CD5- -> 24 (Naive Unswitched B).",
    9: "Disjoint IgD x CD27 x CD38 partition on antigen-experienced B/ASC: CD27++CD38++(CD138+) -> 29 (Plasmablast/Plasma), else IgD+CD27+ -> 26 (Unswitched Memory B), else IgD-CD27+ -> 27 (Class-Switched Memory B), else IgD-CD27- -> 28 (Double-Negative Atypical B).",
    10: "Disjoint partition on cytotoxic NK: CD56-CD16+ -> 32 (CD56-CD16+ NK), else CD56dimCD57+NKG2C+ -> 31 (Adaptive NK), else CD56dimCD16+ -> 30 (Mature Cytotoxic CD56dim NK).",
    11: "Disjoint partition on CD56bright cytokine NK: CD56brightCD16-CD69+ -> 35 (Tissue-Homing/Activated CD56brightCD69+ NK), else CD56brightCD16dim -> 34 (Transitional CD56brightCD16dim NK), else CD56brightCD16-CD69- -> 33 (Immature CD56brightCD16- NK).",
    12: "Disjoint partition on CD14++CD16- classical monocytes: HLA-DRlo/neg -> 37 (HLA-DRlo/neg MDSC-like Monocyte), else HLA-DR+CD64++CD86+ -> 49 (Activated CD64++CD86+ Classical Monocyte), else HLA-DR+ resting -> 36 (Classical CD14++CD16- Monocyte).",
    13: "Disjoint CD14 partition on CD16+ monocytes (`Parent 13: Intermediate / Non-Classical (CD16+) Monocyte`): CD14++CD16+ -> 38 (Intermediate Monocyte); CD14lo/-CD16++ -> 39 (Non-Classical Patrolling Monocyte).",
    14: "Disjoint lineage-negative HLA-DR+ DC partition: CD123++CD303/304+ -> 42 (pDC), else CD141++ -> 40 (cDC1), else CD1c+ -> 41 (cDC2), else CD11c+CD16+CD14- -> 43 (CD16+ Inflammatory mDC).",
    15: "Disjoint maturation partition on CD66b+/CD15+ neutrophils: CD16loCD10- -> 45 (Immature/Low-Density Neutrophil); CD16++CD10+ -> 44 (Mature PMN Neutrophil).",
}

assert len(TIER5_50_TAXONOMY_TREE) == 50, "Taxonomy must contain exactly 50 subsets."
TIER5_GRANULAR_NAMES: Dict[int, str] = {spec["id"]: spec["name"] for spec in TIER5_50_TAXONOMY_TREE}
TIER5_GRANULAR_CLASSES: List[str] = [TIER5_GRANULAR_NAMES[i] for i in range(50)]


TIER5_TO_TIER4_PARENT: List[int] = [spec["tier4_parent"] for spec in TIER5_50_TAXONOMY_TREE]
TIER5_TO_TIER3_PARENT: List[int] = [spec["tier3_parent"] for spec in TIER5_50_TAXONOMY_TREE]
TIER5_TO_5PART_PARENT: List[int] = [spec["tier2_5part_parent"] for spec in TIER5_50_TAXONOMY_TREE]
TIER5_TO_T2_PARENT: List[int] = [spec["tier2_lineage_parent"] for spec in TIER5_50_TAXONOMY_TREE]

TIER4_TO_TIER3_PARENT: List[int] = [
    0, 0, 0, 0,
    1, 1, 1, 1,
    2, 2,
    3, 3,
    4, 4, 4,
    5, 5, 5,
]

TIER4_TO_5PART_PARENT: List[int] = [
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    1, 1, 1,
    2,
    3,
    4,
]

TIER4_18_IDENTIFIABILITY_SPECS: Tuple[Tuple[Tuple[str, ...], Tuple[Tuple[str, ...], ...]], ...] = (
    (("cd3", "cd4"), (("cd45ra", "cd45ro", "ccr7", "cd27"),)),
    (("cd3", "cd4"), (("cd45ra", "cd45ro"), ("ccr7", "cd27"))),
    (("cd3", "cd4"), (("cd45ra", "cd45ro", "ccr7", "cd27"),)),
    (("cd3", "cd4"), (("cd25", "foxp3"),)),
    (("cd3", "cd8"), (("cd45ra", "cd45ro", "ccr7", "cd27"),)),
    (("cd3", "cd8"), (("cd45ra", "cd45ro", "ccr7", "cd27"),)),
    (("cd3", "cd8"), (("cd45ra", "cd57", "klrg1"),)),
    (("cd3",), (("tcrgd", "cd56", "cd161", "tcr_va7_2", "tcr_va24", "tcr_vd1", "tcr_vd2"),)),
    ((), (("cd19", "cd20"),)),
    ((), (("cd19", "cd20"), ("cd27", "cd38", "igd", "cd138"))),
    (("cd56",), (("cd16", "cd57"),)),
    (("cd56",), (("cd16", "cd127"),)),
    (("cd14",), ()),
    ((), (("cd16",), ("cd14", "hladr"))),
    (("hladr",), (("cd11c", "cd123", "cd1c", "cd141", "cd303_304"),)),
    ((), (("cd66b_15", "cd16", "cd11b", "cd10"),)),
    ((), (("siglec8", "ccr3", "cd66b_15", "cd16"),)),
    ((), (("cd123", "fcer1a", "ccr3"),)),
)


def compute_panel_identifiability_mask_v12(
    active_marker_ids: Set[int],
    extra_active_keys: Optional[Set[str]] = None,
) -> torch.Tensor:
    active_keys: Set[str] = {
        CANONICAL_ANTIGENS_V12[m_id]
        for m_id in active_marker_ids
        if m_id in CANONICAL_ANTIGENS_V12
    }
    if extra_active_keys:
        active_keys |= {k.lower().strip() for k in extra_active_keys}

    mask = torch.zeros(50, dtype=torch.bool)
    for spec in TIER5_50_TAXONOMY_TREE:
        c = spec["id"]
        has_all = all(req in active_keys for req in spec["all_of"])
        has_any = all(
            any(opt in active_keys for opt in group)
            for group in spec["any_of_groups"]
        )
        mask[c] = bool(has_all and has_any)
    return mask


def compute_tier4_identifiability_mask_v12(active_marker_ids: Set[int]) -> torch.Tensor:
    active_keys: Set[str] = {
        CANONICAL_ANTIGENS_V12[m_id]
        for m_id in active_marker_ids
        if m_id in CANONICAL_ANTIGENS_V12
    }
    mask = torch.zeros(18, dtype=torch.bool)
    for c, (all_of, any_groups) in enumerate(TIER4_18_IDENTIFIABILITY_SPECS):
        has_all = all(req in active_keys for req in all_of)
        has_any = all(any(opt in active_keys for opt in grp) for grp in any_groups)
        mask[c] = bool(has_all and has_any)
    return mask


def couple_hierarchical_logits_v12(
    logits_5part: torch.Tensor,
    logits_t3fine: torch.Tensor,
    logits_t4ext: torch.Tensor,
    logits_t5gran: Optional[torch.Tensor] = None,
    alpha_parent: Union[float, torch.Tensor] = 0.75,
    alpha_t5_parent: Optional[Union[float, torch.Tensor]] = None,
    panel_id_mask_50: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    orig_shape_t4 = logits_t4ext.shape
    flat_5p = logits_5part.reshape(-1, 5).float()
    flat_t3 = logits_t3fine.reshape(-1, 6).float()
    flat_t4 = logits_t4ext.reshape(-1, 18).float()

    device = flat_t4.device
    log_p_5part = F.log_softmax(flat_5p, dim=-1)
    log_p_t3 = F.log_softmax(flat_t3, dim=-1)

    t3_parent_idx = torch.tensor(TIER4_TO_TIER3_PARENT, device=device, dtype=torch.long)
    wbc_parent_idx = torch.tensor(TIER4_TO_5PART_PARENT, device=device, dtype=torch.long)

    parent_log_prior_t4 = log_p_t3[:, t3_parent_idx].clone()
    parent_log_prior_t4[:, 15:18] = log_p_5part[:, wbc_parent_idx[15:18]]

    cond_log_p_t4 = torch.zeros_like(flat_t4)
    for p_id in range(5):
        sib_mask = [i for i, p in enumerate(TIER4_TO_TIER3_PARENT[:15]) if p == p_id]
        if sib_mask:
            cond_log_p_t4[:, sib_mask] = F.log_softmax(flat_t4[:, sib_mask], dim=-1)
    cond_log_p_t4[:, 15:18] = 0.0

    coupled_log_p_t4 = (
        (1.0 - alpha_parent) * F.log_softmax(flat_t4, dim=-1)
        + alpha_parent * (parent_log_prior_t4 + cond_log_p_t4)
    )
    coupled_log_p_t4 = F.log_softmax(coupled_log_p_t4, dim=-1)
    out_t4 = coupled_log_p_t4.view(orig_shape_t4).to(logits_t4ext.dtype)

    if logits_t5gran is None:
        return out_t4, None

    a5 = 1.0 if alpha_t5_parent is None else alpha_t5_parent
    orig_shape_t5 = logits_t5gran.shape
    flat_t5 = logits_t5gran.reshape(-1, 50).float()
    t4_parent_idx = torch.tensor(TIER5_TO_TIER4_PARENT, device=device, dtype=torch.long)
    cond_log_p_t5 = torch.zeros_like(flat_t5)
    id50_list = panel_id_mask_50.detach().cpu().bool().tolist() if panel_id_mask_50 is not None else None

    for t4_id in range(18):
        sib_t5 = [i for i, p in enumerate(TIER5_TO_TIER4_PARENT) if p == t4_id]
        if len(sib_t5) == 1:
            cond_log_p_t5[:, sib_t5[0]] = 0.0
        elif len(sib_t5) > 1:
            sub_lg = flat_t5[:, sib_t5]
            if id50_list is not None:
                ident_pos = [pos for pos, cid in enumerate(sib_t5) if id50_list[cid]]
                if 0 < len(ident_pos) < len(sib_t5):
                    mask_vec = torch.tensor(
                        [0.0 if id50_list[cid] else -35.0 for cid in sib_t5],
                        device=device,
                        dtype=sub_lg.dtype,
                    )
                    sub_lg = sub_lg + mask_vec.unsqueeze(0)
            cond_log_p_t5[:, sib_t5] = F.log_softmax(sub_lg, dim=-1)

    hier_log_p_t5 = coupled_log_p_t4[:, t4_parent_idx] + cond_log_p_t5
    if isinstance(a5, (int, float)) and float(a5) >= 0.9999:
        coupled_log_p_t5 = hier_log_p_t5
    else:
        coupled_log_p_t5 = F.log_softmax(
            (1.0 - a5) * F.log_softmax(flat_t5, dim=-1) + a5 * hier_log_p_t5,
            dim=-1,
        )
    out_t5 = coupled_log_p_t5.view(orig_shape_t5).to(logits_t5gran.dtype)
    return out_t4, out_t5


def rollup_unidentifiable_siblings_logsumexp(
    log_probs_t5: torch.Tensor,
    identifiability_mask: Union[torch.Tensor, Set[int], Sequence[int]],
) -> Tuple[torch.Tensor, List[int]]:
    if isinstance(identifiability_mask, torch.Tensor):
        id_mask = identifiability_mask.detach().cpu().bool().tolist()
    else:
        id_mask = compute_panel_identifiability_mask_v12(set(int(x) for x in identifiability_mask)).tolist()

    orig_shape = log_probs_t5.shape
    rolled = F.log_softmax(log_probs_t5.reshape(-1, 50).float(), dim=-1).clone()
    class_remap = list(range(50))
    for t4_id in range(18):
        sib_indices = [i for i, p in enumerate(TIER5_TO_TIER4_PARENT) if p == t4_id]
        if len(sib_indices) <= 1:
            continue
        ident = [i for i in sib_indices if id_mask[i]]
        unident = [i for i in sib_indices if not id_mask[i]]
        if not unident:
            continue
        primary_slot = ident[0] if len(ident) == 1 else sib_indices[0]
        merge_group = sorted(set(unident) | {primary_slot})
        if len(merge_group) > 1:
            lse = torch.logsumexp(rolled[:, merge_group], dim=-1)
            rolled[:, primary_slot] = lse
            for dup_slot in merge_group:
                if dup_slot != primary_slot:
                    rolled[:, dup_slot] = -1e9
                    class_remap[dup_slot] = primary_slot
    return rolled.view(orig_shape).to(log_probs_t5.dtype), class_remap


def rollup_tier4_unidentifiable_logsumexp(
    log_probs_t4: torch.Tensor,
    identifiability_mask_t4: Union[torch.Tensor, Set[int], Sequence[int]],
) -> Tuple[torch.Tensor, List[int]]:
    if isinstance(identifiability_mask_t4, torch.Tensor):
        id_mask = identifiability_mask_t4.detach().cpu().bool().tolist()
    else:
        id_mask = compute_tier4_identifiability_mask_v12(set(int(x) for x in identifiability_mask_t4)).tolist()

    if not any(id_mask):
        return log_probs_t4, list(range(18))

    orig_shape = log_probs_t4.shape
    rolled = F.log_softmax(log_probs_t4.reshape(-1, 18).float(), dim=-1).clone()
    class_remap = list(range(18))
    for t3_id in range(5):
        sib_indices = [i for i, p in enumerate(TIER4_TO_TIER3_PARENT[:15]) if p == t3_id]
        if len(sib_indices) <= 1:
            continue
        ident = [i for i in sib_indices if id_mask[i]]
        unident = [i for i in sib_indices if not id_mask[i]]
        if 0 < len(ident) < len(sib_indices):
            lse_all = torch.logsumexp(rolled[:, sib_indices], dim=-1, keepdim=True)
            rolled[:, ident] = F.log_softmax(rolled[:, ident], dim=-1) + lse_all
            for dup in unident:
                rolled[:, dup] = -1e9
                class_remap[dup] = ident[0]
        elif len(ident) == 0:
            for dup in unident:
                rolled[:, dup] = -1e9
    for g_id in (15, 16, 17):
        if not id_mask[g_id]:
            rolled[:, g_id] = -1e9
    rolled = F.log_softmax(rolled, dim=-1)
    return rolled.view(orig_shape).to(log_probs_t4.dtype), class_remap


def hash_unseen_antigen_to_v12_bucket(raw_marker_name: str) -> int:
    cleaned = re.sub(r"[^a-z0-9]", "", raw_marker_name.lower())
    if not cleaned:
        return PAD_TOKEN_ID_V12
    trigrams = [cleaned[i : i + 3] for i in range(max(1, len(cleaned) - 2))]
    payload = "|".join(trigrams).encode("utf-8")
    digest_int = int.from_bytes(hashlib.blake2b(payload, digest_size=8).digest(), "little")
    return N_CANONICAL_V12 + (digest_int % N_HASH_BUCKETS_V12)


FLUOR_NOISE_REGEX_V12 = re.compile(
    r"\b(fjcomp|comp|unmixed|fl\d+|fitc|pe|percp|cy5\.?5|cy7|cy5|apc|bv\d+|buv\d+|v450|v500|"
    r"pacific\s*blue|pacific\s*orange|pacblue|pacorange|alexa\s*fluor\s*\d+|alexa\s*\d+|"
    r"af\d+|qdot\s*\d+|qd\d+|efluor\s*\d+|ef\d+|cf\d+|brilliant\s*violet\s*\d+|"
    r"super\s*bright\s*\d+|sb\d+|spark\s*blue\s*\d+|spark\s*nir\s*\d+|spark\s*yg\s*\d+|"
    r"cfluor\s*\w+|novafluor\s*\w+|starbright\s*\w+|kiravia\s*\w+|realblue\s*\d+|realyellow\s*\d+|"
    r"texas\s*red|petr|pecf594|pedazzle\s*\d*|r700|r718|fire\s*\d+|spark\s*\d+|bb\d+|"
    r"vio\s*blue|vio\s*green|vio\s*bright|ecd|pc5\.?5?|pc7|kr\b|krome\s*orange|"
    r"area|height|width|int|log|lin|hlog|biotin|streptavidin|strep)\b",
    re.IGNORECASE,
)

SCATTER_TIME_REGEX_V12 = re.compile(
    r"^(fsc|ssc|fs\b|ss\b|time|event_length|event|width|pulse|hdr|sample|index|center|offset|residual|af[-_\s]*a$)\b",
    re.IGNORECASE,
)

ORDERED_MARKER_PATTERNS_V12: List[Tuple[str, str]] = [
    (r"(?<![a-z0-9])(live[/_\s-]*dead|l[/_\s]d|ldy|ld[-_\s]*(?:aqua|yellow|blue|red|green|nir|violet)|ld|viab\w*|vivid|zombie\w*|aqua|7[-_\s]*aad|dapi|propidium|pi|fvs\d*|sytox|draq7|efluor\s*780\s*viab|fixable\s*viab)(?![a-z0-9])", "viab"),
    (r"\bcd45ra\b", "cd45ra"),
    (r"\bcd45ro\b", "cd45ro"),
    (r"\bcd45\b", "cd45"),
    (r"\b(va7[\._\s-]*2|tcr[-_\s]*va7[\._\s-]*2|trav1[-_\s]*2)\b", "tcr_va7_2"),
    (r"\b(va24|tcr[-_\s]*va24|ja18|6b11|inkt\s*tcr)\b", "tcr_va24"),
    (r"\b(vd1|vdelta1|tcr[-_\s]*vd1)\b", "tcr_vd1"),
    (r"\b(vd2|vdelta2|tcr[-_\s]*vd2|vg9)\b", "tcr_vd2"),
    (r"\b(tcr[-_\s]*g\s*d|gd[-_\s]*tcr|gammadelta)\b|^\s*gd\s*$", "tcrgd"),
    (r"\b(cx3cr1)\b", "cx3cr1"),
    (r"\b(cxcr6|cd186)\b", "cxcr6"),
    (r"\b(cxcr5|cd185)\b", "cxcr5"),
    (r"\b(cxcr3|cd183)\b", "cxcr3"),
    (r"\b(ccr10)\b", "ccr10"),
    (r"\b(ccr7|cd197)\b", "ccr7"),
    (r"\b(ccr6|cd196)\b", "ccr6"),
    (r"\b(ccr5|cd195)\b", "ccr5"),
    (r"\b(ccr4|cd194)\b", "ccr4"),
    (r"\b(ccr3|cd193)\b", "ccr3"),
    (r"\b(siglec[-_\s]*8)\b", "siglec8"),
    (r"\b(fce?r1a?|fce?ri\w*|fc\s*epsilon)\b", "fcer1a"),
    (r"\b(crth2|cd294|ptgdr2)\b", "crth2"),
    (r"\b(st2\b|il1rl1|il[-_\s]*33r\w*)\b", "st2"),
    (r"\b(nkp46|cd335|ncr1)\b", "nkp46"),
    (r"\b(nkp44|cd336|ncr2)\b", "nkp44"),
    (r"\b(nkp30|cd337|ncr3)\b", "nkp30"),
    (r"\b(nkg2a|cd159a|klrc1)\b", "nkg2a"),
    (r"\b(nkg2c|cd159c|klrc2)\b", "nkg2c"),
    (r"\b(nkg2d|cd314|klrk1)\b", "nkg2d"),
    (r"\b(kir\d*\w*|cd158\w*)\b", "kir2dl"),
    (r"\b(tigit)\b", "tigit"),
    (r"\b(tim[-_\s]*3|cd366|havcr2)\b", "tim3"),
    (r"\b(lag[-_\s]*3|cd223)\b", "lag3"),
    (r"\b(ctla[-_\s]*4|cd152)\b", "ctla4"),
    (r"\b(icos\b|cd278)\b", "icos"),
    (r"\b(ox[-_\s]*40|cd134|tnfrsf4)\b", "ox40"),
    (r"\b(pd[-_\s]*1\b|cd279|pdcd1)\b", "pd1"),
    (r"\b(klrg[-_\s]*1)\b", "klrg1"),
    (r"\b(bcma|cd269|tnfrsf17)\b", "bcma"),
    (r"\b(flt[-_\s]*3|cd135)\b", "flt3"),
    (r"\b(itgb7|integrin[-_\s]*b7|beta[-_\s]*7)\b", "itgb7"),
    (r"\b(cla\b|cutaneous\s*lymphocyte)\b", "cla"),
    (r"\b(tcf[-_\s]*1|tcf[-_\s]*7)\b", "tcf1"),
    (r"\b(tox\b)\b", "tox"),
    (r"\b(eomes\w*)\b", "eomes"),
    (r"\b(t[-_\s]*bet|tbx21)\b", "tbet"),
    (r"\b(gata[-_\s]*3)\b", "gata3"),
    (r"\b(ror[-_\s]*g\w*|rorc)\b", "rorgt"),
    (r"\b(helios|ikzf2)\b", "helios"),
    (r"\b(bcl[-_\s]*6)\b", "bcl6"),
    (r"\b(foxp3)\b", "foxp3"),
    (r"\b(gm[-_\s]*csf|csf2)\b", "gmcsf"),
    (r"\b(ifn[-_\s]*g\w*|interferon[-_\s]*g\w*)\b", "ifng"),
    (r"\b(tnf[-_\s]*a\w*|tnf\b)\b", "tnfa"),
    (r"\b(il[-_\s]*17\w*)\b", "il17a"),
    (r"\b(il[-_\s]*21)\b", "il21"),
    (r"\b(il[-_\s]*10)\b", "il10"),
    (r"\b(il[-_\s]*4\b)\b", "il4"),
    (r"\b(il[-_\s]*2\b)\b", "il2"),
    (r"\b(gzmb|granzyme[-_\s]*b|granzyme)\b", "gzmb"),
    (r"\b(prf1|perforin\w*)\b", "prf1"),
    (r"\b(ki[-_\s]*67)\b", "ki67"),
    (r"\b(cd303|cd304|bdca[-_\s]*[24]|neuropilin)", "cd303_304"),
    (r"\b(cd244|2b4)\b", "cd244"),
    (r"\b(cd235\w*|glycophorin)\b", "cd235a"),
    (r"\b(cd226|dnam[-_\s]*1)\b", "cd226"),
    (r"\b(cd206|mrc1)\b", "cd206"),
    (r"\b(cd169|siglec[-_\s]*1)\b", "cd169"),
    (r"\b(cd163)\b", "cd163"),
    (r"\b(cd161|klrb1)\b", "cd161"),
    (r"\b(cd160)\b", "cd160"),
    (r"\b(cd154|cd40l|cd40[-_\s]*ligand|tnfsf5)\b", "cd154"),
    (r"\b(cd141|bdca[-_\s]*3)\b", "cd141"),
    (r"\b(cd138|syndecan[-_\s]*1)\b", "cd138"),
    (r"\b(cd137|4[-_\s]*1bb)\b", "cd137"),
    (r"\b(cd127|il[-_\s]*7r\w*)\b", "cd127"),
    (r"\b(cd123|il[-_\s]*3r\w*)\b", "cd123"),
    (r"\b(cd117|c[-_\s]*kit)\b", "cd117"),
    (r"\b(cd107a?|lamp[-_\s]*1)\b", "cd107a"),
    (r"\b(cd103)\b", "cd103"),
    (r"\b(cd66\w*|ceacam\w*|cd15\b)\b", "cd66b_15"),
    (r"\b(cd49a|itga1)\b", "cd49a"),
    (r"\b(cd49d|itga4)\b", "cd49d"),
    (r"\b(cd11c)\b", "cd11c"),
    (r"\b(cd11b|mac[-_\s]*1)\b", "cd11b"),
    (r"\b(cd11a|lfa[-_\s]*1)\b", "cd11a"),
    (r"\b(cd1c|bdca[-_\s]*1)\b", "cd1c"),
    (r"\b(cd1d)\b", "cd1d"),
    (r"\b(cd95|fas\b|apo[-_\s]*1)\b", "cd95"),
    (r"\b(cd90|thy[-_\s]*1)\b", "cd90"),
    (r"\b(cd86)\b", "cd86"),
    (r"\b(cd80)\b", "cd80"),
    (r"\b(cd73)\b", "cd73"),
    (r"\b(cd71|tfr1)\b", "cd71"),
    (r"\b(cd69)\b", "cd69"),
    (r"\b(cd64|fcgr1)\b", "cd64"),
    (r"\b(cd61|itgb3)\b", "cd61"),
    (r"\b(cd57)\b", "cd57"),
    (r"\b(cd56|ncam\w*)\b", "cd56"),
    (r"\b(cd41|itga2b)\b", "cd41"),
    (r"\b(cd40\b)\b", "cd40"),
    (r"\b(cd39|entpd1)\b", "cd39"),
    (r"\b(cd38)\b", "cd38"),
    (r"\b(cd34)\b", "cd34"),
    (r"\b(cd33)\b", "cd33"),
    (r"\b(cd32|fcgr2)\b", "cd32"),
    (r"\b(cd28)\b", "cd28"),
    (r"\b(cd27)\b", "cd27"),
    (r"\b(cd25|il[-_\s]*2r\w*)\b", "cd25"),
    (r"\b(cd24)\b", "cd24"),
    (r"\b(cd23|fcer2)\b", "cd23"),
    (r"\b(cd21|cr2\b)\b", "cd21"),
    (r"\b(cd20)\b", "cd20"),
    (r"\b(cd19[\s_/+]20|cd19[/+\s_]cd20)\b", "cd19"),
    (r"\b(cd19)\b", "cd19"),
    (r"\b(cd18|itgb2)\b", "cd18"),
    (r"\b(cd16)\b", "cd16"),
    (r"\b(cd14)\b", "cd14"),
    (r"\b(cd13|anpep)\b", "cd13"),
    (r"\b(cd10|mme\b|calla)\b", "cd10"),
    (r"\b(hla[-_\s]*dr|mhcii|mhc[-_\s]*ii|i[-_\s]*a/i[-_\s]*e)\b", "hladr"),
    (r"\b(igd)\b", "igd"),
    (r"\b(igm)\b", "igm"),
    (r"\bcd8[ab]?\b", "cd8"),
    (r"\bcd7\b", "cd7"),
    (r"\bcd5\b", "cd5"),
    (r"\bcd4\b", "cd4"),
    (r"\bcd3[e]?\b", "cd3"),
    (r"\bcd2\b", "cd2"),
]

_COMPILED_MARKER_PATTERNS_V12: List[Tuple[re.Pattern[str], str]] = [
    (re.compile(pat, re.IGNORECASE), canon) for pat, canon in ORDERED_MARKER_PATTERNS_V12
]


def resolve_v12_marker(
    pnn: str = "",
    pns: str = "",
    explicit_mapping: Optional[Dict[str, str]] = None,
    allow_open_vocab_hash: bool = True,
) -> Optional[Tuple[int, str]]:
    pnn_s = (pnn or "").strip()
    pns_s = (pns or "").strip()

    if SCATTER_TIME_REGEX_V12.match(pnn_s) or SCATTER_TIME_REGEX_V12.match(pns_s):
        return None

    if explicit_mapping:
        for cand_key in (pnn_s, pnn_s.strip("<>"), pns_s):
            if cand_key and cand_key in explicit_mapping:
                mapped_val = explicit_mapping[cand_key].strip()
                if mapped_val == "":
                    return None
                pns_s = mapped_val
                break

    for raw_tok in (pns_s, pnn_s):
        low_tok = raw_tok.lower().strip()
        if low_tok.startswith("fl_"):
            low_tok = low_tok[3:]
        if low_tok == "cd19_20":
            return KEY_TO_ANTIGEN_ID_V12["cd19"], "cd19"
        if low_tok in KEY_TO_ANTIGEN_ID_V12:
            return KEY_TO_ANTIGEN_ID_V12[low_tok], low_tok

    for source_text, is_stain_desc in ((pns_s, True), (pnn_s, False)):
        if not source_text or source_text.lower() in ("none", "empty", "unstained", "blank", "-", "na", "af", "autofluorescence"):
            continue
        if re.search(r"\b(lin[-_\s]*1|lineage|dump|tetramer|\btet\b|\bclip\b|\bhiv\b|\bflu\b)\b", source_text, re.I):
            return None

        norm_text = source_text.replace("_", " ")
        norm_text = re.sub(r"\bcd\s+(\d+[a-z]?)\b", r"cd\1", norm_text, flags=re.I)
        norm_text = re.sub(
            r"\bcd\d+[a-z]?(?:/\d+[a-z]?)+\b",
            lambda m: "/".join(
                [m.group(0).split("/")[0]]
                + [p if p.lower().startswith("cd") else f"CD{p}" for p in m.group(0).split("/")[1:]]
            ),
            norm_text,
            flags=re.I,
        )
        norm_text = re.sub(
            r"(CD\d+[A-Z]{0,2})(FITC|PE|APC|PERCP|BV|BUV|AF|V450|V500|QDOT|BB\d+|SPARK|SUPER)",
            r"\1 \2",
            norm_text,
            flags=re.I,
        )

        matched_canon: List[str] = []
        for pat, canon in _COMPILED_MARKER_PATTERNS_V12:
            if pat.search(norm_text):
                if canon not in matched_canon:
                    matched_canon.append(canon)

        if len(matched_canon) == 1:
            c = matched_canon[0]
            return KEY_TO_ANTIGEN_ID_V12[c], c
        if len(matched_canon) == 2 and set(matched_canon) == {"cd19", "cd20"}:
            return KEY_TO_ANTIGEN_ID_V12["cd19"], "cd19"
        if len(matched_canon) > 1:
            return None

        if is_stain_desc and allow_open_vocab_hash:
            stripped = FLUOR_NOISE_REGEX_V12.sub(" ", norm_text)
            stripped = re.sub(r"[^A-Za-z0-9]+", "", stripped).strip()
            if len(stripped) >= 2 and not stripped.isdigit():
                hid = hash_unseen_antigen_to_v12_bucket(stripped)
                return hid, f"openvocab:{stripped.upper()}"

    return None


def build_marker_bio_priors_v12() -> np.ndarray:
    priors = np.zeros((V12_VOCAB_SIZE + 1, 32), dtype=np.float32)

    def _set(name: str, indices_vals: Dict[int, float]) -> None:
        mid = KEY_TO_ANTIGEN_ID_V12[name]
        for k, v in indices_vals.items():
            priors[mid, k] = float(v)

    _set("cd45",      {0: 1.0, 2: 0.8, 5: 0.8, 6: 0.8, 7: 0.7, 8: 0.5})
    _set("viab",      {1: 1.0})
    _set("cd3",       {2: 1.0, 3: 0.7, 4: 0.7})
    _set("cd4",       {2: 0.8, 3: 1.0, 7: 0.25, 13: 0.5, 14: 0.5})
    _set("cd8",       {2: 0.8, 4: 1.0, 6: 0.2, 15: 0.6})
    _set("cd14",      {7: 1.0, 22: 0.5})
    _set("cd19",      {5: 1.0, 19: 0.5})
    _set("cd56",      {6: 1.0, 15: 0.5})
    _set("hladr",     {5: 0.9, 7: 0.9, 9: 1.0, 17: 0.5})
    _set("cd20",      {5: 1.0, 19: -0.5})
    _set("cd16",      {6: 0.8, 7: 0.5, 8: 0.9, 15: 0.6, 22: 1.0})
    _set("cd66b_15",  {8: 1.0})
    _set("cd11b",     {6: 0.5, 7: 0.8, 8: 0.9, 22: 1.0})
    _set("cd11c",     {7: 0.7, 9: 1.0, 22: 1.0})
    _set("cd123",     {8: 0.6, 9: 1.0})
    _set("cd1c",      {9: 1.0, 5: 0.3})
    _set("cd141",     {9: 1.0})
    _set("cd303_304", {9: 1.0})
    _set("cd33",      {7: 0.8, 8: 0.5, 10: 0.7})
    _set("cd34",      {10: 1.0})
    _set("cd235a",    {0: -1.0})
    _set("cd45ra",    {11: 1.0, 12: -0.7, 5: 0.5, 6: 0.5})
    _set("cd45ro",    {11: -0.8, 12: 1.0})
    _set("ccr7",      {11: 0.9, 12: 0.4, 21: 1.0})
    _set("cd27",      {11: 0.7, 12: 0.6, 19: 0.8, 2: 0.6, 5: 0.5})
    _set("cd28",      {11: 0.7, 12: 0.5, 18: -0.7, 2: 0.7})
    _set("cd25",      {13: 1.0, 17: 0.8, 3: 0.5})
    _set("cd127",     {13: -1.0, 12: 0.7, 2: 0.6})
    _set("foxp3",     {13: 1.0, 3: 0.7, 20: 1.0})
    _set("tcrgd",     {2: 0.9, 15: 0.6})
    _set("cd38",      {19: 1.0, 17: 0.8, 10: 0.5, 7: 0.4})
    _set("igd",       {5: 0.9, 11: 1.0, 19: -0.8})
    _set("igm",       {5: 0.9, 11: 0.7})
    _set("cd24",      {5: 0.6, 8: 0.6})
    _set("cxcr5",     {14: 1.0, 5: 0.7, 21: 1.0})
    _set("cxcr3",     {15: 0.8, 12: 0.5, 21: 1.0})
    _set("ccr6",      {16: 1.0, 12: 0.5, 21: 1.0})
    _set("ccr5",      {15: 0.7, 7: 0.4, 21: 1.0})
    _set("pd1",       {18: 1.0, 14: 0.7, 17: 0.6})
    _set("cd57",      {18: 1.0, 15: 0.8, 6: 0.6, 4: 0.5})
    _set("cd69",      {17: 1.0})
    _set("cd103",     {12: 0.7, 22: 0.8})
    _set("cd137",     {17: 1.0, 15: 0.5})
    _set("cd86",      {7: 0.8, 9: 0.8, 5: 0.5, 17: 0.5})
    _set("cd107a",    {15: 1.0, 17: 0.8, 4: 0.5, 6: 0.5, 20: 0.8})
    _set("ifng",      {15: 1.0, 17: 0.8, 20: 1.0})
    _set("il17a",     {16: 1.0, 17: 0.8, 20: 1.0})
    _set("ki67",      {17: 0.9, 20: 1.0})
    _set("tnfa",      {15: 0.9, 17: 0.9, 20: 1.0})
    _set("il2",       {3: 0.6, 12: 0.6, 17: 0.9, 20: 1.0})
    _set("gzmb",      {4: 0.7, 6: 0.7, 15: 1.0, 20: 1.0})
    _set("prf1",      {4: 0.7, 6: 0.8, 15: 1.0, 20: 1.0})
    _set("cd154",     {2: 0.7, 3: 0.9, 14: 0.7, 17: 1.0, 20: 0.6})
    _set("cd161",     {2: 0.5, 6: 0.7, 16: 0.8})

    _set("siglec8", {8: 1.0, 24: 1.0})
    _set("ccr3",    {8: 0.8, 21: 0.8, 24: 0.9, 25: 0.7})
    _set("fcer1a",  {8: 0.7, 9: 0.4, 25: 1.0})
    _set("cd117",   {10: 0.9, 25: 0.9, 28: 0.5, 31: 0.9})
    _set("crth2",   {3: 0.5, 8: 0.6, 24: 0.9, 28: 0.8})
    _set("cd10",    {5: 0.4, 8: 0.8, 10: 0.5, 31: 0.5})
    _set("cd13",    {7: 0.8, 8: 0.8, 10: 0.5, 31: 0.5})
    _set("cd64",    {7: 1.0, 8: 0.4, 22: 0.6})
    _set("cd32",    {5: 0.6, 7: 0.8, 8: 0.7, 25: 0.4})
    _set("cd163",   {7: 0.9, 22: 0.7})
    _set("cd206",   {7: 0.8, 9: 0.5, 22: 0.8})
    _set("cd169",   {7: 0.8, 22: 0.7})
    _set("cd80",    {5: 0.5, 7: 0.7, 9: 0.8, 17: 0.6})
    _set("cd40",    {5: 0.9, 7: 0.6, 9: 0.9, 30: 0.5})
    _set("cd11a",   {0: 0.9, 2: 0.8, 6: 0.8, 7: 0.8, 22: 0.7})
    _set("cd18",    {0: 0.9, 2: 0.7, 7: 0.8, 8: 0.9, 22: 0.8})

    _set("tigit",   {2: 0.6, 6: 0.6, 13: 0.6, 18: 0.9, 26: 1.0})
    _set("tim3",    {4: 0.6, 6: 0.5, 7: 0.4, 18: 0.9, 26: 1.0})
    _set("lag3",    {2: 0.6, 4: 0.6, 18: 0.9, 26: 1.0})
    _set("ctla4",   {3: 0.6, 13: 0.9, 18: 0.8, 20: 0.6, 26: 0.9})
    _set("icos",    {2: 0.7, 3: 0.7, 14: 0.9, 17: 0.8, 27: 0.5})
    _set("ox40",    {3: 0.8, 13: 0.6, 17: 0.9})
    _set("cd39",    {13: 0.8, 18: 0.8, 26: 0.9})
    _set("cd73",    {5: 0.5, 11: 0.6, 27: 0.6})
    _set("cd95",    {12: 0.9, 17: 0.7, 18: 0.5})
    _set("klrg1",   {4: 0.6, 6: 0.7, 15: 0.8, 18: 1.0, 26: 0.5})
    _set("cd2",     {2: 0.95, 6: 0.8})
    _set("cd5",     {2: 0.95, 5: 0.25})
    _set("cd7",     {2: 0.9, 6: 0.9, 10: 0.4})
    _set("cd160",   {4: 0.6, 6: 0.7, 15: 0.7, 26: 0.7})
    _set("cd244",   {4: 0.7, 6: 0.8, 15: 0.7, 26: 0.6})
    _set("cd226",   {2: 0.7, 6: 0.8, 15: 0.6, 27: 0.5})

    _set("tcf1",    {2: 0.8, 11: 0.9, 20: 1.0, 27: 1.0})
    _set("tox",     {4: 0.7, 18: 0.9, 20: 1.0, 26: 1.0})
    _set("eomes",   {4: 0.8, 6: 0.8, 15: 0.9, 20: 1.0, 26: 0.5})
    _set("tbet",    {3: 0.5, 4: 0.8, 6: 0.8, 15: 1.0, 20: 1.0})
    _set("gata3",   {3: 0.8, 20: 1.0, 24: 0.9, 28: 0.6})
    _set("rorgt",   {3: 0.6, 16: 1.0, 20: 1.0, 28: 0.7})
    _set("helios",  {3: 0.6, 13: 1.0, 20: 1.0})
    _set("bcl6",    {5: 0.6, 14: 1.0, 20: 1.0, 27: 0.6, 30: 0.8})
    _set("il4",     {3: 0.7, 17: 0.8, 20: 1.0, 24: 1.0})
    _set("il10",    {3: 0.5, 7: 0.4, 13: 0.8, 20: 1.0})
    _set("il21",    {3: 0.7, 14: 1.0, 17: 0.8, 20: 1.0})
    _set("gmcsf",   {3: 0.6, 15: 0.6, 17: 0.8, 20: 1.0})

    _set("ccr4",      {3: 0.7, 13: 0.6, 21: 1.0, 24: 0.8})
    _set("ccr10",     {3: 0.5, 19: 0.5, 21: 1.0, 22: 0.6})
    _set("cxcr6",     {2: 0.6, 15: 0.7, 21: 1.0, 22: 0.9, 28: 0.6})
    _set("cx3cr1",    {4: 0.6, 6: 0.7, 7: 0.8, 15: 0.8, 21: 1.0})
    _set("cla",       {21: 0.8, 22: 0.9})
    _set("itgb7",     {5: 0.4, 21: 0.8, 22: 0.9})
    _set("cd49a",     {4: 0.5, 6: 0.5, 22: 1.0})
    _set("cd49d",     {2: 0.6, 7: 0.7, 22: 0.8})
    _set("tcr_va7_2", {2: 0.9, 16: 0.6, 28: 1.0})
    _set("tcr_va24",  {2: 0.9, 28: 1.0})
    _set("tcr_vd1",   {2: 0.9, 15: 0.6, 22: 0.5, 28: 1.0})
    _set("tcr_vd2",   {2: 0.9, 15: 0.7, 28: 1.0})
    _set("nkg2a",     {4: 0.4, 6: 0.9, 29: 1.0})
    _set("nkg2c",     {6: 0.9, 15: 0.8, 18: 0.6, 29: 1.0})
    _set("nkg2d",     {4: 0.8, 6: 0.9, 15: 0.8, 28: 0.6, 29: 1.0})
    _set("nkp46",     {6: 1.0, 28: 0.4, 29: 1.0})
    _set("nkp30",     {6: 1.0, 29: 1.0})
    _set("kir2dl",    {4: 0.3, 6: 0.9, 15: 0.8, 29: 1.0})

    _set("cd138",   {5: 0.4, 19: 1.0, 30: 1.0})
    _set("bcma",    {5: 0.5, 19: 1.0, 30: 1.0})
    _set("cd21",    {5: 0.9, 11: 0.5, 30: 0.7})
    _set("cd23",    {5: 0.8, 11: 0.6, 24: 0.4, 30: 0.6})
    _set("cd1d",    {5: 0.6, 7: 0.7, 9: 0.8, 28: 0.5})
    _set("cd90",    {10: 1.0, 31: 1.0})
    _set("flt3",    {9: 0.7, 10: 0.9, 31: 1.0})
    _set("cd71",    {10: 0.7, 17: 0.7, 31: 0.9})
    _set("cd41",    {10: 0.5, 31: 1.0})
    _set("cd61",    {10: 0.5, 31: 1.0})
    _set("st2",     {8: 0.5, 24: 0.9, 28: 0.9})
    _set("nkp44",   {6: 0.6, 28: 0.9, 29: 0.8})

    for h in range(N_HASH_BUCKETS_V12):
        idx = N_CANONICAL_V12 + h
        priors[idx, 23] = 1.0
        ang1 = 2.0 * np.pi * (h / float(N_HASH_BUCKETS_V12))
        ang2 = 4.0 * np.pi * (h / float(N_HASH_BUCKETS_V12))
        priors[idx, 17] = 0.25 * float(np.cos(ang1))
        priors[idx, 18] = 0.25 * float(np.sin(ang1))
        priors[idx, 26] = 0.20 * float(np.cos(ang2))
        priors[idx, 27] = 0.20 * float(np.sin(ang2))

    return priors


MARKER_BIO_PRIORS_V12: np.ndarray = build_marker_bio_priors_v12()


V12_EXPERT_NAMES: List[str] = [
    "zero",
    "1fl_cd3",
    "1fl_cd19",
    "1fl_cd45",
    "1fl_viab",
    "1fl_cd14",
    "1fl_cd56",
    "1fl_hladr",
    "1fl_cd8",
    "2fl_viab_cd45",
    "2fl_tcell",
    "oligoplex_open",
    "universal",
]
NUM_V12_EXPERTS: int = len(V12_EXPERT_NAMES)

_ONE_DYE_MID_TO_EXPERT_V12: Dict[int, int] = {
    KEY_TO_ANTIGEN_ID_V12["cd3"]: 1,
    KEY_TO_ANTIGEN_ID_V12["cd19"]: 2,
    KEY_TO_ANTIGEN_ID_V12["cd20"]: 2,
    KEY_TO_ANTIGEN_ID_V12["cd45"]: 3,
    KEY_TO_ANTIGEN_ID_V12["viab"]: 4,
    KEY_TO_ANTIGEN_ID_V12["cd14"]: 5,
    KEY_TO_ANTIGEN_ID_V12["cd56"]: 6,
    KEY_TO_ANTIGEN_ID_V12["hladr"]: 7,
    KEY_TO_ANTIGEN_ID_V12["cd8"]: 8,
}


def route_panel_to_expert_id_v12(active_marker_ids: Sequence[int]) -> int:
    mset = {int(m) for m in active_marker_ids if 0 <= int(m) < PAD_TOKEN_ID_V12}
    k = len(mset)
    if k == 0:
        return 0

    if k == 1:
        m0 = next(iter(mset))
        return _ONE_DYE_MID_TO_EXPERT_V12.get(m0, 12)

    if mset == {KEY_TO_ANTIGEN_ID_V12["cd19"], KEY_TO_ANTIGEN_ID_V12["cd20"]}:
        return 2

    if k == 2:
        if mset == {KEY_TO_ANTIGEN_ID_V12["cd45"], KEY_TO_ANTIGEN_ID_V12["viab"]}:
            return 9
        if mset.issubset({KEY_TO_ANTIGEN_ID_V12["cd3"], KEY_TO_ANTIGEN_ID_V12["cd4"], KEY_TO_ANTIGEN_ID_V12["cd8"]}):
            return 10
        return 12

    if k == 3:
        if mset == {KEY_TO_ANTIGEN_ID_V12["cd3"], KEY_TO_ANTIGEN_ID_V12["cd4"], KEY_TO_ANTIGEN_ID_V12["cd8"]}:
            return 10
        if mset in (
            {KEY_TO_ANTIGEN_ID_V12["cd45"], KEY_TO_ANTIGEN_ID_V12["cd3"], KEY_TO_ANTIGEN_ID_V12["cd8"]},
            {KEY_TO_ANTIGEN_ID_V12["viab"], KEY_TO_ANTIGEN_ID_V12["cd45"], KEY_TO_ANTIGEN_ID_V12["cd3"]},
            {KEY_TO_ANTIGEN_ID_V12["cd45"], KEY_TO_ANTIGEN_ID_V12["cd3"], KEY_TO_ANTIGEN_ID_V12["cd19"]},
            {KEY_TO_ANTIGEN_ID_V12["cd45"], KEY_TO_ANTIGEN_ID_V12["cd3"], KEY_TO_ANTIGEN_ID_V12["cd20"]},
        ):
            return 11
        return 12

    return 12


def export_v12_ontology_dictionary(out_json_path: Path) -> Dict[str, Any]:
    out_json_path.parent.mkdir(parents=True, exist_ok=True)
    canon_entries: List[Dict[str, Any]] = []
    for mid in range(N_CANONICAL_V12):
        key = CANONICAL_ANTIGENS_V12[mid]
        pats = [pat for pat, c in ORDERED_MARKER_PATTERNS_V12 if c == key]
        canon_entries.append({
            "antigen_id": mid,
            "canonical_key": key,
            "origin_generation": "v11_frozen" if mid < N_CANONICAL_V11 else "v12_expanded",
            "regex_patterns": pats,
            "bio_prior_32d": [round(float(x), 4) for x in MARKER_BIO_PRIORS_V12[mid]],
        })
    payload = {
        "ontology_version": "Leonore_v12_160ID",
        "n_canonical_antigens": N_CANONICAL_V12,
        "n_hash_buckets": N_HASH_BUCKETS_V12,
        "pad_token_id": PAD_TOKEN_ID_V12,
        "k_max_simultaneous_markers": K_MAX_V12,
        "fluorochrome_stripping_regex": FLUOR_NOISE_REGEX_V12.pattern,
        "scatter_time_exclusion_regex": SCATTER_TIME_REGEX_V12.pattern,
        "canonical_antigens": canon_entries,
        "tier4_18_names": {str(k): v for k, v in TIER4_EXTENDED_NAMES.items()},
        "tier5_50_taxonomy": [
            {
                "id": s["id"],
                "name": s["name"],
                "tier4_parent": s["tier4_parent"],
                "tier4_parent_name": TIER4_EXTENDED_NAMES[s["tier4_parent"]],
                "tier3_parent": s["tier3_parent"],
                "tier2_5part_parent": s["tier2_5part_parent"],
                "tier2_lineage_parent": s["tier2_lineage_parent"],
                "all_of": list(s["all_of"]),
                "any_of_groups": [list(g) for g in s["any_of_groups"]],
            }
            for s in TIER5_50_TAXONOMY_TREE
        ],
        "mutually_exclusive_partition_rules": {str(k): v for k, v in TIER5_MUTUALLY_EXCLUSIVE_PARTITION_RULES_V12.items()},
    }
    out_json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload
