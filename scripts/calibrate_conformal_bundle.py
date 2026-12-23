#!/usr/bin/env python3

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import shutil
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple
import warnings

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.metrics import (
    PANEL_IDENTIFIABLE_SPECS_13,
    filter_tier4_identifiable_tubes,
    rollup_probs_and_labels,
)
from src.inference.clustered_mondrian import fit_clustered_mondrian_cutoffs_v12
from src.inference.mondrian_conformal import (
    CELL_HEAD_NAMES_V12,
    CONFORMAL_CONTRACT_VERSION_V12,
    MultiTierBalancedTemperatureScalerV12,
    V12_HEAD_SIZES,
    assert_strict_temp_vs_conformal_disjointness,
    audit_serialized_conformal_cutoffs_v12,
    fit_hierarchical_doubly_mondrian_cutoffs_v12,
)
from src.models.leonore import LeonoreV12R2
from src.preprocessing.fcs_extractor import FEATURE_NAMES_18D
from src.data.tube_loader import map_cytometer_to_fluidics_group_v12
from src.preprocessing.marker_ontology import (
    CANONICAL_9_MARKERS,
    KEY_TO_ANTIGEN_ID_V12,
    NUM_V12_EXPERTS,
    ONTOLOGY_SCHEMA_VERSION_V12,
    PAD_TOKEN_ID_V12,
)
from src.preprocessing.leukocyte_normalizer import (
    NORMALIZATION_CONTRACT_VERSION_R2,
    SingleTubeMultiScaleNormalizerR2,
)
from src.preprocessing.flowjo_gating import uint32_to_scatter_mask

R1_DATA_DIR = PROJECT_ROOT / "artifacts" / "data"
R2_CKPT_DIR = PROJECT_ROOT / "artifacts" / "checkpoints"
R2_MAN_DIR = PROJECT_ROOT / "artifacts" / "manifests"
R2_REP_DIR = PROJECT_ROOT / "artifacts" / "reports"

SHARED_MODULES_R2: Sequence[str] = (
    "models/set_transformer.py",
    "models/leonore.py",
    "inference/mondrian_conformal.py",
    "inference/clustered_mondrian.py",
    "inference/domain_adaptation.py",
    "preprocessing/marker_ontology.py",
    "preprocessing/multiscale_normalizer.py",
    "preprocessing/leukocyte_normalizer.py",
    "preprocessing/flowjo_gating.py",
)

PANEL_REGIMES_13_V12: List[Dict[str, Any]] = [
    {"regime_id": "zero_scatter",   "display": "0-Dye Scatter",    "marker_ids": [],        "force_zero": True,  "primary_tier": "tier2",        "expert_idx": 0},
    {"regime_id": "1fl_viab",       "display": "+Viability",       "marker_ids": [1],       "force_zero": False, "primary_tier": "tier1",        "expert_idx": 4},
    {"regime_id": "1fl_cd45",       "display": "+CD45",            "marker_ids": [0],       "force_zero": False, "primary_tier": "tier2",        "expert_idx": 3},
    {"regime_id": "1fl_cd14",       "display": "+CD14",            "marker_ids": [5],       "force_zero": False, "primary_tier": "tier2",        "expert_idx": 5},
    {"regime_id": "1fl_hladr",      "display": "+HLA-DR",          "marker_ids": [8],       "force_zero": False, "primary_tier": "tier2",        "expert_idx": 7},
    {"regime_id": "1fl_cd19",       "display": "+CD19",            "marker_ids": [6],       "force_zero": False, "primary_tier": "tier3_merged", "expert_idx": 2},
    {"regime_id": "1fl_cd3",        "display": "+CD3",             "marker_ids": [2],       "force_zero": False, "primary_tier": "tier3_merged", "expert_idx": 1},
    {"regime_id": "1fl_cd56",       "display": "+CD56",            "marker_ids": [7],       "force_zero": False, "primary_tier": "tier3_merged", "expert_idx": 6},
    {"regime_id": "1fl_cd8",        "display": "+CD8",             "marker_ids": [4],       "force_zero": False, "primary_tier": "tier3",        "expert_idx": 8},
    {"regime_id": "2fl_viab_cd45",  "display": "+Viab +CD45",      "marker_ids": [0, 1],    "force_zero": False, "primary_tier": "tier2",        "expert_idx": 9},
    {"regime_id": "2fl_cd3_cd8",    "display": "+CD3 +CD8",        "marker_ids": [2, 4],    "force_zero": False, "primary_tier": "tier3",        "expert_idx": 10},
    {"regime_id": "3fl_oligoplex",  "display": "+CD45 +CD3 +CD19", "marker_ids": [0, 2, 6], "force_zero": False, "primary_tier": "tier3",        "expert_idx": 11},
    {"regime_id": "universal_full", "display": "Universal (4-48)", "marker_ids": None,      "force_zero": False, "primary_tier": "tier3_merged", "expert_idx": 12},
]


def restandardize_scatter_18d(sc_i: np.ndarray, obs_i: np.ndarray) -> np.ndarray:
    if len(sc_i) < 64:
        return sc_i
    sc_out = sc_i.copy()
    for c_s in range(6):
        if obs_i[c_s]:
            v_s = sc_out[:, c_s]
            q75, q50, q25 = np.percentile(v_s, [75.0, 50.0, 25.0])
            sc_out[:, c_s] = np.clip((v_s - float(q50)) / max(float(q75 - q25), 0.35), -8.0, 8.0)
    for z_i, q_i in ((0, 15), (3, 16)):
        ord_s = np.argsort(np.argsort(sc_out[:, z_i], kind="mergesort"), kind="mergesort")
        sc_out[:, q_i] = ((ord_s.astype(np.float32) + 0.5) / float(len(sc_out))).astype(np.float32)
    return sc_out


def ensure_regime_eval_cols(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "tier3_merged_t" not in out.columns and "tier3_merged_label" in out.columns:
        out["tier3_merged_t"] = out["tier3_merged_label"]
    if "eligible_tier3_merged" not in out.columns and "tier3_merged_t" in out.columns:
        out["eligible_tier3_merged"] = out["tier3_merged_t"].fillna(-1) >= 0
    return out


def extract_attune_pbmc_from_highplex_df(
    hp_df: pd.DataFrame,
    studies: Tuple[str, ...] = ("SDY1655",),
    max_tubes: int = 24,
    seed: int = 777,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    df_e = ensure_regime_eval_cols(hp_df)
    sub = df_e[df_e["study_id"].astype(str).isin(set(studies))].copy()
    if len(sub) == 0:
        return pd.DataFrame()

    t2_col = "tier2_label" if "tier2_label" in sub.columns else None
    out_tubes = []
    gcols = [c for c in ("raw_file_hash", "tube_id") if c in sub.columns] or ["tube_id"]
    for (_, tid), g in sub.groupby(gcols, sort=False):
        if len(out_tubes) >= max_tubes:
            break
        g_ng = g[g[t2_col].fillna(-1) != 2].copy() if t2_col is not None else g.copy()
        if len(g_ng) < 200:
            continue
        obs = (
            uint32_to_scatter_mask(int(g_ng["scatter_mask_u32"].iloc[0]))
            if "scatter_mask_u32" in g_ng.columns and pd.notna(g_ng["scatter_mask_u32"].iloc[0])
            else np.ones(18, dtype=bool)
        )
        sc_raw = np.nan_to_num(g_ng[FEATURE_NAMES_18D].to_numpy(dtype=np.float32), nan=0.0)
        sc_std = restandardize_scatter_18d(sc_raw, obs)
        for j_c, col_c in enumerate(FEATURE_NAMES_18D):
            g_ng[col_c] = sc_std[:, j_c]
        out_tubes.append(g_ng)

        yt = g_ng["tier3_merged_t"].fillna(-1).to_numpy()
        nk_i = np.where(yt == 2)[0]
        ot_i = np.where((yt >= 0) & (yt != 2))[0]
        if len(nk_i) >= 35 and len(ot_i) >= 35 and len(out_tubes) < max_tubes:
            gnk = g_ng.iloc[np.concatenate([rng.choice(nk_i, 1500, replace=True), rng.choice(ot_i, 400, replace=True)])].copy()
            sc_nk = restandardize_scatter_18d(gnk[FEATURE_NAMES_18D].to_numpy(dtype=np.float32), obs)
            for j_c, col_c in enumerate(FEATURE_NAMES_18D):
                gnk[col_c] = sc_nk[:, j_c]
            gnk["tube_id"] = f"{tid}__attune_nk80"
            if "raw_file_hash" in gnk.columns:
                gnk["raw_file_hash"] = gnk["raw_file_hash"].astype(str) + "__nk80"
            out_tubes.append(gnk)

    return pd.concat(out_tubes, ignore_index=True) if out_tubes else pd.DataFrame()


def build_pbmc_nk_b_val_df(val_sel_df: pd.DataFrame, val_hp_raw: pd.DataFrame) -> pd.DataFrame:
    rng = np.random.default_rng(777)
    extra = []
    for (_, tid), g in val_sel_df.groupby(["study_id", "tube_id"], sort=False):
        if "tier3_merged_t" not in g.columns:
            continue
        yt = g["tier3_merged_t"].fillna(-1).to_numpy()
        nk_i = np.where(yt == 2)[0]
        ot_nk = np.where((yt >= 0) & (yt != 2))[0]
        if len(nk_i) >= 35 and len(ot_nk) >= 35 and len(extra) < 16:
            gnk = g.iloc[np.concatenate([rng.choice(nk_i, 1600, replace=True), rng.choice(ot_nk, 400, replace=True)])].copy()
            gnk["tube_id"] = f"{tid}__val_nk80"
            extra.append(gnk)
    att_val = extract_attune_pbmc_from_highplex_df(val_hp_raw, studies=("SDY1655",), max_tubes=20, seed=777)
    parts = [ensure_regime_eval_cols(val_sel_df)] + extra + ([att_val] if len(att_val) > 0 else [])
    return pd.concat(parts, ignore_index=True)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_r2_whole_tubes(parquet_path: Path) -> List[Dict[str, Any]]:
    df = pd.read_parquet(parquet_path)
    gcols = [c for c in ("raw_file_hash", "tube_id") if c in df.columns] or ["study_id", "donor_id", "tube_id"]
    tubes: List[Dict[str, Any]] = []
    extra_legacy = [
        ("cd16", KEY_TO_ANTIGEN_ID_V12["cd16"]),
        ("cd66b", KEY_TO_ANTIGEN_ID_V12["cd66b_15"]),
        ("cd15", KEY_TO_ANTIGEN_ID_V12["cd66b_15"]),
        ("cd20", KEY_TO_ANTIGEN_ID_V12["cd20"]),
    ]

    for _, g in df.groupby(gcols, sort=False):
        if len(g) == 0:
            continue
        sc_np = np.nan_to_num(g[FEATURE_NAMES_18D].to_numpy(dtype=np.float32), nan=0.0, posinf=12.0, neginf=-12.0)
        obs_np = (
            uint32_to_scatter_mask(int(g["scatter_mask_u32"].iloc[0])).astype(np.float32)
            if "scatter_mask_u32" in g.columns and pd.notna(g["scatter_mask_u32"].iloc[0])
            else np.ones(18, dtype=np.float32)
        )
        is_sp = False
        if "cytometer" in g.columns and pd.notna(g["cytometer"].iloc[0]):
            is_sp = map_cytometer_to_fluidics_group_v12(str(g["cytometer"].iloc[0])) == 3

        mids_l: List[int] = []
        arcs_l: List[np.ndarray] = []
        if "v12_mid_0" in g.columns and "v12_fl_arc_0" in g.columns and pd.notna(g["v12_mid_0"].iloc[0]):
            for j in range(48):
                mc, ac = f"v12_mid_{j}", f"v12_fl_arc_{j}"
                if mc in g.columns and ac in g.columns and pd.notna(g[mc].iloc[0]):
                    mid = int(g[mc].iloc[0])
                    if 0 <= mid < PAD_TOKEN_ID_V12:
                        mids_l.append(mid)
                        arcs_l.append(np.nan_to_num(g[ac].to_numpy(dtype=np.float32), nan=0.0))
        else:
            seen = set()
            for m_i, m_nm in enumerate(CANONICAL_9_MARKERS):
                av_c, fl_c = f"marker_avail_{m_nm}", f"fl_{m_nm}"
                if fl_c in g.columns and (bool(g[av_c].any()) if av_c in g.columns else bool(g[fl_c].notna().any())):
                    seen.add(m_i)
                    mids_l.append(m_i)
                    arcs_l.append(np.nan_to_num(g[fl_c].to_numpy(dtype=np.float32), nan=0.0))
            for ex_c, ex_m in extra_legacy:
                if ex_m not in seen:
                    av_c, fl_c = f"marker_avail_{ex_c}", f"fl_{ex_c}"
                    if fl_c in g.columns and (bool(g[av_c].any()) if av_c in g.columns else bool(g[fl_c].notna().any())):
                        seen.add(ex_m)
                        mids_l.append(ex_m)
                        arcs_l.append(np.nan_to_num(g[fl_c].to_numpy(dtype=np.float32), nan=0.0))

        if mids_l:
            fids = np.array(mids_l, dtype=np.int64)
            fl5, m_lk, _ = SingleTubeMultiScaleNormalizerR2.normalize_panel_5d_r2(
                np.stack(arcs_l, axis=1), fids, feat_18d=sc_np, is_spectral=is_sp, use_leukocyte_core=True
            )
            sc_np = SingleTubeMultiScaleNormalizerR2.restandardize_scatter_18d_on_mask_r2(sc_np, m_lk)
        else:
            fids, fl5 = None, None

        def _lbl(cands: Sequence[str], ec: Optional[str]) -> np.ndarray:
            for cc in cands:
                if cc in g.columns:
                    arr = g[cc].fillna(-1).to_numpy(dtype=np.int64)
                    if ec and ec in g.columns:
                        arr = np.where(g[ec].fillna(False).to_numpy(dtype=bool), arr, -1)
                    return arr
            return np.full(len(g), -1, dtype=np.int64)

        lbls = {
            "tier1": _lbl(("tier1_label", "tier1"), "eligible_tier1_qc"),
            "tier2": _lbl(("tier2_label", "tier2"), "eligible_tier2_lineage"),
            "tier2_5part": _lbl(("tier2_5part_label", "tier2_5part"), "eligible_tier2_5part"),
            "tier3_merged": _lbl(("tier3_merged_t", "tier3_merged_label", "tier3_merged"), "eligible_tier3_merged"),
            "tier3": _lbl(("tier3_label", "tier3"), "eligible_tier3_fine"),
            "tier4_extended": _lbl(("tier4_extended_label", "tier4_extended"), "eligible_tier4_extended"),
            "tier5_granular": _lbl(("tier5_granular_label", "tier5_granular"), "eligible_tier5_granular"),
        }
        sp_lbl = int(g["specimen_label"].iloc[0]) if "specimen_label" in g.columns and pd.notna(g["specimen_label"].iloc[0]) else -1
        rec_donor = (
            str(g["reconciled_donor_id"].iloc[0])
            if "reconciled_donor_id" in g.columns and pd.notna(g["reconciled_donor_id"].iloc[0])
            else str(g["donor_id"].iloc[0])
        )
        tubes.append({
            "study_id": str(g["study_id"].iloc[0]) if "study_id" in g.columns else "study",
            "donor_id": str(g["donor_id"].iloc[0]) if "donor_id" in g.columns else "donor",
            "reconciled_donor_id": rec_donor,
            "tube_id": str(g["tube_id"].iloc[0]) if "tube_id" in g.columns else "tube",
            "scatter_18d": sc_np,
            "scatter_obs_mask": obs_np,
            "fl_vals": fl5,
            "fl_ids": fids,
            "labels": lbls,
            "specimen_label": sp_lbl,
        })
    return tubes


def precache_r2_df_tubes(df: pd.DataFrame) -> List[Dict[str, Any]]:
    df_r = ensure_regime_eval_cols(df).reset_index(drop=True)
    gcols = [c for c in ("raw_file_hash", "tube_id") if c in df_r.columns] or ["study_id", "donor_id", "tube_id"]
    cached: List[Dict[str, Any]] = []
    extra_legacy = [
        ("cd16", KEY_TO_ANTIGEN_ID_V12["cd16"]),
        ("cd66b", KEY_TO_ANTIGEN_ID_V12["cd66b_15"]),
        ("cd15", KEY_TO_ANTIGEN_ID_V12["cd66b_15"]),
        ("cd20", KEY_TO_ANTIGEN_ID_V12["cd20"]),
    ]

    for _, g in df_r.groupby(gcols, sort=False):
        if len(g) == 0:
            continue
        sc_np = np.nan_to_num(g[FEATURE_NAMES_18D].to_numpy(dtype=np.float32), nan=0.0, posinf=12.0, neginf=-12.0)
        obs_np = (
            uint32_to_scatter_mask(int(g["scatter_mask_u32"].iloc[0])).astype(np.float32)
            if "scatter_mask_u32" in g.columns and pd.notna(g["scatter_mask_u32"].iloc[0])
            else np.ones(18, dtype=np.float32)
        )
        is_sp = False
        if "cytometer" in g.columns and pd.notna(g["cytometer"].iloc[0]):
            is_sp = map_cytometer_to_fluidics_group_v12(str(g["cytometer"].iloc[0])) == 3

        mids_l, arcs_l = [], []
        if "v12_mid_0" in g.columns and "v12_fl_arc_0" in g.columns and pd.notna(g["v12_mid_0"].iloc[0]):
            for j in range(48):
                mc, ac = f"v12_mid_{j}", f"v12_fl_arc_{j}"
                if mc in g.columns and ac in g.columns and pd.notna(g[mc].iloc[0]):
                    mid = int(g[mc].iloc[0])
                    if 0 <= mid < PAD_TOKEN_ID_V12:
                        mids_l.append(mid)
                        arcs_l.append(np.nan_to_num(g[ac].to_numpy(dtype=np.float32), nan=0.0))
        else:
            seen = set()
            for m_i, m_nm in enumerate(CANONICAL_9_MARKERS):
                av_c, fl_c = f"marker_avail_{m_nm}", f"fl_{m_nm}"
                if fl_c in g.columns and (bool(g[av_c].any()) if av_c in g.columns else bool(g[fl_c].notna().any())):
                    seen.add(m_i)
                    mids_l.append(m_i)
                    arcs_l.append(np.nan_to_num(g[fl_c].to_numpy(dtype=np.float32), nan=0.0))
            for ex_c, ex_m in extra_legacy:
                if ex_m not in seen:
                    av_c, fl_c = f"marker_avail_{ex_c}", f"fl_{ex_c}"
                    if fl_c in g.columns and (bool(g[av_c].any()) if av_c in g.columns else bool(g[fl_c].notna().any())):
                        seen.add(ex_m)
                        mids_l.append(ex_m)
                        arcs_l.append(np.nan_to_num(g[fl_c].to_numpy(dtype=np.float32), nan=0.0))

        if mids_l:
            fids = np.array(mids_l, dtype=np.int64)
            fl5, m_lk, _ = SingleTubeMultiScaleNormalizerR2.normalize_panel_5d_r2(
                np.stack(arcs_l, axis=1), fids, feat_18d=sc_np, is_spectral=is_sp, use_leukocyte_core=True
            )
            sc_np = SingleTubeMultiScaleNormalizerR2.restandardize_scatter_18d_on_mask_r2(sc_np, m_lk)
        else:
            fids, fl5 = None, None

        lbls = {}
        for tk, lc, ec in [
            ("tier1", "tier1_label", "eligible_tier1_qc"),
            ("tier2", "tier2_label", "eligible_tier2_lineage"),
            ("tier3_merged", "tier3_merged_t", "eligible_tier3_merged"),
            ("tier3", "tier3_label", "eligible_tier3_fine"),
        ]:
            yv = g[lc].fillna(-1).to_numpy(dtype=np.int64) if lc in g.columns else np.full(len(g), -1, dtype=np.int64)
            if ec in g.columns:
                yv = np.where(g[ec].fillna(False).to_numpy(dtype=bool), yv, -1)
            lbls[tk] = yv

        st_id = str(g["study_id"].iloc[0]) if "study_id" in g.columns else ""
        ref_spec_map = {"SDY1655": 1, "SDY1086": 1, "SDY984": 1, "zenodo/3987326": 1, "SDY1290": 0, "SDY1256": 0, "SDY1886": 0}
        sp_true = int(g["specimen_label"].iloc[0]) if ("specimen_label" in g.columns and pd.notna(g["specimen_label"].iloc[0])) else int(ref_spec_map.get(st_id, -1))
        rec_donor = (
            str(g["reconciled_donor_id"].iloc[0])
            if "reconciled_donor_id" in g.columns and pd.notna(g["reconciled_donor_id"].iloc[0])
            else str(g["donor_id"].iloc[0])
        )
        cached.append({
            "sc": sc_np, "obs": obs_np, "fids": fids, "fl5": fl5, "labels": lbls,
            "spec_true": sp_true, "study_id": st_id, "donor": rec_donor,
        })
    return cached


@torch.no_grad()
def evaluate_r2_tubes(
    model: LeonoreV12R2,
    tubes: List[Dict[str, Any]],
    device: torch.device,
    temp_scaler: Optional[MultiTierBalancedTemperatureScalerV12] = None,
    force_expert_id: Optional[int] = 12,
) -> Dict[str, Any]:
    model.eval()
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    logits_buf = {h: [] for h in CELL_HEAD_NAMES_V12}
    probs_buf = {h: [] for h in CELL_HEAD_NAMES_V12}
    labels_buf = {h: [] for h in CELL_HEAD_NAMES_V12}
    sp_t_buf, sp_p_buf, dn_buf, sp_lg_buf, sp_lbl_buf = [], [], [], [], []

    for tb in tubes:
        sc = torch.from_numpy(tb["scatter_18d"]).unsqueeze(0).to(device)
        ob = torch.from_numpy(tb["scatter_obs_mask"]).unsqueeze(0).to(device)
        fv = torch.from_numpy(tb["fl_vals"]).unsqueeze(0).to(device) if tb["fl_vals"] is not None else None
        fi = torch.from_numpy(tb["fl_ids"]).unsqueeze(0).to(device) if tb["fl_ids"] is not None else None
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
            out = model(sc, fv, fi, scatter_obs_mask=ob, force_expert_id=force_expert_id, mask_unidentifiable_t5=True)
        eid = int(out["routed_expert_id"].view(-1)[0].item())
        raw_d = {k: out[k].float() for k in (*CELL_HEAD_NAMES_V12, "specimen_logits")}
        cal_d = temp_scaler.scale_logits(raw_d, expert_id=eid) if temp_scaler is not None else raw_d

        n_c = len(tb["scatter_18d"])
        for h in CELL_HEAD_NAMES_V12:
            logits_buf[h].append(raw_d[h].squeeze(0).cpu().numpy())
            probs_buf[h].append(F.softmax(cal_d[h].squeeze(0), dim=-1).cpu().numpy())
            labels_buf[h].append(tb["labels"][h])

        sp_lg = raw_d["specimen_logits"].squeeze(0).cpu().numpy()
        sp_p = int(F.softmax(cal_d["specimen_logits"].squeeze(0), dim=-1).argmax().item())
        sp_lg_buf.append(sp_lg)
        sp_lbl_buf.append(int(tb["specimen_label"]))
        sp_t_buf.append(np.full(n_c, int(tb["specimen_label"]), dtype=np.int64))
        sp_p_buf.append(np.full(n_c, sp_p, dtype=np.int64))
        dn_buf.append(np.full(n_c, str(tb["reconciled_donor_id"]), dtype=object))

    return {
        "logits": {h: np.concatenate(logits_buf[h], axis=0) for h in CELL_HEAD_NAMES_V12},
        "probs": {h: np.concatenate(probs_buf[h], axis=0) for h in CELL_HEAD_NAMES_V12},
        "labels": {h: np.concatenate(labels_buf[h], axis=0) for h in CELL_HEAD_NAMES_V12},
        "cell_spec_true": np.concatenate(sp_t_buf, axis=0),
        "cell_spec_pred": np.concatenate(sp_p_buf, axis=0),
        "cell_donors": np.concatenate(dn_buf, axis=0),
        "spec_logits": np.stack(sp_lg_buf, axis=0),
        "spec_labels": np.array(sp_lbl_buf, dtype=np.int64),
    }


@torch.no_grad()
def eval_13_regimes_r2(
    model: LeonoreV12R2,
    cached_tubes: List[Dict[str, Any]],
    device: torch.device,
    temp_scaler: Optional[MultiTierBalancedTemperatureScalerV12] = None,
) -> Dict[str, Dict[str, Any]]:
    model.eval()
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    results: Dict[str, Dict[str, Any]] = {}

    for reg in PANEL_REGIMES_13_V12:
        rid = reg["regime_id"]
        eid = int(reg["expert_idx"])
        ptier = reg["primary_tier"]
        req_mids = list(reg["marker_ids"] or [])
        id_spec = PANEL_IDENTIFIABLE_SPECS_13[rid]
        id_head = id_spec["source_tier"]

        lg_l, pr_l, lb_l, st_l, sp_l, dn_l = [], [], [], [], [], []
        ip_l, il_l, ist_l, isp_l, idn_l = [], [], [], [], []

        for tb in cached_tubes:
            fids = tb["fids"]
            fl5 = tb["fl5"]
            if req_mids:
                if fids is None or fl5 is None:
                    continue
                fl_list = fids.tolist()
                if not all(m in fl_list for m in req_mids):
                    continue
                pos = [fl_list.index(m) for m in req_mids]
                fv_t = torch.from_numpy(fl5[:, pos, :]).unsqueeze(0).to(device)
                fi_t = torch.tensor([req_mids], dtype=torch.long, device=device)
            elif rid == "universal_full":
                fv_t = torch.from_numpy(fl5).unsqueeze(0).to(device) if fl5 is not None else None
                fi_t = torch.from_numpy(fids).unsqueeze(0).to(device) if fids is not None else None
            else:
                fv_t, fi_t = None, None

            sc_t = torch.from_numpy(tb["sc"]).unsqueeze(0).to(device)
            ob_t = torch.from_numpy(tb["obs"]).unsqueeze(0).to(device)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                out = model(sc_t, fv_t, fi_t, scatter_obs_mask=ob_t, force_expert_id=eid)
            raw_d = {k: out[k].float() for k in ("tier1", "tier2", "tier3_merged", "tier3", "specimen_logits")}
            cal_d = temp_scaler.scale_logits(raw_d, expert_id=eid) if temp_scaler is not None else raw_d

            sp_pred = int(F.softmax(cal_d["specimen_logits"].squeeze(0), dim=-1).argmax().item())
            y_p = tb["labels"][ptier]
            vm = (y_p >= 0) & (y_p < V12_HEAD_SIZES[ptier])
            if np.any(vm):
                lg_l.append(raw_d[ptier].squeeze(0).cpu().numpy()[vm])
                pr_l.append(F.softmax(cal_d[ptier].squeeze(0), dim=-1).cpu().numpy()[vm])
                lb_l.append(y_p[vm])
                n_m = int(vm.sum())
                st_l.append(np.full(n_m, int(tb["spec_true"]), dtype=np.int64))
                sp_l.append(np.full(n_m, sp_pred, dtype=np.int64))
                dn_l.append(np.full(n_m, tb["donor"], dtype=object))

            y_id = tb["labels"][id_head]
            vm_id = (y_id >= 0) & (y_id < V12_HEAD_SIZES[id_head])
            if np.any(vm_id):
                ip_l.append(F.softmax(cal_d[id_head].squeeze(0), dim=-1).cpu().numpy()[vm_id])
                il_l.append(y_id[vm_id])
                n_mi = int(vm_id.sum())
                ist_l.append(np.full(n_mi, int(tb["spec_true"]), dtype=np.int64))
                isp_l.append(np.full(n_mi, sp_pred, dtype=np.int64))
                idn_l.append(np.full(n_mi, tb["donor"], dtype=object))

        results[rid] = {
            "n_cells": int(sum(len(x) for x in lb_l)),
            "_logits": np.concatenate(lg_l, axis=0) if lg_l else np.zeros((0, V12_HEAD_SIZES[ptier]), dtype=np.float32),
            "_probs": np.concatenate(pr_l, axis=0) if pr_l else np.zeros((0, V12_HEAD_SIZES[ptier]), dtype=np.float32),
            "_labels": np.concatenate(lb_l, axis=0) if lb_l else np.zeros(0, dtype=np.int64),
            "_spec_true": np.concatenate(st_l, axis=0) if st_l else np.zeros(0, dtype=np.int64),
            "_spec": np.concatenate(sp_l, axis=0) if sp_l else np.zeros(0, dtype=np.int64),
            "_donors": np.concatenate(dn_l, axis=0) if dn_l else np.zeros(0, dtype=object),
            "_id_probs": np.concatenate(ip_l, axis=0) if ip_l else np.zeros((0, V12_HEAD_SIZES[id_head]), dtype=np.float32),
            "_id_labels": np.concatenate(il_l, axis=0) if il_l else np.zeros(0, dtype=np.int64),
            "_id_spec_true": np.concatenate(ist_l, axis=0) if ist_l else np.zeros(0, dtype=np.int64),
            "_id_spec": np.concatenate(isp_l, axis=0) if isp_l else np.zeros(0, dtype=np.int64),
            "_id_donors": np.concatenate(idn_l, axis=0) if idn_l else np.zeros(0, dtype=object),
        }
    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=str, required=True)
    ap.add_argument("--write-manifests", action="store_true", help="Write release_bundle.json and release_manifest.json")
    ap.add_argument("--deploy-only", action="store_true", help="Reuse existing calibrated temperature and conformal cutoffs")
    ap.add_argument("--extra-val-parquet", type=str, default=str(PROJECT_ROOT / "artifacts" / "data" / "val_r3_immport.parquet"), help="Optional extra Val parquet (default: artifacts/v12_r3/data/val_r3_immport.parquet)")
    ap.add_argument("--extra-cal-parquet", type=str, default=str(PROJECT_ROOT / "artifacts" / "data" / "cal_r3_immport.parquet"), help="Optional extra Cal parquet (default: artifacts/v12_r3/data/cal_r3_immport.parquet)")
    ap.add_argument("--out-root", type=str, default=str(PROJECT_ROOT / "artifacts"), help="Artifact root dir (default: artifacts/v12_r3)")
    ap.add_argument("--generation", type=str, default="v12_r3", help="Release generation tag (default: v12_r3)")
    ap.add_argument("--bundle-version", type=str, default="leonore-12.3.0-r3", help="Software/bundle version string")
    ap.add_argument("--corpus-cells", type=int, default=730983759)
    ap.add_argument("--corpus-tubes", type=int, default=14552)
    ap.add_argument("--corpus-highplex-tubes", type=int, default=11501)
    ap.add_argument("--corpus-studies", type=int, default=75)
    ap.add_argument("--corpus-donors", type=int, default=3583)
    args = ap.parse_args()

    out_root = Path(args.out_root).resolve()
    out_ckpt_dir = out_root / "checkpoints"
    out_man_dir = out_root / "manifests"
    out_repro_dir = out_root / "reproducibility"
    gen_tag = str(args.generation)
    bundle_ver = str(args.bundle_version)

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_p = Path(args.checkpoint).resolve()
    ck = torch.load(ckpt_p, map_location="cpu", weights_only=False)
    model = LeonoreV12R2(**ck.get("model_config", {})).to(device)
    model.load_state_dict(ck["model_state_dict"], strict=True)
    model.apply_heuristic_nk_cd3_rule = False
    model.eval()

    total_params = sum(p.numel() for p in model.parameters())
    inactive_params = sum(
        p.numel() for n, p in model.named_parameters()
        if any(n.startswith(pfx) for pfx in ("e2_2ch_", "e0_", "ssl_scatter_recon_head."))
        or any(n.startswith(f"{b}.{ei}.") for b in ("expert_cell_lora", "expert_ctx_lora", "expert_global_gate", "expert_heads") for ei in range(12))
    )
    active_params = total_params - inactive_params
    print(f"=== Leonore {gen_tag} 13-Expert Calibration & Deploy ({ckpt_p.name} | {total_params:,} total / {active_params:,} active params) ===", flush=True)

    temp_r2_out = out_ckpt_dir / f"temperature_{gen_tag}.pt"
    cut_r2_out = out_ckpt_dir / f"conformal_cutoffs_{gen_tag}.json"

    if not args.deploy_only:
        val_hp_p = R1_DATA_DIR / "v12_highplex_val_r1.parquet"
        val_ref_p = R1_DATA_DIR / "refv4_model_selection_r1.parquet"
        cal_hp_p = R1_DATA_DIR / "v12_highplex_cal_r1.parquet"
        cal_ref_p = R1_DATA_DIR / "refv4_conformal_calibration_r1.parquet"
        tst_hp_p = R1_DATA_DIR / "v12_highplex_test_r1.parquet"
        tst_s1_p = R1_DATA_DIR / "refv4_held_out_test_suite1_r1.parquet"

        val_tubes = filter_tier4_identifiable_tubes(load_r2_whole_tubes(val_hp_p), strict_parent_match=True)
        cal_tubes = filter_tier4_identifiable_tubes(load_r2_whole_tubes(cal_hp_p), strict_parent_match=True)
        if args.extra_val_parquet and Path(args.extra_val_parquet).is_file():
            extra_val_tubes = filter_tier4_identifiable_tubes(load_r2_whole_tubes(Path(args.extra_val_parquet)), strict_parent_match=True)
            print(f"  Appending extra Val tubes: +{len(extra_val_tubes)} tubes ({len({t['reconciled_donor_id'] for t in extra_val_tubes})} donors)", flush=True)
            val_tubes = val_tubes + extra_val_tubes
        if args.extra_cal_parquet and Path(args.extra_cal_parquet).is_file():
            extra_cal_tubes = filter_tier4_identifiable_tubes(load_r2_whole_tubes(Path(args.extra_cal_parquet)), strict_parent_match=True)
            print(f"  Appending extra Cal tubes: +{len(extra_cal_tubes)} tubes ({len({t['reconciled_donor_id'] for t in extra_cal_tubes})} donors)", flush=True)
            cal_tubes = cal_tubes + extra_cal_tubes
        tst_tubes = filter_tier4_identifiable_tubes(load_r2_whole_tubes(tst_hp_p))
        val_sel_df = pd.read_parquet(val_ref_p)
        conf_cal_df = pd.read_parquet(cal_ref_p)
        held_test_df = pd.read_parquet(tst_s1_p)

        val_donors = sorted({t["reconciled_donor_id"] for t in val_tubes} | set(val_sel_df["donor_id"].astype(str)))
        cal_donors = sorted({t["reconciled_donor_id"] for t in cal_tubes} | set(conf_cal_df["donor_id"].astype(str)))
        tst_donors = sorted({t["reconciled_donor_id"] for t in tst_tubes} | set(held_test_df["donor_id"].astype(str)))
        assert_strict_temp_vs_conformal_disjointness(val_donors, cal_donors)
        assert len(set(val_donors) & set(tst_donors)) == 0
        assert len(set(cal_donors) & set(tst_donors)) == 0
        print(f"  [PASS] Strict 3-way donor disjointness: {len(val_donors)} val | {len(cal_donors)} cal | {len(tst_donors)} test (0 overlaps)", flush=True)

        t_scaler = MultiTierBalancedTemperatureScalerV12(num_experts=NUM_V12_EXPERTS).to(device)
        val_out_univ = evaluate_r2_tubes(model, val_tubes, device, temp_scaler=None, force_expert_id=12)
        temps_fit: Dict[str, float] = {}
        for h in CELL_HEAD_NAMES_V12:
            t_fit = t_scaler.fit_key(f"e12__{h}", val_out_univ["logits"][h], val_out_univ["labels"][h], class_balanced=True)
            with torch.no_grad():
                t_scaler.log_temps[f"global__{h}"].copy_(t_scaler.log_temps[f"e12__{h}"])
            temps_fit[f"e12__{h}"] = round(float(t_fit), 4)
        t_spec = t_scaler.fit_key("global__specimen_logits", val_out_univ["spec_logits"], val_out_univ["spec_labels"], class_balanced=True)
        temps_fit["global__specimen_logits"] = round(float(t_spec), 4)

        val_hp_raw = ensure_regime_eval_cols(pd.read_parquet(val_hp_p))
        val_hp_sub = (
            val_hp_raw[~val_hp_raw["study_id"].astype(str).isin({"SDY180", "SDY1086"})]
            .groupby(["study_id", "tube_id"], sort=False, group_keys=False)
            .head(512)
            .reset_index(drop=True)
        )
        val_nk_df = build_pbmc_nk_b_val_df(val_sel_df, val_hp_raw)
        val_cached_13 = precache_r2_df_tubes(val_nk_df) + precache_r2_df_tubes(val_hp_sub)
        if args.extra_val_parquet and Path(args.extra_val_parquet).is_file():
            ex_val_raw = ensure_regime_eval_cols(pd.read_parquet(Path(args.extra_val_parquet)))
            ex_val_sub = ex_val_raw.groupby(["study_id", "tube_id"], sort=False, group_keys=False).head(512).reset_index(drop=True)
            val_cached_13 = val_cached_13 + precache_r2_df_tubes(ex_val_sub)
        ev_val_13 = eval_13_regimes_r2(model, val_cached_13, device, temp_scaler=None)
        for reg in PANEL_REGIMES_13_V12[:-1]:
            rid, eid, ptier = reg["regime_id"], int(reg["expert_idx"]), reg["primary_tier"]
            if ev_val_13[rid]["n_cells"] >= 30:
                tf_e = t_scaler.fit_key(f"e{eid}__{ptier}", ev_val_13[rid]["_logits"], ev_val_13[rid]["_labels"])
                temps_fit[f"e{eid}__{ptier}"] = round(float(tf_e), 4)

        out_ckpt_dir.mkdir(parents=True, exist_ok=True)
        torch.save({k: v.detach().cpu() for k, v in t_scaler.state_dict().items()}, temp_r2_out)
        print(f"  [PASS] Saved 13-expert temperature scaler -> {temp_r2_out.name}: {temps_fit}", flush=True)

        val_cal_univ = evaluate_r2_tubes(model, val_tubes, device, temp_scaler=t_scaler, force_expert_id=12)
        val_cal_zero = evaluate_r2_tubes(
            model, [{**t, "fl_vals": None, "fl_ids": None} for t in val_tubes], device, temp_scaler=t_scaler, force_expert_id=0
        )
        cal_out_univ = evaluate_r2_tubes(model, cal_tubes, device, temp_scaler=t_scaler, force_expert_id=12)
        cal_out_zero = evaluate_r2_tubes(
            model, [{**t, "fl_vals": None, "fl_ids": None} for t in cal_tubes], device, temp_scaler=t_scaler, force_expert_id=0
        )

        cutoffs_r2: Dict[str, Any] = {
            "generation": gen_tag,
            "conformal_contract_version": CONFORMAL_CONTRACT_VERSION_V12,
            "ontology_schema_version": ONTOLOGY_SCHEMA_VERSION_V12,
            "normalization_contract_version": NORMALIZATION_CONTRACT_VERSION_R2,
            "calibrated_at_utc": datetime.now(timezone.utc).isoformat(),
            "default_conformal_mode": "exact_clustered",
            "supported_conformal_modes": ["exact", "exact_clustered", "heuristic"],
            "primary_model_mode": "model_only_no_heuristic_nk_cd3_rule",
            "score_definition": (
                "Coverage-Preserving Top-1-Union RR-LAC: "
                "C(x; alpha) = {y : 1 - p_y(x) + lambda_rank * max(0, rank(x, y) - 1) <= q_{y, S_hat(x), alpha}} "
                "U {argmax_{y'} p_{y'}(x)}"
            ),
            "lambda_rank": 0.005,
            "temperature_split": f"val_{gen_tag} ({len({t['reconciled_donor_id'] for t in val_tubes})} hp donors) + refv4_model_selection_r1 ({val_sel_df['donor_id'].nunique()} donors)",
            "conformal_split": f"cal_{gen_tag} ({len({t['reconciled_donor_id'] for t in cal_tubes})} hp donors) + refv4_conformal_calibration_r1 ({conf_cal_df['donor_id'].nunique()} donors)",
            "highplex_universal_e12": {},
            "highplex_universal_e12_model_plus_rules": {},
            "highplex_zero_e0": {},
            "by_score_type_e12": {},
            "by_regime_13": {},
            "by_regime_13_identifiable": {},
        }

        for h in CELL_HEAD_NAMES_V12:
            c_dim = V12_HEAD_SIZES[h]
            h_u12 = fit_hierarchical_doubly_mondrian_cutoffs_v12(
                cal_out_univ["probs"][h], cal_out_univ["labels"][h],
                cal_out_univ["cell_spec_true"], cal_out_univ["cell_spec_pred"],
                cal_out_univ["cell_donors"], num_classes=c_dim, score_type="rr_lac", lambda_reg=0.005,
            )
            h_u12["clustered_exact"] = fit_clustered_mondrian_cutoffs_v12(
                val_cal_univ["probs"][h], val_cal_univ["labels"][h], val_cal_univ["cell_donors"],
                cal_out_univ["probs"][h], cal_out_univ["labels"][h], cal_out_univ["cell_donors"],
                num_classes=c_dim, score_type="rr_lac", lambda_reg=0.005, k_reg=1,
                val_singleton_u_min=24 if c_dim <= 6 else 22, n_rare_clusters=2,
            )
            cutoffs_r2["highplex_universal_e12"][h] = h_u12
            cutoffs_r2["highplex_universal_e12_model_plus_rules"][h] = h_u12

            h_z0 = fit_hierarchical_doubly_mondrian_cutoffs_v12(
                cal_out_zero["probs"][h], cal_out_zero["labels"][h],
                cal_out_zero["cell_spec_true"], cal_out_zero["cell_spec_pred"],
                cal_out_zero["cell_donors"], num_classes=c_dim, score_type="rr_lac", lambda_reg=0.005,
            )
            h_z0["clustered_exact"] = fit_clustered_mondrian_cutoffs_v12(
                val_cal_zero["probs"][h], val_cal_zero["labels"][h], val_cal_zero["cell_donors"],
                cal_out_zero["probs"][h], cal_out_zero["labels"][h], cal_out_zero["cell_donors"],
                num_classes=c_dim, score_type="rr_lac", lambda_reg=0.005, k_reg=1,
                val_singleton_u_min=24 if c_dim <= 6 else 22, n_rare_clusters=2,
            )
            cutoffs_r2["highplex_zero_e0"][h] = h_z0

        for stype in ("lac", "rr_lac"):
            cutoffs_r2["by_score_type_e12"][stype] = {}
            for h in ("tier2", "tier2_5part", "tier3", "tier4_extended", "tier5_granular"):
                cutoffs_r2["by_score_type_e12"][stype][h] = fit_hierarchical_doubly_mondrian_cutoffs_v12(
                    cal_out_univ["probs"][h], cal_out_univ["labels"][h],
                    cal_out_univ["cell_spec_true"], cal_out_univ["cell_spec_pred"],
                    cal_out_univ["cell_donors"], num_classes=V12_HEAD_SIZES[h], score_type=stype, lambda_reg=0.005,
                )

        cal_hp_cached = []
        for tb_h in cal_tubes:
            st_h = str(tb_h.get("study_id", ""))
            if st_h == "SDY180":
                continue
            fids_h, fl5_h = tb_h["fl_ids"], tb_h["fl_vals"]
            if fids_h is not None and fl5_h is not None:
                act_m = (fids_h >= 0) & (fids_h < PAD_TOKEN_ID_V12)
                fids_use = fids_h[act_m].astype(np.int64) if np.any(act_m) else None
                fl5_use = fl5_h[:, act_m, :].astype(np.float32) if np.any(act_m) else None
            else:
                fids_use, fl5_use = None, None
            mset_h = set(int(x) for x in fids_use.tolist()) if fids_use is not None else set()
            is_full_lin = {2, 5, 7}.issubset(mset_h) and (6 in mset_h or 9 in mset_h)
            is_wb_gran = int(tb_h.get("specimen_label", -1)) == 0 and (0 in mset_h) and (10 in mset_h or 11 in mset_h)
            is_wb_lymph = int(tb_h.get("specimen_label", -1)) == 0 and ({2, 3, 4}.issubset(mset_h) or {2, 6}.issubset(mset_h))
            if not (is_full_lin or is_wb_gran or is_wb_lymph):
                continue
            cal_hp_cached.append({
                "sc": tb_h["scatter_18d"].astype(np.float32),
                "obs": tb_h["scatter_obs_mask"].astype(np.float32),
                "fids": fids_use, "fl5": fl5_use,
                "labels": {k: tb_h["labels"][k] for k in ("tier1", "tier2", "tier3_merged", "tier3")},
                "spec_true": int(tb_h.get("specimen_label", -1)),
                "study_id": st_h, "donor": str(tb_h["reconciled_donor_id"]),
            })

        cal_cached_main = precache_r2_df_tubes(conf_cal_df) + cal_hp_cached
        cal_13_all = eval_13_regimes_r2(model, cal_cached_main, device, temp_scaler=t_scaler)
        val_13_cal = eval_13_regimes_r2(model, val_cached_13, device, temp_scaler=t_scaler)

        by_expert_unified: Dict[str, Any] = {
            "0": dict(cutoffs_r2["highplex_zero_e0"]),
            "12": dict(cutoffs_r2["highplex_universal_e12"]),
        }
        for reg in PANEL_REGIMES_13_V12:
            rid, eid, ptier = reg["regime_id"], int(reg["expert_idx"]), reg["primary_tier"]
            c_dim = V12_HEAD_SIZES[ptier]
            src = cal_13_all[rid]
            reg_cut = fit_hierarchical_doubly_mondrian_cutoffs_v12(
                probs=src["_probs"], labels=src["_labels"],
                specimen_true=src["_spec_true"], specimen_pred=src["_spec"],
                donor_ids=src["_donors"], num_classes=c_dim, score_type="rr_lac", lambda_reg=0.005,
            )
            vsrc = val_13_cal[rid]
            if len(vsrc["_labels"]) >= 50 and len(src["_labels"]) >= 50:
                reg_cut["clustered_exact"] = fit_clustered_mondrian_cutoffs_v12(
                    vsrc["_probs"], vsrc["_labels"], vsrc["_donors"],
                    src["_probs"], src["_labels"], src["_donors"],
                    num_classes=c_dim, score_type="rr_lac", lambda_reg=0.005, k_reg=1,
                    val_singleton_u_min=24 if c_dim <= 6 else 22, n_rare_clusters=2,
                )
            cutoffs_r2["by_regime_13"][rid] = reg_cut

            id_spec = PANEL_IDENTIFIABLE_SPECS_13[rid]
            id_probs, id_labels = rollup_probs_and_labels(src["_id_probs"], src["_id_labels"], id_spec["groups"])
            cutoffs_r2["by_regime_13_identifiable"][rid] = fit_hierarchical_doubly_mondrian_cutoffs_v12(
                probs=id_probs, labels=id_labels,
                specimen_true=src["_id_spec_true"], specimen_pred=src["_id_spec"],
                donor_ids=src["_id_donors"], num_classes=id_spec["num_classes"],
                score_type="rr_lac", lambda_reg=0.005,
            )
            if str(eid) not in by_expert_unified:
                by_expert_unified[str(eid)] = dict(cutoffs_r2["highplex_universal_e12"])
            by_expert_unified[str(eid)][ptier] = reg_cut

        cutoffs_r2["zero"] = cutoffs_r2["highplex_zero_e0"]
        cutoffs_r2["universal"] = cutoffs_r2["highplex_universal_e12"]
        cutoffs_r2["unified"] = {"by_expert": by_expert_unified}
        cutoffs_r2["cascade"] = {
            "stage1_cutoffs": cutoffs_r2["highplex_zero_e0"],
            "stage2_by_expert": by_expert_unified,
        }

        audit_res = audit_serialized_conformal_cutoffs_v12(cutoffs_r2)
        assert audit_res["passed"] is True and audit_res["n_violations"] == 0, f"Cutoff audit failed: {audit_res}"
        print(f"  [PASS] Full 13-expert conformal cutoff audit passed ({audit_res['total_serialized_strata_checked']:,} strata, 0 violations!)", flush=True)

        cut_r2_out.write_text(json.dumps(cutoffs_r2, separators=(",", ":")), encoding="utf-8")
        print(f"  [PASS] Wrote compact 13-expert conformal cutoffs -> {cut_r2_out} ({cut_r2_out.stat().st_size / 1e6:.2f} MB)", flush=True)

    else:
        assert temp_r2_out.is_file() and cut_r2_out.is_file(), "--deploy-only requires existing calibrated files!"
        print(f"  [DEPLOY-ONLY] Reusing calibrated {temp_r2_out.name} & {cut_r2_out.name}", flush=True)

    if args.write_manifests:
        src_root = PROJECT_ROOT / "src"
        mod_hashes: Dict[str, str] = {
            rel: _sha256_file(src_root / rel) for rel in SHARED_MODULES_R2
        }
        assert "tokenizer.sem_priors" in ck["model_state_dict"], "sem_priors must be embedded inside checkpoint!"

        bundle = {
            "bundle_version": bundle_ver,
            "generation": gen_tag,
            "arch_version": "v12_r2",
            "ontology_schema_version": ONTOLOGY_SCHEMA_VERSION_V12,
            "conformal_contract_version": CONFORMAL_CONTRACT_VERSION_V12,
            "normalization_contract_version": NORMALIZATION_CONTRACT_VERSION_R2,
            "default_conformal_mode": "exact_clustered",
            "supported_conformal_modes": ["exact", "exact_clustered", "heuristic"],
            "primary_model_mode": "model_only",
            "validated_specimen_scope": "pbmc_leukapheresis_lymphoid",
            "whole_blood_guardrail_policy": "reject_unless_explicit_exploratory_override",
            "checkpoint": "model.pt",
            "temperature_scaler": "temperature.pt",
            "conformal_cutoffs": "conformal_cutoffs.json",
            "artifact_sha256": {
                "model.pt": _sha256_file(ckpt_p),
                "temperature.pt": _sha256_file(temp_r2_out),
                "conformal_cutoffs.json": _sha256_file(cut_r2_out),
            },
            "source_module_sha256": mod_hashes,
            "d_model": 384,
            "nhead": 6,
            "num_intra_layers": 4,
            "num_experts": 13,
            "lora_rank": 32,
            "total_parameters": int(total_params),
            "active_parameters_per_forward_pass": int(active_params),
            "checkpoint_size_mb": round(ckpt_p.stat().st_size / (1024 * 1024), 1),
            "corpus_cells": int(args.corpus_cells),
            "corpus_tubes": int(args.corpus_tubes),
            "corpus_highplex_tubes": int(args.corpus_highplex_tubes),
            "corpus_studies": int(args.corpus_studies),
            "corpus_donors": int(args.corpus_donors),
            "ontology_vocab_size": 160,
            "canonical_antigens": 128,
            "open_vocab_hash_buckets": 32,
            "k_max_markers": 48,
            "antigen_skip_dim": 960,
            "taxonomic_tiers": {
                "tier1": 3, "tier2": 3, "tier2_5part": 5, "tier3_merged": 5,
                "tier3": 6, "tier4_extended": 18, "tier5_granular": 50,
            },
            "conformal_method": f"hierarchical_lee_2023_doubly_mondrian_and_clustered_rr_lac_{gen_tag}",
            "flowjo_lineage_scale_step": 40000,
        }
        out_man_dir.mkdir(parents=True, exist_ok=True)
        (out_man_dir / "release_bundle.json").write_text(json.dumps(bundle, indent=2), encoding="utf-8")

        out_repro_dir.mkdir(parents=True, exist_ok=True)
        release_manifest = {
            "release_version": bundle_ver,
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "contracts": {
                "conformal_contract_version": CONFORMAL_CONTRACT_VERSION_V12,
                "ontology_schema_version": ONTOLOGY_SCHEMA_VERSION_V12,
                "normalization_contract_version": NORMALIZATION_CONTRACT_VERSION_R2,
                "default_conformal_mode": "exact_clustered",
                "supported_conformal_modes": ["exact", "exact_clustered", "heuristic"],
            },
            "source_modules": {
                rel: {
                    "sha256": mod_hashes[rel],
                    "size_bytes": (src_root / rel).stat().st_size,
                }
                for rel in SHARED_MODULES_R2
            },
            "artifacts": {
                "checkpoint": {
                    "path": "artifacts/checkpoints/model.pt",
                    "sha256": bundle["artifact_sha256"]["model.pt"],
                    "size_bytes": ckpt_p.stat().st_size,
                },
                "temperature_scaler": {
                    "path": "artifacts/checkpoints/temperature.pt",
                    "sha256": bundle["artifact_sha256"]["temperature.pt"],
                    "size_bytes": temp_r2_out.stat().st_size,
                },
                "conformal_cutoffs": {
                    "path": "artifacts/checkpoints/conformal_cutoffs.json",
                    "sha256": bundle["artifact_sha256"]["conformal_cutoffs.json"],
                    "size_bytes": cut_r2_out.stat().st_size,
                },
            },
        }
        (out_repro_dir / "release_manifest.json").write_text(json.dumps(release_manifest, indent=2), encoding="utf-8")
        print(f"  Wrote release_bundle.json and release_manifest.json ({len(mod_hashes)} pinned src/ modules)", flush=True)

    print(f"Completed 13-expert calibration in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
