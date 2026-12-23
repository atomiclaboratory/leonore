#!/usr/bin/env python3

from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple
import warnings

import numpy as np
from sklearn.metrics import balanced_accuracy_score, f1_score
import torch
import torch.nn as nn
import torch.nn.functional as F

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.tube_loader import (
    V12R2CompositeMmapDataset,
    parquet_to_v12_whole_tubes,
)
from src.inference.mondrian_conformal import (
    CELL_HEAD_NAMES_V12,
    V12_HEAD_SIZES,
)
from src.models.set_transformer import (
    SlicedWassersteinFluidicsLoss,
    _rollup_t3_to_t3m_logits,
)
from src.models.leonore import (
    CORE_LINEAGE_GRAN_IDS_R2,
    LeonoreV12R2,
)
from src.preprocessing.marker_ontology import (
    K_MAX_V12,
    PAD_TOKEN_ID_V12,
    TIER5_TO_TIER4_PARENT,
    V12_VOCAB_SIZE,
    compute_panel_identifiability_mask_v12,
    couple_hierarchical_logits_v12,
)
from src.preprocessing.leukocyte_normalizer import (
    SingleTubeMultiScaleNormalizerR2,
    SingleTubeMultiScaleNormalizerR2 as SingleTubeMultiScaleNormalizerV12,
)

V12_MMAP_DIR = PROJECT_ROOT / "artifacts" / "v12" / "data" / "mmap_v12_standalone"
R2_DATA_DIR = PROJECT_ROOT / "artifacts" / "v12_r2" / "data"
R2_ADDON_DIR = R2_DATA_DIR / "mmap_r2_addon"
R2_UNSTAINED_NPZ = R2_DATA_DIR / "paired_unstained_r2.npz"
R2_CKPT_DIR = PROJECT_ROOT / "artifacts" / "v12_r2" / "checkpoints"
R3_CKPT_DIR = PROJECT_ROOT / "artifacts" / "checkpoints"
R1_DATA_DIR = PROJECT_ROOT / "artifacts" / "v12_r1" / "data"
V12_CKPT_PATH = R2_CKPT_DIR / "leonore_v12_r2_unified.pt"
V12_MAN_DIR = PROJECT_ROOT / "artifacts" / "v12_r1" / "manifests"

OBS_2CH_INDICES = [0, 3, 12, 13, 15, 16, 17]
DROP_4CH_INDICES = [2, 5, 8, 9]
DROP_5CH_INDICES = [5, 9]
DROP_NO_SSCH_INDICES = [4, 5, 7, 9, 11, 14]

CORE_SET_R2 = set(CORE_LINEAGE_GRAN_IDS_R2)
DISTRACTOR_CAND_IDS = np.array([i for i in range(32, V12_VOCAB_SIZE) if i not in CORE_SET_R2], dtype=np.int64)

SPECIALIST_SPECS_R2: Dict[int, Dict[str, Any]] = {
    0:  {"name": "zero_scatter",   "marker_ids": [],        "wb_frac": 0.25, "steps": 220},
    1:  {"name": "1fl_cd3",        "marker_ids": [2],       "wb_frac": 0.25, "steps": 220},
    2:  {"name": "1fl_cd19",       "marker_ids": [6],       "wb_frac": 0.20, "steps": 220},
    3:  {"name": "1fl_cd45",       "marker_ids": [0],       "wb_frac": 0.50, "steps": 360},
    4:  {"name": "1fl_viab",       "marker_ids": [1],       "wb_frac": 0.35, "steps": 220},
    5:  {"name": "1fl_cd14",       "marker_ids": [5],       "wb_frac": 0.25, "steps": 220},
    6:  {"name": "1fl_cd56",       "marker_ids": [7],       "wb_frac": 0.20, "steps": 220},
    7:  {"name": "1fl_hladr",      "marker_ids": [8],       "wb_frac": 0.25, "steps": 220},
    8:  {"name": "1fl_cd8",        "marker_ids": [4],       "wb_frac": 0.20, "steps": 220},
    9:  {"name": "2fl_viab_cd45",  "marker_ids": [0, 1],    "wb_frac": 0.45, "steps": 240},
    10: {"name": "2fl_cd3_cd8",    "marker_ids": [2, 4],    "wb_frac": 0.20, "steps": 220},
    11: {"name": "3fl_oligoplex",  "marker_ids": [0, 2, 6], "wb_frac": 0.25, "steps": 240},
}

_FORK_DS: Optional[V12R2CompositeMmapDataset] = None


def _fork_sample_tube_worker(args_w: Tuple[int, int, int, bool, float, str]) -> Dict[str, Any]:
    ti_w, n_cells_w, seed_w, do_dir, d_prob, dir_mode = args_w
    assert _FORK_DS is not None
    local_rng = np.random.default_rng(seed_w)
    it_w = _FORK_DS.sample_tube(ti_w, target_n=n_cells_w, rng=local_rng)
    if do_dir and d_prob > 0.0 and float(local_rng.random()) < d_prob:
        if dir_mode == "stage_b_wb_only":
            if it_w["specimen_label"] == 0:
                it_w = dirichlet_resample_tube_item_r2(it_w, local_rng, mode="wb_dominant")
        elif dir_mode == "stage_b_e0_mix":
            if it_w["specimen_label"] == 0:
                it_w = dirichlet_resample_tube_item_r2(it_w, local_rng, mode="wb_dominant")
            elif it_w["specimen_label"] == 1:
                it_w = dirichlet_resample_tube_item_r2(it_w, local_rng, mode="pan_lymph")
        elif dir_mode == "stage_a1":
            if it_w["specimen_label"] == 0 and int((it_w["elig"][:, 1] & (it_w["labels"][:, 1] == 2)).sum()) >= 64:
                it_w = dirichlet_resample_tube_item_r2(it_w, local_rng, mode="wb_dominant")
            elif it_w["specimen_label"] != 0:
                u_d = float(local_rng.random())
                it_w = dirichlet_resample_tube_item_r2(it_w, local_rng, mode=("pan_positive" if u_d < 0.65 else "rare_mono"))
    it_w.pop("fl_arcsinh", None)
    return it_w


def _build_clean_wb_pools(tdf: Any) -> Tuple[np.ndarray, np.ndarray]:
    n_neut = tdf["n_neut"].to_numpy(dtype=np.int64)
    n_eos = tdf["n_eos"].to_numpy(dtype=np.int64)
    n_baso = tdf["n_baso"].to_numpy(dtype=np.int64)
    n_cells = tdf["n_cells"].to_numpy(dtype=np.int64)
    sid = tdf["study_id"].astype(str).to_numpy()
    split_orig = tdf["split_origin"].astype(str).to_numpy() if "split_origin" in tdf.columns else np.full(len(tdf), "")
    spec_l = tdf["specimen_label"].to_numpy(dtype=np.int64)

    neut_frac = n_neut.astype(np.float64) / np.maximum(n_cells.astype(np.float64), 1.0)
    gran_base = np.where((spec_l == 0) & (n_neut >= 200) & (neut_frac >= 0.20) & (n_cells >= 512))[0]
    aurora_wb = np.where((sid == "zenodo_23950826_wb_aurora") & (n_neut >= 200) & (neut_frac >= 0.15))[0]
    fortessa_wb = np.where((sid == "zenodo_21869988_omip_25color_wb") & (n_neut >= 200))[0]
    has_r3_wb = bool((split_orig == "r3_immport_train").any())

    if has_r3_wb:
        wb_gran_idx = gran_base.copy()
        if len(aurora_wb) > 0:
            wb_gran_idx = np.concatenate([wb_gran_idx, np.tile(aurora_wb, 4)])
        if len(fortessa_wb) > 0:
            wb_gran_idx = np.concatenate([wb_gran_idx, np.tile(fortessa_wb, 45)])
    else:
        wb_gran_idx = np.concatenate([
            gran_base,
            np.tile(aurora_wb, 3) if len(aurora_wb) > 0 else np.array([], dtype=np.int64),
            np.tile(fortessa_wb, 16) if len(fortessa_wb) > 0 else np.array([], dtype=np.int64),
        ])

    not_s218 = (sid != "SDY218")
    rare_eb = np.where(not_s218 & (spec_l == 0) & ((n_baso >= 5) | (n_eos >= 5)) & (n_cells >= 256))[0]
    sdy1290_baso = np.where((sid == "SDY1290_r2_regated") & (n_baso >= 10))[0]
    eos_rich = np.where(not_s218 & (spec_l == 0) & (n_eos >= 15) & (n_cells >= 256))[0]
    baso_rich = np.where(not_s218 & (spec_l == 0) & (n_baso >= 15) & (n_cells >= 256))[0]
    wb_rare_idx = np.concatenate([
        wb_gran_idx,
        rare_eb,
        eos_rich if len(eos_rich) > 0 else np.array([], dtype=np.int64),
        baso_rich if len(baso_rich) > 0 else np.array([], dtype=np.int64),
        np.tile(sdy1290_baso, 2) if len(sdy1290_baso) > 0 else np.array([], dtype=np.int64),
        np.tile(fortessa_wb, 100 if has_r3_wb else 10) if len(fortessa_wb) > 0 else np.array([], dtype=np.int64),
    ])
    return wb_gran_idx, wb_rare_idx


def tensor_dict_sha256(params: Sequence[torch.Tensor]) -> str:
    h = hashlib.sha256()
    for p in params:
        h.update(p.detach().cpu().float().numpy().tobytes())
    return h.hexdigest()


def build_v12_log_priors(device: torch.device) -> Dict[str, torch.Tensor]:
    counts_p = V12_MAN_DIR / "v12_specimen_class_counts.json"
    raw = json.loads(counts_p.read_text(encoding="utf-8")) if counts_p.exists() else {}
    out: Dict[str, torch.Tensor] = {}
    for h_name in CELL_HEAD_NAMES_V12:
        c_dim = V12_HEAD_SIZES[h_name]
        mat = np.array(raw.get(h_name, np.ones((3, c_dim))), dtype=np.float64)
        rows = []
        for s_i in range(3):
            row = mat[s_i].copy() if s_i < len(mat) else np.ones(c_dim, dtype=np.float64)
            tot = float(row.sum())
            if tot < 200.0:
                row = mat[2].copy() if len(mat) > 2 and mat[2].sum() >= 200.0 else np.ones(c_dim, dtype=np.float64)
                tot = max(float(row.sum()), float(c_dim))
            floor_cnt = max(50.0, 0.001 * (tot / float(c_dim)))
            pr = (row + floor_cnt) / float((row + floor_cnt).sum())
            lp = np.log(pr) - float(np.mean(np.log(pr)))
            rows.append(np.clip(lp, -3.5, 3.5))
        out[h_name] = torch.tensor(np.stack(rows, axis=0), dtype=torch.float32, device=device)
    return out


def compute_head_loss_r2(
    logits: torch.Tensor,
    targets: torch.Tensor,
    elig_mask: torch.Tensor,
    is_gold: torch.Tensor,
    spec_tube: torch.Tensor,
    lp_table: torch.Tensor,
    tau_la: float = 0.16,
    focal_gamma: float = 0.65,
    label_smoothing: float = 0.008,
    is_log_prob_head: bool = False,
    rare_class_boost: Optional[Dict[int, float]] = None,
) -> Optional[torch.Tensor]:
    c_dim = logits.shape[-1]
    valid = elig_mask & (targets >= 0) & (targets < c_dim)
    if not bool(valid.any()):
        return None
    b, n = targets.shape
    spec_cell = spec_tube.view(b, 1).expand(b, n)
    log_v = logits[valid].float()
    tgt_v = targets[valid].long()
    sp_v = spec_cell[valid]
    sp_idx = torch.where((sp_v == 0) | (sp_v == 1), sp_v, torch.full_like(sp_v, 2)).long()

    adj = log_v + float(tau_la) * lp_table[sp_idx]
    if is_log_prob_head and abs(tau_la) < 1e-6 and label_smoothing <= 0.0:
        ce = F.nll_loss(F.log_softmax(adj, dim=-1), tgt_v, reduction="none")
    else:
        ce = F.cross_entropy(adj, tgt_v, reduction="none", label_smoothing=label_smoothing)

    if focal_gamma > 0.0:
        with torch.no_grad():
            pt = F.softmax(adj, dim=-1).gather(1, tgt_v.unsqueeze(1)).squeeze(1).clamp(1e-5, 1.0)
            mod = ((1.0 - pt) ** focal_gamma).clamp(min=0.40, max=2.4)
        ce = ce * mod

    w_cell = torch.where(is_gold[valid], 2.4, 1.0).to(ce.dtype)
    if rare_class_boost:
        for cid, mult in rare_class_boost.items():
            w_cell = torch.where(tgt_v == cid, w_cell * float(mult), w_cell)
    return (ce * w_cell).sum() / w_cell.sum().clamp(min=1.0)


def compute_marker_exclusion_loss_r2(
    logits_t3: torch.Tensor,
    logits_5p: torch.Tensor,
    logits_t2: torch.Tensor,
    fl_vals: torch.Tensor,
    fl_ids: torch.Tensor,
    valid_mask: torch.Tensor,
) -> torch.Tensor:
    probs_t3 = F.softmax(logits_t3.float(), dim=-1)
    probs_5p = F.softmax(logits_5p.float(), dim=-1)
    probs_t2 = F.softmax(logits_t2.float(), dim=-1)
    b, n, _ = probs_t3.shape
    penalties: List[torch.Tensor] = []

    for bi in range(b):
        ids_b = fl_ids[bi].tolist()
        vm_b = valid_mask[bi].bool()
        if not bool(vm_b.any()):
            continue
        p_b = probs_t3[bi]
        p5_b = probs_5p[bi]
        p2_b = probs_t2[bi]

        j_cd3 = ids_b.index(2) if 2 in ids_b else -1
        j_cd14 = ids_b.index(5) if 5 in ids_b else -1
        j_cd19 = ids_b.index(6) if 6 in ids_b else -1
        j_cd16 = ids_b.index(10) if 10 in ids_b else -1
        j_cd66 = ids_b.index(11) if 11 in ids_b else -1
        j_ccr3 = ids_b.index(55) if 55 in ids_b else -1

        if j_cd3 >= 0:
            z_neg3 = fl_vals[bi, :, j_cd3, 0]
            z_anc3 = fl_vals[bi, :, j_cd3, 1]
            p_gmm3 = fl_vals[bi, :, j_cd3, 2]
            cd3_neg = vm_b & (z_neg3 < -0.15) & (p_gmm3 < 0.12) & (z_anc3 < 0.15)
            if int(cd3_neg.sum()) >= 8:
                p_t_bleed = (p_b[cd3_neg, 0] + p_b[cd3_neg, 1]).clamp(0.0, 0.999)
                penalties.append((-torch.log(1.0 - p_t_bleed)).mean())

            cd3_pos = vm_b & (z_neg3 > 1.25) & (p_gmm3 > 0.88)
            if int(cd3_pos.sum()) >= 8:
                p_non_t = (p_b[cd3_pos, 2] + p_b[cd3_pos, 3]).clamp(0.0, 0.999)
                penalties.append(0.5 * (-torch.log(1.0 - p_non_t)).mean())

        if j_cd14 >= 0:
            z14 = fl_vals[bi, :, j_cd14, 0]
            p14 = fl_vals[bi, :, j_cd14, 2]
            m14 = vm_b & (z14 > 1.50) & (p14 > 0.88)
            if j_cd3 >= 0:
                m14 = m14 & (fl_vals[bi, :, j_cd3, 2] < 0.15)
            if j_cd66 >= 0:
                m14 = m14 & (fl_vals[bi, :, j_cd66, 2] < 0.20)
            if int(m14.sum()) >= 8:
                p_ly = (p_b[m14, 0] + p_b[m14, 1] + p_b[m14, 2] + p_b[m14, 3]).clamp(0.0, 0.999)
                penalties.append(0.5 * (-torch.log(1.0 - p_ly)).mean())

        if j_cd19 >= 0:
            z19 = fl_vals[bi, :, j_cd19, 0]
            p19 = fl_vals[bi, :, j_cd19, 2]
            m19 = vm_b & (z19 > 1.50) & (p19 > 0.88)
            if j_cd3 >= 0:
                m19 = m19 & (fl_vals[bi, :, j_cd3, 2] < 0.15)
            if j_cd66 >= 0:
                m19 = m19 & (fl_vals[bi, :, j_cd66, 2] < 0.20)
            if int(m19.sum()) >= 8:
                p_non_b = (p_b[m19, 0] + p_b[m19, 1] + p_b[m19, 3] + p_b[m19, 4]).clamp(0.0, 0.999)
                penalties.append(0.5 * (-torch.log(1.0 - p_non_b)).mean())

        if j_cd66 >= 0:
            z66 = fl_vals[bi, :, j_cd66, 0]
            p66 = fl_vals[bi, :, j_cd66, 2]
            m66 = vm_b & (z66 > 1.00) & (p66 > 0.86)
            if j_cd3 >= 0:
                m66 = m66 & (fl_vals[bi, :, j_cd3, 2] < 0.15)
            if j_cd14 >= 0:
                m66 = m66 & (fl_vals[bi, :, j_cd14, 2] < 0.15)
            if int(m66.sum()) >= 8:
                p_nongran_5p = (p5_b[m66, 0] + p5_b[m66, 1]).clamp(0.0, 0.999)
                p_nongran_t2 = (p2_b[m66, 0] + p2_b[m66, 1]).clamp(0.0, 0.999)
                penalties.append(0.8 * (-torch.log(1.0 - p_nongran_5p)).mean() + 0.5 * (-torch.log(1.0 - p_nongran_t2)).mean())
                if j_cd16 >= 0:
                    m_neut = m66 & (fl_vals[bi, :, j_cd16, 2] > 0.86) & (fl_vals[bi, :, j_cd16, 0] > 1.2)
                    if int(m_neut.sum()) >= 8:
                        penalties.append(0.6 * (-torch.log(p5_b[m_neut, 2].clamp(1e-4, 1.0))).mean())

        if j_ccr3 >= 0:
            m_ccr = vm_b & (fl_vals[bi, :, j_ccr3, 0] > 1.85)
            if j_cd16 >= 0:
                m_ccr = m_ccr & (fl_vals[bi, :, j_cd16, 2] < 0.20)
            if j_cd3 >= 0:
                m_ccr = m_ccr & (fl_vals[bi, :, j_cd3, 2] < 0.20)
            if j_cd14 >= 0:
                m_ccr = m_ccr & (fl_vals[bi, :, j_cd14, 2] < 0.20)
            if int(m_ccr.sum()) >= 4:
                p_eb = (p5_b[m_ccr, 3] + p5_b[m_ccr, 4]).clamp(1e-4, 1.0)
                penalties.append(0.7 * (-torch.log(p_eb)).mean())

    if not penalties:
        return logits_t3.sum() * 0.0
    return torch.stack(penalties).mean()


def dirichlet_resample_tube_item_r2(
    item: Dict[str, Any],
    rng: np.random.Generator,
    mode: str = "auto",
) -> Dict[str, Any]:
    arc = item.get("fl_arcsinh")
    if arc is None:
        return item
    vm = item["attention_mask"]
    n_v = int(vm.sum())
    n_tgt = len(vm)
    if n_v < 256:
        return item

    lab7 = item["labels"][:n_v]
    elig7 = item["elig"][:n_v]
    scat = item["scatter_18d"][:n_v]
    arc_v = arc[:n_v]
    gd_v = item["is_gold"][:n_v]
    fl_ids = item["fl_ids"]
    k_act_pos = np.where(fl_ids < PAD_TOKEN_ID_V12)[0]
    if len(k_act_pos) == 0:
        return item
    k_hi = int(k_act_pos.max()) + 1

    t2 = lab7[:, 1]
    e2 = elig7[:, 1]
    t5p = lab7[:, 2]
    e5p = elig7[:, 2]
    t3 = lab7[:, 4]
    e3 = elig7[:, 4]

    sel_idx: Optional[np.ndarray] = None
    new_spec = int(item["specimen_label"])

    if mode == "wb_dominant" or (mode == "auto" and int((e2 & (t2 == 2)).sum()) >= 64):
        idx_l = np.where(e2 & (t2 == 0))[0]
        idx_m = np.where(e2 & (t2 == 1))[0]
        idx_n = np.where(e5p & (t5p == 2))[0]
        idx_e = np.where(e5p & (t5p == 3))[0]
        idx_b = np.where(e5p & (t5p == 4))[0]
        idx_g = np.where(e2 & (t2 == 2))[0]
        if len(idx_g) >= 64 and (len(idx_l) >= 16 or len(idx_m) >= 16):
            p_g = float(rng.uniform(0.62, 0.88))
            p_e = float(rng.uniform(0.015, 0.05)) if len(idx_e) >= 3 else 0.0
            p_b = float(rng.uniform(0.01, 0.035)) if len(idx_b) >= 3 else 0.0
            rem = max(0.08, 1.0 - p_g - p_e - p_b)
            p_m = rem * float(rng.uniform(0.20, 0.40)) if len(idx_m) >= 8 else 0.0
            p_l = max(0.04, rem - p_m)
            parts = []
            for pool, frac in ((idx_l, p_l), (idx_m, p_m), (idx_n if len(idx_n) >= 32 else idx_g, p_g), (idx_e, p_e), (idx_b, p_b)):
                cnt = int(round(frac * n_tgt))
                if cnt > 0 and len(pool) > 0:
                    parts.append(rng.choice(pool, size=cnt, replace=(len(pool) < cnt)))
            if parts:
                sel_idx = np.concatenate(parts)
                new_spec = 0

    elif mode == "pan_positive":
        cands = [np.where(e3 & (t3 == c))[0] for c in range(5) if int((e3 & (t3 == c)).sum()) >= 64]
        if cands:
            dom = cands[int(rng.integers(0, len(cands)))]
            others = np.setdiff1d(np.arange(n_v), dom)
            f_dom = float(rng.uniform(0.86, 0.985))
            n_d = int(round(f_dom * n_tgt))
            n_o = max(0, n_tgt - n_d)
            p1 = rng.choice(dom, size=n_d, replace=(len(dom) < n_d))
            p2 = rng.choice(others, size=n_o, replace=(len(others) < n_o)) if (n_o > 0 and len(others) > 0) else np.array([], dtype=np.int64)
            sel_idx = np.concatenate([p1, p2]) if len(p2) > 0 else p1
            new_spec = -1

    elif mode == "pan_lymph":
        idx_l = np.where(e2 & (t2 == 0))[0]
        idx_m = np.where(e2 & (t2 == 1))[0]
        if len(idx_l) >= 64:
            f_m = float(rng.uniform(0.0, 0.015)) if len(idx_m) >= 4 else 0.0
            n_m = int(round(f_m * n_tgt))
            n_l = n_tgt - n_m
            parts_pl = [rng.choice(idx_l, size=n_l, replace=(len(idx_l) < n_l))]
            if n_m > 0 and len(idx_m) > 0:
                parts_pl.append(rng.choice(idx_m, size=n_m, replace=(len(idx_m) < n_m)))
            sel_idx = np.concatenate(parts_pl)
            new_spec = 1

    elif mode == "rare_mono":
        idx_l = np.where(e2 & (t2 == 0))[0]
        idx_m = np.where(e2 & (t2 == 1))[0]
        if len(idx_l) >= 64 and len(idx_m) >= 8:
            f_m = float(rng.uniform(0.010, 0.035))
            n_m = max(4, int(round(f_m * n_tgt)))
            n_l = n_tgt - n_m
            sel_idx = np.concatenate([
                rng.choice(idx_l, size=n_l, replace=(len(idx_l) < n_l)),
                rng.choice(idx_m, size=n_m, replace=(len(idx_m) < n_m)),
            ])

    if sel_idx is None or len(sel_idx) < 128:
        return item

    if len(sel_idx) > n_tgt:
        sel_idx = sel_idx[:n_tgt]
    elif len(sel_idx) < n_tgt:
        sel_idx = np.concatenate([sel_idx, rng.choice(sel_idx, size=(n_tgt - len(sel_idx)), replace=True)])
    rng.shuffle(sel_idx)

    scat_new = scat[sel_idx].copy()
    arc_new = arc_v[sel_idx].copy()
    lab_new = lab7[sel_idx].copy()
    elig_new = elig7[sel_idx].copy()
    gd_new = gd_v[sel_idx].copy()

    if new_spec == 0 and float(rng.random()) < 0.30:
        n_deb = int(round(float(rng.uniform(0.18, 0.42)) * n_tgt))
        deb_i = np.arange(n_tgt - n_deb, n_tgt)
        scat_new[deb_i, 0] = rng.normal(-2.6, 0.45, size=n_deb).astype(np.float32)
        scat_new[deb_i, 3] = rng.normal(-1.4, 0.45, size=n_deb).astype(np.float32)
        arc_new[deb_i, :k_hi] = rng.normal(0.05, 0.35, size=(n_deb, k_hi)).astype(np.float32)
        lab_new[deb_i, :] = -1
        elig_new[deb_i, :] = False
        lab_new[deb_i, 0] = 0
        elig_new[deb_i, 0] = True
        gd_new[deb_i] = False
        p_shuf = rng.permutation(n_tgt)
        scat_new, arc_new, lab_new, elig_new, gd_new = scat_new[p_shuf], arc_new[p_shuf], lab_new[p_shuf], elig_new[p_shuf], gd_new[p_shuf]

    fl_5d = np.zeros((n_tgt, K_MAX_V12, 5), dtype=np.float32)
    fl5_sub, m_leuk, _ = SingleTubeMultiScaleNormalizerV12.normalize_panel_5d_r2(
        arc_new[:, :k_hi],
        fl_ids[:k_hi],
        feat_18d=scat_new,
        is_spectral=bool(item.get("is_spectral", False)),
        use_leukocyte_core=True,
    )
    fl_5d[:, :k_hi, :] = fl5_sub
    scat_new = SingleTubeMultiScaleNormalizerV12.restandardize_scatter_18d_on_mask_r2(scat_new, m_leuk, force=True)

    out = dict(item)
    out["scatter_18d"] = scat_new
    out["fl_vals"] = fl_5d
    out["labels"] = lab_new
    out["elig"] = elig_new
    out["is_gold"] = gd_new
    out["attention_mask"] = np.ones(n_tgt, dtype=bool)
    out["specimen_label"] = new_spec
    return out


def apply_r2_curriculum(
    fl_vals: torch.Tensor,
    fl_ids: torch.Tensor,
    scat_obs: torch.Tensor,
    rng: np.random.Generator,
    zero_prob: float = 0.05,
    distractor_prob: float = 0.38,
    spectral_jitter_prob: float = 0.25,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    b, n, kt, fd = fl_vals.shape
    device = fl_vals.device
    k_pad = K_MAX_V12 if distractor_prob > 0.0 else kt
    fv = torch.zeros((b, n, k_pad, fd), dtype=fl_vals.dtype, device=device)
    fi = torch.full((b, k_pad), PAD_TOKEN_ID_V12, dtype=fl_ids.dtype, device=device)
    fv[:, :, :kt, :] = fl_vals
    fi[:, :kt] = fl_ids
    obs = scat_obs.clone()

    for bi in range(b):
        act = torch.where(fi[bi] < PAD_TOKEN_ID_V12)[0].cpu().numpy()
        k_act = len(act)
        row_set = {int(fi[bi, int(s)]) for s in act}

        if (10 in row_set) and (11 in row_set) and float(rng.random()) < 0.28:
            for s in act:
                if int(fi[bi, int(s)]) == 11:
                    fi[bi, int(s)] = PAD_TOKEN_ID_V12
                    fv[bi, :, int(s), :] = 0.0
        if (56 in row_set) and (14 in row_set or 55 in row_set) and float(rng.random()) < 0.35:
            for s in act:
                if int(fi[bi, int(s)]) == 56:
                    fi[bi, int(s)] = PAD_TOKEN_ID_V12
                    fv[bi, :, int(s), :] = 0.0
        if (55 in row_set) and (14 in row_set) and (8 in row_set) and float(rng.random()) < 0.30:
            for s in act:
                if int(fi[bi, int(s)]) == 8:
                    fi[bi, int(s)] = PAD_TOKEN_ID_V12
                    fv[bi, :, int(s), :] = 0.0

        act = torch.where(fi[bi] < PAD_TOKEN_ID_V12)[0].cpu().numpy()
        k_act = len(act)
        u = float(rng.random())

        if k_act == 0:
            pass
        elif u < (1.0 - zero_prob - 0.32):
            if k_act >= 6 and k_act <= 30 and float(rng.random()) < distractor_prob:
                free_slots = torch.where(fi[bi] >= PAD_TOKEN_ID_V12)[0].cpu().numpy()
                avail_ids = np.setdiff1d(DISTRACTOR_CAND_IDS, np.array(list(row_set), dtype=np.int64))
                n_add = min(len(free_slots), len(avail_ids), int(rng.integers(6, 20)))
                if n_add >= 4:
                    chosen_slots = free_slots[:n_add]
                    chosen_ids = rng.choice(avail_ids, size=n_add, replace=False)
                    src_slots = rng.choice(act, size=n_add, replace=True)
                    for m_i in range(n_add):
                        sl_i = int(chosen_slots[m_i])
                        fi[bi, sl_i] = int(chosen_ids[m_i])
                        base_src = fv[bi, :, int(src_slots[m_i]), :]
                        noise_5 = torch.randn((n, fd), device=device, dtype=fv.dtype)
                        noise_5[:, 2] = torch.sigmoid(noise_5[:, 0] * 1.5 - 1.2)
                        noise_5[:, 3] = noise_5[:, 3].clamp(-3.0, 3.0)
                        noise_5[:, 4] = torch.tensor(float(rng.uniform(-0.3, 0.8)), device=device, dtype=fv.dtype)
                        mix = float(rng.uniform(0.0, 0.25))
                        fv[bi, :, sl_i, :] = (mix * base_src + (1.0 - mix) * noise_5).to(fv.dtype)
        elif u < (1.0 - zero_prob - 0.16) and k_act >= 2:
            drop_s = int(rng.choice(act))
            fi[bi, drop_s] = PAD_TOKEN_ID_V12
            fv[bi, :, drop_s, :] = 0.0
        elif u < (1.0 - zero_prob) and k_act >= 2:
            k_keep = int(rng.integers(1, min(k_act, 10) if k_act > 2 else k_act))
            keep_s = set(rng.choice(act, size=k_keep, replace=False).tolist())
            for s in act:
                if int(s) not in keep_s:
                    fi[bi, int(s)] = PAD_TOKEN_ID_V12
                    fv[bi, :, int(s), :] = 0.0
        else:
            fi[bi, :] = PAD_TOKEN_ID_V12
            fv[bi, :, :, :] = 0.0

        if float(rng.random()) < spectral_jitter_prob:
            act_now = fi[bi] < PAD_TOKEN_ID_V12
            if bool(act_now.any()):
                scale = float(rng.uniform(0.92, 1.08))
                fv[bi, :, act_now, 0:2] = (fv[bi, :, act_now, 0:2] * scale + torch.randn_like(fv[bi, :, act_now, 0:2]) * 0.08).clamp(-4.0, 6.0)

        rs = float(rng.random())
        if rs < 0.14:
            m2 = torch.zeros(18, dtype=torch.bool, device=device)
            m2[OBS_2CH_INDICES] = True
            obs[bi] = m2.to(obs.dtype)
        elif rs < 0.30:
            obs[bi, DROP_NO_SSCH_INDICES] = 0
        elif rs < 0.40:
            obs[bi, DROP_4CH_INDICES] = 0
        elif rs < 0.45:
            obs[bi, DROP_5CH_INDICES] = 0

    act_cols = torch.where((fi < PAD_TOKEN_ID_V12).any(dim=0))[0]
    k_eff = max(1, int(act_cols.max().item()) + 1) if len(act_cols) > 0 else 1
    return fv[:, :, :k_eff, :], fi[:, :k_eff], obs


@torch.no_grad()
def evaluate_r2_val_tubes(
    model: LeonoreV12R2,
    tubes: List[Dict[str, Any]],
    device: torch.device,
    force_expert_id: Optional[int] = 12,
) -> Dict[str, float]:
    model.eval()
    preds: Dict[str, List[np.ndarray]] = {h: [] for h in CELL_HEAD_NAMES_V12}
    trues: Dict[str, List[np.ndarray]] = {h: [] for h in CELL_HEAD_NAMES_V12}
    amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

    for tb in tubes:
        sc = torch.from_numpy(tb["scatter_18d"]).unsqueeze(0).to(device)
        obs = torch.from_numpy(tb["scatter_obs_mask"]).unsqueeze(0).to(device)
        fv = torch.from_numpy(tb["fl_vals"]).unsqueeze(0).to(device) if tb["fl_vals"] is not None else None
        fi = torch.from_numpy(tb["fl_ids"]).unsqueeze(0).to(device) if tb["fl_ids"] is not None else None
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
            out = model(sc, fv, fi, scatter_obs_mask=obs, force_expert_id=force_expert_id, mask_unidentifiable_t5=True)
        for h in CELL_HEAD_NAMES_V12:
            preds[h].append(out[h].float().squeeze(0).argmax(dim=-1).cpu().numpy())
            trues[h].append(tb["labels"][h])

    metrics: Dict[str, float] = {}
    for h in CELL_HEAD_NAMES_V12:
        yt = np.concatenate(trues[h])
        yp = np.concatenate(preds[h])
        vm = (yt >= 0) & (yt < V12_HEAD_SIZES[h])
        if int(vm.sum()) >= 20:
            yv, pv = yt[vm], yp[vm]
            pres = sorted(np.unique(yv).tolist())
            metrics[f"{h}_acc"] = float((yv == pv).mean())
            metrics[f"{h}_macro_f1"] = float(f1_score(yv, pv, labels=pres, average="macro", zero_division=0))
    return metrics


@torch.no_grad()
def _extract_cached_r2_embeddings(
    model: LeonoreV12R2,
    tubes: List[Dict[str, Any]],
    device: torch.device,
) -> Dict[str, Any]:
    model.eval()
    amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    z_l, ac_l, ae_l, m50_l = [], [], [], []
    lbl_buf: Dict[str, List[np.ndarray]] = {h: [] for h in CELL_HEAD_NAMES_V12}

    for tb in tubes:
        sc = torch.from_numpy(tb["scatter_18d"]).unsqueeze(0).to(device)
        obs = torch.from_numpy(tb["scatter_obs_mask"]).unsqueeze(0).to(device)
        if tb["fl_vals"] is not None and tb["fl_ids"] is not None:
            fv = torch.from_numpy(tb["fl_vals"]).unsqueeze(0).to(device)
            fi = torch.from_numpy(tb["fl_ids"]).unsqueeze(0).to(device)
            if "orig_id50" in tb and tb["orig_id50"] is not None:
                id50 = tb["orig_id50"]
            else:
                mset = {int(x) for x in tb["fl_ids"].tolist() if 0 <= int(x) < PAD_TOKEN_ID_V12}
                id50 = compute_panel_identifiability_mask_v12(mset).numpy()
        else:
            fv, fi = None, None
            id50 = np.zeros(50, dtype=bool)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
            out = model(sc, fv, fi, scatter_obs_mask=obs, force_expert_id=12)
        z_np = out["embeddings"].squeeze(0).float().cpu().numpy()
        z_l.append(z_np)
        ac_l.append(out["ant_core"].squeeze(0).float().cpu().numpy())
        ae_l.append(out["ant_ext"].squeeze(0).float().cpu().numpy())
        m50_l.append(np.broadcast_to(id50[None, :], (len(z_np), 50)).copy())
        for h in CELL_HEAD_NAMES_V12:
            lbl_buf[h].append(tb["labels"][h])

    return {
        "z": np.concatenate(z_l, axis=0),
        "ant_core": np.concatenate(ac_l, axis=0),
        "ant_ext": np.concatenate(ae_l, axis=0),
        "id50": np.concatenate(m50_l, axis=0),
        "labels": {h: np.concatenate(lbl_buf[h], axis=0) for h in CELL_HEAD_NAMES_V12},
    }


@torch.no_grad()
def _eval_dualres_head_on_cache(
    hb: nn.Module,
    cache_d: Dict[str, Any],
    device: torch.device,
) -> Dict[str, Tuple[float, float]]:
    hb.eval()
    z_all, ac_all, ae_all, id50_all = cache_d["z"], cache_d["ant_core"], cache_d["ant_ext"], cache_d["id50"]
    n = len(z_all)
    preds = {h: np.zeros(n, dtype=np.int64) for h in CELL_HEAD_NAMES_V12}
    t4_parent_t = torch.tensor(TIER5_TO_TIER4_PARENT, device=device, dtype=torch.long)

    for st in range(0, n, 16384):
        en = min(st + 16384, n)
        zt = torch.from_numpy(z_all[st:en]).to(device)
        ac = torch.from_numpy(ac_all[st:en]).to(device)
        ae = torch.from_numpy(ae_all[st:en]).to(device)
        m50 = torch.from_numpy(id50_all[st:en]).to(device)
        hd = hb(zt, ant_core=ac, ant_ext=ae, apply_coupling=False)
        l_5p, l_t3 = hd["tier2_5part"], hd["tier3"]
        l_t3m = _rollup_t3_to_t3m_logits(l_t3)
        a4 = float(torch.sigmoid(hb.couple_t4_logit).item())
        c4, _ = couple_hierarchical_logits_v12(l_5p, l_t3, hd["tier4_raw"], logits_t5gran=None, alpha_parent=a4)
        raw5 = hd["tier5_raw"]
        cond5 = torch.zeros_like(raw5)
        for t4_id in range(18):
            sibs = [i for i, p in enumerate(TIER5_TO_TIER4_PARENT) if p == t4_id]
            if len(sibs) == 1:
                cond5[:, sibs[0]] = 0.0
            elif len(sibs) > 1:
                sub_lg, sub_m = raw5[:, sibs], m50[:, sibs]
                has_some = sub_m.any(dim=1, keepdim=True) & (~sub_m.all(dim=1, keepdim=True))
                adj_lg = torch.where(has_some & (~sub_m), sub_lg - 35.0, sub_lg)
                cond5[:, sibs] = F.log_softmax(adj_lg, dim=-1)
        c5 = c4[:, t4_parent_t] + cond5
        preds["tier1"][st:en] = hd["tier1"].argmax(-1).cpu().numpy()
        preds["tier2"][st:en] = hd["tier2"].argmax(-1).cpu().numpy()
        preds["tier2_5part"][st:en] = l_5p.argmax(-1).cpu().numpy()
        preds["tier3_merged"][st:en] = l_t3m.argmax(-1).cpu().numpy()
        preds["tier3"][st:en] = l_t3.argmax(-1).cpu().numpy()
        preds["tier4_extended"][st:en] = c4.argmax(-1).cpu().numpy()
        preds["tier5_granular"][st:en] = c5.argmax(-1).cpu().numpy()

    res: Dict[str, Tuple[float, float]] = {}
    for hk in CELL_HEAD_NAMES_V12:
        yv = cache_d["labels"][hk]
        vm = (yv >= 0) & (yv < V12_HEAD_SIZES[hk])
        if hk == "tier5_granular":
            vm = vm & id50_all[np.arange(n), np.clip(yv, 0, 49)]
        if int(vm.sum()) >= 10:
            yt_h, yp_h = yv[vm], preds[hk][vm]
            pres = sorted(np.unique(yt_h).tolist())
            res[hk] = (
                float((yt_h == yp_h).mean()),
                float(f1_score(yt_h, yp_h, labels=pres, average="macro", zero_division=0)),
            )
    return res


def polish_stage_a2_r2(
    model: LeonoreV12R2,
    ds: V12R2CompositeMmapDataset,
    val_tubes: List[Dict[str, Any]],
    val_ref_tubes: List[Dict[str, Any]],
    device: torch.device,
    steps: int = 800,
    seed: int = 42,
    mp_pool: Optional[Any] = None,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, Any]]:
    print(f"\n=== STAGE A2 POLISH (Natural-Prior Warmup + DualRes SwiGLU 7-Head Hierarchy Bank, {steps} steps) ===", flush=True)
    t0 = time.time()
    rng = np.random.default_rng(seed + 17)
    for p in model.parameters():
        p.requires_grad = False

    tdf = ds.tube_df
    anchor_studies = {
        "SDY1655", "SDY1290", "SDY38", "cytoformer_second_external_validation",
        "SDY404", "SDY212", "SDY56", "SDY67",
    }
    _, wb_rare_idx = _build_clean_wb_pools(tdf)
    is_gold = tdf["is_gold_tube"].to_numpy(dtype=bool) | (tdf["split_origin"].astype(str) == "second_external_train").to_numpy()
    is_spec = tdf["is_spectral"].to_numpy(dtype=bool)
    is_hp = tdf["has_t5"].to_numpy(dtype=bool) | tdf["has_t4"].to_numpy(dtype=bool) | (tdf["n_active_markers"].to_numpy() >= 10)
    is_anc = tdf["study_id"].astype(str).isin(anchor_studies).to_numpy() & tdf["has_sft"].to_numpy(dtype=bool)

    gold_idx = np.where(is_gold)[0]
    spec_idx = np.where(is_spec)[0]
    hp_idx = np.where(is_hp)[0]
    anc_idx = np.where(is_anc)[0]

    hp_base_idx = np.where(is_hp & (np.arange(len(tdf)) < ds.n_base))[0]
    hp_addon_idx = np.where(
        is_hp
        & (np.arange(len(tdf)) >= ds.n_base)
        & (~tdf["study_id"].astype(str).isin({"SDY1625", "SDY824"}).to_numpy())
    )[0]
    sel_list = [
        rng.choice(hp_base_idx, size=min(1200, len(hp_base_idx)), replace=False) if len(hp_base_idx) > 0 else np.array([], dtype=np.int64),
        rng.choice(hp_addon_idx, size=min(350, len(hp_addon_idx)), replace=False) if len(hp_addon_idx) > 0 else np.array([], dtype=np.int64),
        rng.choice(anc_idx, size=min(650, len(anc_idx)), replace=False),
        rng.choice(wb_rare_idx, size=min(750, len(wb_rare_idx)), replace=(len(wb_rare_idx) < 750)),
        rng.choice(gold_idx, size=min(550, len(gold_idx)), replace=False) if len(gold_idx) > 550 else (np.tile(gold_idx, 5) if len(gold_idx) > 0 else np.array([], dtype=np.int64)),
        rng.choice(spec_idx, size=min(450, len(spec_idx)), replace=False) if len(spec_idx) > 550 else (np.tile(spec_idx, 4) if len(spec_idx) > 0 else np.array([], dtype=np.int64)),
    ]
    sel_all = np.concatenate(sel_list)
    wb_gran_idx_a2, _ = _build_clean_wb_pools(tdf)
    sel_wb_dir = rng.choice(wb_gran_idx_a2, size=420, replace=(len(wb_gran_idx_a2) < 420))

    seeds_a2 = rng.integers(0, 2**31 - 1, size=len(sel_all)).tolist()
    tasks_a2 = [(int(ti), 1536, int(sd_i), False, 0.0, "none") for ti, sd_i in zip(sel_all.tolist(), seeds_a2)]
    seeds_dir = rng.integers(0, 2**31 - 1, size=len(sel_wb_dir)).tolist()
    tasks_dir = [(int(ti), 1536, int(sd_i), True, 1.0, "stage_b_wb_only") for ti, sd_i in zip(sel_wb_dir.tolist(), seeds_dir)]
    raw_items = mp_pool.map(_fork_sample_tube_worker, tasks_a2 + tasks_dir, chunksize=8) if mp_pool is not None else [
        _fork_sample_tube_worker(t) for t in (tasks_a2 + tasks_dir)
    ]
    n_base_a2 = len(tasks_a2)

    partial_templates = [
        {1, 2, 3, 21, 22, 23, 24},
        {5, 7, 8, 10, 11, 12, 13, 14, 15, 16},
        {0, 1, 2, 3, 4, 5, 6, 7, 8},
    ]

    a2_tubes: List[Dict[str, Any]] = []
    for idx_k, it in enumerate(raw_items):
        vm_i = it["attention_mask"]
        if int(vm_i.sum()) < 32:
            continue
        act_ki = np.where(it["fl_ids"] < PAD_TOKEN_ID_V12)[0]
        obs_m_i = it["scatter_obs_mask"].astype(np.float32).copy()
        fl_v_i = it["fl_vals"][vm_i][:, act_ki, :] if len(act_ki) > 0 else None
        fl_id_i = it["fl_ids"][act_ki] if len(act_ki) > 0 else None
        if idx_k >= n_base_a2:
            if float(rng.random()) < 0.55:
                obs_m_i[DROP_NO_SSCH_INDICES] = 0.0
            if fl_id_i is not None and len(fl_id_i) >= 4 and float(rng.random()) < 0.45:
                keep_j = [j for j, m_v in enumerate(fl_id_i.tolist()) if int(m_v) not in (8, 56)]
                if len(keep_j) >= 3:
                    fl_v_i = fl_v_i[:, keep_j, :]
                    fl_id_i = fl_id_i[keep_j]
            if fl_id_i is not None and fl_v_i is not None and float(rng.random()) < 0.45:
                neut_rows = it["elig"][vm_i, 2] & (it["labels"][vm_i, 2] == 2)
                n_gr = int(neut_rows.sum())
                if n_gr >= 32:
                    af_cols = [j for j, m_v in enumerate(fl_id_i.tolist()) if int(m_v) in (2, 6, 7, 9)]
                    if af_cols:
                        fl_v_i = fl_v_i.copy()
                        n_pick = min(len(af_cols), int(rng.integers(1, 3)))
                        picked = rng.choice(af_cols, size=n_pick, replace=False)
                        for j_af in picked:
                            fl_v_i[neut_rows, j_af, 0] = rng.uniform(1.4, 3.2, size=n_gr).astype(np.float32)
                            fl_v_i[neut_rows, j_af, 1] = rng.uniform(1.0, 2.5, size=n_gr).astype(np.float32)
                            fl_v_i[neut_rows, j_af, 2] = rng.uniform(0.80, 0.99, size=n_gr).astype(np.float32)
                            fl_v_i[neut_rows, j_af, 3] = rng.uniform(0.50, 0.92, size=n_gr).astype(np.float32)
        elif fl_id_i is not None and fl_v_i is not None and len(fl_id_i) >= 8 and len(fl_id_i) < (K_MAX_V12 - 6) and float(rng.random()) < 0.35:
            exist_set = set(int(x) for x in fl_id_i.tolist())
            cand_d = [int(x) for x in DISTRACTOR_CAND_IDS.tolist() if int(x) not in exist_set]
            n_add = min(int(rng.integers(4, 15)), K_MAX_V12 - len(fl_id_i), len(cand_d))
            if n_add > 0:
                add_ids = rng.choice(cand_d, size=n_add, replace=False).astype(np.int64)
                n_v_i = fl_v_i.shape[0]
                noise_5d = np.zeros((n_v_i, n_add, 5), dtype=np.float32)
                noise_5d[:, :, 0] = rng.normal(0.0, 0.9, size=(n_v_i, n_add)).clip(-3.5, 4.0)
                noise_5d[:, :, 1] = noise_5d[:, :, 0] * 0.7
                noise_5d[:, :, 2] = rng.beta(0.6, 2.5, size=(n_v_i, n_add))
                noise_5d[:, :, 3] = rng.normal(0.0, 0.9, size=(n_v_i, n_add)).clip(-3.0, 3.0)
                noise_5d[:, :, 4] = rng.normal(-0.2, 0.6, size=(n_v_i, n_add)).clip(-1.5, 3.0)
                fl_v_i = np.concatenate([fl_v_i, noise_5d], axis=1)
                fl_id_i = np.concatenate([fl_id_i, add_ids], axis=0)
        lbl_map = {
            h_n: np.where(it["elig"][vm_i, c_idx], it["labels"][vm_i, c_idx], -1)
            for c_idx, h_n in enumerate(CELL_HEAD_NAMES_V12)
        }
        has_cd27 = (fl_id_i is not None) and (24 in fl_id_i.tolist())
        if not has_cd27:
            l4_m = lbl_map["tier4_extended"]
            lbl_map["tier4_extended"] = np.where((l4_m == 8) | (l4_m == 9), -1, l4_m)
            l5_m = lbl_map["tier5_granular"]
            lbl_map["tier5_granular"] = np.where((l5_m >= 23) & (l5_m <= 29), -1, l5_m)
        tb_rec = {
            "scatter_18d": it["scatter_18d"][vm_i],
            "scatter_obs_mask": obs_m_i,
            "fl_vals": fl_v_i,
            "fl_ids": fl_id_i,
            "labels": lbl_map,
        }
        a2_tubes.append(tb_rec)
        if idx_k < 320 and tb_rec["fl_ids"] is not None and len(tb_rec["fl_ids"]) >= 6:
            tmpl = partial_templates[idx_k % len(partial_templates)]
            keep_pos = [j for j, mid_v in enumerate(tb_rec["fl_ids"].tolist()) if int(mid_v) in tmpl]
            if len(keep_pos) >= 3:
                a2_tubes.append({
                    "scatter_18d": tb_rec["scatter_18d"],
                    "scatter_obs_mask": tb_rec["scatter_obs_mask"],
                    "fl_vals": tb_rec["fl_vals"][:, keep_pos, :],
                    "fl_ids": tb_rec["fl_ids"][keep_pos],
                    "labels": tb_rec["labels"],
                })
        if 320 <= idx_k < 560 and tb_rec["fl_ids"] is not None and 6 <= len(tb_rec["fl_ids"]) <= 28:
            row_s = set(tb_rec["fl_ids"].tolist())
            avail_d = np.setdiff1d(DISTRACTOR_CAND_IDS, np.array(list(row_s), dtype=np.int64))
            n_add = min(len(avail_d), K_MAX_V12 - len(tb_rec["fl_ids"]), int(rng.integers(10, 19)))
            if n_add >= 6:
                add_ids = rng.choice(avail_d, size=n_add, replace=False)
                nv = len(tb_rec["scatter_18d"])
                add_fv = rng.normal(0.0, 1.0, size=(nv, n_add, 5)).astype(np.float32)
                add_fv[:, :, 2] = 1.0 / (1.0 + np.exp(-(add_fv[:, :, 0] * 1.4 - 1.0)))
                add_fv[:, :, 3] = np.clip(add_fv[:, :, 3], -3.0, 3.0)
                add_fv[:, :, 4] = float(rng.uniform(-0.2, 0.7))
                a2_tubes.append({
                    "scatter_18d": tb_rec["scatter_18d"],
                    "scatter_obs_mask": tb_rec["scatter_obs_mask"],
                    "fl_vals": np.concatenate([tb_rec["fl_vals"], add_fv], axis=1),
                    "fl_ids": np.concatenate([tb_rec["fl_ids"], add_ids], axis=0),
                    "orig_id50": compute_panel_identifiability_mask_v12(row_s).numpy(),
                    "labels": tb_rec["labels"],
                })

    tr_cache = _extract_cached_r2_embeddings(model, a2_tubes, device)
    val_cache = _extract_cached_r2_embeddings(model, val_tubes, device)
    val_ref_cache = _extract_cached_r2_embeddings(model, val_ref_tubes, device)
    print(f"  Cached {len(tr_cache['z']):,} cells ({len(a2_tubes)} tubes incl. 5x .wsp gold + 320 partial + 240 40-ch) in {time.time()-t0:.1f}s", flush=True)

    hb12 = model.expert_heads[12]
    for p in hb12.parameters():
        p.requires_grad = True
    hb12.couple_t5_logit.requires_grad = False

    nat_pools: Dict[str, np.ndarray] = {}
    cls_pools: Dict[str, List[np.ndarray]] = {}
    for hk in CELL_HEAD_NAMES_V12:
        yv = tr_cache["labels"][hk]
        vm_hk = (yv >= 0) & (yv < V12_HEAD_SIZES[hk])
        if hk == "tier5_granular":
            vm_hk = vm_hk & tr_cache["id50"][np.arange(len(yv)), np.clip(yv, 0, 49)]
        nat_pools[hk] = np.where(vm_hk)[0]
        cls_pools[hk] = [np.where(vm_hk & (yv == ci))[0] for ci in range(V12_HEAD_SIZES[hk]) if int((vm_hk & (yv == ci)).sum()) >= 5]

    z_tr, ac_tr, ae_tr, id50_tr = tr_cache["z"], tr_cache["ant_core"], tr_cache["ant_ext"], tr_cache["id50"]
    t4_parent_t = torch.tensor(TIER5_TO_TIER4_PARENT, device=device, dtype=torch.long)

    opt_nat = torch.optim.AdamW([p for p in hb12.parameters() if p.requires_grad], lr=7.5e-4, weight_decay=1e-4)
    for _ in range(220):
        hb12.train()
        opt_nat.zero_grad(set_to_none=True)
        l_nat = torch.tensor(0.0, device=device)
        for hk, w_hk in [("tier1", 1.0), ("tier2", 1.2), ("tier3", 1.5)]:
            na = nat_pools[hk]
            if len(na) < 64:
                continue
            bi = rng.choice(na, size=min(4096, len(na)), replace=False)
            zt = torch.from_numpy(z_tr[bi]).to(device)
            ac = torch.from_numpy(ac_tr[bi]).to(device)
            ae = torch.from_numpy(ae_tr[bi]).to(device)
            yt = torch.from_numpy(tr_cache["labels"][hk][bi]).long().to(device)
            hd_n = hb12(zt, ant_core=ac, ant_ext=ae, apply_coupling=False)
            l_nat = l_nat + w_hk * F.cross_entropy(hd_n[hk], yt, label_smoothing=0.003)
        l_nat = l_nat + 0.05 * (hb12.ext_gate_coarse ** 2)
        l_nat.backward()
        torch.nn.utils.clip_grad_norm_(hb12.parameters(), 2.0)
        opt_nat.step()
    nat_hb12_sd = copy.deepcopy(hb12.state_dict())

    opt_h = torch.optim.AdamW([p for p in hb12.parameters() if p.requires_grad], lr=9.5e-4, weight_decay=1e-4)
    sch_h = torch.optim.lr_scheduler.CosineAnnealingLR(opt_h, T_max=steps, eta_min=2.0e-5)
    best_sd = copy.deepcopy(hb12.state_dict())
    best_sc = -1.0

    for st_h in range(1, steps + 1):
        hb12.train()
        opt_h.zero_grad(set_to_none=True)
        loss_h = torch.tensor(0.0, device=device)

        for hk, w_hk, n_nat_sz, n_bal_tot in [
            ("tier1",          0.9, 3584,  384),
            ("tier2",          1.2, 3584,  384),
            ("tier2_5part",    1.8, 3584,  640),
            ("tier3",          1.7, 3840,  384),
            ("tier4_extended", 2.0, 2816, 1600),
            ("tier5_granular", 2.2, 3072, 1400),
        ]:
            nat_arr = nat_pools[hk]
            pools = cls_pools[hk]
            if len(nat_arr) < 32 or not pools:
                continue
            idx_nat = rng.choice(nat_arr, size=min(n_nat_sz, len(nat_arr)), replace=False)
            per_c = max(12, n_bal_tot // len(pools))
            idx_bal = np.concatenate([rng.choice(ac_p, size=per_c, replace=(len(ac_p) < per_c)) for ac_p in pools])
            b_idx = np.concatenate([idx_nat, idx_bal])

            zt = torch.from_numpy(z_tr[b_idx]).to(device)
            ac = torch.from_numpy(ac_tr[b_idx]).to(device)
            ae = torch.from_numpy(ae_tr[b_idx]).to(device)
            yt = torch.from_numpy(tr_cache["labels"][hk][b_idx]).long().to(device)

            hd = hb12(zt, ant_core=ac, ant_ext=ae, apply_coupling=False)
            if hk in ("tier1", "tier2", "tier2_5part", "tier3"):
                loss_h = loss_h + w_hk * F.cross_entropy(hd[hk], yt, label_smoothing=0.003)
            elif hk == "tier4_extended":
                c4, _ = couple_hierarchical_logits_v12(
                    hd["tier2_5part"], hd["tier3"], hd["tier4_raw"], logits_t5gran=None,
                    alpha_parent=torch.sigmoid(hb12.couple_t4_logit),
                )
                loss_h = loss_h + w_hk * F.nll_loss(c4, yt)
            else:
                m50 = torch.from_numpy(id50_tr[b_idx]).to(device)
                with torch.no_grad():
                    c4_d, _ = couple_hierarchical_logits_v12(
                        hd["tier2_5part"], hd["tier3"], hd["tier4_raw"], logits_t5gran=None,
                        alpha_parent=torch.sigmoid(hb12.couple_t4_logit),
                    )
                raw5 = hd["tier5_raw"]
                cond5 = torch.zeros_like(raw5)
                for t4_id in range(18):
                    sibs = [i for i, p in enumerate(TIER5_TO_TIER4_PARENT) if p == t4_id]
                    if len(sibs) == 1:
                        cond5[:, sibs[0]] = 0.0
                    elif len(sibs) > 1:
                        sub_lg, sub_m = raw5[:, sibs], m50[:, sibs]
                        has_some = sub_m.any(dim=1, keepdim=True) & (~sub_m.all(dim=1, keepdim=True))
                        adj_lg = torch.where(has_some & (~sub_m), sub_lg - 35.0, sub_lg)
                        cond5[:, sibs] = F.log_softmax(adj_lg, dim=-1)
                loss_h = loss_h + w_hk * F.nll_loss(c4_d[:, t4_parent_t] + cond5, yt)

        loss_h = loss_h + 0.05 * (hb12.ext_gate_coarse ** 2)
        loss_h.backward()
        torch.nn.utils.clip_grad_norm_(hb12.parameters(), 2.0)
        opt_h.step()
        sch_h.step()

        if st_h % 200 == 0 or st_h == steps:
            r12 = _eval_dualres_head_on_cache(hb12, val_cache, device)
            r_ref = _eval_dualres_head_on_cache(hb12, val_ref_cache, device)
            sc_h = (
                0.20 * r_ref["tier3"][0]
                + 0.18 * r12["tier3"][0]
                + 0.17 * (0.5 * r12["tier2_5part"][0] + 0.5 * r12["tier2_5part"][1])
                + 0.25 * (0.65 * r12["tier4_extended"][0] + 0.35 * r12["tier4_extended"][1])
                + 0.20 * (0.65 * r12["tier5_granular"][0] + 0.35 * r12["tier5_granular"][1])
            )
            print(
                f"  [Stage A2 {st_h}/{steps}] RefT3={r_ref['tier3'][0]:.4f} | "
                f"5P=({r12['tier2_5part'][0]:.4f}/{r12['tier2_5part'][1]:.4f}) | "
                f"T3=({r12['tier3'][0]:.4f}/{r12['tier3'][1]:.4f}) | "
                f"T4=({r12['tier4_extended'][0]:.4f}/{r12['tier4_extended'][1]:.4f}) | "
                f"T5=({r12['tier5_granular'][0]:.4f}/{r12['tier5_granular'][1]:.4f}) | "
                f"ext_g_c={float(torch.tanh(hb12.ext_gate_coarse).item()):+.3f}",
                flush=True,
            )
            if sc_h > best_sc:
                best_sc = sc_h
                best_sd = copy.deepcopy(hb12.state_dict())

    hb12.load_state_dict(best_sd)
    for p in model.parameters():
        p.requires_grad = True
    return nat_hb12_sd, {"stage_a2_best_score": round(best_sc, 4)}


def distill_specialists_r2(
    model: LeonoreV12R2,
    ds: V12R2CompositeMmapDataset,
    expert_list: List[int],
    device: torch.device,
    seed: int = 42,
    steps_scale: float = 1.0,
    nat_hb12_sd: Optional[Dict[str, torch.Tensor]] = None,
    init_from_nat: bool = False,
    mp_pool: Optional[Any] = None,
) -> Dict[str, Any]:
    print(f"\n=== STAGE B: Zero-Interference Specialist Distillation (experts={expert_list}) ===", flush=True)
    rng = np.random.default_rng(seed + 101)
    amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

    for p in model.parameters():
        p.requires_grad = False
    frozen_params = [
        p for n, p in model.named_parameters()
        if not any(n.startswith(pfx) for pfx in ("expert_cell_lora.", "expert_ctx_lora.", "expert_global_gate.", "expert_heads.", "e2_2ch_", "e0_"))
    ] + list(model.expert_cell_lora[12].parameters()) + list(model.expert_ctx_lora[12].parameters()) + list(model.expert_global_gate[12].parameters()) + list(model.expert_heads[12].parameters())
    sha_before = tensor_dict_sha256(frozen_params)

    tdf = ds.tube_df
    wb_gran_pool, _ = _build_clean_wb_pools(tdf)
    pbmc_pool = np.where((tdf["specimen_label"].to_numpy() == 1) & (tdf["has_sft"].to_numpy(dtype=bool)) & (tdf["n_cells"].to_numpy() >= 512))[0]
    neut_frac_b = tdf["n_neut"].to_numpy(dtype=np.float64) / np.maximum(tdf["n_cells"].to_numpy(dtype=np.float64), 1.0)
    paired_base = np.where(
        (ds.paired_unstained_idx >= 0)
        & (tdf["specimen_label"].to_numpy(dtype=np.int64) == 0)
        & (tdf["n_neut"].to_numpy(dtype=np.int64) >= 200)
        & (neut_frac_b >= 0.20)
    )[0]
    paired_aurora = np.where(
        (ds.paired_unstained_idx >= 0)
        & (tdf["study_id"].astype(str).to_numpy() == "zenodo_23950826_wb_aurora")
    )[0]
    paired_pool = np.concatenate([paired_base, np.tile(paired_aurora, 3)]) if len(paired_aurora) > 0 else paired_base
    print(f"  Stage B pools: WB_gran={len(wb_gran_pool)} (uniq={len(np.unique(wb_gran_pool))}), PBMC={len(pbmc_pool)}, Paired-Unstained-WB={len(paired_pool)}", flush=True)

    fl_sets_all = [set(json.loads(js)) for js in tdf["fl_ids_json"].tolist()]
    swd_un = SlicedWassersteinFluidicsLoss(d_model=model.d_model, num_projections=48).to(device)
    summary: Dict[str, Any] = {}

    multi_templates_b: Dict[int, List[List[int]]] = {
        10: [[2, 4], [2, 3], [2, 3, 4]],
        11: [[0, 2, 6], [0, 2, 4], [0, 1, 2]],
    }

    for eid in expert_list:
        spec = SPECIALIST_SPECS_R2[eid]
        m_ids = spec["marker_ids"]
        wb_frac = float(spec["wb_frac"])
        n_steps = max(80, int(round(spec["steps"] * steps_scale)))

        if m_ids:
            req_s = set(m_ids)
            has_req = np.array([req_s.issubset(s) for s in fl_sets_all], dtype=bool)
            wb_e = wb_gran_pool[has_req[wb_gran_pool]]
            pbmc_e = pbmc_pool[has_req[pbmc_pool]]
            if len(wb_e) < 8:
                wb_e = np.where(has_req)[0]
            if len(pbmc_e) < 8:
                pbmc_e = np.where(has_req)[0]
        else:
            wb_e, pbmc_e = wb_gran_pool, pbmc_pool

        train_mods = [
            model.expert_cell_lora[eid],
            model.expert_ctx_lora[eid],
            model.expert_global_gate[eid],
            model.expert_heads[eid],
        ]
        if eid == 0:
            train_mods.extend([model.e0_specimen_head, model.e0_tube_cond, model.e0_spec_t2_bias, model.e0_spec_5p_bias])
        if eid == 2:
            train_mods.extend([model.e2_2ch_cell_lora, model.e2_2ch_ctx_lora, model.e2_2ch_global_gate, model.e2_2ch_heads])

        if init_from_nat and nat_hb12_sd is not None:
            model.expert_heads[eid].load_state_dict(nat_hb12_sd, strict=True)
            if eid == 2:
                model.e2_2ch_heads.load_state_dict(nat_hb12_sd, strict=True)

        if eid == 0:
            with torch.no_grad():
                if float(model.expert_global_gate[0].bias.mean().item()) < -1.0:
                    model.expert_global_gate[0].bias.fill_(0.5)
                    model.expert_global_gate[0].weight.mul_(0.1)

        for m in train_mods:
            for p in m.parameters():
                p.requires_grad = True
        model.expert_heads[eid].couple_t5_logit.requires_grad = False
        if eid == 2:
            model.e2_2ch_heads.couple_t5_logit.requires_grad = False

        if eid == 0:
            base_mods = [model.expert_cell_lora[0], model.expert_ctx_lora[0], model.expert_global_gate[0], model.expert_heads[0]]
            cond_mods = [model.e0_specimen_head, model.e0_tube_cond]
            bias_mods = [model.e0_spec_t2_bias, model.e0_spec_5p_bias]
            opt_e = torch.optim.AdamW([
                {"params": [p for m in base_mods for p in m.parameters() if p.requires_grad], "lr": 3.5e-4, "weight_decay": 1e-4},
                {"params": [p for m in cond_mods for p in m.parameters() if p.requires_grad], "lr": 1.5e-3, "weight_decay": 1e-4},
                {"params": [p for m in bias_mods for p in m.parameters() if p.requires_grad], "lr": 6.0e-2, "weight_decay": 0.0},
            ])
        else:
            opt_e = torch.optim.AdamW([p for m in train_mods for p in m.parameters() if p.requires_grad], lr=5.5e-4, weight_decay=1e-4)
        sch_e = torch.optim.lr_scheduler.CosineAnnealingLR(opt_e, T_max=n_steps, eta_min=2.0e-5)
        t_e = time.time()
        last_loss = 0.0

        def _make_stage_b_tasks(b_sz_loc: int = 6) -> Tuple[List[Tuple[int, int, int, bool, float, str]], int]:
            n_wb = max(1, int(round(wb_frac * b_sz_loc)))
            n_pb = b_sz_loc - n_wb
            chosen = np.concatenate([
                rng.choice(wb_e, size=n_wb, replace=(len(wb_e) < n_wb)),
                rng.choice(pbmc_e, size=n_pb, replace=(len(pbmc_e) < n_pb)),
            ])
            hp_bi = -1
            if eid == 0 and len(paired_pool) > 0 and float(rng.random()) < 0.55:
                chosen[0] = int(rng.choice(paired_pool))
                hp_bi = 0
            seeds_b = rng.integers(0, 2**31 - 1, size=len(chosen)).tolist()
            tasks_b = []
            for bi, (ti, sd_i) in enumerate(zip(chosen.tolist(), seeds_b)):
                do_d = (eid in (0, 3)) and (bi != hp_bi)
                d_mode_b = "stage_b_e0_mix" if eid == 0 else "stage_b_wb_only"
                tasks_b.append((int(ti), 1536, int(sd_i), do_d, 0.24 if do_d else 0.0, d_mode_b))
            return tasks_b, hp_bi

        next_tasks, next_hp_bi = _make_stage_b_tasks(6)
        pending_res = mp_pool.map_async(_fork_sample_tube_worker, next_tasks) if mp_pool is not None else None

        for st in range(1, n_steps + 1):
            b_sz = 6
            has_pair_bi = next_hp_bi
            items = pending_res.get() if pending_res is not None else [_fork_sample_tube_worker(t) for t in next_tasks]
            if st < n_steps:
                next_tasks, next_hp_bi = _make_stage_b_tasks(6)
                pending_res = mp_pool.map_async(_fork_sample_tube_worker, next_tasks) if mp_pool is not None else None
            else:
                pending_res = None

            sc = torch.from_numpy(np.stack([x["scatter_18d"] for x in items])).to(device)
            ob = torch.from_numpy(np.stack([x["scatter_obs_mask"] for x in items])).to(device)
            am = torch.from_numpy(np.stack([x["attention_mask"] for x in items])).to(device)
            lb = torch.from_numpy(np.stack([x["labels"] for x in items])).to(device)
            el = torch.from_numpy(np.stack([x["elig"] for x in items])).to(device)
            fv_full_raw = np.stack([x["fl_vals"] for x in items])
            fi_full_raw = np.stack([x["fl_ids"] for x in items])
            act_c = np.where((fi_full_raw < PAD_TOKEN_ID_V12).any(axis=0))[0]
            kt = max(1, int(act_c.max()) + 1) if len(act_c) > 0 else 1
            fv_full = torch.from_numpy(fv_full_raw[:, :, :kt, :]).to(device)
            fi_full = torch.from_numpy(fi_full_raw[:, :kt]).to(device)

            use_m_ids = m_ids
            if eid in multi_templates_b:
                use_m_ids = multi_templates_b[eid][st % len(multi_templates_b[eid])]

            if use_m_ids:
                k_sp = len(use_m_ids)
                fv_st = torch.zeros((b_sz, sc.shape[1], k_sp, 5), dtype=torch.float32, device=device)
                fi_st = torch.full((b_sz, k_sp), PAD_TOKEN_ID_V12, dtype=torch.long, device=device)
                for bi in range(b_sz):
                    row_l = fi_full[bi].tolist()
                    for j_sp, req_m in enumerate(use_m_ids):
                        if req_m in row_l:
                            src_j = row_l.index(req_m)
                            fi_st[bi, j_sp] = req_m
                            fv_st[bi, :, j_sp, :] = fv_full[bi, :, src_j, :]
            else:
                fv_st, fi_st = None, None

            ob_st = ob.clone()
            for bi in range(b_sz):
                rs_b = float(rng.random())
                if rs_b < 0.25:
                    m2 = torch.zeros(18, dtype=torch.bool, device=device); m2[OBS_2CH_INDICES] = True
                    ob_st[bi] = m2.to(ob_st.dtype)
                elif rs_b < 0.50:
                    ob_st[bi, DROP_NO_SSCH_INDICES] = 0
                elif rs_b < 0.60:
                    ob_st[bi, DROP_4CH_INDICES] = 0

            model.eval()
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                t_out = model(sc, fv_full, fi_full, scatter_obs_mask=ob, attention_mask=am, force_expert_id=12)

            for m in train_mods:
                m.train()
            opt_e.zero_grad(set_to_none=True)
            if eid == 0:
                t2_cls_w = None
                kd_w = 0.15
            elif eid == 3:
                t2_cls_w = torch.tensor([1.0, 3.0, 2.0], dtype=torch.float32, device=device)
                kd_w = 0.25
            else:
                t2_cls_w = None
                kd_w = 0.42

            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                s_out = model(sc, fv_st, fi_st, scatter_obs_mask=ob_st, attention_mask=am, force_expert_id=eid)
                loss_e = sc.sum() * 0.0
                tau_kd = 2.0
                for hk, col_i, w_h in [("tier1", 0, 0.8), ("tier2", 1, 2.2), ("tier2_5part", 2, 1.5), ("tier3_merged", 3, 1.2), ("tier3", 4, 1.2)]:
                    s_lg = s_out[hk].float()
                    t_lg = t_out[hk].float().detach()
                    vm_c = am.bool()
                    if bool(vm_c.any()):
                        kd = F.kl_div(
                            F.log_softmax(s_lg[vm_c] / tau_kd, dim=-1),
                            F.softmax(t_lg[vm_c] / tau_kd, dim=-1),
                            reduction="batchmean",
                        ) * (tau_kd * tau_kd)
                        loss_e = loss_e + kd_w * w_h * kd
                    v_gt = el[:, :, col_i] & (lb[:, :, col_i] >= 0) & (lb[:, :, col_i] < V12_HEAD_SIZES[hk])
                    if bool(v_gt.any()):
                        cw_use = t2_cls_w if hk == "tier2" else None
                        loss_e = loss_e + 1.00 * w_h * F.cross_entropy(
                            s_lg[v_gt], lb[:, :, col_i][v_gt].long(), weight=cw_use, label_smoothing=0.004
                        )

                if eid == 0:
                    sp_b = torch.tensor([x["specimen_label"] for x in items], dtype=torch.long, device=device)
                    sp_v = (sp_b == 0) | (sp_b == 1)
                    if bool(sp_v.any()):
                        loss_e = loss_e + 1.25 * F.cross_entropy(s_out["specimen_logits"][sp_v].float(), sp_b[sp_v])
                    is_pbmc_tube = (sp_b == 1)
                    if bool(is_pbmc_tube.any()):
                        p2_pb = F.softmax(s_out["tier2"][is_pbmc_tube].float(), dim=-1)
                        am_pb = am[is_pbmc_tube].bool()
                        if bool(am_pb.any()):
                            gran_bleed = p2_pb[..., 2][am_pb].clamp(0.0, 0.999)
                            loss_e = loss_e + 4.50 * (-torch.log(1.0 - gran_bleed)).mean()
                            p5_pb = F.softmax(s_out["tier2_5part"][is_pbmc_tube].float(), dim=-1)
                            gran5_bleed = p5_pb[..., 2:].sum(dim=-1)[am_pb].clamp(0.0, 0.999)
                            loss_e = loss_e + 2.50 * (-torch.log(1.0 - gran5_bleed)).mean()

                if eid == 0 and has_pair_bi >= 0:
                    un_idx = int(items[has_pair_bi]["paired_unstained_idx"])
                    un_sc_np = ds.sample_paired_unstained_scatter(un_idx, target_n=sc.shape[1], rng=rng)
                    if un_sc_np is not None:
                        un_sc = torch.from_numpy(un_sc_np).unsqueeze(0).to(device)
                        un_ob = ob_st[has_pair_bi : has_pair_bi + 1]
                        un_out = model(un_sc, None, None, scatter_obs_mask=un_ob, force_expert_id=0)
                        z_pair = torch.cat([s_out["embeddings"][has_pair_bi : has_pair_bi + 1], un_out["embeddings"]], dim=0)
                        y_dummy = torch.zeros((2, sc.shape[1]), dtype=torch.long, device=device)
                        g_pair = torch.tensor([0, 1], dtype=torch.long, device=device)
                        loss_un_swd = swd_un(z_pair, y_dummy, g_pair)
                        p_st_m = F.softmax(s_out["tier2"][has_pair_bi].float(), dim=-1).mean(dim=0).clamp(1e-5, 1.0)
                        p_un_m = F.softmax(un_out["tier2"][0].float(), dim=-1).mean(dim=0).clamp(1e-5, 1.0)
                        loss_un_prior = F.kl_div(p_un_m.log(), p_st_m.detach(), reduction="sum") + F.kl_div(p_st_m.log(), p_un_m.detach(), reduction="sum")
                        loss_e = loss_e + 0.35 * loss_un_swd + 0.40 * loss_un_prior

            loss_e.backward()
            torch.nn.utils.clip_grad_norm_([p for m in train_mods for p in m.parameters() if p.requires_grad], 1.5)
            opt_e.step()
            sch_e.step()
            last_loss = float(loss_e.item())

        for m in train_mods:
            for p in m.parameters():
                p.requires_grad = False
        print(f"  [Stage B e={eid:2d} ({spec['name']:14s})] steps={n_steps} loss={last_loss:.4f} ({time.time()-t_e:.1f}s)", flush=True)
        summary[f"e{eid}"] = {"name": spec["name"], "steps": n_steps, "final_loss": round(last_loss, 4)}

    sha_after = tensor_dict_sha256(frozen_params)
    assert sha_before == sha_after, "ZERO-INTERFERENCE VIOLATION: Trunk/e=12 weights mutated during Stage B!"
    print(f"  [PASS] Stage B Zero-Interference SHA-256 verified ({sha_after[:16]}...)", flush=True)
    for p in model.parameters():
        p.requires_grad = True
    return summary


def main() -> None:
    global _FORK_DS
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", type=str, required=True, help="Checkpoint tag under --out-dir (default: artifacts/checkpoints/)")
    ap.add_argument("--from-scratch", action="store_true", help="Train completely from scratch (Stage A0+A1+A2+B)")
    ap.add_argument("--warmstart-ckpt", type=str, default=str(V12_CKPT_PATH))
    ap.add_argument("--ssl-steps", type=int, default=400)
    ap.add_argument("--a1-steps", type=int, default=700)
    ap.add_argument("--a2-steps", type=int, default=800)
    ap.add_argument("--batch-tubes", type=int, default=8)
    ap.add_argument("--lr-a1", type=float, default=2.2e-4)
    ap.add_argument("--exclusion-weight", type=float, default=0.35)
    ap.add_argument("--distractor-prob", type=float, default=0.40)
    ap.add_argument("--dirichlet-prob", type=float, default=0.25)
    ap.add_argument("--experts", type=str, default="all", help="Comma-separated Stage B experts (e.g. '0,3' or 'all')")
    ap.add_argument("--polish-e0-pbmc-steps", type=int, default=0, help="Train ONLY e0_pbmc_heads on PBMC tubes (trunk, e=1..12, WB e=0 100%% frozen)")
    ap.add_argument("--polish-e12-specimen-steps", type=int, default=0, help="Recalibrate ONLY e=1..12 specimen_head on natural corpus WB/PBMC prior (all cell heads 100%% frozen)")
    ap.add_argument("--stage-b-scale", type=float, default=1.0)
    ap.add_argument("--num-workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--extra-addon-dirs", type=str, default="", help="Comma-separated extra addon mmap dirs (e.g. artifacts/v12_r3/data/mmap_r3_immport)")
    ap.add_argument("--extra-unstained-npzs", type=str, default="", help="Comma-separated extra paired unstained .npz files")
    ap.add_argument("--extra-val-parquet", type=str, default="", help="Optional extra Val parquet (e.g. artifacts/v12_r3/data/val_r3_immport.parquet)")
    ap.add_argument("--out-dir", type=str, default=str(R3_CKPT_DIR), help="Output checkpoint directory (default: artifacts/checkpoints)")
    ap.add_argument("--ckpt-prefix", type=str, default="leonore_v12_r3", help="Checkpoint filename prefix (default: leonore_v12_r3)")
    args = ap.parse_args()

    t_start = time.time()
    out_ckpt_dir = Path(args.out_dir)
    out_ckpt_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    extra_addons = [Path(p.strip()) for p in args.extra_addon_dirs.split(",") if p.strip()]
    extra_unsts = [Path(p.strip()) for p in args.extra_unstained_npzs.split(",") if p.strip()]

    print(f"=== Leonore {args.ckpt_prefix} Training ({args.tag}) | from_scratch={args.from_scratch} | workers={args.num_workers} ===", flush=True)
    ds = V12R2CompositeMmapDataset(
        base_mmap_dir=V12_MMAP_DIR,
        addon_mmap_dir=R2_ADDON_DIR,
        addon_mmap_dirs=extra_addons,
        paired_unstained_npz=R2_UNSTAINED_NPZ,
        paired_unstained_npzs=extra_unsts,
        context_cells=1536,
        seed=args.seed,
        return_arcsinh=True,
        use_r2_norm=True,
    )
    print(f"  Composite dataset: {len(ds)} tubes (base={ds.n_base}, addons={len(ds)-ds.n_base}, spectral={int(ds.is_spectral.sum())}, WB={int((ds.spec_labels==0).sum())}, unstained_pool={len(ds.unstained_scatters)})", flush=True)
    _FORK_DS = ds
    mp_pool = mp.get_context("fork").Pool(processes=max(1, int(args.num_workers))) if args.num_workers > 0 else None

    try:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
        torch.manual_seed(args.seed)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(args.seed)

        val_tubes = parquet_to_v12_whole_tubes(R1_DATA_DIR / "v12_highplex_val_r1.parquet", use_r2_norm=True)
        n_val_r1 = len(val_tubes)
        if args.extra_val_parquet and Path(args.extra_val_parquet).is_file():
            extra_val = parquet_to_v12_whole_tubes(Path(args.extra_val_parquet), use_r2_norm=True)
            val_tubes = val_tubes + extra_val
        val_ref_tubes = parquet_to_v12_whole_tubes(R1_DATA_DIR / "refv4_model_selection_r1.parquet", use_r2_norm=True)
        print(f"  Loaded Val ({n_val_r1} r1 + {len(val_tubes)-n_val_r1} extra = {len(val_tubes)} highplex tubes, {len(val_ref_tubes)} ref tubes) with 5D r2 norm on {device}.", flush=True)

        model = LeonoreV12R2().to(device)
        if not args.from_scratch:
            ws_p = Path(args.warmstart_ckpt)
            ckpt = torch.load(ws_p, map_location="cpu", weights_only=False)
            sd = ckpt.get("model_state_dict", ckpt.get("model_state", ckpt))
            if str(ckpt.get("arch_version", "")).startswith("v12_r2") if isinstance(ckpt, dict) else False:
                miss, unexp = model.load_state_dict(sd, strict=False)
                if miss and any(k.startswith("e0_specimen_head.") for k in miss):
                    model.e0_specimen_head.load_state_dict(model.specimen_head.state_dict())
                print(f"  Resumed v12_r2 checkpoint: {ws_p.name} (new_r2_keys={len(miss)}, unexp={len(unexp)})", flush=True)
            else:
                ws_info = model.load_warmstart_from_v12(sd)
                print(f"  Warm-started LeonoreV12R2 from {ws_p.name}: {ws_info}", flush=True)

        lp_tables = build_v12_log_priors(device)
        swd_fn = SlicedWassersteinFluidicsLoss(d_model=model.d_model, num_projections=48).to(device)

        tdf = ds.tube_df
        wb_gran_idx, wb_rare_idx = _build_clean_wb_pools(tdf)
        split_orig_a1 = tdf["split_origin"].astype(str).to_numpy() if "split_origin" in tdf.columns else np.full(len(tdf), "")
        spec_gold_idx = np.where(
            tdf["is_spectral"].to_numpy(dtype=bool)
            | tdf["is_gold_tube"].to_numpy(dtype=bool)
            | (tdf["is_addon"].to_numpy(dtype=bool) & (split_orig_a1 != "r3_immport_train"))
            | ((split_orig_a1 == "r3_immport_train") & (tdf["n_active_markers"].to_numpy() >= 15))
        )[0]
        hp_idx = np.where(tdf["has_t5"].to_numpy(dtype=bool) | tdf["has_t4"].to_numpy(dtype=bool) | (tdf["n_active_markers"].to_numpy() >= 10))[0]
        all_idx = np.arange(len(ds))
        print(f"  Clean Pools: wb_gran={len(wb_gran_idx)}, wb_rare={len(wb_rare_idx)}, spec_gold_addon={len(spec_gold_idx)}, hp={len(hp_idx)}, all={len(all_idx)}", flush=True)

        def _make_r2_tasks(b_sz: int, n_cells: int = 1536, apply_dirichlet: bool = True) -> List[Tuple[int, int, int, bool, float, str]]:
            n_wb = max(2, int(round(0.30 * b_sz)))
            n_sg = max(2, int(round(0.25 * b_sz)))
            n_hp = max(1, int(round(0.25 * b_sz)))
            n_al = max(1, b_sz - n_wb - n_sg - n_hp)
            chosen = np.concatenate([
                rng.choice(wb_rare_idx, size=n_wb, replace=(len(wb_rare_idx) < n_wb)),
                rng.choice(spec_gold_idx, size=n_sg, replace=(len(spec_gold_idx) < n_sg)),
                rng.choice(hp_idx, size=n_hp, replace=(len(hp_idx) < n_hp)),
                rng.choice(all_idx, size=n_al, replace=False),
            ])
            seeds = rng.integers(0, 2**31 - 1, size=len(chosen)).tolist()
            return [(int(ti), n_cells, int(sd_i), apply_dirichlet, float(args.dirichlet_prob), "stage_a1") for ti, sd_i in zip(chosen.tolist(), seeds)]

        if args.from_scratch and args.ssl_steps > 0:
            print(f"\n=== STAGE A0: From-Scratch Optical SSL + Fluidics SWD Warmup ({args.ssl_steps} steps) ===", flush=True)
            opt_a0 = torch.optim.AdamW(model.parameters(), lr=4.0e-4, weight_decay=1e-4)
            t_a0 = time.time()
            next_t0 = _make_r2_tasks(args.batch_tubes, 1536, apply_dirichlet=False)
            pend0 = mp_pool.map_async(_fork_sample_tube_worker, next_t0) if mp_pool is not None else None
            for st0 in range(1, args.ssl_steps + 1):
                for pg in opt_a0.param_groups:
                    pg["lr"] = 4.0e-4 * min(1.0, st0 / 80.0)
                model.train()
                items = pend0.get() if pend0 is not None else [_fork_sample_tube_worker(t) for t in next_t0]
                if st0 < args.ssl_steps:
                    next_t0 = _make_r2_tasks(args.batch_tubes, 1536, apply_dirichlet=False)
                    pend0 = mp_pool.map_async(_fork_sample_tube_worker, next_t0) if mp_pool is not None else None
                else:
                    pend0 = None

                sc = torch.from_numpy(np.stack([x["scatter_18d"] for x in items])).to(device)
                ob = torch.from_numpy(np.stack([x["scatter_obs_mask"] for x in items])).to(device)
                fv_r = np.stack([x["fl_vals"] for x in items])
                fi_r = np.stack([x["fl_ids"] for x in items])
                ac_c = np.where((fi_r < PAD_TOKEN_ID_V12).any(axis=0))[0]
                kt = max(1, int(ac_c.max()) + 1) if len(ac_c) > 0 else 1
                fv = torch.from_numpy(fv_r[:, :, :kt, :]).to(device)
                fi = torch.from_numpy(fi_r[:, :kt]).to(device)
                am = torch.from_numpy(np.stack([x["attention_mask"] for x in items])).to(device)
                lb = torch.from_numpy(np.stack([x["labels"] for x in items])).to(device)
                el = torch.from_numpy(np.stack([x["elig"] for x in items])).to(device)
                gd = torch.from_numpy(np.stack([x["is_gold"] for x in items])).to(device)
                sp = torch.tensor([x["specimen_label"] for x in items], dtype=torch.long, device=device)
                fg = torch.tensor([x["fluidics_group"] for x in items], dtype=torch.long, device=device)

                fv_c, fi_c, ob_c = apply_r2_curriculum(fv, fi, ob, rng, zero_prob=0.35, distractor_prob=0.20)
                opt_a0.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                    out = model(sc, fv_c, fi_c, scatter_obs_mask=ob_c, attention_mask=am, force_expert_id=12, return_ssl_recon=True)
                    m3 = am.unsqueeze(-1) & ob.bool().unsqueeze(1)
                    loss_rec = F.smooth_l1_loss(out["ssl_scatter_recon"][m3].float(), sc[m3].float(), beta=0.25)
                    t2_swd = torch.where(el[:, :, 1], lb[:, :, 1], torch.full_like(lb[:, :, 1], -1))
                    loss_swd = swd_fn(out["embeddings"], t2_swd, fg)
                    loss_sup = sc.sum() * 0.0
                    for h_nm, col_i, w_h in [("tier1", 0, 1.0), ("tier2", 1, 1.4), ("tier2_5part", 2, 1.4), ("tier3", 4, 1.2)]:
                        lh = compute_head_loss_r2(out[h_nm], lb[:, :, col_i], el[:, :, col_i], gd, sp, lp_tables[h_nm], tau_la=0.08, focal_gamma=0.4)
                        if lh is not None:
                            loss_sup = loss_sup + w_h * lh
                    loss_a0 = 1.0 * loss_rec + 0.20 * loss_swd + loss_sup
                loss_a0.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
                opt_a0.step()
                if st0 % 100 == 0 or st0 == args.ssl_steps:
                    print(f"  [Stage A0 {st0}/{args.ssl_steps}] loss={float(loss_a0.item()):.4f} ({time.time()-t_a0:.1f}s)", flush=True)

        best_a1_score = -1.0
        if args.a1_steps > 0:
            print(f"\n=== STAGE A1: Joint R2 Trunk + Semantic/Attention Tokenizer + Split-Skip ({args.a1_steps} steps, lr={args.lr_a1}) ===", flush=True)
            opt_a1 = torch.optim.AdamW(model.parameters(), lr=args.lr_a1, weight_decay=1e-4)
            warmup_a1 = min(80, max(20, args.a1_steps // 10))
            def _lr_lambda_a1(step_i: int) -> float:
                if step_i < warmup_a1:
                    return float(step_i + 1) / float(warmup_a1)
                prog = float(step_i - warmup_a1) / float(max(1, args.a1_steps - warmup_a1))
                return 0.06 + 0.94 * 0.5 * (1.0 + float(np.cos(np.pi * min(1.0, prog))))
            sch_a1 = torch.optim.lr_scheduler.LambdaLR(opt_a1, lr_lambda=_lr_lambda_a1)

            ema_model = copy.deepcopy(model).to(device)
            ema_model.eval()
            ema_decay = 0.990 if args.a1_steps <= 900 else 0.995
            best_a1_state = copy.deepcopy(model.state_dict())
            t_a1 = time.time()

            rare_5p_boost = {2: 1.5, 3: 4.0, 4: 5.5}
            rare_t3_boost = {3: 1.6, 5: 1.8}
            rare_t4_boost = {1: 1.6, 7: 2.4, 13: 2.6, 14: 2.6, 15: 1.8, 16: 4.0, 17: 5.5, 10: 1.5, 11: 2.0}

            eval_every = max(250, args.a1_steps // 5)
            next_t1 = _make_r2_tasks(args.batch_tubes, 1536, apply_dirichlet=True)
            pend1 = mp_pool.map_async(_fork_sample_tube_worker, next_t1) if mp_pool is not None else None

            for st1 in range(1, args.a1_steps + 1):
                model.train()
                items = pend1.get() if pend1 is not None else [_fork_sample_tube_worker(t) for t in next_t1]
                if st1 < args.a1_steps:
                    next_t1 = _make_r2_tasks(args.batch_tubes, 1536, apply_dirichlet=True)
                    pend1 = mp_pool.map_async(_fork_sample_tube_worker, next_t1) if mp_pool is not None else None
                else:
                    pend1 = None

                sc = torch.from_numpy(np.stack([x["scatter_18d"] for x in items])).to(device)
                ob = torch.from_numpy(np.stack([x["scatter_obs_mask"] for x in items])).to(device)
                fv_r = np.stack([x["fl_vals"] for x in items])
                fi_r = np.stack([x["fl_ids"] for x in items])
                ac_c = np.where((fi_r < PAD_TOKEN_ID_V12).any(axis=0))[0]
                kt = max(1, int(ac_c.max()) + 1) if len(ac_c) > 0 else 1
                fv = torch.from_numpy(fv_r[:, :, :kt, :]).to(device)
                fi = torch.from_numpy(fi_r[:, :kt]).to(device)
                am = torch.from_numpy(np.stack([x["attention_mask"] for x in items])).to(device)
                lb = torch.from_numpy(np.stack([x["labels"] for x in items])).to(device)
                el = torch.from_numpy(np.stack([x["elig"] for x in items])).to(device)
                gd = torch.from_numpy(np.stack([x["is_gold"] for x in items])).to(device)
                sp = torch.tensor([x["specimen_label"] for x in items], dtype=torch.long, device=device)
                fg = torch.tensor([x["fluidics_group"] for x in items], dtype=torch.long, device=device)

                fv_c, fi_c, ob_c = apply_r2_curriculum(
                    fv, fi, ob, rng, zero_prob=0.05, distractor_prob=args.distractor_prob, spectral_jitter_prob=0.25
                )

                opt_a1.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                    out = model(sc, fv_c, fi_c, scatter_obs_mask=ob_c, attention_mask=am, force_expert_id=12, return_ssl_recon=True)
                    loss_tot = sc.sum() * 0.0
                    head_specs = [
                        ("tier1",          0, 0.04, 1.0, False, None),
                        ("tier2",          1, 0.06, 1.4, False, None),
                        ("tier2_5part",    2, 0.10, 2.2, False, rare_5p_boost),
                        ("tier3_merged",   3, 0.06, 1.1, False, None),
                        ("tier3",          4, 0.07, 1.8, False, rare_t3_boost),
                        ("tier4_extended", 5, 0.09, 2.3, True,  rare_t4_boost),
                        ("tier5_granular", 6, 0.10, 2.2, True,  None),
                    ]
                    for h_nm, col_i, tau_v, w_h, is_lp, r_bst in head_specs:
                        lh = compute_head_loss_r2(
                            out[h_nm], lb[:, :, col_i], el[:, :, col_i], gd, sp, lp_tables[h_nm],
                            tau_la=tau_v, focal_gamma=0.65, label_smoothing=0.005, is_log_prob_head=is_lp,
                            rare_class_boost=r_bst,
                        )
                        if lh is not None:
                            loss_tot = loss_tot + w_h * lh

                    loss_excl = compute_marker_exclusion_loss_r2(out["tier3"], out["tier2_5part"], out["tier2"], fv_c, fi_c, am)
                    loss_tot = loss_tot + args.exclusion_weight * loss_excl

                    sp_v = (sp == 0) | (sp == 1)
                    if bool(sp_v.any()):
                        loss_tot = loss_tot + 0.35 * F.cross_entropy(out["specimen_logits"][sp_v].float(), sp[sp_v])
                    t2_swd = torch.where(el[:, :, 1], lb[:, :, 1], torch.full_like(lb[:, :, 1], -1))
                    loss_tot = loss_tot + 0.22 * swd_fn(out["embeddings"], t2_swd, fg)
                    obs_m3 = am.unsqueeze(-1) & ob.bool().unsqueeze(1)
                    if bool(obs_m3.any()):
                        loss_tot = loss_tot + 0.10 * F.smooth_l1_loss(out["ssl_scatter_recon"][obs_m3].float(), sc[obs_m3].float(), beta=0.25)
                    loss_tot = loss_tot + 0.04 * (model.expert_heads[12].ext_gate_coarse ** 2)

                loss_tot.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
                opt_a1.step()
                sch_a1.step()

                with torch.no_grad():
                    for p_ema, p_cur in zip(ema_model.parameters(), model.parameters()):
                        p_ema.data.mul_(ema_decay).add_(p_cur.data, alpha=(1.0 - ema_decay))

                if st1 % eval_every == 0 or st1 == args.a1_steps:
                    vm = evaluate_r2_val_tubes(ema_model, val_tubes, device, force_expert_id=12)
                    sc_val = (
                        0.22 * vm.get("tier3_acc", 0.0)
                        + 0.20 * vm.get("tier2_5part_macro_f1", 0.0)
                        + 0.30 * (0.65 * vm.get("tier4_extended_acc", 0.0) + 0.35 * vm.get("tier4_extended_macro_f1", 0.0))
                        + 0.28 * (0.65 * vm.get("tier5_granular_acc", 0.0) + 0.35 * vm.get("tier5_granular_macro_f1", 0.0))
                    )
                    print(
                        f"  [Stage A1 {st1}/{args.a1_steps}] loss={float(loss_tot.item()):.4f} excl={float(loss_excl.item()):.4f} | "
                        f"Val T3={vm.get('tier3_acc',0):.4f}(F1={vm.get('tier3_macro_f1',0):.4f}) "
                        f"5P_F1={vm.get('tier2_5part_macro_f1',0):.4f} "
                        f"T4={vm.get('tier4_extended_acc',0):.4f}(F1={vm.get('tier4_extended_macro_f1',0):.4f}) "
                        f"T5={vm.get('tier5_granular_acc',0):.4f}(F1={vm.get('tier5_granular_macro_f1',0):.4f}) "
                        f"({time.time()-t_a1:.1f}s)",
                        flush=True,
                    )
                    if sc_val > best_a1_score:
                        best_a1_score = sc_val
                        best_a1_state = copy.deepcopy(ema_model.state_dict())

            model.load_state_dict(best_a1_state)
        else:
            print("\n=== Skipping Stage A1 (--a1-steps 0; polishing Stage A2/B on frozen trunk) ===", flush=True)

        if args.a2_steps > 0:
            nat_hb12_sd, a2_info = polish_stage_a2_r2(
                model, ds, val_tubes, val_ref_tubes, device, steps=args.a2_steps, seed=args.seed, mp_pool=mp_pool
            )
        else:
            nat_hb12_sd, a2_info = None, {"skipped": True}
            print("\n=== Skipping Stage A2 (--a2-steps 0; keeping frozen e=12 intact!) ===", flush=True)

        if args.experts.strip().lower() == "all":
            exp_list = list(range(12))
        elif args.experts.strip().lower() in ("none", ""):
            exp_list = []
        else:
            exp_list = [int(x.strip()) for x in args.experts.split(",") if x.strip()]

        sb_info = {}
        if exp_list:
            sb_info = distill_specialists_r2(
                model, ds, exp_list, device, seed=args.seed, steps_scale=args.stage_b_scale,
                nat_hb12_sd=nat_hb12_sd, init_from_nat=bool(args.from_scratch), mp_pool=mp_pool,
            )

        if args.polish_e0_pbmc_steps > 0:
            print(f"\n=== STAGE B-PBMC: Zero-Interference e=0 PBMC Branch + Quantile Specimen Router ({args.polish_e0_pbmc_steps} steps) ===", flush=True)
            for p in model.parameters():
                p.requires_grad = False
            train_pfxs = ("e0_pbmc_heads.", "e0_specimen_head.", "e0_spec_dist_head.")
            frozen_non_pb = [p for n, p in model.named_parameters() if not any(n.startswith(x) for x in train_pfxs)]
            sha_pb_before = tensor_dict_sha256(frozen_non_pb)
            for mod_pb in (model.e0_pbmc_heads, model.e0_specimen_head, model.e0_spec_dist_head):
                for p in mod_pb.parameters():
                    p.requires_grad = True
            model.e0_pbmc_heads.couple_t5_logit.requires_grad = False

            wb_e0_pool, _ = _build_clean_wb_pools(tdf)
            pbmc_pool = np.where((tdf["specimen_label"].to_numpy() == 1) & (tdf["has_sft"].to_numpy(dtype=bool)) & (tdf["n_cells"].to_numpy() >= 512))[0]
            opt_pb = torch.optim.AdamW([
                {"params": [p for p in model.e0_pbmc_heads.parameters() if p.requires_grad], "lr": 1.0e-3, "weight_decay": 1e-4},
                {"params": [p for p in model.e0_specimen_head.parameters() if p.requires_grad], "lr": 4.0e-4, "weight_decay": 1e-3},
                {"params": [p for p in model.e0_spec_dist_head.parameters() if p.requires_grad], "lr": 1.5e-3, "weight_decay": 1e-3},
            ])
            sch_pb = torch.optim.lr_scheduler.CosineAnnealingLR(opt_pb, T_max=args.polish_e0_pbmc_steps, eta_min=2e-5)
            rng_pb = np.random.default_rng(args.seed + 777)
            t2_pb_cw = None
            t_pb = time.time()

            def _mk_pb_tasks(bs: int = 8):
                n_wb = max(2, bs // 4)
                n_pb = bs - n_wb
                ch_wb = rng_pb.choice(wb_e0_pool, size=n_wb, replace=(len(wb_e0_pool) < n_wb))
                ch_pb = rng_pb.choice(pbmc_pool, size=n_pb, replace=(len(pbmc_pool) < n_pb))
                chosen = np.concatenate([ch_wb, ch_pb])
                sds = rng_pb.integers(0, 2**31 - 1, size=bs).tolist()
                return [(int(ti), 1536, int(s), False, 0.0, "stage_b_e0_mix") for ti, s in zip(chosen.tolist(), sds)]

            nx_t = _mk_pb_tasks(8)
            pend_pb = mp_pool.map_async(_fork_sample_tube_worker, nx_t) if mp_pool is not None else None
            last_l = 0.0
            last_sp_acc = 0.0
            for st_p in range(1, args.polish_e0_pbmc_steps + 1):
                items_p = pend_pb.get() if pend_pb is not None else [_fork_sample_tube_worker(t) for t in nx_t]
                if st_p < args.polish_e0_pbmc_steps:
                    nx_t = _mk_pb_tasks(8)
                    pend_pb = mp_pool.map_async(_fork_sample_tube_worker, nx_t) if mp_pool is not None else None
                else:
                    pend_pb = None

                sc_list, am_list = [], []
                for it_p in items_p:
                    sc_i = it_p["scatter_18d"].copy()
                    am_i = it_p["attention_mask"].copy()
                    if int(it_p["specimen_label"]) == 0 and float(rng_pb.random()) < 0.55:
                        lk_m = am_i & it_p["elig"][:, 1] & (it_p["labels"][:, 1] >= 0) & (it_p["labels"][:, 1] < 3)
                        if int(lk_m.sum()) >= 256:
                            sc_i = SingleTubeMultiScaleNormalizerR2.restandardize_scatter_18d_on_mask_r2(sc_i, lk_m)
                            am_i = lk_m
                    sc_list.append(sc_i)
                    am_list.append(am_i)

                sc = torch.from_numpy(np.stack(sc_list)).to(device)
                ob = torch.from_numpy(np.stack([x["scatter_obs_mask"] for x in items_p])).to(device)
                am = torch.from_numpy(np.stack(am_list)).to(device)
                lb = torch.from_numpy(np.stack([x["labels"] for x in items_p])).to(device)
                el = torch.from_numpy(np.stack([x["elig"] for x in items_p])).to(device)
                sp_b = torch.tensor([x["specimen_label"] for x in items_p], dtype=torch.long, device=device)
                fv_r = np.stack([x["fl_vals"] for x in items_p])
                fi_r = np.stack([x["fl_ids"] for x in items_p])
                ac_c = np.where((fi_r < PAD_TOKEN_ID_V12).any(axis=0))[0]
                kt = max(1, int(ac_c.max()) + 1) if len(ac_c) > 0 else 1
                fv_full = torch.from_numpy(fv_r[:, :, :kt, :]).to(device)
                fi_full = torch.from_numpy(fi_r[:, :kt]).to(device)

                ob_st = ob.clone()
                for bi in range(len(items_p)):
                    rs_b = float(rng_pb.random())
                    if rs_b < 0.22:
                        m2 = torch.zeros(18, dtype=torch.bool, device=device); m2[OBS_2CH_INDICES] = True
                        ob_st[bi] = m2.to(ob_st.dtype)
                    elif rs_b < 0.42:
                        ob_st[bi, DROP_NO_SSCH_INDICES] = 0
                    elif rs_b < 0.62:
                        ob_st[bi, DROP_4CH_INDICES] = 0

                model.eval()
                is_pb = sp_b == 1
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                    t_out = model(sc[is_pb], fv_full[is_pb], fi_full[is_pb], scatter_obs_mask=ob[is_pb], attention_mask=am[is_pb], force_expert_id=12)

                model.e0_pbmc_heads.train()
                model.e0_specimen_head.train()
                model.e0_spec_dist_head.train()
                opt_pb.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                    e0_out = model(sc, None, None, scatter_obs_mask=ob_st, attention_mask=am, force_expert_id=0)
                    sp_lg_all = e0_out["specimen_logits"].float()
                    loss_sp = 2.5 * F.cross_entropy(sp_lg_all, sp_b)
                    last_sp_acc = float((sp_lg_all.argmax(-1) == sp_b).float().mean().item())

                    z_pb = e0_out["embeddings"][is_pb].detach()
                    ac_pb = e0_out["ant_core"][is_pb].detach()
                    ae_pb = e0_out["ant_ext"][is_pb].detach()
                    hd_pb = model.e0_pbmc_heads(z_pb, ant_core=ac_pb, ant_ext=ae_pb, apply_coupling=False, panel_id_mask_50=None)
                    loss_p = loss_sp
                    tau_kd = 2.0
                    vm_c = am[is_pb].bool()
                    el_pb = el[is_pb]
                    lb_pb = lb[is_pb]
                    for hk, col_i, w_h in [("tier1", 0, 0.8), ("tier2", 1, 2.5), ("tier2_5part", 2, 1.5), ("tier3_merged", 3, 1.2), ("tier3", 4, 1.2)]:
                        s_lg = hd_pb[hk].float()
                        t_lg = t_out[hk].float().detach()
                        if hk == "tier2":
                            t_lg = t_lg.clone()
                            t_lg[..., 2] = -20.0
                        elif hk == "tier2_5part":
                            t_lg = t_lg.clone()
                            t_lg[..., 2:] = -20.0
                        if bool(vm_c.any()):
                            kd = F.kl_div(F.log_softmax(s_lg[vm_c] / tau_kd, dim=-1), F.softmax(t_lg[vm_c] / tau_kd, dim=-1), reduction="batchmean") * (tau_kd * tau_kd)
                            loss_p = loss_p + 0.30 * w_h * kd
                        v_gt = el_pb[:, :, col_i] & (lb_pb[:, :, col_i] >= 0) & (lb_pb[:, :, col_i] < V12_HEAD_SIZES[hk])
                        if bool(v_gt.any()):
                            cw_use = t2_pb_cw if hk == "tier2" else None
                            loss_p = loss_p + 1.00 * w_h * F.cross_entropy(s_lg[v_gt], lb_pb[:, :, col_i][v_gt].long(), weight=cw_use, label_smoothing=0.002)
                    if bool(vm_c.any()):
                        p2_g = F.softmax(hd_pb["tier2"].float(), dim=-1)[..., 2][vm_c].clamp(0.0, 0.999)
                        p5_g = F.softmax(hd_pb["tier2_5part"].float(), dim=-1)[..., 2:].sum(dim=-1)[vm_c].clamp(0.0, 0.999)
                        loss_p = loss_p + 3.0 * (-torch.log(1.0 - p2_g)).mean() + 2.0 * (-torch.log(1.0 - p5_g)).mean()
                loss_p.backward()
                torch.nn.utils.clip_grad_norm_(
                    [p for m_p in (model.e0_pbmc_heads, model.e0_specimen_head, model.e0_spec_dist_head) for p in m_p.parameters() if p.requires_grad],
                    1.5,
                )
                opt_pb.step()
                sch_pb.step()
                last_l = float(loss_p.item())

            sha_pb_after = tensor_dict_sha256(frozen_non_pb)
            assert sha_pb_before == sha_pb_after, "ZERO-INTERFERENCE VIOLATION in e0_pbmc_heads / specimen router!"
            print(f"  [PASS] e0_pbmc_heads + e0_spec_dist_head trained ({args.polish_e0_pbmc_steps} steps, loss={last_l:.4f}, sp_acc={last_sp_acc*100:.1f}%, {time.time()-t_pb:.1f}s) | Frozen SHA-256 verified ({sha_pb_after[:16]}...)", flush=True)
            sb_info["e0_pbmc_heads"] = {"steps": args.polish_e0_pbmc_steps, "final_loss": round(last_l, 4), "final_sp_acc": round(last_sp_acc, 4)}
            for p in model.parameters():
                p.requires_grad = True

        if args.polish_e12_specimen_steps > 0:
            print(f"\n=== STAGE B-SPEC12: Zero-Interference e=1..12 specimen_head Recalibration ({args.polish_e12_specimen_steps} steps) ===", flush=True)
            for p in model.parameters():
                p.requires_grad = False
            frozen_non_sp12 = [p for n, p in model.named_parameters() if not (n.startswith("specimen_head.") or n.startswith("specimen_comp_head."))]
            sha_sp12_before = tensor_dict_sha256(frozen_non_sp12)
            for mod_sp in (model.specimen_head, model.specimen_comp_head):
                for p in mod_sp.parameters():
                    p.requires_grad = True

            for mod_sp in (model.specimen_head, model.specimen_comp_head):
                for mod_l in mod_sp.modules():
                    if hasattr(mod_l, "reset_parameters"):
                        mod_l.reset_parameters()

            st_arr = tdf["study_id"].astype(str).to_numpy()
            is_1655 = np.char.startswith(st_arr.astype(str), "SDY1655")
            gran_fr = tdf["n_neut"].to_numpy(dtype=np.float32) / np.maximum(1.0, tdf["n_cells"].to_numpy(dtype=np.float32))
            wb_gran_true = np.where((tdf["specimen_label"].to_numpy() == 0) & (~is_1655) & (gran_fr >= 0.10) & (tdf["n_cells"].to_numpy() >= 512))[0]
            wb_sp_pool = np.where((tdf["specimen_label"].to_numpy() == 0) & (~is_1655) & (tdf["n_cells"].to_numpy() >= 512))[0]
            pb_sp_pool = np.where(((tdf["specimen_label"].to_numpy() == 1) | (is_1655 & (gran_fr < 0.12))) & (tdf["n_cells"].to_numpy() >= 512))[0]
            print(f"  STAGE B-SPEC12 pools: WB_gran={len(wb_gran_true)} | WB_all={len(wb_sp_pool)} | PBMC={len(pb_sp_pool)}", flush=True)
            opt_sp12 = torch.optim.AdamW([
                {"params": list(model.specimen_head.parameters()), "lr": 3.5e-4, "weight_decay": 5e-2},
                {"params": list(model.specimen_comp_head.parameters()), "lr": 5.0e-3, "weight_decay": 1e-3},
            ])
            sch_sp12 = torch.optim.lr_scheduler.CosineAnnealingLR(opt_sp12, T_max=args.polish_e12_specimen_steps, eta_min=2e-5)
            rng_sp = np.random.default_rng(args.seed + 909)
            t_sp12 = time.time()

            def _mk_sp12_tasks(bs: int = 10):
                ch_wbg = rng_sp.choice(wb_gran_true, size=1, replace=False)
                ch_wba = rng_sp.choice(wb_sp_pool, size=1, replace=False)
                ch_pb = rng_sp.choice(pb_sp_pool, size=bs - 2, replace=(len(pb_sp_pool) < bs - 2))
                chosen = np.concatenate([ch_wbg, ch_wba, ch_pb])
                sds = rng_sp.integers(0, 2**31 - 1, size=bs).tolist()
                return [(int(ti), 1536, int(s), False, 0.0, "stage_a1") for ti, s in zip(chosen.tolist(), sds)]

            nx_s = _mk_sp12_tasks(10)
            pend_s = mp_pool.map_async(_fork_sample_tube_worker, nx_s) if mp_pool is not None else None
            last_sp_l, last_sp_a = 0.0, 0.0
            for st_s in range(1, args.polish_e12_specimen_steps + 1):
                items_s = pend_s.get() if pend_s is not None else [_fork_sample_tube_worker(t) for t in nx_s]
                if st_s < args.polish_e12_specimen_steps:
                    nx_s = _mk_sp12_tasks(10)
                    pend_s = mp_pool.map_async(_fork_sample_tube_worker, nx_s) if mp_pool is not None else None
                else:
                    pend_s = None

                sc = torch.from_numpy(np.stack([x["scatter_18d"] for x in items_s])).to(device)
                ob = torch.from_numpy(np.stack([x["scatter_obs_mask"] for x in items_s])).to(device)
                am = torch.from_numpy(np.stack([x["attention_mask"] for x in items_s])).to(device)
                sp_b = torch.tensor([0, 0] + [1] * (len(items_s) - 2), dtype=torch.long, device=device)
                fv_r = np.stack([x["fl_vals"] for x in items_s])
                fi_r = np.stack([x["fl_ids"] for x in items_s])
                ac_c = np.where((fi_r < PAD_TOKEN_ID_V12).any(axis=0))[0]
                kt = max(1, int(ac_c.max()) + 1) if len(ac_c) > 0 else 1
                fv = torch.from_numpy(fv_r[:, :, :kt, :]).to(device)
                fi = torch.from_numpy(fi_r[:, :kt]).to(device)

                for bi in range(len(items_s)):
                    if float(rng_sp.random()) < 0.40:
                        act_j = torch.where(fi[bi] < PAD_TOKEN_ID_V12)[0]
                        if len(act_j) > 5:
                            k_keep = int(rng_sp.integers(4, min(len(act_j), 11)))
                            drop_j = act_j[torch.randperm(len(act_j), device=device)[k_keep:]]
                            fi[bi, drop_j] = PAD_TOKEN_ID_V12
                            fv[bi, :, drop_j, :] = 0.0

                model.eval()
                model.specimen_head.train()
                model.specimen_comp_head.train()
                opt_sp12.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                    out_s = model(sc, fv, fi, scatter_obs_mask=ob, attention_mask=am, force_expert_id=12)
                    lg_s = out_s["specimen_logits"].float()
                    p2_s = F.softmax(out_s["tier2"].float(), dim=-1)
                    p5_s = F.softmax(out_s["tier2_5part"].float(), dim=-1)
                    am_f = am.float().unsqueeze(-1)
                    den_s = am_f.sum(dim=1).clamp(min=1.0)
                    c8_s = torch.cat([(p2_s * am_f).sum(dim=1) / den_s, (p5_s * am_f).sum(dim=1) / den_s], dim=-1)
                    lg_comp_s = model.specimen_comp_head(c8_s.to(next(model.specimen_comp_head.parameters()).dtype)).float()
                    lg_ctx_s = lg_s - lg_comp_s
                    comp_idx = torch.tensor([0] + list(range(2, len(items_s))), dtype=torch.long, device=device)
                    loss_s = (
                        1.00 * F.cross_entropy(lg_ctx_s, sp_b, label_smoothing=0.05)
                        + 1.50 * F.cross_entropy(lg_comp_s[comp_idx], sp_b[comp_idx])
                        + 0.35 * F.cross_entropy(lg_s, sp_b)
                    )
                    last_sp_a = float((lg_s.argmax(-1) == sp_b).float().mean().item())
                loss_s.backward()
                torch.nn.utils.clip_grad_norm_(
                    list(model.specimen_head.parameters()) + list(model.specimen_comp_head.parameters()), 1.5
                )
                opt_sp12.step()
                sch_sp12.step()
                last_sp_l = float(loss_s.item())

            sha_sp12_after = tensor_dict_sha256(frozen_non_sp12)
            assert sha_sp12_before == sha_sp12_after, "ZERO-INTERFERENCE VIOLATION in specimen_head recalibration!"
            print(f"  [PASS] e=1..12 specimen_head recalibrated ({args.polish_e12_specimen_steps} steps, loss={last_sp_l:.4f}, acc={last_sp_a*100:.1f}%, {time.time()-t_sp12:.1f}s) | Frozen SHA-256 verified ({sha_sp12_after[:16]}...)", flush=True)
            sb_info["e12_specimen_head"] = {"steps": args.polish_e12_specimen_steps, "final_loss": round(last_sp_l, 4), "final_acc": round(last_sp_a, 4)}
            for p in model.parameters():
                p.requires_grad = True

        ckpt_out = out_ckpt_dir / f"{args.ckpt_prefix}_{args.tag}.pt"
        payload = {
            "arch_version": "v12_r2",
            "generation": "v12_r3" if "r3" in args.ckpt_prefix else "v12_r2",
            "tag": args.tag,
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "elapsed_sec": round(time.time() - t_start, 1),
            "from_scratch": bool(args.from_scratch),
            "model_config": {},
            "train_args": vars(args),
            "stage_a1_best_val_score": round(best_a1_score, 4),
            "stage_a2_info": a2_info,
            "stage_b_info": sb_info,
            "model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        }
        torch.save(payload, ckpt_out)
        print(f"\n[PASS] Saved Leonore v12_r2 checkpoint -> {ckpt_out} (total {payload['elapsed_sec']}s)", flush=True)
    finally:
        if mp_pool is not None:
            mp_pool.close()
            mp_pool.join()


if __name__ == "__main__":
    main()
