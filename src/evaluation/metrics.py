from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, f1_score
import torch
import torch.nn.functional as F

from src.data.tube_loader import translate_v11_mid_to_v12
from src.inference.mondrian_conformal import (
    CELL_HEAD_NAMES_V12,
    MultiTierBalancedTemperatureScalerV12,
    V12_HEAD_SIZES,
)
from src.models.set_transformer import LeonoreV12, _rollup_t3_to_t3m_logits
from src.preprocessing.fcs_extractor import FEATURE_NAMES_18D
from src.preprocessing.marker_ontology import (
    CANONICAL_9_MARKERS,
    K_MAX_V12,
    KEY_TO_ANTIGEN_ID_V12,
    NUM_V12_EXPERTS,
    PAD_TOKEN_ID_V12,
    compute_panel_identifiability_mask_v12,
    compute_tier4_identifiability_mask_v12,
    rollup_tier4_unidentifiable_logsumexp,
    rollup_unidentifiable_siblings_logsumexp,
)
from src.preprocessing.multiscale_normalizer import SingleTubeMultiScaleNormalizerV12
from src.preprocessing.flowjo_gating import uint32_to_scatter_mask

PROJECT_ROOT = Path(os.environ.get("LEONORE_ROOT", Path(__file__).resolve().parents[2])).resolve()
V12_CKPT_DIR = PROJECT_ROOT / "artifacts" / "checkpoints"
V12_R1_CKPT_DIR = PROJECT_ROOT / "artifacts" / "checkpoints"

PANEL_REGIMES_13: List[Dict[str, Any]] = [
    {"regime_id": "zero_scatter",   "display": "0-Dye Scatter",    "marker_ids": [],        "force_zero": True,  "primary_tier": "tier2_lineage", "head_key": "tier2",        "expert_idx": 0},
    {"regime_id": "1fl_viab",       "display": "+Viability",       "marker_ids": [1],       "force_zero": False, "primary_tier": "tier1_qc",      "head_key": "tier1",        "expert_idx": 4},
    {"regime_id": "1fl_cd45",       "display": "+CD45",            "marker_ids": [0],       "force_zero": False, "primary_tier": "tier2_lineage", "head_key": "tier2",        "expert_idx": 3},
    {"regime_id": "1fl_cd14",       "display": "+CD14",            "marker_ids": [5],       "force_zero": False, "primary_tier": "tier2_lineage", "head_key": "tier2",        "expert_idx": 5},
    {"regime_id": "1fl_hladr",      "display": "+HLA-DR",          "marker_ids": [8],       "force_zero": False, "primary_tier": "tier2_lineage", "head_key": "tier2",        "expert_idx": 7},
    {"regime_id": "1fl_cd19",       "display": "+CD19",            "marker_ids": [6],       "force_zero": False, "primary_tier": "tier3_merged",  "head_key": "tier3_merged", "expert_idx": 2},
    {"regime_id": "1fl_cd3",        "display": "+CD3",             "marker_ids": [2],       "force_zero": False, "primary_tier": "tier3_merged",  "head_key": "tier3_merged", "expert_idx": 1},
    {"regime_id": "1fl_cd56",       "display": "+CD56",            "marker_ids": [7],       "force_zero": False, "primary_tier": "tier3_merged",  "head_key": "tier3_merged", "expert_idx": 6},
    {"regime_id": "1fl_cd8",        "display": "+CD8",             "marker_ids": [4],       "force_zero": False, "primary_tier": "tier3_fine",    "head_key": "tier3",        "expert_idx": 8},
    {"regime_id": "2fl_viab_cd45",  "display": "+Viab +CD45",      "marker_ids": [0, 1],    "force_zero": False, "primary_tier": "tier2_lineage", "head_key": "tier2",        "expert_idx": 9},
    {"regime_id": "2fl_cd3_cd8",    "display": "+CD3 +CD8",        "marker_ids": [2, 4],    "force_zero": False, "primary_tier": "tier3_fine",    "head_key": "tier3",        "expert_idx": 10},
    {"regime_id": "3fl_oligoplex",  "display": "+CD45 +CD3 +CD19", "marker_ids": [0, 2, 6], "force_zero": False, "primary_tier": "tier3_fine",    "head_key": "tier3",        "expert_idx": 11},
    {"regime_id": "universal_full", "display": "Universal (4-48)", "marker_ids": None,      "force_zero": False, "primary_tier": "tier3_merged",  "head_key": "tier3_merged", "expert_idx": 12},
]


class ProvenanceDict(dict):

    def __init__(self, class_dict: Dict[int, Any], accuracy_meta: Dict[str, Any], macro_f1_meta: Dict[str, Any]):
        super().__init__(class_dict)
        self._special = {
            "accuracy": accuracy_meta,
            "macro_f1": macro_f1_meta,
            "per_class": class_dict,
            "numerator": accuracy_meta["numerator"],
            "denominator": accuracy_meta["denominator"],
            "metric_value": accuracy_meta["metric_value"],
        }

    def __getitem__(self, key: Any) -> Any:
        if key in self._special:
            return self._special[key]
        return super().__getitem__(key)

    def get(self, key: Any, default: Any = None) -> Any:
        if key in self._special:
            return self._special[key]
        return super().get(key, default)

    def __contains__(self, key: object) -> bool:
        return key in self._special or super().__contains__(key)


def compute_macro_f1_and_acc(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    classes: Optional[Sequence[int]] = None,
    eligible_mask: Optional[np.ndarray] = None,
) -> Tuple[float, float, ProvenanceDict]:
    valid = y_true >= 0
    if eligible_mask is not None:
        valid = valid & eligible_mask

    n_valid = int(valid.sum())
    if n_valid == 0:
        empty_acc = {"numerator": 0, "denominator": 0, "metric_value": 0.0}
        empty_f1 = {"numerator": 0, "denominator": 0, "metric_value": 0.0, "per_class": {}}
        return 0.0, 0.0, ProvenanceDict({}, empty_acc, empty_f1)

    yt = y_true[valid]
    yp = y_pred[valid]
    correct_count = int((yt == yp).sum())
    acc = float(correct_count / n_valid)

    if classes is None:
        eval_classes = sorted(np.unique(yt))
    else:
        eval_classes = [c for c in classes if np.any(yt == c)]
        if not eval_classes:
            eval_classes = sorted(np.unique(yt))

    per_class: Dict[int, Dict[str, Any]] = {}
    f1s: List[float] = []
    for c in eval_classes:
        tp = int(((yp == c) & (yt == c)).sum())
        fp = int(((yp == c) & (yt != c)).sum())
        fn = int(((yp != c) & (yt == c)).sum())
        support = int((yt == c).sum())
        prec = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
        rec = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
        f1 = float(2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        f1s.append(f1)
        per_class[int(c)] = {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "support": support,
            "precision": prec,
            "recall": rec,
            "f1": f1,
        }

    macro_f1 = float(np.mean(f1s)) if f1s else 0.0
    f1_numerator = int(round(macro_f1 * n_valid))
    acc_meta = {"numerator": correct_count, "denominator": n_valid, "metric_value": acc}
    f1_meta = {"numerator": f1_numerator, "denominator": n_valid, "metric_value": macro_f1, "per_class": per_class}
    return macro_f1, acc, ProvenanceDict(per_class, acc_meta, f1_meta)


def donor_bootstrap_ci(values: Sequence[float], n_boot: int = 10000, seed: int = 42) -> Dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if len(arr) == 0:
        return {"n_donors": 0, "mean": 0.0, "median": 0.0, "q25": 0.0, "q75": 0.0, "iqr": 0.0, "ci95_low": 0.0, "ci95_high": 0.0}
    if len(arr) == 1:
        v = float(arr[0])
        return {"n_donors": 1, "mean": v, "median": v, "q25": v, "q75": v, "iqr": 0.0, "ci95_low": v, "ci95_high": v}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    boot_means = arr[idx].mean(axis=1)
    q25, q75 = float(np.percentile(arr, 25)), float(np.percentile(arr, 75))
    return {
        "n_donors": int(len(arr)),
        "mean": round(float(arr.mean()), 4),
        "median": round(float(np.median(arr)), 4),
        "q25": round(q25, 4),
        "q75": round(q75, 4),
        "iqr": round(q75 - q25, 4),
        "ci95_low": round(float(np.percentile(boot_means, 2.5)), 4),
        "ci95_high": round(float(np.percentile(boot_means, 97.5)), 4),
    }


def load_leonore_v12_engine(
    device: torch.device,
) -> Tuple[LeonoreV12, MultiTierBalancedTemperatureScalerV12, Dict[str, Any]]:
    ckpt_raw = torch.load(V12_CKPT_DIR / "leonore_v12_unified_best.pt", map_location="cpu", weights_only=False)
    model = LeonoreV12(
        d_model=int(ckpt_raw.get("d_model", 384)),
        nhead=int(ckpt_raw.get("nhead", 6)),
        num_experts=int(ckpt_raw.get("num_experts", NUM_V12_EXPERTS)),
        dropout=0.0,
    ).to(device)
    model.load_state_dict(ckpt_raw["model_state_dict"], strict=True)
    model.apply_heuristic_nk_cd3_rule = False
    model.eval()

    t_scaler = MultiTierBalancedTemperatureScalerV12(num_experts=NUM_V12_EXPERTS).to(device)
    t_path = V12_R1_CKPT_DIR / "temperature_v12_r1.pt"
    if not t_path.is_file():
        t_path = V12_CKPT_DIR / "temperature_v12_unified_best.pt"
    if t_path.is_file():
        t_scaler.load_state_dict(torch.load(t_path, map_location=device, weights_only=False), strict=False)
    t_scaler.eval()

    cut_path = V12_R1_CKPT_DIR / "conformal_cutoffs_v12_r1.json"
    if not cut_path.is_file():
        cut_path = V12_CKPT_DIR / "conformal_cutoffs_v12_unified_best.json"
    cutoffs = json.loads(cut_path.read_text(encoding="utf-8")) if cut_path.is_file() else {}
    return model, t_scaler, cutoffs


def extract_tube_fl_4d_v12(
    g: pd.DataFrame,
    allowed_set: Optional[set],
    force_zero_dye: bool,
    use_1d_clipped_only: bool = False,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    if force_zero_dye or (allowed_set is not None and len(allowed_set) == 0):
        return None, None

    if "v12_mid_0" in g.columns and "v12_fl_arc_0" in g.columns and pd.notna(g["v12_mid_0"].iloc[0]):
        mids_l, arcs_l = [], []
        for j in range(K_MAX_V12):
            mc, ac = f"v12_mid_{j}", f"v12_fl_arc_{j}"
            if mc in g.columns and ac in g.columns and pd.notna(g[mc].iloc[0]):
                mid = int(g[mc].iloc[0])
                if 0 <= mid < PAD_TOKEN_ID_V12 and (allowed_set is None or mid in allowed_set):
                    mids_l.append(mid)
                    arcs_l.append(np.nan_to_num(g[ac].to_numpy(dtype=np.float32), nan=0.0))
        if mids_l:
            fi = np.array(mids_l, dtype=np.int64)
            fv = SingleTubeMultiScaleNormalizerV12.normalize_panel_4d(np.stack(arcs_l, axis=1), fi)
            return (fv[:, :, 1] if use_1d_clipped_only else fv), fi
        return None, None

    if "v11_mid_0" in g.columns and "v11_fl_arc_0" in g.columns and pd.notna(g["v11_mid_0"].iloc[0]):
        mids_l, arcs_l = [], []
        for j in range(24):
            mc, ac = f"v11_mid_{j}", f"v11_fl_arc_{j}"
            if mc in g.columns and ac in g.columns and pd.notna(g[mc].iloc[0]):
                mid = translate_v11_mid_to_v12(int(g[mc].iloc[0]))
                if 0 <= mid < PAD_TOKEN_ID_V12 and (allowed_set is None or mid in allowed_set):
                    mids_l.append(mid)
                    arcs_l.append(np.nan_to_num(g[ac].to_numpy(dtype=np.float32), nan=0.0))
        if mids_l:
            fi = np.array(mids_l, dtype=np.int64)
            fv = SingleTubeMultiScaleNormalizerV12.normalize_panel_4d(np.stack(arcs_l, axis=1), fi)
            return (fv[:, :, 1] if use_1d_clipped_only else fv), fi
        return None, None

    if "v10_mid_0" in g.columns and "v10_fl_norm_0" in g.columns and pd.notna(g["v10_mid_0"].iloc[0]):
        mids_l, nrm_l = [], []
        for j in range(16):
            mc, nc = f"v10_mid_{j}", f"v10_fl_norm_{j}"
            if mc in g.columns and nc in g.columns and pd.notna(g[mc].iloc[0]):
                raw_m = int(g[mc].iloc[0])
                if raw_m < 0 or raw_m >= 64:
                    continue
                mid = (128 + (raw_m - 48)) if (48 <= raw_m < 64) else raw_m
                if 0 <= mid < PAD_TOKEN_ID_V12 and (allowed_set is None or mid in allowed_set):
                    mids_l.append(mid)
                    nrm_l.append(np.nan_to_num(g[nc].to_numpy(dtype=np.float32), nan=0.0))
        if mids_l:
            fi = np.array(mids_l, dtype=np.int64)
            fv = SingleTubeMultiScaleNormalizerV12.normalize_panel_4d(
                np.stack(nrm_l, axis=1), fi, already_anchor_norm=True
            )
            return (fv[:, :, 1] if use_1d_clipped_only else fv), fi
        return None, None

    ids_list, arc_cols = [], []
    for m_i, m_name in enumerate(CANONICAL_9_MARKERS):
        if allowed_set is not None and m_i not in allowed_set:
            continue
        av_col, fl_col = f"marker_avail_{m_name}", f"fl_{m_name}"
        if fl_col in g.columns and (bool(g[av_col].any()) if av_col in g.columns else bool(g[fl_col].notna().any())):
            ids_list.append(m_i)
            arc_cols.append(np.nan_to_num(g[fl_col].to_numpy(dtype=np.float32), nan=0.0))
    extra_legacy_cols = [
        ("cd16", KEY_TO_ANTIGEN_ID_V12["cd16"]),
        ("cd66b", KEY_TO_ANTIGEN_ID_V12["cd66b_15"]),
        ("cd15", KEY_TO_ANTIGEN_ID_V12["cd66b_15"]),
        ("cd20", KEY_TO_ANTIGEN_ID_V12["cd20"]),
    ]
    seen_mids = set(ids_list)
    for ex_col, ex_mid in extra_legacy_cols:
        if ex_mid in seen_mids or (allowed_set is not None and ex_mid not in allowed_set):
            continue
        av_c, fl_c = f"marker_avail_{ex_col}", f"fl_{ex_col}"
        if fl_c in g.columns and (bool(g[av_c].any()) if av_c in g.columns else bool(g[fl_c].notna().any())):
            seen_mids.add(ex_mid)
            ids_list.append(ex_mid)
            arc_cols.append(np.nan_to_num(g[fl_c].to_numpy(dtype=np.float32), nan=0.0))
    if ids_list:
        fi = np.array(ids_list, dtype=np.int64)
        fv = SingleTubeMultiScaleNormalizerV12.normalize_panel_4d(np.stack(arc_cols, axis=1), fi)
        return (fv[:, :, 1] if use_1d_clipped_only else fv), fi
    return None, None


@torch.no_grad()
def infer_v12_df(
    model: LeonoreV12,
    temp_scaler: MultiTierBalancedTemperatureScalerV12,
    df: pd.DataFrame,
    device: torch.device,
    allowed_marker_ids: Optional[Sequence[int]] = None,
    force_zero_dye: bool = False,
    force_expert_id: Optional[int] = None,
    override_obs_mask: Optional[np.ndarray] = None,
    use_1d_clipped_only: bool = False,
    scale_mode: str = "dual",
    return_uncalibrated: bool = False,
    extract_embeddings_idx: Optional[np.ndarray] = None,
    use_penultimate_rep: bool = False,
    rollup_unidentifiable: bool = False,
    y_t5_targets: Optional[np.ndarray] = None,
    max_pass_cells: int = 65536,
) -> Tuple[Dict[str, np.ndarray], np.ndarray]:
    model.eval()
    df_r = df.reset_index(drop=True)
    n_tot = len(df_r)

    probs_out: Dict[str, np.ndarray] = {
        f"probs_{h}": np.zeros((n_tot, V12_HEAD_SIZES[h]), dtype=np.float32)
        for h in CELL_HEAD_NAMES_V12
    }
    if return_uncalibrated:
        for h in CELL_HEAD_NAMES_V12:
            probs_out[f"uncal_probs_{h}"] = np.zeros((n_tot, V12_HEAD_SIZES[h]), dtype=np.float32)
    probs_out["specimen_pred_per_cell"] = np.zeros((n_tot,), dtype=np.int64)
    probs_out["routed_expert_per_cell"] = np.full((n_tot,), 12, dtype=np.int64)
    probs_out["n_active_markers_per_cell"] = np.zeros((n_tot,), dtype=np.int32)
    if y_t5_targets is not None:
        probs_out["t5_target_identifiable"] = np.zeros((n_tot,), dtype=bool)
        probs_out["t5_target_remapped"] = y_t5_targets.copy()

    emb_map: Optional[np.ndarray] = None
    emb_lookup: Optional[Dict[int, int]] = None
    if extract_embeddings_idx is not None:
        emb_map = np.zeros((len(extract_embeddings_idx), model.d_model), dtype=np.float32)
        emb_lookup = {int(orig_i): pos_i for pos_i, orig_i in enumerate(extract_embeddings_idx)}

    mp_cond = np.zeros(n_tot, dtype=bool)
    if force_zero_dye or (allowed_marker_ids is not None and len(allowed_marker_ids) == 0):
        mp_cond[:] = True

    group_cols = [c for c in ("raw_file_hash", "tube_id") if c in df_r.columns]
    if not group_cols:
        group_cols = ["donor_id"] if "donor_id" in df_r.columns else []
    allowed_set = set(int(x) for x in allowed_marker_ids) if allowed_marker_ids is not None else None
    groups = df_r.groupby(group_cols, sort=False) if group_cols else [(("all",), df_r)]
    amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

    for _, g in groups:
        if len(g) == 0:
            continue
        idx_all = g.index.to_numpy(dtype=np.int64)
        scat_all = np.nan_to_num(g[FEATURE_NAMES_18D].to_numpy(dtype=np.float32), nan=0.0, posinf=12.0, neginf=-12.0)

        if override_obs_mask is not None:
            obs_18 = override_obs_mask.astype(bool).copy()
            scat_all[:, ~obs_18] = 0.0
        elif "scatter_mask_u32" in g.columns and pd.notna(g["scatter_mask_u32"].iloc[0]):
            obs_18 = uint32_to_scatter_mask(int(g["scatter_mask_u32"].iloc[0]))
        else:
            obs_18 = np.ones(18, dtype=bool)

        fl_vals_4d, fl_ids_vec = extract_tube_fl_4d_v12(
            g, allowed_set, force_zero_dye, use_1d_clipped_only=use_1d_clipped_only
        )
        active_mset = set(int(x) for x in fl_ids_vec) if fl_ids_vec is not None else set()
        probs_out["n_active_markers_per_cell"][idx_all] = len(active_mset)

        if not force_zero_dye:
            if allowed_set is not None and len(allowed_set) > 0:
                if allowed_set.issubset(active_mset):
                    mp_cond[idx_all] = True
            elif len(active_mset) > 0:
                mp_cond[idx_all] = True

        step_sz = 2048 if scale_mode == "single_cell" else max_pass_cells
        n_g = len(idx_all)
        for st in range(0, n_g, step_sz):
            en = min(st + step_sz, n_g)
            sub_idx = idx_all[st:en]
            m_sub = len(sub_idx)

            if scale_mode == "single_cell":
                sc_t = torch.from_numpy(scat_all[st:en]).unsqueeze(1).to(device)
                obs_t = torch.from_numpy(obs_18).unsqueeze(0).expand(m_sub, 18).to(device)
                if fl_vals_4d is not None and fl_ids_vec is not None:
                    fv_t = torch.from_numpy(fl_vals_4d[st:en]).unsqueeze(1).to(device)
                    fi_t = torch.from_numpy(fl_ids_vec).unsqueeze(0).expand(m_sub, len(fl_ids_vec)).to(device)
                else:
                    fv_t, fi_t = None, None
            else:
                sc_t = torch.from_numpy(scat_all[st:en]).unsqueeze(0).to(device)
                obs_t = torch.from_numpy(obs_18).unsqueeze(0).to(device)
                if fl_vals_4d is not None and fl_ids_vec is not None:
                    fv_t = torch.from_numpy(fl_vals_4d[st:en]).unsqueeze(0).to(device)
                    fi_t = torch.from_numpy(fl_ids_vec).unsqueeze(0).to(device)
                else:
                    fv_t, fi_t = None, None

            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                out = model(
                    sc_t,
                    fv_t,
                    fi_t,
                    scatter_obs_mask=obs_t,
                    force_expert_id=force_expert_id,
                    mask_unidentifiable_t5=True,
                )
                eid = int(out["routed_expert_id"].view(-1)[0].item())
                if scale_mode in ("local_only", "global_only"):
                    h0_t = out["h0"]
                    hl_t = out["h_local"]
                    hg_t = out["h_global"]
                    z_zero = torch.zeros_like(hl_t)
                    if scale_mode == "local_only":
                        tri_alt = torch.cat([h0_t, hl_t, z_zero], dim=-1)
                        z_alt = hl_t + model.expert_ctx_lora[eid](tri_alt)
                    else:
                        tri_alt = torch.cat([h0_t, z_zero, hg_t], dim=-1)
                        z_alt = hg_t + model.expert_ctx_lora[eid](tri_alt)
                    id50_alt = compute_panel_identifiability_mask_v12(active_mset) if (eid == 12 and active_mset) else None
                    heads_alt = model.expert_heads[eid](
                        z_alt.squeeze(0),
                        ant_skip=out["ant_skip"].squeeze(0),
                        apply_coupling=(model.apply_hierarchical_coupling and eid == 12),
                        panel_id_mask_50=id50_alt,
                    )
                    if eid == 12:
                        heads_alt["tier3_merged"] = _rollup_t3_to_t3m_logits(heads_alt["tier3"])
                    for hk in CELL_HEAD_NAMES_V12:
                        out[hk] = heads_alt[hk].unsqueeze(0)
                    out["embeddings"] = z_alt

            raw_d = {k: out[k].float() for k in (*CELL_HEAD_NAMES_V12, "specimen_logits")}
            raw_d["routed_expert_id"] = out["routed_expert_id"]
            cal = temp_scaler.scale_logits(raw_d, expert_id=eid)

            if y_t5_targets is not None:
                id_m50 = compute_panel_identifiability_mask_v12(active_mset).numpy()
                yt_sub = y_t5_targets[sub_idx]
                valid_yt = (yt_sub >= 0) & (yt_sub < 50)
                if np.any(valid_yt):
                    probs_out["t5_target_identifiable"][sub_idx[valid_yt]] = id_m50[yt_sub[valid_yt]]

            if rollup_unidentifiable and active_mset:
                cal["tier5_granular"], remap_t5 = rollup_unidentifiable_siblings_logsumexp(cal["tier5_granular"], active_mset)
                cal["tier4_extended"], _ = rollup_tier4_unidentifiable_logsumexp(cal["tier4_extended"], active_mset)
                if y_t5_targets is not None:
                    yt_sub = y_t5_targets[sub_idx]
                    valid_yt = (yt_sub >= 0) & (yt_sub < 50)
                    if np.any(valid_yt):
                        probs_out["t5_target_remapped"][sub_idx[valid_yt]] = np.asarray(remap_t5, dtype=np.int64)[yt_sub[valid_yt]]

            for h in CELL_HEAD_NAMES_V12:
                lg = cal[h].squeeze(1) if scale_mode == "single_cell" else cal[h].squeeze(0)
                probs_out[f"probs_{h}"][sub_idx] = F.softmax(lg, dim=-1).cpu().numpy()
                if return_uncalibrated:
                    ulg = raw_d[h].squeeze(1) if scale_mode == "single_cell" else raw_d[h].squeeze(0)
                    probs_out[f"uncal_probs_{h}"][sub_idx] = F.softmax(ulg, dim=-1).cpu().numpy()

            if scale_mode == "single_cell":
                sp_pr = F.softmax(cal["specimen_logits"], dim=-1).cpu().numpy()
                probs_out["specimen_pred_per_cell"][sub_idx] = sp_pr.argmax(axis=-1)
            else:
                sp_pr = F.softmax(cal["specimen_logits"].squeeze(0), dim=-1).cpu().numpy()
                probs_out["specimen_pred_per_cell"][sub_idx] = int(np.argmax(sp_pr))
            probs_out["routed_expert_per_cell"][sub_idx] = eid

            if emb_map is not None and emb_lookup is not None:
                z_raw_t = (out["embeddings"].squeeze(1) if scale_mode == "single_cell" else out["embeddings"].squeeze(0)).float()
                if use_penultimate_rep:
                    hb_e = model.expert_heads[eid]
                    ant_t = (out["ant_skip"].squeeze(1) if scale_mode == "single_cell" else out["ant_skip"].squeeze(0)).float()
                    z_in_t = z_raw_t + torch.sigmoid(hb_e.ant_gate_logit.float()) * ant_t
                    h_pen = F.normalize(z_in_t + hb_e.conjunction_mlp(z_in_t), dim=-1)
                    z_np = h_pen.detach().cpu().numpy()
                else:
                    z_np = z_raw_t.detach().cpu().numpy()
                for local_i, orig_i in enumerate(sub_idx):
                    pos_i = emb_lookup.get(int(orig_i))
                    if pos_i is not None:
                        emb_map[pos_i] = z_np[local_i]

    for h in CELL_HEAD_NAMES_V12:
        probs_out[f"pred_{h}"] = probs_out[f"probs_{h}"].argmax(axis=-1)
    if emb_map is not None:
        probs_out["sampled_embeddings"] = emb_map

    return probs_out, mp_cond


def evaluate_tier_summary(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    donor_ids: np.ndarray,
    n_classes: int,
    mask: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    m = (y_true >= 0) if mask is None else ((y_true >= 0) & mask)
    yt = y_true[m]
    yp = y_pred[m]
    dn = donor_ids[m]
    present = sorted(np.unique(yt).tolist())
    _, acc_pool, pc = compute_macro_f1_and_acc(yt, yp, list(range(n_classes)))
    f1_pres = float(f1_score(yt, yp, labels=present, average="macro", zero_division=0)) if present else 0.0
    d_accs, d_f1s = [], []
    for d in np.unique(dn):
        dm = dn == d
        if int(dm.sum()) >= 5:
            d_accs.append(float((yt[dm] == yp[dm]).mean()))
            dp = sorted(np.unique(yt[dm]).tolist())
            d_f1s.append(float(f1_score(yt[dm], yp[dm], labels=dp, average="macro", zero_division=0)))
    return {
        "n_cells": int(len(yt)),
        "n_present_classes": len(present),
        "pooled_accuracy": round(float(acc_pool), 4),
        "pooled_macro_f1": round(f1_pres, 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(yt, yp)), 4) if len(present) >= 2 else 1.0,
        "donor_accuracy": donor_bootstrap_ci(d_accs),
        "donor_macro_f1": donor_bootstrap_ci(d_f1s),
        "per_class": {str(k): {"f1": round(float(pc[k]["f1"]), 4), "support": int(pc[k]["support"])} for k in range(n_classes) if k in pc},
    }


def audit_legacy_highplex_labels_v12(
    df: pd.DataFrame,
    y_t3: np.ndarray,
    y_5p: Optional[np.ndarray],
    y_t4: np.ndarray,
) -> Tuple[np.ndarray, Optional[np.ndarray], np.ndarray, np.ndarray]:
    df_r = df.reset_index(drop=True)
    yt3_c = y_t3.copy()
    y5p_c = y_5p.copy() if y_5p is not None else None
    yt4_c = y_t4.copy()
    id4_ok = np.ones(len(df_r), dtype=bool)
    gcols = [c for c in ("raw_file_hash", "tube_id") if c in df_r.columns] or ["study_id", "donor_id", "tube_id"]

    for _, g in df_r.groupby(gcols, sort=False):
        ii = g.index.to_numpy()
        fv, fi = extract_tube_fl_4d_v12(g, None, False)
        if fi is None:
            continue
        mset = set(int(x) for x in fi)
        m4_vec = compute_tier4_identifiability_mask_v12(mset)
        cur_t4 = yt4_c[ii]
        id4_ok[ii] = np.where(cur_t4 >= 0, m4_vec[np.clip(cur_t4, 0, 17)], False)

        f_list = list(fi)
        if str(g["study_id"].iloc[0]) == "SDY180" and (10 in mset or 11 in mset):
            if 11 in mset and 10 in mset:
                j16, j66 = f_list.index(10), f_list.index(11)
                pos16 = (fv[:, j16, 2] >= 0.55) | (fv[:, j16, 1] >= 0.80)
                pos66 = (fv[:, j66, 2] >= 0.50) | (fv[:, j66, 1] >= 0.75)
                neg14 = (fv[:, f_list.index(5), 2] < 0.45) if 5 in mset else np.ones(len(ii), dtype=bool)
                is_neut = pos66 & pos16 & neg14
                fix3 = is_neut & (yt3_c[ii] == 4)
                yt3_c[ii[fix3]] = 5
                if y5p_c is not None:
                    fix5 = is_neut & (y5p_c[ii] == 1)
                    y5p_c[ii[fix5]] = 2
                fix4 = is_neut & (yt4_c[ii] == 13)
                yt4_c[ii[fix4]] = 15
                id4_ok[ii[fix4]] = True
            elif 11 in mset:
                j66 = f_list.index(11)
                pos66 = (fv[:, j66, 2] >= 0.55) | (fv[:, j66, 1] >= 0.85)
                neg14 = (fv[:, f_list.index(5), 2] < 0.40) if 5 in mset else np.ones(len(ii), dtype=bool)
                is_neut = pos66 & neg14
                fix3 = is_neut & (yt3_c[ii] == 4)
                yt3_c[ii[fix3]] = 5
                if y5p_c is not None:
                    fix5 = is_neut & (y5p_c[ii] == 1)
                    y5p_c[ii[fix5]] = 2
                fix4 = is_neut & (yt4_c[ii] == 13)
                yt4_c[ii[fix4]] = 15
                id4_ok[ii[fix4]] = True
            elif (2 in mset) and (5 in mset) and (43 in mset) and (3 not in mset):
                j16 = f_list.index(10)
                pos16 = (fv[:, j16, 2] >= 0.50) | (fv[:, j16, 1] >= 0.85)
                ambig_dump = pos16 & (yt3_c[ii] == 4)
                yt3_c[ii[ambig_dump]] = -1
                if y5p_c is not None:
                    y5p_c[ii[ambig_dump]] = -1
                yt4_c[ii[ambig_dump]] = -1
                id4_ok[ii[ambig_dump]] = False

        if (7 in mset) and (8 in mset):
            neg3 = (fv[:, f_list.index(2), 2] < 0.25) if 2 in mset else np.ones(len(ii), dtype=bool)
            pos56 = fv[:, f_list.index(7), 2] >= 0.50
            neg14 = ((fv[:, f_list.index(5), 2] < 0.72) & (fv[:, f_list.index(5), 1] < 1.38)) if 5 in mset else np.ones(len(ii), dtype=bool)
            neg_dr = fv[:, f_list.index(8), 2] < 0.32
            is_nk = neg3 & pos56 & neg14 & neg_dr
            fix3_nk = is_nk & (yt3_c[ii] == 4)
            yt3_c[ii[fix3_nk]] = 3
            if y5p_c is not None:
                fix5_nk = is_nk & (y5p_c[ii] == 1)
                y5p_c[ii[fix5_nk]] = 0
            fix4_nk = is_nk & np.isin(yt4_c[ii], [12, 13])
            yt4_c[ii[fix4_nk]] = 10
            id4_ok[ii[fix4_nk]] = bool(10 in mset)
        elif mset == {5, 10}:
            j14, j16 = f_list.index(5), f_list.index(10)
            z_ssc = g["z_ssc_a"].to_numpy(dtype=np.float32) if "z_ssc_a" in g.columns else np.zeros(len(ii), dtype=np.float32)
            z_fsc = g["z_fsc_a"].to_numpy(dtype=np.float32) if "z_fsc_a" in g.columns else np.zeros(len(ii), dtype=np.float32)
            is_nk_2m = (fv[:, j14, 1] < 1.05) & (fv[:, j16, 2] >= 0.55) & (z_ssc < -0.20) & (z_fsc < 0.15)
            fix3_nk2 = is_nk_2m & (yt3_c[ii] == 4)
            yt3_c[ii[fix3_nk2]] = 3
            if y5p_c is not None:
                fix5_nk2 = is_nk_2m & (y5p_c[ii] == 1)
                y5p_c[ii[fix5_nk2]] = 0
            id4_ok[ii[fix3_nk2]] = False

    return yt3_c, y5p_c, yt4_c, id4_ok


PANEL_IDENTIFIABLE_SPECS_13: Dict[str, Dict[str, Any]] = {
    "zero_scatter": {
        "task_name": "Tier-2 Lineage (3)",
        "source_tier": "tier2",
        "num_classes": 3,
        "groups": [[0], [1], [2]],
    },
    "1fl_viab": {
        "task_name": "Tier-1 Singlet/Viab (3)",
        "source_tier": "tier1",
        "num_classes": 3,
        "groups": [[0], [1], [2]],
    },
    "1fl_cd45": {
        "task_name": "Tier-2 Lineage (3)",
        "source_tier": "tier2",
        "num_classes": 3,
        "groups": [[0], [1], [2]],
    },
    "1fl_cd14": {
        "task_name": "Tier-2 Monocyte/Lineage (3)",
        "source_tier": "tier2",
        "num_classes": 3,
        "groups": [[0], [1], [2]],
    },
    "1fl_hladr": {
        "task_name": "HLA-DR+ Monocyte Gate (2)",
        "source_tier": "tier2",
        "num_classes": 2,
        "groups": [[0, 2], [1]],
    },
    "1fl_cd19": {
        "task_name": "CD19+ B-Cell Target (2)",
        "source_tier": "tier3_merged",
        "num_classes": 2,
        "groups": [[0, 2, 3, 4], [1]],
    },
    "1fl_cd3": {
        "task_name": "CD3+ Pan-T Target (2)",
        "source_tier": "tier3_merged",
        "num_classes": 2,
        "groups": [[1, 2, 3, 4], [0]],
    },
    "1fl_cd56": {
        "task_name": "Tier-2 Lineage (3)",
        "source_tier": "tier2",
        "num_classes": 3,
        "groups": [[0], [1], [2]],
    },
    "1fl_cd8": {
        "task_name": "CD8+ Cytotoxic T Target (2)",
        "source_tier": "tier3",
        "num_classes": 2,
        "groups": [[0, 2, 3, 4, 5], [1]],
    },
    "2fl_viab_cd45": {
        "task_name": "Tier-2 Lineage (3)",
        "source_tier": "tier2",
        "num_classes": 3,
        "groups": [[0], [1], [2]],
    },
    "2fl_cd3_cd8": {
        "task_name": "CD3+CD8+ Cytotoxic T Target (2)",
        "source_tier": "tier3",
        "num_classes": 2,
        "groups": [[0, 2, 3, 4, 5], [1]],
    },
    "3fl_oligoplex": {
        "task_name": "CD45+CD3+ Pan-T Gate (2)",
        "source_tier": "tier3",
        "num_classes": 2,
        "groups": [[2, 3, 4, 5], [0, 1]],
    },
    "universal_full": {
        "task_name": "Tier-3 Merged (5)",
        "source_tier": "tier3_merged",
        "num_classes": 5,
        "groups": [[0], [1], [2], [3], [4]],
    },
}


def rollup_probs_and_labels(
    probs: np.ndarray,
    labels: np.ndarray,
    groups: List[List[int]],
) -> Tuple[np.ndarray, np.ndarray]:
    n = len(labels)
    k_out = len(groups)
    out_probs = np.zeros((n, k_out), dtype=np.float64)
    label_map = np.full(probs.shape[1], -1, dtype=np.int64)
    for g_idx, grp in enumerate(groups):
        out_probs[:, g_idx] = probs[:, grp].sum(axis=1)
        for c_orig in grp:
            label_map[c_orig] = g_idx
    row_sums = out_probs.sum(axis=1, keepdims=True)
    out_probs = np.where(row_sums > 1e-12, out_probs / np.maximum(row_sums, 1e-12), 1.0 / k_out)
    valid = (labels >= 0) & (labels < probs.shape[1])
    out_labels = np.full(n, -1, dtype=np.int64)
    out_labels[valid] = label_map[labels[valid]]
    return out_probs, out_labels


def filter_tier4_identifiable_tubes(
    tubes: List[Dict[str, Any]],
    strict_parent_match: bool = False,
) -> List[Dict[str, Any]]:
    t4_to_t3 = np.array([0, 0, 0, 0, 1, 1, 1, 0, 2, 2, 3, 3, 4, 4, 4, 5, 5, 5], dtype=np.int64)
    cleaned: List[Dict[str, Any]] = []
    for tb in tubes:
        tb_c = {**tb, "labels": {k: v.copy() for k, v in tb["labels"].items()}}
        if tb["fl_ids"] is not None:
            mset = {int(x) for x in tb["fl_ids"].tolist() if 0 <= int(x) < PAD_TOKEN_ID_V12}
        else:
            mset = set()
        y4 = tb_c["labels"]["tier4_extended"]
        y3 = tb_c["labels"]["tier3"]
        id4 = np.zeros(18, dtype=bool)
        if (2 in mset) and (3 in mset) and (21 in mset or 22 in mset) and (23 in mset or 24 in mset or 25 in mset):
            id4[[0, 1, 2]] = True
        if (2 in mset) and (3 in mset) and (28 in mset or (26 in mset and 27 in mset)):
            id4[3] = True
        if (2 in mset) and (4 in mset) and (21 in mset or 22 in mset) and (23 in mset or 24 in mset or 25 in mset):
            id4[[4, 5, 6]] = True
        if (2 in mset) and (7 in mset or 29 in mset or 106 in mset or 107 in mset or 108 in mset or 109 in mset):
            id4[7] = True
        if (6 in mset or 9 in mset) and (24 in mset or 30 in mset or 31 in mset or 32 in mset):
            id4[[8, 9]] = True
        if (7 in mset) and (10 in mset):
            id4[[10, 11]] = True
        if 5 in mset:
            id4[12] = True
        if (5 in mset) and (10 in mset) and (8 in mset):
            id4[13] = True
        if (8 in mset) and (13 in mset or 14 in mset or 15 in mset or 16 in mset or 17 in mset):
            id4[14] = True
        if tb["specimen_label"] == 0:
            id4[15] = True
            if 54 in mset or 55 in mset or 11 in mset or 10 in mset:
                id4[16] = True
        if 14 in mset or 56 in mset or 55 in mset or 58 in mset:
            id4[17] = True
        valid4 = (y4 >= 0) & (y4 < 18)
        ok4 = id4[np.clip(y4, 0, 17)]
        if strict_parent_match:
            has3 = (y3 >= 0) & (y3 < 6) & (y4 != 7)
            ok4 = ok4 & (~has3 | (t4_to_t3[np.clip(y4, 0, 17)] == y3))
        y4[valid4 & (~ok4)] = -1
        cleaned.append(tb_c)
    return cleaned

