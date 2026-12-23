from __future__ import annotations

import hashlib
from pathlib import Path
import re
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
if (_REPO_ROOT / "src" / "models" / "leonore.py").is_file():
    if str(_REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(_REPO_ROOT))

from src.inference.mondrian_conformal import (
    CELL_HEAD_NAMES_V12,
    CONFORMAL_CONTRACT_VERSION_V12,
    MultiTierBalancedTemperatureScalerV12,
    V12_HEAD_SIZES,
    evaluate_conformal_prediction_sets_v12,
    lookup_hierarchical_q_vector,
)
from src.models.set_transformer import LeonoreV12
from src.models.leonore import LeonoreV12R2
from src.preprocessing.marker_ontology import (
    K_MAX_V12,
    N_CANONICAL_V12,
    NUM_V12_EXPERTS,
    ONTOLOGY_SCHEMA_VERSION_V12,
    PAD_TOKEN_ID_V12,
    TIER2_5PART_NAMES,
    TIER3_FINE_NAMES,
    TIER4_EXTENDED_NAMES,
    resolve_v12_marker,
    route_panel_to_expert_id_v12,
)
from src.preprocessing.multiscale_normalizer import SingleTubeMultiScaleNormalizerV12
from src.preprocessing.leukocyte_normalizer import (
    NORMALIZATION_CONTRACT_VERSION_R2,
    SingleTubeMultiScaleNormalizerR2,
)

Leonore = LeonoreV12R2
MultiTierBalancedTemperatureScaler = MultiTierBalancedTemperatureScalerV12
SingleTubeMultiScaleNormalizer = SingleTubeMultiScaleNormalizerR2
resolve_leonore_marker = resolve_v12_marker


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def infer_scatter_obs_mask_from_18d(feat_18d: np.ndarray) -> np.ndarray:
    mask = np.ones(18, dtype=np.float32)
    if feat_18d.ndim != 2 or feat_18d.shape[1] != 18 or len(feat_18d) == 0:
        return mask
    stds = np.nanstd(feat_18d, axis=0)
    for j in range(18):
        if not np.isfinite(stds[j]) or float(stds[j]) < 1e-6:
            mask[j] = 0.0
    mask[0] = 1.0
    mask[3] = 1.0
    return mask


def _sanitize_det_name(name: Any) -> str:
    raw = str(name if name is not None else "").strip()
    cleaned = re.sub(r"[\x00-\x1f\x7f-\x9f]", "", raw)
    cleaned = re.sub(r"[<>\"'`;\\|&$]", "", cleaned)
    cleaned = cleaned.replace("..", "")
    cleaned = re.sub(r"^[=+\-@]+", "", cleaned).strip()
    return cleaned[:64].strip()


def apply_spillover_compensation(
    events: np.ndarray,
    meta: Dict[str, Any],
    channel_names: Optional[Sequence[str]] = None,
) -> Tuple[np.ndarray, bool]:
    if events.ndim != 2 or len(events) == 0 or not isinstance(meta, dict):
        return events, False

    meta_up: Dict[str, Any] = {str(k).upper(): v for k, v in meta.items()}
    if str(meta_up.get("$COMPENSATION_APPLIED", "")).strip().lower() == "true":
        return events, False

    spill_raw = (
        meta_up.get("$SPILLOVER")
        or meta_up.get("SPILLOVER")
        or meta_up.get("$SPILL")
        or meta_up.get("SPILL")
        or ""
    )
    spill_str = str(spill_raw).strip()
    if not spill_str:
        return events, False

    parts = [p.strip() for p in spill_str.split(",") if p.strip() != ""]
    if len(parts) < 6:
        return events, False
    try:
        n_sp = int(parts[0])
    except ValueError:
        return events, False

    par = int(events.shape[1])
    if n_sp < 2 or n_sp > par or n_sp > 64 or len(parts) < (1 + n_sp + n_sp * n_sp):
        return events, False

    det_tokens = parts[1 : 1 + n_sp]
    try:
        sp_vals = [float(x) for x in parts[1 + n_sp : 1 + n_sp + n_sp * n_sp]]
    except ValueError:
        return events, False
    sp_mat = np.asarray(sp_vals, dtype=np.float64).reshape((n_sp, n_sp))
    if not np.all(np.isfinite(sp_mat)):
        return events, False

    off_diag = np.abs(sp_mat - np.diag(np.diag(sp_mat)))
    if float(np.max(off_diag)) < 1e-5:
        return events, False

    pnn_lookup: Dict[str, int] = {}
    for p in range(1, par + 1):
        pnn = str(meta_up.get(f"$P{p}N") or "").strip()
        if not pnn and channel_names is not None and (p - 1) < len(channel_names):
            pnn = str(channel_names[p - 1] or "").strip()
        if pnn:
            low_pnn = pnn.lower()
            if low_pnn.startswith("comp-") or low_pnn.startswith("comp_"):
                return events, False
            pnn_lookup[low_pnn] = p - 1
            san = _sanitize_det_name(pnn).lower()
            if san:
                pnn_lookup[san] = p - 1

    col_indices: List[int] = []
    for dt_tok in det_tokens:
        low_tok = dt_tok.lower()
        idx: Optional[int] = pnn_lookup.get(low_tok)
        if idx is None:
            idx = pnn_lookup.get(_sanitize_det_name(dt_tok).lower())
        if idx is None and dt_tok.isdigit():
            one_based = int(dt_tok)
            if 1 <= one_based <= par:
                idx = one_based - 1
        if idx is None or idx in col_indices:
            return events, False
        col_indices.append(idx)

    try:
        if float(np.linalg.cond(sp_mat)) > 1e4:
            return events, False
        inv_sp = np.linalg.inv(sp_mat)
    except np.linalg.LinAlgError:
        return events, False

    out = np.array(events, dtype=np.float32, copy=True)
    out[:, col_indices] = (out[:, col_indices].astype(np.float64) @ inv_sp).astype(np.float32)
    return out, True


def _extract_head_cutoff_dict(
    cutoffs_payload: Dict[str, Any],
    tier_name: str,
    expert_id: int,
) -> Dict[str, Any]:
    if not isinstance(cutoffs_payload, dict):
        return {}
    if "by_alpha" in cutoffs_payload:
        return cutoffs_payload
    unified_blk = cutoffs_payload.get("unified")
    if isinstance(unified_blk, dict):
        u_be = unified_blk.get("by_expert")
        if isinstance(u_be, dict):
            ent = u_be.get(str(int(expert_id)))
            if isinstance(ent, dict):
                if tier_name in ent and isinstance(ent[tier_name], dict):
                    return ent[tier_name]
                if "by_alpha" in ent:
                    return ent
    for block in ("by_expert", "by_regime_13"):
        sub = cutoffs_payload.get(block, {})
        if isinstance(sub, dict):
            ent = sub.get(str(int(expert_id)))
            if isinstance(ent, dict):
                if tier_name in ent and isinstance(ent[tier_name], dict):
                    return ent[tier_name]
                if "by_alpha" in ent:
                    return ent
    for block in ("universal", "heads", "by_tier"):
        sub = cutoffs_payload.get(block, {})
        if isinstance(sub, dict) and isinstance(sub.get(tier_name), dict):
            return sub[tier_name]
    if isinstance(cutoffs_payload.get(tier_name), dict):
        return cutoffs_payload[tier_name]
    return cutoffs_payload


def predict_conformal_sets(
    probs: np.ndarray,
    cutoffs_payload: Dict[str, Any],
    *,
    tier_name: str = "tier3",
    expert_id: int = 12,
    specimen_pred: int = 1,
    alpha: float = 0.05,
    conformal_mode: str = "exact_clustered",
    return_raw_empty_mask: bool = False,
) -> Tuple[List[List[int]], Dict[str, Any]]:
    n_cells, _ = probs.shape
    spec_vec = np.full(n_cells, int(specimen_pred), dtype=np.int64)
    head_cutoffs = _extract_head_cutoff_dict(cutoffs_payload, tier_name=tier_name, expert_id=expert_id)
    p_f64 = np.asarray(probs, dtype=np.float64)
    res = evaluate_conformal_prediction_sets_v12(
        probs=p_f64,
        head_cutoff_dict=head_cutoffs,
        labels=None,
        specimen_labels=spec_vec,
        alpha=float(alpha),
        mondrian_mode="doubly_mondrian",
        enforce_nonempty_top1=False,
        conformal_mode=conformal_mode,
        return_mask=True,
    )
    raw_mask = np.asarray(res["mask"], dtype=bool)
    raw_empty_mask = raw_mask.sum(axis=1) == 0 if n_cells else np.zeros(0, dtype=bool)
    pset_mask = raw_mask.copy()
    if n_cells:
        pset_mask[np.arange(n_cells), np.argmax(p_f64, axis=1)] = True
    set_sizes = pset_mask.sum(axis=1)
    pred_sets = [np.flatnonzero(pset_mask[i]).tolist() for i in range(n_cells)]
    meta: Dict[str, Any] = {
        "conformal_mode": str(res.get("conformal_mode", conformal_mode)),
        "conformal_contract_version": str(
            res.get("conformal_contract_version", CONFORMAL_CONTRACT_VERSION_V12)
        ),
        "alpha_requested": float(alpha),
        "mean_set_size": round(float(set_sizes.mean()), 5) if n_cells else 0.0,
        "singleton_rate": round(float((set_sizes == 1).mean()), 5) if n_cells else 0.0,
        "raw_empty_rate": round(float(raw_empty_mask.mean()), 5) if n_cells else 0.0,
        "finite_sample_guarantee_preserved": bool(
            res.get("guaranteed_finite_sample", str(conformal_mode).strip().lower() in ("exact", "exact_clustered"))
        ),
        "validity_metadata": res.get("validity_metadata", {}),
    }
    if return_raw_empty_mask:
        meta["raw_empty_mask"] = raw_empty_mask
    return pred_sets, meta


__all__ = [
    "CELL_HEAD_NAMES_V12",
    "CONFORMAL_CONTRACT_VERSION_V12",
    "K_MAX_V12",
    "Leonore",
    "LeonoreV12",
    "LeonoreV12R2",
    "MultiTierBalancedTemperatureScaler",
    "MultiTierBalancedTemperatureScalerV12",
    "N_CANONICAL_V12",
    "NORMALIZATION_CONTRACT_VERSION_R2",
    "NUM_V12_EXPERTS",
    "ONTOLOGY_SCHEMA_VERSION_V12",
    "PAD_TOKEN_ID_V12",
    "SingleTubeMultiScaleNormalizer",
    "SingleTubeMultiScaleNormalizerR2",
    "SingleTubeMultiScaleNormalizerV12",
    "TIER2_5PART_NAMES",
    "TIER3_FINE_NAMES",
    "TIER4_EXTENDED_NAMES",
    "V12_HEAD_SIZES",
    "apply_spillover_compensation",
    "evaluate_conformal_prediction_sets_v12",
    "infer_scatter_obs_mask_from_18d",
    "lookup_hierarchical_q_vector",
    "predict_conformal_sets",
    "resolve_leonore_marker",
    "resolve_v12_marker",
    "route_panel_to_expert_id_v12",
    "sha256_file",
]
