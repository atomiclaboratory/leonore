from __future__ import annotations

import math
import re
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.preprocessing.marker_ontology import NUM_V12_EXPERTS

CONFORMAL_CONTRACT_VERSION_V12: str = "12.1.0-exact-contract-r1"

V12_HEAD_SIZES: Dict[str, int] = {
    "tier1": 3,
    "tier2": 3,
    "tier2_5part": 5,
    "tier3_merged": 5,
    "tier3": 6,
    "tier4_extended": 18,
    "tier5_granular": 50,
    "specimen_logits": 2,
}

CELL_HEAD_NAMES_V12: Tuple[str, ...] = (
    "tier1",
    "tier2",
    "tier2_5part",
    "tier3_merged",
    "tier3",
    "tier4_extended",
    "tier5_granular",
)

DEFAULT_ALPHAS_V12: Tuple[float, ...] = (
    0.004, 0.006, 0.008, 0.01, 0.012, 0.02, 0.025, 0.03, 0.04,
    0.05, 0.06, 0.075, 0.08, 0.09, 0.10, 0.12, 0.15, 0.18, 0.20, 0.25, 0.30,
)

_SUB_ACCESSION_RE = re.compile(r"(SUB\d+)")


def normalize_donor_ids_v12(donor_ids: Sequence[Any]) -> np.ndarray:
    out: List[str] = []
    for raw in donor_ids:
        s = str(raw).strip()
        m = _SUB_ACCESSION_RE.search(s)
        if m:
            out.append(m.group(1))
        else:
            out.append(s)
    return np.asarray(out, dtype=str)


def normalize_conformal_mode(
    conformal_mode: Optional[str] = None,
    strict_exact_fallback: Optional[bool] = None,
) -> str:
    if conformal_mode is not None:
        m = str(conformal_mode).strip().lower()
        if m == "exact":
            return "exact"
        if m in ("exact_clustered", "clustered_exact"):
            return "exact_clustered"
        if m in ("heuristic", "operational"):
            return "heuristic"
        raise ValueError(
            f"Unsupported conformal_mode={conformal_mode!r}; expected 'exact', 'exact_clustered', or 'heuristic'."
        )
    if strict_exact_fallback is not None:
        return "exact" if bool(strict_exact_fallback) else "heuristic"
    return "exact"


def assert_strict_temp_vs_conformal_disjointness(
    temp_val_donors: Sequence[str],
    conformal_cal_donors: Sequence[str],
) -> None:
    s_val = {d.lower() for d in normalize_donor_ids_v12(temp_val_donors) if d}
    s_cal = {d.lower() for d in normalize_donor_ids_v12(conformal_cal_donors) if d}
    overlap = sorted(s_val & s_cal)
    if overlap:
        raise RuntimeError(
            f"Conformal exchangeability violation: {len(overlap)} biological donors shared between "
            f"Temperature Validation Split and Conformal Calibration Split: {overlap[:10]}"
        )


class MultiTierBalancedTemperatureScalerV12(nn.Module):

    def __init__(self, num_experts: int = NUM_V12_EXPERTS):
        super().__init__()
        self.num_experts = num_experts
        params: Dict[str, nn.Parameter] = {}
        for h in V12_HEAD_SIZES:
            params[f"global__{h}"] = nn.Parameter(torch.zeros(1, dtype=torch.float32))
            if h != "specimen_logits":
                for e in range(num_experts):
                    params[f"e{e}__{h}"] = nn.Parameter(torch.zeros(1, dtype=torch.float32))
        self.log_temps = nn.ParameterDict(params)

    def get_temp(self, head: str, expert_id: Optional[int] = None) -> torch.Tensor:
        if expert_id is not None and head != "specimen_logits":
            key = f"e{int(expert_id)}__{head}"
            if key in self.log_temps:
                return torch.exp(self.log_temps[key]).clamp(min=0.35, max=6.0)
        gkey = f"global__{head}"
        if gkey in self.log_temps:
            return torch.exp(self.log_temps[gkey]).clamp(min=0.35, max=6.0)
        return torch.tensor(1.0, dtype=torch.float32, device=next(self.parameters()).device)

    def scale_logits(
        self,
        logits_dict: Dict[str, torch.Tensor],
        expert_id: Optional[int] = None,
    ) -> Dict[str, torch.Tensor]:
        eff_eid = expert_id
        if eff_eid is None and "routed_expert_id" in logits_dict:
            re_t = logits_dict["routed_expert_id"]
            if re_t.numel() >= 1:
                vals = re_t.detach().view(-1).cpu().tolist()
                if len(set(int(v) for v in vals)) == 1:
                    eff_eid = int(vals[0])

        out: Dict[str, torch.Tensor] = {}
        for k, v in logits_dict.items():
            if k in V12_HEAD_SIZES:
                t_raw = self.get_temp(k, expert_id=eff_eid)
                t = (t_raw if v.requires_grad else t_raw.detach()).to(v.device, v.dtype)
                out[k] = v / t
            else:
                out[k] = v
        return out

    @torch.no_grad()
    def predict_proba_head(
        self,
        head: str,
        logits: torch.Tensor,
        expert_id: Optional[int] = None,
    ) -> torch.Tensor:
        t = self.get_temp(head, expert_id=expert_id).to(logits.device, torch.float32)
        return F.softmax(logits.float() / t, dim=-1)

    @staticmethod
    def _ece_and_nll_np(logits_np: np.ndarray, y_np: np.ndarray, temp: float, n_bins: int = 15) -> Tuple[float, float]:
        scaled = logits_np.astype(np.float64) / max(float(temp), 1e-4)
        scaled -= scaled.max(axis=1, keepdims=True)
        exp_s = np.exp(scaled)
        probs = exp_s / exp_s.sum(axis=1, keepdims=True)
        nll = float(-np.log(np.clip(probs[np.arange(len(y_np)), y_np], 1e-12, 1.0)).mean())
        conf = probs.max(axis=1)
        acc = (probs.argmax(axis=1) == y_np).astype(np.float64)
        bins = np.linspace(0.0, 1.0, n_bins + 1)
        ece = 0.0
        n = max(1, len(y_np))
        for i in range(n_bins):
            m = (conf >= bins[i]) & (conf <= bins[i + 1] if i == n_bins - 1 else conf < bins[i + 1])
            if np.any(m):
                ece += (float(m.sum()) / n) * abs(float(acc[m].mean()) - float(conf[m].mean()))
        return float(ece), nll

    def fit_key(
        self,
        param_key: str,
        logits: np.ndarray,
        labels: np.ndarray,
        class_balanced: bool = True,
        max_iter: int = 80,
    ) -> float:
        valid = (labels >= 0) & (labels < logits.shape[-1])
        if int(valid.sum()) < 30:
            return float(torch.exp(self.log_temps[param_key]).clamp(0.35, 6.0).item())

        dev = next(self.parameters()).device
        x_np = logits[valid].astype(np.float32)
        y_np = labels[valid].astype(np.int64)
        c_dim = x_np.shape[-1]

        ece_base, nll_base = self._ece_and_nll_np(x_np, y_np, 1.0)

        if class_balanced:
            counts = np.bincount(y_np, minlength=c_dim).astype(np.float64)
            present = counts > 0
            mean_cnt = float(counts[present].mean()) if np.any(present) else 1.0
            cls_w = np.ones(c_dim, dtype=np.float32)
            if np.any(present):
                raw_w = (mean_cnt / np.maximum(counts[present], 1.0)) ** 0.25
                cls_w[present] = np.clip(raw_w, 0.65, 2.20).astype(np.float32)
            sample_w = torch.from_numpy(cls_w[y_np]).to(dev)
        else:
            sample_w = torch.ones(len(y_np), dtype=torch.float32, device=dev)

        x_t = torch.from_numpy(x_np).to(dev)
        y_t = torch.from_numpy(y_np).to(dev)
        w_sum = sample_w.sum().clamp(min=1.0)

        param = self.log_temps[param_key]
        opt = torch.optim.LBFGS([param], lr=0.1, max_iter=max_iter, line_search_fn="strong_wolfe")

        def _closure() -> torch.Tensor:
            opt.zero_grad()
            t = torch.exp(param).clamp(min=0.45, max=2.80)
            ce = F.cross_entropy(x_t / t, y_t, reduction="none")
            reg = 0.015 * (param ** 2).sum()
            loss = (ce * sample_w).sum() / w_sum + reg
            loss.backward()
            return loss

        opt.step(_closure)
        t_lbfgs = float(torch.exp(param.detach()).clamp(0.45, 2.80).item())

        cand_ts = np.unique(np.append(np.linspace(0.50, 2.50, 161), [1.0, t_lbfgs]))
        best_t = 1.0
        best_obj = ece_base + 0.015 * nll_base
        for tc in cand_ts:
            ec, nl = self._ece_and_nll_np(x_np, y_np, float(tc))
            if ec <= ece_base + 1e-7 and nl <= nll_base + 0.02:
                obj = ec + 0.015 * nl
                if obj < best_obj - 1e-9:
                    best_obj = obj
                    best_t = float(tc)

        with torch.no_grad():
            param.fill_(math.log(max(0.45, min(2.80, best_t))))
        return float(torch.exp(param).item())


def compute_max_possible_score_v12(
    score_type: str,
    num_classes: int,
    lambda_reg: float = 0.005,
) -> float:
    base = 2.0 if score_type in ("aps", "cum_raps") else 1.0
    return float(base + float(max(num_classes, 1)) * max(float(lambda_reg), 0.01) + 0.25)


def compute_lac_nonconformity_matrix(probs: np.ndarray) -> np.ndarray:
    p = np.asarray(probs, dtype=np.float64)
    return 1.0 - p


def compute_rr_lac_nonconformity_matrix(
    probs: np.ndarray,
    lambda_reg: float = 0.005,
    k_reg: int = 1,
) -> np.ndarray:
    p = np.asarray(probs, dtype=np.float64)
    n, c_dim = p.shape
    if n == 0:
        return np.zeros((0, c_dim), dtype=np.float64)
    desc_order = np.argsort(-p, axis=1, kind="mergesort")
    ranks = np.empty_like(desc_order)
    row_idx = np.arange(n)[:, None]
    ranks[row_idx, desc_order] = np.arange(1, c_dim + 1)[None, :]
    return (1.0 - p) + float(lambda_reg) * np.maximum(0, ranks - int(k_reg))


def compute_cumulative_raps_nonconformity_matrix(
    probs: np.ndarray,
    lambda_raps: float = 0.005,
    k_reg: int = 1,
    randomized: bool = False,
    seed: int = 42,
) -> np.ndarray:
    p = np.asarray(probs, dtype=np.float64)
    n, c_dim = p.shape
    if n == 0:
        return np.zeros((0, c_dim), dtype=np.float64)

    desc_order = np.argsort(-p, axis=1, kind="mergesort")
    row_idx = np.arange(n)[:, None]
    p_sorted = p[row_idx, desc_order]
    cum_before = np.cumsum(p_sorted, axis=1) - p_sorted

    if randomized:
        rng = np.random.default_rng(seed)
        u = rng.uniform(0.0, 1.0, size=(n, c_dim))
    else:
        u = np.ones((n, c_dim), dtype=np.float64)

    ranks_sorted = np.arange(1, c_dim + 1, dtype=np.float64)[None, :]
    reg_sorted = float(lambda_raps) * np.maximum(0.0, ranks_sorted - float(k_reg))
    scores_sorted = cum_before + u * p_sorted + reg_sorted

    scores = np.empty_like(scores_sorted)
    scores[row_idx, desc_order] = scores_sorted
    return scores


def compute_cumulative_raps_test_matrix(
    probs: np.ndarray,
    lambda_raps: float = 0.005,
    k_reg: int = 1,
) -> np.ndarray:
    p = np.asarray(probs, dtype=np.float64)
    n, c_dim = p.shape
    if n == 0:
        return np.zeros((0, c_dim), dtype=np.float64)
    desc_order = np.argsort(-p, axis=1, kind="mergesort")
    row_idx = np.arange(n)[:, None]
    p_sorted = p[row_idx, desc_order]
    cum_before = np.cumsum(p_sorted, axis=1) - p_sorted
    ranks_sorted = np.arange(1, c_dim + 1, dtype=np.float64)[None, :]
    reg_sorted = float(lambda_raps) * np.maximum(0.0, ranks_sorted - float(k_reg))
    scores_sorted = cum_before + reg_sorted
    scores = np.empty_like(scores_sorted)
    scores[row_idx, desc_order] = scores_sorted
    return scores


def compute_nonconformity_matrix_v12(
    probs: np.ndarray,
    score_type: str = "rr_lac",
    lambda_reg: float = 0.005,
    k_reg: int = 1,
    is_test: bool = False,
) -> np.ndarray:
    p = np.asarray(probs, dtype=np.float64)
    if score_type == "lac":
        return compute_lac_nonconformity_matrix(p)
    if score_type == "aps":
        if is_test:
            return compute_cumulative_raps_test_matrix(p, lambda_raps=0.0, k_reg=1)
        return compute_cumulative_raps_nonconformity_matrix(p, lambda_raps=0.0, k_reg=1)
    if score_type == "cum_raps":
        if is_test:
            return compute_cumulative_raps_test_matrix(p, lambda_raps=lambda_reg, k_reg=k_reg)
        return compute_cumulative_raps_nonconformity_matrix(p, lambda_raps=lambda_reg, k_reg=k_reg)
    return compute_rr_lac_nonconformity_matrix(p, lambda_reg=lambda_reg, k_reg=k_reg)


def _bootstrap_donor_ci95(
    donor_vals: Sequence[float],
    n_boot: int = 2000,
    seed: int = 42,
) -> Tuple[float, float]:
    arr = np.asarray(list(donor_vals), dtype=np.float64)
    m = len(arr)
    if m == 0:
        return 0.0, 0.0
    if m == 1:
        v = round(float(arr[0]), 5)
        return v, v
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, m, size=(n_boot, m))
    means = arr[idx].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return round(float(lo), 5), round(float(hi), 5)


def required_donors_for_exact_lee(alpha: float) -> int:
    if alpha <= 0.0:
        return 10**9
    if alpha >= 1.0:
        return 0
    return int(math.ceil((1.0 / float(alpha)) - 1e-12) - 1)


def compute_vovk_cell_quantile(scores: np.ndarray, alpha: float, max_possible_score: float = 2.50) -> float:
    if alpha <= 0.0:
        return float(max_possible_score)
    if alpha >= 1.0:
        return -1.0
    n = int(len(scores))
    if n == 0:
        return float(max_possible_score)
    k = int(math.ceil((n + 1.0) * (1.0 - float(alpha)) - 1e-12))
    if k <= 0:
        return -1.0
    if k > n:
        return float(max_possible_score)
    s_sorted = np.sort(np.asarray(scores, dtype=np.float64))
    return float(s_sorted[k - 1])


def compute_hierarchical_lee2023_donor_quantile(
    scores: np.ndarray,
    donors: np.ndarray,
    alpha: float,
    max_possible_score: float = 2.50,
) -> Tuple[float, int, bool]:
    if alpha <= 0.0:
        u_c = int(len(np.unique(donors))) if len(scores) > 0 and len(donors) == len(scores) else 0
        return float(max_possible_score), u_c, False
    if alpha >= 1.0:
        u_c = int(len(np.unique(donors))) if len(scores) > 0 and len(donors) == len(scores) else 0
        return -1.0, u_c, True

    n = int(len(scores))
    if n == 0 or len(donors) != n:
        return float(max_possible_score), 0, False

    u_vals, inv, counts = np.unique(np.asarray(donors), return_inverse=True, return_counts=True)
    u_cnt = int(len(u_vals))
    min_u_req = required_donors_for_exact_lee(alpha)
    k_don = int(math.ceil((u_cnt + 1.0) * (1.0 - float(alpha)) - 1e-12))
    if k_don <= 0:
        return -1.0, u_cnt, True
    if u_cnt < min_u_req or u_cnt <= 0 or k_don > u_cnt:
        return float(max_possible_score), u_cnt, False

    sc_arr = np.asarray(scores, dtype=np.float64)
    order = np.argsort(sc_arr, kind="mergesort")
    s_ord = sc_arr[order]
    donor_unit_w = 1.0 / counts[inv[order]].astype(np.float64)
    cum_units = np.cumsum(donor_unit_w)
    cum_units[-1] = float(u_cnt)

    idx = int(np.searchsorted(cum_units, float(k_don) - 1e-12, side="left"))
    idx = min(max(0, idx), n - 1)
    q_lee = float(s_ord[idx])
    return q_lee, u_cnt, True


def compute_two_stage_donor_summary_quantile(
    scores: np.ndarray,
    donors: np.ndarray,
    alpha: float,
    alpha_in_frac: float = 0.50,
    max_possible_score: float = 2.50,
) -> Tuple[float, int, bool]:
    n = int(len(scores))
    if n == 0 or len(donors) != n or alpha <= 0.0:
        return float(max_possible_score), 0, False
    if alpha >= 1.0:
        return -1.0, int(len(np.unique(donors))), True

    d_str = np.asarray(donors)
    u_vals, inv = np.unique(d_str, return_inverse=True)
    u_cnt = int(len(u_vals))

    alpha_in = float(alpha) * float(np.clip(alpha_in_frac, 0.10, 0.90))
    alpha_out = (float(alpha) - alpha_in) / max(1.0 - alpha_in, 1e-12)
    k_out = int(math.ceil((u_cnt + 1.0) * (1.0 - alpha_out) - 1e-12))
    if k_out > u_cnt or u_cnt <= 0:
        return float(max_possible_score), u_cnt, False
    if k_out <= 0:
        return -1.0, u_cnt, True

    order_u = np.argsort(inv, kind="mergesort")
    inv_sorted = inv[order_u]
    scores_sorted = np.asarray(scores, dtype=np.float64)[order_u]
    splits = np.flatnonzero(np.diff(inv_sorted)) + 1
    groups = np.split(scores_sorted, splits)
    donor_qs = np.array([float(np.quantile(g_s, 1.0 - alpha_in, method="higher")) for g_s in groups], dtype=np.float64)

    q_sorted = np.sort(donor_qs)
    return float(q_sorted[k_out - 1]), u_cnt, True


def classify_stratum_validity(
    u_donors: int,
    n_cells: int,
    alpha: float,
    q_deployed: float,
    q_exact_candidate: float,
    max_score: float,
    cluster_method: str = "lee_2023",
) -> Tuple[str, bool, bool]:
    if alpha >= 1.0:
        return "exact_alpha_ge_one", True, False
    if alpha <= 0.0:
        is_triv = q_deployed >= max_score - 1e-12
        return ("exact_alpha_le_zero_trivial_bound", True, True) if is_triv else ("heuristic_capped", False, False)

    min_u = required_donors_for_exact_lee(alpha)
    is_triv = bool(q_deployed >= max_score - 1e-12)

    if n_cells <= 0:
        if is_triv:
            return "exact_unobserved_trivial_bound", True, True
        return "heuristic_unobserved_fallback", False, False

    if u_donors < min_u:
        if is_triv:
            return "exact_sparse_trivial_bound", True, True
        return "heuristic_sparse_shrinkage", False, False

    if q_deployed + 1e-14 >= q_exact_candidate:
        tag = "exact_two_stage_donor_cluster" if cluster_method == "two_stage" else "exact_hierarchical_donor_cluster"
        return tag, True, is_triv

    return "heuristic_downward_capped", False, False


def fit_hierarchical_doubly_mondrian_cutoffs_v12(
    probs: np.ndarray,
    labels: np.ndarray,
    specimen_true: Optional[np.ndarray] = None,
    specimen_pred: Optional[np.ndarray] = None,
    donor_ids: Optional[np.ndarray] = None,
    num_classes: int = 6,
    alphas: Sequence[float] = DEFAULT_ALPHAS_V12,
    score_type: str = "rr_lac",
    lambda_reg: float = 0.005,
    k_reg: int = 1,
    cluster_method: str = "lee_2023",
    strict_infinite_sparse_donors: bool = False,
    store_calibration_scores: bool = False,
) -> Dict[str, Any]:
    max_score = compute_max_possible_score_v12(score_type, num_classes, lambda_reg=lambda_reg)
    labels_arr = np.asarray(labels, dtype=np.int64)
    valid = (labels_arr >= 0) & (labels_arr < num_classes)
    p_v = np.asarray(probs[valid], dtype=np.float64) if len(labels_arr) > 0 else np.zeros((0, num_classes), dtype=np.float64)
    y_v = labels_arr[valid]
    s_true_v = (
        np.asarray(specimen_true[valid], dtype=np.int64)
        if specimen_true is not None and len(specimen_true) == len(labels_arr)
        else np.full(len(y_v), -1, dtype=np.int64)
    )
    s_pred_v = (
        np.asarray(specimen_pred[valid], dtype=np.int64)
        if specimen_pred is not None and len(specimen_pred) == len(labels_arr)
        else s_true_v.copy()
    )
    if donor_ids is not None and len(donor_ids) == len(labels_arr):
        d_v_raw = normalize_donor_ids_v12(np.asarray(donor_ids)[valid])
    else:
        d_v_raw = np.asarray([f"cell_{i}" for i in range(len(y_v))], dtype=str)

    n_total = int(len(y_v))
    if n_total > 0:
        u_uniq, d_v = np.unique(d_v_raw, return_inverse=True)
        u_total = int(len(u_uniq))
    else:
        d_v = np.zeros(0, dtype=np.int64)
        u_total = 0

    s_mat = compute_nonconformity_matrix_v12(
        p_v, score_type=score_type, lambda_reg=lambda_reg, k_reg=k_reg, is_test=False
    )
    true_scores = s_mat[np.arange(n_total), y_v] if n_total > 0 else np.zeros(0, dtype=np.float64)

    s_part_v = np.where((s_pred_v == 0) | (s_pred_v == 1), s_pred_v, -1)

    cls_cnt: List[int] = []
    cls_cnt_wb: List[int] = []
    cls_cnt_pb: List[int] = []
    cls_u: List[int] = []
    cls_u_wb: List[int] = []
    cls_u_pb: List[int] = []
    eps_wb: List[Optional[float]] = []
    eps_pb: List[Optional[float]] = []

    for c in range(num_classes):
        mc = y_v == c
        mc_wb = mc & (s_part_v == 0)
        mc_pb = mc & (s_part_v == 1)
        mc_true_wb = mc & (s_true_v == 0)
        mc_true_pb = mc & (s_true_v == 1)
        cls_cnt.append(int(mc.sum()))
        cls_cnt_wb.append(int(mc_wb.sum()))
        cls_cnt_pb.append(int(mc_pb.sum()))
        cls_u.append(int(len(np.unique(d_v[mc]))) if np.any(mc) else 0)
        cls_u_wb.append(int(len(np.unique(d_v[mc_wb]))) if np.any(mc_wb) else 0)
        cls_u_pb.append(int(len(np.unique(d_v[mc_pb]))) if np.any(mc_pb) else 0)
        eps_wb.append(round(float((s_pred_v[mc_true_wb] != 0).mean()), 5) if np.any(mc_true_wb) else None)
        eps_pb.append(round(float((s_pred_v[mc_true_pb] != 1).mean()), 5) if np.any(mc_true_pb) else None)

    known_sp = (s_true_v == 0) | (s_true_v == 1)
    eps_global = round(float((s_pred_v[known_sp] != s_true_v[known_sp]).mean()), 5) if np.any(known_sp) else 0.0

    if score_type == "rr_lac":
        op_zero_prob_guard = (1.0 + 1.2 * float(lambda_reg)) if num_classes <= 3 else (1.0 + 0.6 * float(lambda_reg))
    elif score_type in ("aps", "cum_raps"):
        op_zero_prob_guard = 0.9965
    else:
        op_zero_prob_guard = 0.9950

    def _fit_one_stratum(
        sc_sub: np.ndarray,
        dn_sub: np.ndarray,
        a_val: float,
        fallback_heur_q: float,
    ) -> Tuple[float, float, float, int]:
        n_s = int(len(sc_sub))
        if n_s == 0:
            q_heur = max_score if strict_infinite_sparse_donors else float(min(fallback_heur_q, op_zero_prob_guard))
            return float(max_score), float(q_heur), float(max_score), 0

        q_cell = compute_vovk_cell_quantile(sc_sub, a_val, max_possible_score=max_score)
        q_lee, u_s, is_lee_valid = compute_hierarchical_lee2023_donor_quantile(
            sc_sub, dn_sub, a_val, max_possible_score=max_score
        )
        q_2st, _, is_2st_valid = compute_two_stage_donor_summary_quantile(
            sc_sub, dn_sub, a_val, max_possible_score=max_score
        )

        if cluster_method == "two_stage":
            q_exact = float(max(q_cell, q_2st)) if is_2st_valid else float(max_score)
            is_supported = is_2st_valid
        else:
            q_exact = float(max(q_cell, q_lee)) if is_lee_valid else float(max_score)
            is_supported = is_lee_valid

        if strict_infinite_sparse_donors:
            return q_exact, q_exact, float(q_2st), u_s

        if is_supported:
            q_heur = float(min(q_exact, op_zero_prob_guard))
            return q_exact, q_heur, float(q_2st), u_s

        q_emp_cell = float(np.clip(np.quantile(sc_sub, min(1.0, 1.0 - 0.5 * float(a_val)), method="higher"), 0.0, max_score))
        u_vals, inv, cnts = np.unique(dn_sub, return_inverse=True, return_counts=True)
        w_emp = 1.0 / (float(len(u_vals)) * cnts[inv].astype(np.float64))
        w_emp /= float(w_emp.sum())
        ord_i = np.argsort(sc_sub, kind="mergesort")
        cw = np.cumsum(w_emp[ord_i])
        cw[-1] = 1.0
        tau_emp = min(1.0, ((float(len(u_vals)) + 0.5) * (1.0 - float(a_val))) / max(1.0, float(len(u_vals))))
        idx_e = min(max(0, int(np.searchsorted(cw, tau_emp - 1e-12, side="left"))), n_s - 1)
        q_emp_don = float(np.clip(sc_sub[ord_i][idx_e], 0.0, max_score))
        local_guard = (
            (1.0 + 2.4 * float(lambda_reg))
            if (score_type == "rr_lac" and len(u_vals) <= 4 and q_emp_don > op_zero_prob_guard)
            else op_zero_prob_guard
        )
        q_shrunk = max(
            min(q_cell, local_guard),
            min(q_emp_cell, local_guard),
            min(q_emp_don, local_guard),
            min(fallback_heur_q, op_zero_prob_guard),
        )
        return q_exact, float(np.clip(q_shrunk, 0.0, max_score)), float(q_2st), u_s

    sorted_alphas = sorted(float(x) for x in set(alphas) if 0.0 < float(x) < 1.0)
    by_alpha: Dict[str, Any] = {}
    alpha_keys_ordered: List[str] = []

    for a in sorted_alphas:
        min_u_req = required_donors_for_exact_lee(a)
        q_marg_cell = compute_vovk_cell_quantile(true_scores, a, max_possible_score=max_score)
        q_marg_lee, _, marg_valid = compute_hierarchical_lee2023_donor_quantile(
            true_scores, d_v, a, max_possible_score=max_score
        )
        q_marg_exact = float(max(q_marg_cell, q_marg_lee)) if (marg_valid and n_total > 0) else float(max_score)
        q_marg_heur = float(min(q_marg_exact, op_zero_prob_guard)) if marg_valid else float(min(q_marg_cell, op_zero_prob_guard))

        well_qs: List[float] = []
        for c in range(num_classes):
            if cls_u[c] >= min_u_req and cls_cnt[c] >= 1:
                ql, _, ok_l = compute_hierarchical_lee2023_donor_quantile(
                    true_scores[y_v == c], d_v[y_v == c], a, max_possible_score=max_score
                )
                qc = compute_vovk_cell_quantile(true_scores[y_v == c], a, max_possible_score=max_score)
                if ok_l:
                    well_qs.append(max(qc, ql))
        fb_heur_ref = float(np.percentile(well_qs, 90.0)) if well_qs else q_marg_heur

        q_glob_ex_l: List[float] = []
        q_wb_ex_l: List[float] = []
        q_pb_ex_l: List[float] = []
        q_glob_he_l: List[float] = []
        q_wb_he_l: List[float] = []
        q_pb_he_l: List[float] = []
        q_2st_l: List[float] = []

        for c in range(num_classes):
            mc = y_v == c
            qg_ex, qg_he, q2g, _ = _fit_one_stratum(true_scores[mc], d_v[mc], a, fb_heur_ref)

            mc_wb = mc & (s_part_v == 0)
            qwb_ex, qwb_he, _, _ = _fit_one_stratum(true_scores[mc_wb], d_v[mc_wb], a, qg_he)
            if int(mc_wb.sum()) < 10 and not strict_infinite_sparse_donors:
                qwb_he = qg_he

            mc_pb = mc & (s_part_v == 1)
            qpb_ex, qpb_he, _, _ = _fit_one_stratum(true_scores[mc_pb], d_v[mc_pb], a, qg_he)
            if int(mc_pb.sum()) < 10 and not strict_infinite_sparse_donors:
                qpb_he = qg_he

            q_glob_ex_l.append(float(qg_ex))
            q_wb_ex_l.append(float(qwb_ex))
            q_pb_ex_l.append(float(qpb_ex))
            q_glob_he_l.append(float(qg_he))
            q_wb_he_l.append(float(qwb_he))
            q_pb_he_l.append(float(qpb_he))
            q_2st_l.append(float(q2g))

        akey = f"{a:.4f}".rstrip("0").rstrip(".") if (a * 100) % 1 != 0 else f"{a:.2f}"
        alpha_keys_ordered.append(akey)
        by_alpha[akey] = {
            "alpha": float(a),
            "min_donors_for_exact_cluster_bound": int(min_u_req),
            "max_possible_score": float(max_score),
            "q_hat_marginal": float(q_marg_exact),
            "q_hat_marginal_exact": float(q_marg_exact),
            "q_hat_marginal_heuristic": float(q_marg_heur),
            "q_hat_marginal_cell_only": float(q_marg_cell),
            "q_hat_mondrian": list(q_glob_ex_l),
            "q_hat_mondrian_wb": list(q_wb_ex_l),
            "q_hat_mondrian_pbmc": list(q_pb_ex_l),
            "q_hat_mondrian_exact": list(q_glob_ex_l),
            "q_hat_mondrian_wb_exact": list(q_wb_ex_l),
            "q_hat_mondrian_pbmc_exact": list(q_pb_ex_l),
            "q_hat_mondrian_heuristic": list(q_glob_he_l),
            "q_hat_mondrian_wb_heuristic": list(q_wb_he_l),
            "q_hat_mondrian_pbmc_heuristic": list(q_pb_he_l),
            "q_hat_two_stage_donor": list(q_2st_l),
            "class_counts": cls_cnt,
            "class_counts_wb": cls_cnt_wb,
            "class_counts_pbmc": cls_cnt_pb,
            "donor_counts": cls_u,
            "donor_counts_wb": cls_u_wb,
            "donor_counts_pbmc": cls_u_pb,
            "specimen_error_eps_wb": eps_wb,
            "specimen_error_eps_pbmc": eps_pb,
            "specimen_error_eps_global": eps_global,
        }

    for idx_k in range(len(alpha_keys_ordered) - 2, -1, -1):
        cur_e = by_alpha[alpha_keys_ordered[idx_k]]
        nxt_e = by_alpha[alpha_keys_ordered[idx_k + 1]]
        for sfield in ("q_hat_marginal", "q_hat_marginal_exact", "q_hat_marginal_heuristic"):
            cur_e[sfield] = float(max(float(cur_e[sfield]), float(nxt_e[sfield])))
        for vfield in (
            "q_hat_mondrian",
            "q_hat_mondrian_wb",
            "q_hat_mondrian_pbmc",
            "q_hat_mondrian_exact",
            "q_hat_mondrian_wb_exact",
            "q_hat_mondrian_pbmc_exact",
            "q_hat_mondrian_heuristic",
            "q_hat_mondrian_wb_heuristic",
            "q_hat_mondrian_pbmc_heuristic",
        ):
            cur_e[vfield] = [
                float(max(float(v_cur), float(v_nxt)))
                for v_cur, v_nxt in zip(cur_e[vfield], nxt_e[vfield])
            ]

    for akey in alpha_keys_ordered:
        ent = by_alpha[akey]
        a_f = float(ent["alpha"])
        reg_g_ex, reg_wb_ex, reg_pb_ex = [], [], []
        reg_g_he, reg_wb_he, reg_pb_he = [], [], []
        guar_g_ex, guar_wb_ex, guar_pb_ex = [], [], []
        guar_g_he, guar_wb_he, guar_pb_he = [], [], []

        for c in range(num_classes):
            rg_e, gg_e, _ = classify_stratum_validity(
                cls_u[c], cls_cnt[c], a_f, ent["q_hat_mondrian_exact"][c], ent["q_hat_mondrian_exact"][c], max_score, cluster_method
            )
            rwb_e, gwb_e, _ = classify_stratum_validity(
                cls_u_wb[c], cls_cnt_wb[c], a_f, ent["q_hat_mondrian_wb_exact"][c], ent["q_hat_mondrian_wb_exact"][c], max_score, cluster_method
            )
            rpb_e, gpb_e, _ = classify_stratum_validity(
                cls_u_pb[c], cls_cnt_pb[c], a_f, ent["q_hat_mondrian_pbmc_exact"][c], ent["q_hat_mondrian_pbmc_exact"][c], max_score, cluster_method
            )

            rg_h, gg_h, _ = classify_stratum_validity(
                cls_u[c], cls_cnt[c], a_f, ent["q_hat_mondrian_heuristic"][c], ent["q_hat_mondrian_exact"][c], max_score, cluster_method
            )
            rwb_h, gwb_h, _ = classify_stratum_validity(
                cls_u_wb[c], cls_cnt_wb[c], a_f, ent["q_hat_mondrian_wb_heuristic"][c], ent["q_hat_mondrian_wb_exact"][c], max_score, cluster_method
            )
            rpb_h, gpb_h, _ = classify_stratum_validity(
                cls_u_pb[c], cls_cnt_pb[c], a_f, ent["q_hat_mondrian_pbmc_heuristic"][c], ent["q_hat_mondrian_pbmc_exact"][c], max_score, cluster_method
            )

            reg_g_ex.append(rg_e)
            reg_wb_ex.append(rwb_e)
            reg_pb_ex.append(rpb_e)
            guar_g_ex.append(gg_e)
            guar_wb_ex.append(gwb_e)
            guar_pb_ex.append(gpb_e)

            reg_g_he.append(rg_h)
            reg_wb_he.append(rwb_h)
            reg_pb_he.append(rpb_h)
            guar_g_he.append(gg_h)
            guar_wb_he.append(gwb_h)
            guar_pb_he.append(gpb_h)

        ent["validity_regime_global"] = reg_g_ex
        ent["validity_regime_wb"] = reg_wb_ex
        ent["validity_regime_pbmc"] = reg_pb_ex
        ent["validity_regime_global_exact"] = reg_g_ex
        ent["validity_regime_wb_exact"] = reg_wb_ex
        ent["validity_regime_pbmc_exact"] = reg_pb_ex
        ent["guaranteed_finite_sample_global_exact"] = guar_g_ex
        ent["guaranteed_finite_sample_wb_exact"] = guar_wb_ex
        ent["guaranteed_finite_sample_pbmc_exact"] = guar_pb_ex

        ent["validity_regime_global_heuristic"] = reg_g_he
        ent["validity_regime_wb_heuristic"] = reg_wb_he
        ent["validity_regime_pbmc_heuristic"] = reg_pb_he
        ent["guaranteed_finite_sample_global_heuristic"] = guar_g_he
        ent["guaranteed_finite_sample_wb_heuristic"] = guar_wb_he
        ent["guaranteed_finite_sample_pbmc_heuristic"] = guar_pb_he

    q05 = float(by_alpha.get("0.05", {}).get("q_hat_marginal_exact", max_score))
    q10 = float(by_alpha.get("0.10", {}).get("q_hat_marginal_exact", max_score))
    obs_eps = [e for e in (eps_wb + eps_pb) if e is not None]
    eps_max = round(float(max(obs_eps)), 5) if obs_eps else eps_global

    payload: Dict[str, Any] = {
        "conformal_contract_version": CONFORMAL_CONTRACT_VERSION_V12,
        "q_hat": q05,
        "q_hat_alpha_0_05": q05,
        "q_hat_alpha_0_10": q10,
        "max_possible_score": float(max_score),
        "nominal_alpha": 0.05,
        "score_type": score_type,
        "lambda_raps": float(lambda_reg),
        "lambda_reg": float(lambda_reg),
        "k_reg": int(k_reg),
        "num_classes": int(num_classes),
        "non_empty_top1": bool(score_type != "lac"),
        "calibration_method": f"hierarchical_{cluster_method}_doubly_mondrian_{score_type}_v12_r1",
        "n_cal_total": int(n_total),
        "u_cal_donors_total": int(u_total),
        "class_counts": cls_cnt,
        "class_counts_wb": cls_cnt_wb,
        "class_counts_pbmc": cls_cnt_pb,
        "donor_counts": cls_u,
        "donor_counts_wb": cls_u_wb,
        "donor_counts_pbmc": cls_u_pb,
        "specimen_error_eps_wb": eps_wb,
        "specimen_error_eps_pbmc": eps_pb,
        "specimen_error_eps_global": eps_global,
        "specimen_error_eps_max": eps_max,
        "by_alpha": by_alpha,
    }
    if store_calibration_scores:
        payload["_calibration_arrays"] = {
            "true_scores": true_scores.tolist(),
            "y_v": y_v.tolist(),
            "s_part_v": s_part_v.tolist(),
            "d_v": d_v.tolist(),
            "cluster_method": cluster_method,
        }
    return payload


def audit_serialized_conformal_cutoffs_v12(cutoffs_obj: Dict[str, Any]) -> Dict[str, Any]:
    total_checked = 0
    violations: List[Dict[str, Any]] = []

    def _walk(node: Any, path: str) -> None:
        nonlocal total_checked
        if not isinstance(node, dict):
            return
        if "by_alpha" in node and isinstance(node["by_alpha"], dict):
            max_sc = float(node.get("max_possible_score", 1.09))
            for ak, ent in node["by_alpha"].items():
                if not isinstance(ent, dict):
                    continue
                a_val = float(ent.get("alpha", 0.05))
                min_u = int(ent.get("min_donors_for_exact_cluster_bound", required_donors_for_exact_lee(a_val)))
                checks = [
                    ("global_exact", ent.get("q_hat_mondrian", []), ent.get("q_hat_mondrian_exact", []), ent.get("validity_regime_global", []), ent.get("donor_counts", [])),
                    ("wb_exact", ent.get("q_hat_mondrian_wb", []), ent.get("q_hat_mondrian_wb_exact", []), ent.get("validity_regime_wb", []), ent.get("donor_counts_wb", [])),
                    ("pbmc_exact", ent.get("q_hat_mondrian_pbmc", []), ent.get("q_hat_mondrian_pbmc_exact", []), ent.get("validity_regime_pbmc", []), ent.get("donor_counts_pbmc", [])),
                    ("global_heur", ent.get("q_hat_mondrian_heuristic", []), ent.get("q_hat_mondrian_exact", []), ent.get("validity_regime_global_heuristic", []), ent.get("donor_counts", [])),
                    ("wb_heur", ent.get("q_hat_mondrian_wb_heuristic", []), ent.get("q_hat_mondrian_wb_exact", []), ent.get("validity_regime_wb_heuristic", []), ent.get("donor_counts_wb", [])),
                    ("pbmc_heur", ent.get("q_hat_mondrian_pbmc_heuristic", []), ent.get("q_hat_mondrian_pbmc_exact", []), ent.get("validity_regime_pbmc_heuristic", []), ent.get("donor_counts_pbmc", [])),
                ]
                for tag_nm, q_dep_l, q_ex_l, reg_l, u_l in checks:
                    if not (q_dep_l and reg_l and len(q_dep_l) == len(reg_l)):
                        continue
                    for c_i, (qd, reg_s) in enumerate(zip(q_dep_l, reg_l)):
                        total_checked += 1
                        qe = float(q_ex_l[c_i]) if c_i < len(q_ex_l) else float(qd)
                        uc = int(u_l[c_i]) if c_i < len(u_l) else 0
                        if str(reg_s).startswith("exact"):
                            if float(qd) + 1e-12 < qe:
                                violations.append({
                                    "path": f"{path}.by_alpha[{ak}].{tag_nm}[{c_i}]",
                                    "reason": "deployed_q_below_exact_q",
                                    "q_deployed": float(qd),
                                    "q_exact": qe,
                                    "regime": str(reg_s),
                                })
                            if uc < min_u and float(qd) + 1e-9 < max_sc:
                                violations.append({
                                    "path": f"{path}.by_alpha[{ak}].{tag_nm}[{c_i}]",
                                    "reason": "insufficient_donors_without_trivial_bound",
                                    "u_donors": uc,
                                    "min_u_required": min_u,
                                    "q_deployed": float(qd),
                                    "max_score": max_sc,
                                    "regime": str(reg_s),
                                })
            return
        for k, v in node.items():
            if k != "_calibration_arrays" and isinstance(v, dict):
                _walk(v, f"{path}.{k}" if path else str(k))

    _walk(cutoffs_obj, "")
    return {
        "passed": len(violations) == 0,
        "total_serialized_strata_checked": total_checked,
        "n_violations": len(violations),
        "violations": violations[:50],
    }


def _lookup_alpha_entry(by_a: Dict[str, Any], alpha: float) -> Optional[Dict[str, Any]]:
    for k_cand in (
        f"{alpha:.2f}",
        f"{alpha:.3f}".rstrip("0").rstrip("."),
        f"{alpha:.4f}".rstrip("0").rstrip("."),
    ):
        if k_cand in by_a:
            return by_a[k_cand]
    for _, ent in by_a.items():
        if isinstance(ent, dict) and "alpha" in ent and abs(float(ent["alpha"]) - float(alpha)) <= 1e-12:
            return ent
    return None


def get_conformal_q_vector_v12(
    head_cutoff_dict: Union[float, Dict[str, Any]],
    num_classes: int,
    alpha: float = 0.05,
    specimen_id: Optional[int] = None,
    mondrian_mode: str = "doubly_mondrian",
    strict_exact_fallback: Optional[bool] = None,
    *,
    conformal_mode: Optional[str] = None,
    on_unsupported_alpha: str = "trivial_max",
    return_metadata: bool = False,
) -> Any:
    eff_mode = normalize_conformal_mode(conformal_mode, strict_exact_fallback)
    eff_a = float(alpha if alpha is not None else 0.05)

    if not isinstance(head_cutoff_dict, dict):
        q_fb = float(head_cutoff_dict)
        meta_fb = {
            "conformal_mode": "heuristic",
            "guaranteed_finite_sample": False,
            "alpha_resolution": "uncalibrated_scalar_constant",
            "validity_regimes": ["heuristic_scalar_constant"] * num_classes,
            "donor_counts": [0] * num_classes,
        }
        qv_fb = np.full(num_classes, q_fb, dtype=np.float64)
        return (qv_fb, q_fb, meta_fb) if return_metadata else (qv_fb, q_fb)

    stype = str(head_cutoff_dict.get("score_type", "rr_lac"))
    lam = float(head_cutoff_dict.get("lambda_reg", head_cutoff_dict.get("lambda_raps", 0.005)))
    max_score = float(head_cutoff_dict.get("max_possible_score", compute_max_possible_score_v12(stype, num_classes, lam)))

    if eff_a <= 0.0:
        qv0 = np.full(num_classes, max_score, dtype=np.float64)
        m0 = {
            "conformal_mode": eff_mode,
            "guaranteed_finite_sample": True,
            "alpha_resolution": "alpha_le_zero_trivial_bound",
            "validity_regimes": ["exact_alpha_le_zero_trivial_bound"] * num_classes,
            "donor_counts": list(head_cutoff_dict.get("donor_counts", [0] * num_classes)),
        }
        return (qv0, max_score, m0) if return_metadata else (qv0, max_score)

    if eff_a >= 1.0:
        qv1 = np.full(num_classes, -1.0, dtype=np.float64)
        m1 = {
            "conformal_mode": eff_mode,
            "guaranteed_finite_sample": True,
            "alpha_resolution": "alpha_ge_one",
            "validity_regimes": ["exact_alpha_ge_one"] * num_classes,
            "donor_counts": list(head_cutoff_dict.get("donor_counts", [0] * num_classes)),
        }
        return (qv1, -1.0, m1) if return_metadata else (qv1, -1.0)

    by_a = head_cutoff_dict.get("by_alpha", {})

    if eff_mode == "exact_clustered":
        cl_dict = head_cutoff_dict.get("clustered_exact")
        if isinstance(cl_dict, dict) and isinstance(cl_dict.get("by_alpha"), dict):
            by_a_cl = cl_dict["by_alpha"]
            avail_cl = sorted(
                (float(v["alpha"]), k, v)
                for k, v in by_a_cl.items()
                if isinstance(v, dict) and "alpha" in v and "q_hat_clustered_exact" in v
            )
            if avail_cl:
                if eff_a < avail_cl[0][0] - 1e-12:
                    if on_unsupported_alpha == "raise":
                        raise ValueError(
                            f"Requested alpha={eff_a} is strictly below minimum calibrated clustered grid alpha={avail_cl[0][0]}."
                        )
                    qv_triv = np.full(num_classes, max_score, dtype=np.float64)
                    meta_triv = {
                        "conformal_mode": "exact_clustered",
                        "guaranteed_finite_sample": True,
                        "alpha_resolution": "below_grid_min_conservative_trivial_bound",
                        "validity_regimes": ["exact_below_grid_min_trivial_bound"] * num_classes,
                        "donor_counts": list(head_cutoff_dict.get("donor_counts", [0] * num_classes)),
                    }
                    return (qv_triv, max_score, meta_triv) if return_metadata else (qv_triv, max_score)

                chosen_a, _chosen_k, chosen_ent = avail_cl[0]
                for a_g, k_g, ent_g in avail_cl:
                    if a_g <= eff_a + 1e-12:
                        chosen_a, _chosen_k, chosen_ent = a_g, k_g, ent_g
                    else:
                        break
                qv_cl = np.asarray(chosen_ent["q_hat_clustered_exact"], dtype=np.float64)
                if len(qv_cl) == num_classes:
                    res_lbl = (
                        "exact_clustered_grid_alpha"
                        if abs(chosen_a - eff_a) <= 1e-12
                        else f"exact_clustered_conservative_floor_alpha_{chosen_a:.4g}"
                    )
                    regs_cl = list(chosen_ent.get("validity_regime_clustered_exact", ["exact_clustered_donor_bound"] * num_classes))
                    u_cl = list(chosen_ent.get("class_effective_cluster_u_cal", [0] * num_classes))
                    qm_cl = float(np.median(qv_cl))
                    meta_cl = {
                        "conformal_mode": "exact_clustered",
                        "guaranteed_finite_sample": True,
                        "alpha_resolution": res_lbl,
                        "validity_regimes": regs_cl,
                        "donor_counts": u_cl,
                        "clusters": cl_dict.get("clusters", []),
                    }
                    return (qv_cl, qm_cl, meta_cl) if return_metadata else (qv_cl, qm_cl)

    def _extract_from_ent(ent: Dict[str, Any], a_lookup_label: str) -> Tuple[Optional[np.ndarray], float, Dict[str, Any]]:
        is_ex = eff_mode in ("exact", "exact_clustered")
        qm_k = "q_hat_marginal_exact" if (is_ex and "q_hat_marginal_exact" in ent) else (
            "q_hat_marginal_heuristic" if (not is_ex and "q_hat_marginal_heuristic" in ent) else "q_hat_marginal"
        )
        qm = float(ent.get(qm_k, max_score if is_ex else 0.95))

        if mondrian_mode == "marginal":
            u_tot = int(head_cutoff_dict.get("u_cal_donors_total", 0))
            n_tot = int(head_cutoff_dict.get("n_cal_total", 0))
            qe_m = float(ent.get("q_hat_marginal_exact", ent.get("q_hat_marginal", qm)))
            rg_m, guar_m, _ = classify_stratum_validity(u_tot, n_tot, float(ent.get("alpha", eff_a)), qm, qe_m, max_score)
            meta = {
                "conformal_mode": eff_mode,
                "guaranteed_finite_sample": bool(guar_m and is_ex),
                "alpha_resolution": a_lookup_label,
                "validity_regimes": [rg_m] * num_classes,
                "donor_counts": [u_tot] * num_classes,
            }
            return np.full(num_classes, qm, dtype=np.float64), qm, meta

        if mondrian_mode == "class_mondrian" or specimen_id not in (0, 1):
            base_q = "q_hat_mondrian_exact" if is_ex else "q_hat_mondrian_heuristic"
            fb_q = "q_hat_mondrian"
            reg_k = "validity_regime_global_exact" if is_ex else "validity_regime_global_heuristic"
            reg_fb = "validity_regime_global"
            u_k = "donor_counts"
            ex_ref_k = "q_hat_mondrian_exact"
        elif specimen_id == 0:
            base_q = "q_hat_mondrian_wb_exact" if is_ex else "q_hat_mondrian_wb_heuristic"
            fb_q = "q_hat_mondrian_wb"
            reg_k = "validity_regime_wb_exact" if is_ex else "validity_regime_wb_heuristic"
            reg_fb = "validity_regime_wb"
            u_k = "donor_counts_wb"
            ex_ref_k = "q_hat_mondrian_wb_exact"
        else:
            base_q = "q_hat_mondrian_pbmc_exact" if is_ex else "q_hat_mondrian_pbmc_heuristic"
            fb_q = "q_hat_mondrian_pbmc"
            reg_k = "validity_regime_pbmc_exact" if is_ex else "validity_regime_pbmc_heuristic"
            reg_fb = "validity_regime_pbmc"
            u_k = "donor_counts_pbmc"
            ex_ref_k = "q_hat_mondrian_pbmc_exact"

        vr = ent.get(base_q) if base_q in ent else ent.get(fb_q)
        if vr is None or len(vr) != num_classes:
            return None, qm, {}

        qv = np.asarray(vr, dtype=np.float64)
        u_vec = list(ent.get(u_k, head_cutoff_dict.get(u_k, [0] * num_classes)))
        ex_vec = ent.get(ex_ref_k, vr)
        regs = ent.get(reg_k) or ent.get(reg_fb)
        if not regs or len(regs) != num_classes:
            regs = []
            for c_i in range(num_classes):
                rc, _, _ = classify_stratum_validity(
                    int(u_vec[c_i]) if c_i < len(u_vec) else 0,
                    1 if (c_i < len(u_vec) and int(u_vec[c_i]) > 0) else 0,
                    float(ent.get("alpha", eff_a)),
                    float(qv[c_i]),
                    float(ex_vec[c_i]) if c_i < len(ex_vec) else float(qv[c_i]),
                    max_score,
                )
                regs.append(rc)

        all_guar = bool(is_ex and all(str(r).startswith("exact") for r in regs))
        meta = {
            "conformal_mode": eff_mode,
            "guaranteed_finite_sample": all_guar,
            "alpha_resolution": a_lookup_label,
            "validity_regimes": list(regs),
            "donor_counts": u_vec,
        }
        return qv, qm, meta

    ent_exact = _lookup_alpha_entry(by_a, eff_a)
    if ent_exact is not None:
        qv, qm, meta = _extract_from_ent(ent_exact, "exact_grid_alpha")
        if qv is not None:
            return (qv, qm, meta) if return_metadata else (qv, qm)

    cal_arrs = head_cutoff_dict.get("_calibration_arrays")
    if isinstance(cal_arrs, dict) and "true_scores" in cal_arrs:
        ts_np = np.asarray(cal_arrs["true_scores"], dtype=np.float64)
        yv_np = np.asarray(cal_arrs["y_v"], dtype=np.int64)
        sp_np = np.asarray(cal_arrs["s_part_v"], dtype=np.int64)
        dv_np = np.asarray(cal_arrs["d_v"], dtype=np.int64)
        cm_str = str(cal_arrs.get("cluster_method", "lee_2023"))
        sub_fit = _fit_from_precomputed_scores_single_alpha(
            ts_np, yv_np, sp_np, dv_np, num_classes, eff_a, stype, lam, cm_str, eff_mode == "exact"
        )
        qv, qm, meta = _extract_from_ent(sub_fit, "exact_recomputed_from_scores")
        if qv is not None:
            return (qv, qm, meta) if return_metadata else (qv, qm)

    grid_ents: List[Tuple[float, Dict[str, Any]]] = []
    for _, ent in by_a.items():
        if isinstance(ent, dict) and "alpha" in ent:
            qv_chk, _, _ = _extract_from_ent(ent, "check")
            if qv_chk is not None:
                grid_ents.append((float(ent["alpha"]), ent))

    if grid_ents:
        grid_ents.sort(key=lambda x: x[0])
        if eff_a < grid_ents[0][0] - 1e-12:
            if eff_mode in ("exact", "exact_clustered"):
                if on_unsupported_alpha == "raise":
                    raise ValueError(
                        f"Requested alpha={eff_a} is strictly below minimum calibrated grid alpha={grid_ents[0][0]}."
                    )
                qv_triv = np.full(num_classes, max_score, dtype=np.float64)
                meta_triv = {
                    "conformal_mode": eff_mode,
                    "guaranteed_finite_sample": True,
                    "alpha_resolution": "below_grid_min_conservative_trivial_bound",
                    "validity_regimes": ["exact_below_grid_min_trivial_bound"] * num_classes,
                    "donor_counts": list(head_cutoff_dict.get("donor_counts", [0] * num_classes)),
                }
                return (qv_triv, max_score, meta_triv) if return_metadata else (qv_triv, max_score)
            else:
                qv_h0, qm_h0, meta_h0 = _extract_from_ent(grid_ents[0][1], "heuristic_clamped_to_grid_min")
                meta_h0["guaranteed_finite_sample"] = False
                return (qv_h0, qm_h0, meta_h0) if return_metadata else (qv_h0, qm_h0)

        floor_ent = grid_ents[0][1]
        floor_a = grid_ents[0][0]
        for a_g, ent_g in grid_ents:
            if a_g <= eff_a + 1e-12:
                floor_a = a_g
                floor_ent = ent_g
            else:
                break
        qv_fl, qm_fl, meta_fl = _extract_from_ent(floor_ent, f"conservative_floor_grid_alpha_{floor_a:.4g}")
        if qv_fl is not None:
            return (qv_fl, qm_fl, meta_fl) if return_metadata else (qv_fl, qm_fl)

    if eff_mode in ("exact", "exact_clustered"):
        if on_unsupported_alpha == "raise":
            raise ValueError(
                f"Cutoff dictionary has no calibrated {num_classes}-class entry for exact conformal evaluation."
            )
        qv_uncal = np.full(num_classes, max_score, dtype=np.float64)
        meta_uncal = {
            "conformal_mode": eff_mode,
            "guaranteed_finite_sample": True,
            "alpha_resolution": "uncalibrated_dimension_trivial_bound",
            "validity_regimes": ["exact_uncalibrated_trivial_bound"] * num_classes,
            "donor_counts": [0] * num_classes,
        }
        return (qv_uncal, max_score, meta_uncal) if return_metadata else (qv_uncal, max_score)

    q_fb = float(head_cutoff_dict.get("q_hat", 0.95))
    qv_fb = np.full(num_classes, q_fb, dtype=np.float64)
    meta_fb = {
        "conformal_mode": "heuristic",
        "guaranteed_finite_sample": False,
        "alpha_resolution": "heuristic_fallback_scalar",
        "validity_regimes": ["heuristic_uncalibrated_fallback"] * num_classes,
        "donor_counts": [0] * num_classes,
    }
    return (qv_fb, q_fb, meta_fb) if return_metadata else (qv_fb, q_fb)


def _fit_from_precomputed_scores_single_alpha(
    true_scores: np.ndarray,
    y_v: np.ndarray,
    s_part_v: np.ndarray,
    d_v: np.ndarray,
    num_classes: int,
    alpha: float,
    score_type: str,
    lambda_reg: float,
    cluster_method: str,
    strict_exact: bool,
) -> Dict[str, Any]:
    max_score = compute_max_possible_score_v12(score_type, num_classes, lambda_reg)
    q_mc = compute_vovk_cell_quantile(true_scores, alpha, max_score)
    q_ml, _, m_ok = compute_hierarchical_lee2023_donor_quantile(true_scores, d_v, alpha, max_score)
    qm_ex = float(max(q_mc, q_ml)) if (m_ok and len(true_scores) > 0) else float(max_score)

    qg_l, qwb_l, qpb_l = [], [], []
    ug_l, uwb_l, upb_l = [], [], []
    rg_l, rwb_l, rpb_l = [], [], []
    for c in range(num_classes):
        for m_bool, dst_q, dst_u, dst_r in [
            (y_v == c, qg_l, ug_l, rg_l),
            ((y_v == c) & (s_part_v == 0), qwb_l, uwb_l, rwb_l),
            ((y_v == c) & (s_part_v == 1), qpb_l, upb_l, rpb_l),
        ]:
            sc_s = true_scores[m_bool]
            dn_s = d_v[m_bool]
            ns = int(len(sc_s))
            if ns == 0:
                dst_q.append(float(max_score))
                dst_u.append(0)
                dst_r.append("exact_unobserved_trivial_bound")
                continue
            qc = compute_vovk_cell_quantile(sc_s, alpha, max_score)
            if cluster_method == "two_stage":
                qd, us, ok = compute_two_stage_donor_summary_quantile(sc_s, dn_s, alpha, max_possible_score=max_score)
            else:
                qd, us, ok = compute_hierarchical_lee2023_donor_quantile(sc_s, dn_s, alpha, max_possible_score=max_score)
            qe = float(max(qc, qd)) if ok else float(max_score)
            rg, _, _ = classify_stratum_validity(us, ns, alpha, qe, qe, max_score, cluster_method)
            dst_q.append(qe)
            dst_u.append(us)
            dst_r.append(rg)

    return {
        "alpha": float(alpha),
        "q_hat_marginal": qm_ex,
        "q_hat_marginal_exact": qm_ex,
        "q_hat_marginal_heuristic": qm_ex,
        "q_hat_mondrian": qg_l,
        "q_hat_mondrian_exact": qg_l,
        "q_hat_mondrian_heuristic": qg_l,
        "q_hat_mondrian_wb": qwb_l,
        "q_hat_mondrian_wb_exact": qwb_l,
        "q_hat_mondrian_wb_heuristic": qwb_l,
        "q_hat_mondrian_pbmc": qpb_l,
        "q_hat_mondrian_pbmc_exact": qpb_l,
        "q_hat_mondrian_pbmc_heuristic": qpb_l,
        "donor_counts": ug_l,
        "donor_counts_wb": uwb_l,
        "donor_counts_pbmc": upb_l,
        "validity_regime_global_exact": rg_l,
        "validity_regime_wb_exact": rwb_l,
        "validity_regime_pbmc_exact": rpb_l,
        "validity_regime_global_heuristic": rg_l,
        "validity_regime_wb_heuristic": rwb_l,
        "validity_regime_pbmc_heuristic": rpb_l,
    }


def lookup_hierarchical_q_vector(
    head_cutoff_dict: Dict[str, Any],
    num_classes: int,
    alpha: float = 0.05,
    specimen_id: Optional[int] = None,
    mode: str = "doubly_mondrian",
    strict_exact_fallback: Optional[bool] = None,
    *,
    conformal_mode: Optional[str] = None,
) -> np.ndarray:
    qv, _ = get_conformal_q_vector_v12(
        head_cutoff_dict,
        num_classes,
        alpha=alpha,
        specimen_id=specimen_id,
        mondrian_mode=mode,
        strict_exact_fallback=strict_exact_fallback,
        conformal_mode=conformal_mode,
    )
    return qv


def project_conformal_sets_to_groups_v12(
    fine_mask: np.ndarray,
    fine_probs: np.ndarray,
    capability_groups: Sequence[Tuple[str, Sequence[int]]],
) -> Tuple[np.ndarray, np.ndarray, Dict[int, str]]:
    n = len(fine_mask)
    g_cnt = len(capability_groups)
    g_mask = np.zeros((n, g_cnt), dtype=bool)
    g_probs = np.zeros((n, g_cnt), dtype=np.float32)
    g_labels: Dict[int, str] = {}
    for g_i, (g_name, fine_indices) in enumerate(capability_groups):
        g_labels[g_i] = str(g_name)
        idx = [int(c) for c in fine_indices if 0 <= int(c) < fine_mask.shape[1]]
        if idx:
            g_mask[:, g_i] = np.any(fine_mask[:, idx], axis=1)
            g_probs[:, g_i] = np.sum(fine_probs[:, idx], axis=1)
    row_sums = np.maximum(np.sum(g_probs, axis=1, keepdims=True), 1e-8)
    g_probs = (g_probs / row_sums).astype(np.float32)
    return g_mask, g_probs, g_labels


def evaluate_conformal_prediction_sets_v12(
    probs: np.ndarray,
    head_cutoff_dict: Optional[Dict[str, Any]] = None,
    labels: Optional[np.ndarray] = None,
    specimen_labels: Optional[np.ndarray] = None,
    donor_ids: Optional[np.ndarray] = None,
    alpha: float = 0.05,
    score_type: Optional[str] = None,
    mondrian_mode: str = "doubly_mondrian",
    enforce_nonempty_top1: Optional[bool] = None,
    strict_exact_fallback: Optional[bool] = None,
    *,
    conformal_mode: Optional[str] = None,
    cutoff_table: Optional[Dict[str, Any]] = None,
    specimen_pred: Optional[np.ndarray] = None,
    partition_mode: Optional[str] = None,
    return_mask: bool = False,
) -> Dict[str, Any]:
    if head_cutoff_dict is None:
        if cutoff_table is None:
            raise ValueError("Either `head_cutoff_dict` or `cutoff_table` must be provided.")
        head_cutoff_dict = cutoff_table
    if specimen_labels is None and specimen_pred is not None:
        specimen_labels = specimen_pred
    if partition_mode is not None:
        mondrian_mode = partition_mode

    eff_mode = normalize_conformal_mode(conformal_mode, strict_exact_fallback)
    p = np.asarray(probs, dtype=np.float64)
    n, c_dim = p.shape if p.ndim == 2 else (0, 0)
    stype = score_type or (str(head_cutoff_dict.get("score_type", "rr_lac")) if isinstance(head_cutoff_dict, dict) else "rr_lac")
    lam = float(head_cutoff_dict.get("lambda_reg", head_cutoff_dict.get("lambda_raps", 0.005))) if isinstance(head_cutoff_dict, dict) else 0.005
    k_reg = int(head_cutoff_dict.get("k_reg", 1)) if isinstance(head_cutoff_dict, dict) else 1
    default_nonempty = bool(head_cutoff_dict.get("non_empty_top1", stype != "lac")) if isinstance(head_cutoff_dict, dict) else (stype != "lac")
    nonempty = default_nonempty if enforce_nonempty_top1 is None else bool(enforce_nonempty_top1)

    is_ex_mode = eff_mode in ("exact", "exact_clustered")
    if n == 0:
        out_empty: Dict[str, Any] = {
            "alpha": float(alpha),
            "conformal_mode": eff_mode,
            "strict_exact_fallback": is_ex_mode,
            "guaranteed_finite_sample": is_ex_mode,
            "mean_set_size": 0.0,
            "empty_set_rate": 0.0,
        }
        if return_mask:
            out_empty["mask"] = np.zeros((0, c_dim), dtype=bool)
        return out_empty

    s_mat = compute_nonconformity_matrix_v12(p, score_type=stype, lambda_reg=lam, k_reg=k_reg, is_test=True)

    q_glob, q_scal, meta_glob = get_conformal_q_vector_v12(
        head_cutoff_dict,
        c_dim,
        alpha=alpha,
        specimen_id=None,
        mondrian_mode=mondrian_mode,
        conformal_mode=eff_mode,
        return_metadata=True,
    )
    use_doubly = (
        mondrian_mode == "doubly_mondrian"
        and specimen_labels is not None
        and len(specimen_labels) == n
        and not (eff_mode == "exact_clustered" and isinstance(head_cutoff_dict, dict) and isinstance(head_cutoff_dict.get("clustered_exact"), dict))
    )
    if use_doubly:
        q_wb, _, meta_wb = get_conformal_q_vector_v12(
            head_cutoff_dict, c_dim, alpha=alpha, specimen_id=0, mondrian_mode="doubly_mondrian",
            conformal_mode=eff_mode, return_metadata=True,
        )
        q_pb, _, meta_pb = get_conformal_q_vector_v12(
            head_cutoff_dict, c_dim, alpha=alpha, specimen_id=1, mondrian_mode="doubly_mondrian",
            conformal_mode=eff_mode, return_metadata=True,
        )
        m_arr = np.asarray(specimen_labels, dtype=np.int64)
        q_per_cell = np.where((m_arr == 0)[:, None], q_wb[None, :], np.where((m_arr == 1)[:, None], q_pb[None, :], q_glob[None, :]))
        mask = s_mat <= q_per_cell
        used_wb = bool(np.any(m_arr == 0))
        used_pb = bool(np.any(m_arr == 1))
        used_gl = bool(np.any((m_arr != 0) & (m_arr != 1)))
        guar = True
        if used_wb and not meta_wb.get("guaranteed_finite_sample", False):
            guar = False
        if used_pb and not meta_pb.get("guaranteed_finite_sample", False):
            guar = False
        if used_gl and not meta_glob.get("guaranteed_finite_sample", False):
            guar = False
        active_meta = {"wb": meta_wb, "pbmc": meta_pb, "global": meta_glob}
    else:
        mask = s_mat <= q_glob[None, :]
        guar = bool(meta_glob.get("guaranteed_finite_sample", False))
        active_meta = {"global": meta_glob}

    top1 = np.argmax(p, axis=1)
    if nonempty:
        mask[np.arange(n), top1] = True

    set_sizes = mask.sum(axis=1)
    single_mask = set_sizes == 1
    empty_mask = set_sizes == 0
    ambig_mask = set_sizes >= 2
    trivial_full_mask = set_sizes == c_dim

    res: Dict[str, Any] = {
        "alpha": float(alpha),
        "score_type": stype,
        "mondrian_mode": mondrian_mode,
        "conformal_mode": eff_mode,
        "strict_exact_fallback": is_ex_mode,
        "guaranteed_finite_sample": bool(guar and is_ex_mode),
        "non_empty_top1": nonempty,
        "q_hat": round(float(q_scal), 6),
        "mean_set_size": round(float(set_sizes.mean()), 4),
        "singleton_rate": round(float(single_mask.mean()), 5),
        "ambiguity_rate": round(float(ambig_mask.mean()), 5),
        "trivial_full_set_rate": round(float(trivial_full_mask.mean()), 5),
        "empty_set_rate": round(float(empty_mask.mean()), 5),
        "abstention_rate": round(float(empty_mask.mean()), 5),
        "validity_metadata": active_meta,
    }
    if return_mask:
        res["mask"] = mask

    if labels is not None and len(labels) == n:
        y = np.asarray(labels, dtype=np.int64)
        val = (y >= 0) & (y < c_dim)
        if np.any(val):
            yv = y[val]
            mv = mask[val]
            sv = set_sizes[val]
            covered = mv[np.arange(len(yv)), yv]

            res["pooled_coverage"] = round(float(covered.mean()), 5)
            res["empirical_coverage"] = res["pooled_coverage"]
            res["marginal_coverage"] = res["pooled_coverage"]
            res["top1_point_accuracy"] = round(float((top1[val] == yv).mean()), 5)

            sing_v = sv == 1
            if np.any(sing_v):
                sing_pred = np.argmax(mv[sing_v], axis=1)
                res["singleton_accuracy"] = round(float((sing_pred == yv[sing_v]).mean()), 5)
                res["singleton_error_rate"] = round(1.0 - res["singleton_accuracy"], 5)
            else:
                res["singleton_accuracy"] = None
                res["singleton_error_rate"] = None

            per_cls_cov: Dict[int, float] = {}
            per_cls_size: Dict[int, float] = {}
            per_cls_sing: Dict[int, float] = {}
            per_cls_sing_err: Dict[int, Optional[float]] = {}
            for c in range(c_dim):
                mc = yv == c
                if int(mc.sum()) > 0:
                    per_cls_cov[c] = round(float(covered[mc].mean()), 5)
                    per_cls_size[c] = round(float(sv[mc].mean()), 4)
                    sc_sing = mc & sing_v
                    per_cls_sing[c] = round(float(sing_v[mc].mean()), 5)
                    if np.any(sc_sing):
                        sp_c = np.argmax(mv[sc_sing], axis=1)
                        per_cls_sing_err[c] = round(float((sp_c != yv[sc_sing]).mean()), 5)
                    else:
                        per_cls_sing_err[c] = 0.0
            res["per_class_coverage"] = per_cls_cov
            res["per_class_mean_set_size"] = per_cls_size
            res["per_class_singleton_rate"] = per_cls_sing
            res["per_class_singleton_error_rate"] = per_cls_sing_err
            substantial_covs = [cov_v for c_id, cov_v in per_cls_cov.items() if int((yv == c_id).sum()) >= 10]
            res["worst_class_coverage"] = (
                round(min(substantial_covs), 5)
                if substantial_covs
                else (round(min(per_cls_cov.values()), 5) if per_cls_cov else None)
            )

            if donor_ids is not None and len(donor_ids) == n:
                dv = normalize_donor_ids_v12(np.asarray(donor_ids)[val])
                uniq_d = np.unique(dv)
                donor_covs = [float(covered[dv == u].mean()) for u in uniq_d]
                donor_sizes = [float(sv[dv == u].mean()) for u in uniq_d]
                ci_lo, ci_hi = _bootstrap_donor_ci95(donor_covs, seed=42)
                sz_lo, sz_hi = _bootstrap_donor_ci95(donor_sizes, seed=45)
                res["u_test_donors"] = int(len(donor_covs))
                res["donor_mean_coverage"] = round(float(np.mean(donor_covs)), 5)
                res["donor_median_coverage"] = round(float(np.median(donor_covs)), 5)
                res["donor_ci95_low"] = ci_lo
                res["donor_ci95_high"] = ci_hi
                res["donor_ci95"] = [ci_lo, ci_hi]
                res["donor_mean_set_size"] = round(float(np.mean(donor_sizes)), 4)
                res["donor_set_size_ci95"] = [sz_lo, sz_hi]
                res["per_donor_coverages"] = [round(x, 5) for x in donor_covs]

                per_cls_donor_cov: Dict[int, float] = {}
                per_cls_donor_ci: Dict[int, List[float]] = {}
                per_cls_u_test: Dict[int, int] = {}
                for c in range(c_dim):
                    mc = yv == c
                    if int(mc.sum()) > 0:
                        d_sub = dv[mc]
                        cov_sub = covered[mc]
                        u_c = np.unique(d_sub)
                        dc_vals = [float(cov_sub[d_sub == u].mean()) for u in u_c]
                        c_lo, c_hi = _bootstrap_donor_ci95(dc_vals, seed=42 + c)
                        per_cls_donor_cov[c] = round(float(np.mean(dc_vals)), 5)
                        per_cls_donor_ci[c] = [c_lo, c_hi]
                        per_cls_u_test[c] = int(len(u_c))
                res["per_class_donor_mean_coverage"] = per_cls_donor_cov
                res["per_class_donor_ci95"] = per_cls_donor_ci
                res["per_class_u_test_donors"] = per_cls_u_test
                sub_dcovs = [
                    dc_v for c_id, dc_v in per_cls_donor_cov.items() if int((yv == c_id).sum()) >= 10
                ]
                res["worst_class_donor_mean_coverage"] = (
                    round(min(sub_dcovs), 5)
                    if sub_dcovs
                    else (round(min(per_cls_donor_cov.values()), 5) if per_cls_donor_cov else None)
                )

    return res


def evaluate_cascade_mode_b_v12(
    probs_stage1: np.ndarray,
    arg2: Any,
    arg3: Any,
    arg4: Any = None,
    arg5: Any = None,
    arg6: Any = None,
    arg7: Any = None,
    specimen_labels: Optional[np.ndarray] = None,
    specimen_labels_stage1: Optional[np.ndarray] = None,
    specimen_labels_stage2: Optional[np.ndarray] = None,
    donor_ids: Optional[np.ndarray] = None,
    alpha: float = 0.10,
    split_mode: str = "bonferroni",
    mondrian_mode: str = "doubly_mondrian",
    strict_exact_fallback: Optional[bool] = None,
    *,
    conformal_mode: Optional[str] = None,
) -> Dict[str, Any]:
    if isinstance(arg2, dict):
        cutoffs_stage1 = arg2
        probs_stage2 = arg3
        cutoffs_stage2 = arg4
        labels = arg5
        if arg6 is not None and specimen_labels is None:
            specimen_labels = arg6
        if arg7 is not None and donor_ids is None:
            donor_ids = arg7
    else:
        probs_stage2 = arg2
        labels = arg3
        if specimen_labels is None:
            specimen_labels = arg4
        if donor_ids is None:
            donor_ids = arg5
        cutoffs_stage1 = arg6
        cutoffs_stage2 = arg7

    eff_mode = normalize_conformal_mode(conformal_mode, strict_exact_fallback)
    sp_s1 = specimen_labels_stage1 if specimen_labels_stage1 is not None else specimen_labels
    sp_s2 = specimen_labels_stage2 if specimen_labels_stage2 is not None else specimen_labels

    disagree_rate = 0.0
    if sp_s1 is not None and sp_s2 is not None and len(sp_s1) == len(sp_s2) and len(sp_s1) > 0:
        disagree_rate = round(float((np.asarray(sp_s1) != np.asarray(sp_s2)).mean()), 5)

    a1 = (0.4 * float(alpha)) if split_mode == "bonferroni" else float(alpha)
    a2 = (0.6 * float(alpha)) if split_mode == "bonferroni" else float(alpha)

    r1 = evaluate_conformal_prediction_sets_v12(
        probs_stage1, cutoffs_stage1, labels=None, specimen_labels=sp_s1,
        alpha=a1, mondrian_mode=mondrian_mode, enforce_nonempty_top1=None,
        conformal_mode=eff_mode, return_mask=True,
    )
    r2 = evaluate_conformal_prediction_sets_v12(
        probs_stage2, cutoffs_stage2, labels=None, specimen_labels=sp_s2,
        alpha=a2, mondrian_mode=mondrian_mode, enforce_nonempty_top1=None,
        conformal_mode=eff_mode, return_mask=True,
    )

    inter_mask = r1["mask"] & r2["mask"]
    c_dim = inter_mask.shape[1]
    y = np.asarray(labels, dtype=np.int64)
    val = (y >= 0) & (y < c_dim)
    yv = y[val]
    mv = inter_mask[val]
    p2v = np.asarray(probs_stage2, dtype=np.float64)[val]

    sizes = mv.sum(axis=1)
    accepted = sizes >= 1
    singletons = sizes == 1
    in_set = mv[np.arange(len(yv)), yv] if len(yv) > 0 else np.zeros(0, dtype=bool)

    masked_p2 = np.where(mv, p2v, -1.0)
    sel_pred = np.argmax(masked_p2, axis=1) if len(yv) > 0 else np.zeros(0, dtype=np.int64)

    acc_frac = float(accepted.mean()) if len(yv) > 0 else 0.0
    uncond_cov = float(in_set.mean()) if len(yv) > 0 else 0.0
    cond_cov = float(in_set[accepted].mean()) if np.any(accepted) else 0.0
    sel_acc = float((sel_pred[accepted] == yv[accepted]).mean()) if np.any(accepted) else 0.0
    sing_pur = float((sel_pred[singletons] == yv[singletons]).mean()) if np.any(singletons) else 0.0

    min_u_req_s1 = required_donors_for_exact_lee(a1)
    min_u_req_s2 = required_donors_for_exact_lee(a2)
    u_s1 = int(cutoffs_stage1.get("u_cal_donors_total", 0))
    u_s2 = int(cutoffs_stage2.get("u_cal_donors_total", 0))

    def _min_active_stratum_u(cut_d: Dict[str, Any], sp_arr: Optional[np.ndarray]) -> int:
        if mondrian_mode == "marginal":
            return int(cut_d.get("u_cal_donors_total", 0))
        u_g = list(cut_d.get("donor_counts", []))
        u_wb = list(cut_d.get("donor_counts_wb", u_g))
        u_pb = list(cut_d.get("donor_counts_pbmc", u_g))
        if mondrian_mode == "class_mondrian" or sp_arr is None:
            present_c = sorted(np.unique(yv).tolist()) if len(yv) > 0 else list(range(len(u_g)))
            return min((int(u_g[c]) for c in present_c if c < len(u_g)), default=0)
        sp_v = np.asarray(sp_arr, dtype=np.int64)[val]
        vals = []
        for c in np.unique(yv):
            c_i = int(c)
            if np.any((yv == c_i) & (sp_v == 0)) and c_i < len(u_wb):
                vals.append(int(u_wb[c_i]))
            if np.any((yv == c_i) & (sp_v == 1)) and c_i < len(u_pb):
                vals.append(int(u_pb[c_i]))
            if np.any((yv == c_i) & (sp_v != 0) & (sp_v != 1)) and c_i < len(u_g):
                vals.append(int(u_g[c_i]))
        return min(vals, default=0)

    min_stratum_u_s1 = _min_active_stratum_u(cutoffs_stage1, sp_s1)
    min_stratum_u_s2 = _min_active_stratum_u(cutoffs_stage2, sp_s2)
    all_strata_finite_supported = bool((min_stratum_u_s1 >= min_u_req_s1) and (min_stratum_u_s2 >= min_u_req_s2))

    out: Dict[str, Any] = {
        "nominal_alpha": float(alpha),
        "target_alpha": float(alpha),
        "split_mode": split_mode,
        "conformal_mode": eff_mode,
        "strict_exact_fallback": eff_mode == "exact",
        "guaranteed_finite_sample": bool(eff_mode == "exact" and r1["guaranteed_finite_sample"] and r2["guaranteed_finite_sample"]),
        "alpha_stage1": round(a1, 4),
        "alpha_stage2": round(a2, 4),
        "min_u_req_stage1": min_u_req_s1,
        "min_u_req_stage2": min_u_req_s2,
        "u_cal_stage1": u_s1,
        "u_cal_stage2": u_s2,
        "min_active_stratum_u_stage1": min_stratum_u_s1,
        "min_active_stratum_u_stage2": min_stratum_u_s2,
        "marginal_donor_supported": bool((u_s1 >= min_u_req_s1) and (u_s2 >= min_u_req_s2)),
        "all_strata_finite_supported": all_strata_finite_supported,
        "stage1_vs_stage2_specimen_disagreement_rate": disagree_rate,
        "target_unconditional_joint_floor": round(max(0.0, 1.0 - (a1 + a2)), 4),
        "n_evaluated_cells": int(len(yv)),
        "mean_set_size": round(float(sizes.mean()), 4) if len(yv) > 0 else 0.0,
        "accepted_non_conflicting_fraction": round(acc_frac, 5),
        "abstention_fraction": round(1.0 - acc_frac, 5),
        "abstention_rate": round(1.0 - acc_frac, 5),
        "unconditional_joint_coverage": round(uncond_cov, 5),
        "unconditional_set_coverage": round(uncond_cov, 5),
        "conditional_coverage_accepted": round(cond_cov, 5),
        "conditional_accepted_set_coverage": round(cond_cov, 5),
        "selective_top1_acc_accepted": round(sel_acc, 5),
        "accepted_top1_accuracy": round(sel_acc, 5),
        "singleton_fraction_overall": round(float(singletons.mean()), 5) if len(yv) > 0 else 0.0,
        "singleton_purity_accepted": round(sing_pur, 5),
    }

    if donor_ids is not None and len(donor_ids) == len(labels) and len(yv) > 0:
        dv = normalize_donor_ids_v12(np.asarray(donor_ids)[val])
        uniq_d = np.unique(dv)
        d_uncond = [float(in_set[dv == u].mean()) for u in uniq_d]
        d_cond_cov = [float(in_set[(dv == u) & accepted].mean()) for u in uniq_d if np.any((dv == u) & accepted)]
        d_acc = [float((sel_pred[(dv == u) & accepted] == yv[(dv == u) & accepted]).mean()) for u in uniq_d if np.any((dv == u) & accepted)]
        d_abst = [float(1.0 - accepted[dv == u].mean()) for u in uniq_d]

        u_lo, u_hi = _bootstrap_donor_ci95(d_uncond, seed=42)
        c_lo, c_hi = _bootstrap_donor_ci95(d_cond_cov, seed=43)
        a_lo, a_hi = _bootstrap_donor_ci95(d_acc, seed=44)

        out["u_test_donors"] = int(len(uniq_d))
        out["donor_mean_unconditional_joint_coverage"] = round(float(np.mean(d_uncond)), 5) if d_uncond else 0.0
        out["donor_unconditional_ci95"] = [u_lo, u_hi]
        out["donor_mean_conditional_accepted_set_coverage"] = round(float(np.mean(d_cond_cov)), 5) if d_cond_cov else 0.0
        out["donor_conditional_accepted_ci95"] = [c_lo, c_hi]
        out["donor_mean_selective_top1_acc"] = round(float(np.mean(d_acc)), 5) if d_acc else 0.0
        out["donor_selective_top1_ci95"] = [a_lo, a_hi]
        out["donor_mean_abstention_fraction"] = round(float(np.mean(d_abst)), 5) if d_abst else 0.0

    return out
