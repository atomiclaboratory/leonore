from __future__ import annotations

from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

from src.inference.mondrian_conformal import (
    DEFAULT_ALPHAS_V12,
    assert_strict_temp_vs_conformal_disjointness,
    compute_max_possible_score_v12,
    compute_nonconformity_matrix_v12,
    compute_vovk_cell_quantile,
    normalize_donor_ids_v12,
    required_donors_for_exact_lee,
)


def compute_exact_lee2023_hcp_quantile_r2(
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
    target_units = float(u_cnt + 1.0) * (1.0 - float(alpha))
    if u_cnt <= 0 or target_units > float(u_cnt) + 1e-12:
        return float(max_possible_score), u_cnt, False

    sc_arr = np.asarray(scores, dtype=np.float64)
    order = np.argsort(sc_arr, kind="mergesort")
    s_ord = sc_arr[order]
    donor_unit_w = 1.0 / counts[inv[order]].astype(np.float64)
    cum_units = np.cumsum(donor_unit_w)
    cum_units[-1] = float(u_cnt)

    idx = int(np.searchsorted(cum_units, target_units - 1e-12, side="left"))
    idx = min(max(0, idx), n - 1)
    return float(s_ord[idx]), u_cnt, True


def fit_clustered_mondrian_cutoffs_v12(
    val_probs: np.ndarray,
    val_labels: np.ndarray,
    val_donor_ids: Sequence[Any],
    cal_probs: np.ndarray,
    cal_labels: np.ndarray,
    cal_donor_ids: Sequence[Any],
    num_classes: int,
    alphas: Sequence[float] = DEFAULT_ALPHAS_V12,
    score_type: str = "rr_lac",
    lambda_reg: float = 0.005,
    k_reg: int = 1,
    val_singleton_u_min: int = 24,
    n_rare_clusters: int = 2,
    cluster_method: str = "lee2023",
) -> Dict[str, Any]:
    assert_strict_temp_vs_conformal_disjointness(
        [str(x) for x in val_donor_ids], [str(x) for x in cal_donor_ids]
    )
    max_score = compute_max_possible_score_v12(score_type, num_classes, lambda_reg=lambda_reg)

    vy = np.asarray(val_labels, dtype=np.int64)
    vm = (vy >= 0) & (vy < num_classes)
    vp = np.asarray(val_probs[vm], dtype=np.float64) if len(vy) > 0 else np.zeros((0, num_classes), dtype=np.float64)
    vy_v = vy[vm]
    vd_v = normalize_donor_ids_v12(np.asarray(val_donor_ids)[vm]) if len(vy) > 0 else np.zeros(0, dtype=str)
    vs_mat = compute_nonconformity_matrix_v12(vp, score_type=score_type, lambda_reg=lambda_reg, k_reg=k_reg, is_test=False)
    vs_true = vs_mat[np.arange(len(vy_v)), vy_v] if len(vy_v) > 0 else np.zeros(0, dtype=np.float64)

    singleton_classes: List[int] = []
    rare_classes: List[int] = []
    val_q_summary: Dict[int, np.ndarray] = {}
    val_u_counts: List[int] = []

    for c in range(num_classes):
        mc = vy_v == c
        u_vc = int(len(np.unique(vd_v[mc]))) if np.any(mc) else 0
        val_u_counts.append(u_vc)
        if np.any(mc):
            val_q_summary[c] = np.quantile(vs_true[mc], [0.50, 0.75, 0.90]).astype(np.float64)
        else:
            val_q_summary[c] = np.array([0.5, 0.8, 0.95], dtype=np.float64)
        if u_vc >= int(val_singleton_u_min):
            singleton_classes.append(c)
        else:
            rare_classes.append(c)

    class_to_cluster: List[int] = [-1] * num_classes
    clusters: List[List[int]] = []
    for c in singleton_classes:
        cid = len(clusters)
        clusters.append([c])
        class_to_cluster[c] = cid

    if rare_classes:
        rare_sorted = sorted(rare_classes, key=lambda c: float(val_q_summary[c][2]))
        k_eff = max(1, min(int(n_rare_clusters), len(rare_sorted)))
        chosen_splits = [rare_sorted]
        for k_try in range(k_eff, 0, -1):
            splits_try = [
                [int(x) for x in arr]
                for arr in np.array_split(np.array(rare_sorted, dtype=np.int64), k_try)
                if len(arr) > 0
            ]
            u_splits = [
                int(len(np.unique(vd_v[np.isin(vy_v, grp)]))) if len(vy_v) > 0 else 0
                for grp in splits_try
            ]
            if k_try == 1 or all(u_s >= int(val_singleton_u_min) for u_s in u_splits):
                chosen_splits = splits_try
                break
        for grp_i in chosen_splits:
            cid = len(clusters)
            clusters.append(grp_i)
            for c in grp_i:
                class_to_cluster[c] = cid

    cy = np.asarray(cal_labels, dtype=np.int64)
    cm = (cy >= 0) & (cy < num_classes)
    cp = np.asarray(cal_probs[cm], dtype=np.float64) if len(cy) > 0 else np.zeros((0, num_classes), dtype=np.float64)
    cy_v = cy[cm]
    cd_raw = normalize_donor_ids_v12(np.asarray(cal_donor_ids)[cm]) if len(cy) > 0 else np.zeros(0, dtype=str)
    if len(cy_v) > 0:
        u_cal_uniq, cd_v = np.unique(cd_raw, return_inverse=True)
        u_cal_tot = int(len(u_cal_uniq))
    else:
        cd_v = np.zeros(0, dtype=np.int64)
        u_cal_tot = 0

    cs_mat = compute_nonconformity_matrix_v12(cp, score_type=score_type, lambda_reg=lambda_reg, k_reg=k_reg, is_test=False)
    cs_true = cs_mat[np.arange(len(cy_v)), cy_v] if len(cy_v) > 0 else np.zeros(0, dtype=np.float64)

    cl_masks: List[np.ndarray] = []
    cl_u_cal: List[int] = []
    cl_n_cal: List[int] = []
    for grp in clusters:
        m_g = np.isin(cy_v, grp)
        cl_masks.append(m_g)
        cl_n_cal.append(int(m_g.sum()))
        cl_u_cal.append(int(len(np.unique(cd_v[m_g]))) if np.any(m_g) else 0)

    sorted_alphas = sorted(float(x) for x in set(alphas) if 0.0 < float(x) < 1.0)
    by_alpha: Dict[str, Any] = {}
    alpha_keys_ordered: List[str] = []

    for a in sorted_alphas:
        min_u_req = required_donors_for_exact_lee(a)
        q_cl_exact: List[float] = []
        reg_cl: List[str] = []
        for gi, m_g in enumerate(cl_masks):
            sc_g = cs_true[m_g]
            dn_g = cd_v[m_g]
            if len(sc_g) == 0:
                q_ex = float(max_score)
                is_ok = False
            else:
                qc = compute_vovk_cell_quantile(sc_g, a, max_possible_score=max_score)
                ql, _, is_lee_ok = compute_exact_lee2023_hcp_quantile_r2(sc_g, dn_g, a, max_possible_score=max_score)
                q_ex = float(max(qc, ql)) if is_lee_ok else float(max_score)
                is_ok = bool(is_lee_ok)
            q_cl_exact.append(q_ex)
            reg_cl.append("exact_clustered_donor_bound" if is_ok else "exact_sparse_trivial_bound")

        q_by_class = [float(q_cl_exact[class_to_cluster[c]]) for c in range(num_classes)]
        reg_by_class = [reg_cl[class_to_cluster[c]] for c in range(num_classes)]
        u_by_class_cluster = [int(cl_u_cal[class_to_cluster[c]]) for c in range(num_classes)]

        akey = f"{a:.4f}".rstrip("0").rstrip(".") if (a * 100) % 1 != 0 else f"{a:.2f}"
        alpha_keys_ordered.append(akey)
        by_alpha[akey] = {
            "alpha": float(a),
            "min_donors_for_exact_cluster_bound": int(min_u_req),
            "max_possible_score": float(max_score),
            "q_hat_clustered_exact": q_by_class,
            "q_hat_by_cluster": q_cl_exact,
            "cluster_donor_counts_cal": cl_u_cal,
            "cluster_cell_counts_cal": cl_n_cal,
            "class_effective_cluster_u_cal": u_by_class_cluster,
            "validity_regime_clustered_exact": reg_by_class,
            "guaranteed_finite_sample_clustered_exact": [True] * num_classes,
        }

    for idx_k in range(len(alpha_keys_ordered) - 2, -1, -1):
        cur_e = by_alpha[alpha_keys_ordered[idx_k]]
        nxt_e = by_alpha[alpha_keys_ordered[idx_k + 1]]
        cur_e["q_hat_clustered_exact"] = [
            float(max(a_v, b_v)) for a_v, b_v in zip(cur_e["q_hat_clustered_exact"], nxt_e["q_hat_clustered_exact"])
        ]
        cur_e["q_hat_by_cluster"] = [
            float(max(a_v, b_v)) for a_v, b_v in zip(cur_e["q_hat_by_cluster"], nxt_e["q_hat_by_cluster"])
        ]

    return {
        "contract_version": "12.2.0-exact-clustered-r2",
        "mode": "exact_clustered",
        "score_type": score_type,
        "lambda_reg": float(lambda_reg),
        "k_reg": int(k_reg),
        "num_classes": int(num_classes),
        "u_cal_donors_total": u_cal_tot,
        "val_singleton_u_min": int(val_singleton_u_min),
        "val_donor_counts": val_u_counts,
        "clusters": clusters,
        "class_to_cluster": class_to_cluster,
        "by_alpha": by_alpha,
    }


def predict_clustered_mondrian_sets_v12(
    probs: np.ndarray,
    clustered_cutoffs: Dict[str, Any],
    alpha: float = 0.05,
    non_empty_top1: bool = True,
) -> Dict[str, Any]:
    p = np.asarray(probs, dtype=np.float64)
    n, c_dim = p.shape
    score_type = str(clustered_cutoffs.get("score_type", "rr_lac"))
    lam = float(clustered_cutoffs.get("lambda_reg", 0.005))
    k_reg = int(clustered_cutoffs.get("k_reg", 1))
    max_score = compute_max_possible_score_v12(score_type, c_dim, lambda_reg=lam)

    by_a = clustered_cutoffs["by_alpha"]
    avail = sorted((float(v["alpha"]), k) for k, v in by_a.items())
    chosen_key = None
    for a_g, k_g in avail:
        if a_g <= float(alpha) + 1e-12:
            chosen_key = k_g
    if chosen_key is None:
        q_vec = np.full(c_dim, max_score, dtype=np.float64)
        eff_alpha = 0.0
    else:
        ent = by_a[chosen_key]
        q_vec = np.asarray(ent["q_hat_clustered_exact"], dtype=np.float64)
        eff_alpha = float(ent["alpha"])

    s_mat = compute_nonconformity_matrix_v12(p, score_type=score_type, lambda_reg=lam, k_reg=k_reg, is_test=True)
    in_set = s_mat <= q_vec[None, :]
    if non_empty_top1 and n > 0:
        top1 = np.argmax(p, axis=1)
        in_set[np.arange(n), top1] = True

    return {
        "prediction_sets": in_set,
        "set_sizes": in_set.sum(axis=1).astype(np.int64),
        "q_vec_used": q_vec,
        "effective_alpha": eff_alpha,
        "guaranteed_finite_sample": True,
        "mode": "exact_clustered",
    }
