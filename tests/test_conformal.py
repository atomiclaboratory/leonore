from __future__ import annotations

import json
import math
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.inference.mondrian_conformal import (
    MultiTierBalancedTemperatureScalerV12 as TemperatureScalerV12,
    audit_serialized_conformal_cutoffs_v12,
    classify_stratum_validity,
    compute_hierarchical_lee2023_donor_quantile,
    compute_max_possible_score_v12,
    compute_rr_lac_nonconformity_matrix,
    evaluate_cascade_mode_b_v12,
    evaluate_conformal_prediction_sets_v12,
    fit_hierarchical_doubly_mondrian_cutoffs_v12,
    get_conformal_q_vector_v12,
    project_conformal_sets_to_groups_v12,
)
from src.models.set_transformer import LeonoreV12
from src.preprocessing.marker_ontology import (
    ONTOLOGY_SCHEMA_VERSION_V12,
    TIER5_50_TAXONOMY_TREE,
    resolve_v12_marker,
)
import fcsparser
from src.preprocessing.flowjo_gating import WSPGateParserV12


def _independent_pure_python_lee_donor_quantile(
    scores: list[float],
    donors: list[str],
    alpha: float,
    max_possible_score: float = 2.50,
) -> tuple[float, int, bool]:
    if alpha <= 0.0:
        u0 = len(set(donors)) if scores else 0
        return float(max_possible_score), u0, False
    if alpha >= 1.0:
        u1 = len(set(donors)) if scores else 0
        return -1.0, u1, True
    if not scores:
        return float(max_possible_score), 0, False

    by_donor: dict[str, list[float]] = {}
    for sc, dn in zip(scores, donors):
        by_donor.setdefault(dn, []).append(float(sc))
    u = len(by_donor)
    min_u = max(1, math.ceil(1.0 / alpha) - 1)
    k_don = math.ceil((u + 1.0) * (1.0 - alpha) - 1e-12)
    if k_don <= 0:
        return -1.0, u, True
    if u < min_u or k_don > u:
        return float(max_possible_score), u, False

    tau_lee = k_don / float(u)
    pairs: list[tuple[float, float]] = []
    for _dn, d_scores in by_donor.items():
        n_u = len(d_scores)
        w = 1.0 / (float(u) * float(n_u))
        for sc in d_scores:
            pairs.append((sc, w))
    pairs.sort(key=lambda item: item[0])
    cum = 0.0
    for sc, w in pairs:
        cum += w
        if cum >= tau_lee - 1e-12:
            return sc, u, True
    return pairs[-1][0], u, True


def test_section2_exact_20donor_counterexample_and_serialized_cutoff_audit() -> None:
    n_donors = 20
    cells_per_donor = 10
    n_tot = n_donors * cells_per_donor
    probs = np.tile(np.array([[0.96, 0.01, 0.01, 0.01, 0.01]], dtype=np.float64), (n_tot, 1))
    labels = np.full(n_tot, 4, dtype=np.int64)
    specimens = np.zeros(n_tot, dtype=np.int64)
    donors = np.repeat([f"D_{u:02d}" for u in range(n_donors)], cells_per_donor)

    s_mat = compute_rr_lac_nonconformity_matrix(probs, lambda_reg=0.005, k_reg=1)
    assert np.isclose(s_mat[0, 4], 1.010, atol=1e-12)

    tbl = fit_hierarchical_doubly_mondrian_cutoffs_v12(
        probs=probs,
        labels=labels,
        specimen_true=specimens,
        specimen_pred=specimens,
        donor_ids=donors,
        num_classes=5,
        alphas=(0.05, 0.10, 0.20),
        score_type="rr_lac",
        lambda_reg=0.005,
        k_reg=1,
    )
    a10 = tbl["by_alpha"]["0.10"]
    q_c4_wb_exact = float(a10["q_hat_mondrian_wb"][4])
    assert q_c4_wb_exact >= 1.010 - 1e-12, f"Exact cutoff was clipped downward: {q_c4_wb_exact}"
    assert a10["validity_regime_wb"][4] == "exact_hierarchical_donor_cluster"
    assert a10["guaranteed_finite_sample_wb_exact"][4] is True

    audit_new = audit_serialized_conformal_cutoffs_v12({"test_head": tbl})
    assert audit_new["passed"] is True and audit_new["n_violations"] == 0

    ev_exact = evaluate_conformal_prediction_sets_v12(
        probs=probs[:20],
        head_cutoff_dict=tbl,
        labels=labels[:20],
        specimen_labels=specimens[:20],
        donor_ids=donors[:20],
        alpha=0.10,
        mondrian_mode="doubly_mondrian",
        conformal_mode="exact",
    )
    assert ev_exact["empirical_coverage"] == 1.0
    assert ev_exact["donor_mean_coverage"] == 1.0
    assert ev_exact["guaranteed_finite_sample"] is True
    assert ev_exact["mean_set_size"] == 5.0

    try:
        from app.core.leonore_v12_arch import evaluate_doubly_mondrian_rr_lac_tier
    except ImportError:
        evaluate_doubly_mondrian_rr_lac_tier = None
    if evaluate_doubly_mondrian_rr_lac_tier is not None:
        web_exact = evaluate_doubly_mondrian_rr_lac_tier(
            probs=probs[:20],
            head_cutoff_dict=tbl,
            class_labels={i: f"C{i}" for i in range(5)},
            reference_labels=labels[:20],
            alpha=0.10,
            specimen_id=0,
            conformal_mode="exact",
        )
        assert web_exact["empirical_coverage"] == 1.0
        assert web_exact["guaranteed_finite_sample"] is True
        assert web_exact["mean_set_size"] == 5.0

    q_c4_wb_heur = float(a10["q_hat_mondrian_wb_heuristic"][4])
    assert q_c4_wb_heur < 1.010
    assert a10["validity_regime_wb_heuristic"][4] == "heuristic_downward_capped"
    assert a10["guaranteed_finite_sample_wb_heuristic"][4] is False

    ev_heur = evaluate_conformal_prediction_sets_v12(
        probs=probs[:20],
        head_cutoff_dict=tbl,
        labels=labels[:20],
        specimen_labels=specimens[:20],
        donor_ids=donors[:20],
        alpha=0.10,
        mondrian_mode="doubly_mondrian",
        conformal_mode="heuristic",
    )
    assert ev_heur["empirical_coverage"] == 0.0
    assert ev_heur["guaranteed_finite_sample"] is False

    tampered_tbl = json.loads(json.dumps(tbl))
    tampered_tbl["by_alpha"]["0.10"]["q_hat_mondrian_wb"][0] = 0.95
    tampered_tbl["by_alpha"]["0.10"]["q_hat_mondrian_wb"][4] = 0.995
    audit_tamp = audit_serialized_conformal_cutoffs_v12({"tampered_head": tampered_tbl})
    assert audit_tamp["passed"] is False and audit_tamp["n_violations"] >= 2

    old_snap_path = ROOT_DIR / "artifacts" / "v12" / "checkpoints" / "conformal_cutoffs_v12_unified_best.json"
    if old_snap_path.is_file():
        old_cutoffs = json.loads(old_snap_path.read_text())
        audit_old = audit_serialized_conformal_cutoffs_v12(old_cutoffs)
        assert audit_old["passed"] is False
        assert audit_old["n_violations"] >= 3000


def test_section2_lee_quantile_reference_edge_cases_and_off_grid_alpha() -> None:
    rng = np.random.default_rng(20261123)

    for trial in range(15):
        u_donors = int(rng.integers(20, 45))
        scores_l: list[float] = []
        donors_l: list[str] = []
        for u in range(u_donors):
            n_u = int(rng.integers(1, 35))
            d_sc = rng.uniform(0.0, 1.02, size=n_u).tolist()
            scores_l.extend(d_sc)
            donors_l.extend([f"U{u:03d}"] * n_u)
        for alpha in (0.05, 0.073, 0.10, 0.20):
            q_impl, u_impl, ok_impl = compute_hierarchical_lee2023_donor_quantile(
                np.asarray(scores_l, dtype=np.float64),
                np.asarray(donors_l),
                alpha=alpha,
                max_possible_score=2.50,
            )
            q_ref, u_ref, ok_ref = _independent_pure_python_lee_donor_quantile(
                scores_l, donors_l, alpha=alpha, max_possible_score=2.50
            )
            assert u_impl == u_ref and ok_impl == ok_ref
            assert np.isclose(q_impl, q_ref, atol=1e-12), f"Mismatch at trial={trial}, alpha={alpha}: {q_impl} vs {q_ref}"

    score_round_down = 0.412345499999999
    probs_tie = np.array([[1.0 - score_round_down, score_round_down]] * 25, dtype=np.float64)
    raw_tie_score = float(compute_rr_lac_nonconformity_matrix(probs_tie[:1])[0, 0])
    assert round(raw_tie_score, 6) < raw_tie_score
    labels_tie = np.zeros(25, dtype=np.int64)
    specs_tie = np.zeros(25, dtype=np.int64)
    donors_tie = np.array([f"DT_{i:02d}" for i in range(25)])
    tbl_tie = fit_hierarchical_doubly_mondrian_cutoffs_v12(
        probs_tie, labels_tie, specs_tie, specs_tie, donors_tie, num_classes=2, alphas=(0.05,)
    )
    q_stored = float(tbl_tie["by_alpha"]["0.05"]["q_hat_mondrian_wb"][0])
    assert q_stored >= raw_tie_score, f"Downward rounding detected: {q_stored} < {raw_tie_score}"
    ev_tie = evaluate_conformal_prediction_sets_v12(
        probs_tie, tbl_tie, labels=labels_tie, specimen_labels=specs_tie, alpha=0.05, conformal_mode="exact"
    )
    assert ev_tie["empirical_coverage"] == 1.0

    probs_sparse = np.array([[1.0, 0.0, 0.0]] * 5, dtype=np.float64)
    labels_sparse = np.ones(5, dtype=np.int64)
    specs_sparse = np.zeros(5, dtype=np.int64)
    donors_sparse = np.array([f"SP_{i}" for i in range(5)])
    tbl_sparse = fit_hierarchical_doubly_mondrian_cutoffs_v12(
        probs_sparse, labels_sparse, specs_sparse, specs_sparse, donors_sparse, num_classes=3, alphas=(0.05, 0.25)
    )
    max_sc_3 = compute_max_possible_score_v12("rr_lac", 3, lambda_reg=0.005)
    ev_sp_005 = evaluate_conformal_prediction_sets_v12(
        probs_sparse, tbl_sparse, labels=labels_sparse, specimen_labels=specs_sparse, alpha=0.05, conformal_mode="exact"
    )
    assert ev_sp_005["guaranteed_finite_sample"] is True
    assert ev_sp_005["mean_set_size"] == 3.0
    assert ev_sp_005["empirical_coverage"] == 1.0
    ev_sp_005_h = evaluate_conformal_prediction_sets_v12(
        probs_sparse, tbl_sparse, labels=labels_sparse, specimen_labels=specs_sparse, alpha=0.05, conformal_mode="heuristic"
    )
    assert ev_sp_005_h["guaranteed_finite_sample"] is False
    q_sp_025 = tbl_sparse["by_alpha"]["0.25"]["q_hat_mondrian_wb"]
    assert float(q_sp_025[0]) >= max_sc_3 - 1e-12
    assert float(q_sp_025[1]) >= 1.005 - 1e-12
    assert float(q_sp_025[2]) >= max_sc_3 - 1e-12

    tbl_empty = fit_hierarchical_doubly_mondrian_cutoffs_v12(
        np.zeros((0, 3), dtype=np.float64),
        np.zeros(0, dtype=np.int64),
        np.zeros(0, dtype=np.int64),
        np.zeros(0, dtype=np.int64),
        np.array([], dtype=object),
        num_classes=3,
        alphas=(0.05,),
    )
    ev_empty = evaluate_conformal_prediction_sets_v12(
        np.array([[0.8, 0.1, 0.1]], dtype=np.float64),
        tbl_empty,
        labels=np.array([2], dtype=np.int64),
        specimen_labels=np.array([0], dtype=np.int64),
        alpha=0.05,
        conformal_mode="exact",
    )
    assert ev_empty["mean_set_size"] == 3.0
    assert ev_empty["empirical_coverage"] == 1.0
    assert ev_empty["guaranteed_finite_sample"] is True

    p_grid = rng.dirichlet(np.ones(4), size=200)
    y_grid = rng.integers(0, 4, size=200)
    s_grid = np.zeros(200, dtype=np.int64)
    d_grid = np.array([f"DG_{i % 80}" for i in range(200)])
    tbl_grid = fit_hierarchical_doubly_mondrian_cutoffs_v12(
        p_grid, y_grid, s_grid, s_grid, d_grid, num_classes=4, alphas=(0.05, 0.10, 0.20)
    )
    ev_a0 = evaluate_conformal_prediction_sets_v12(p_grid[:10], tbl_grid, alpha=0.0, conformal_mode="exact")
    assert ev_a0["mean_set_size"] == 4.0
    assert ev_a0["guaranteed_finite_sample"] is True
    ev_a1 = evaluate_conformal_prediction_sets_v12(p_grid[:10], tbl_grid, alpha=1.0, conformal_mode="exact")
    assert ev_a1["mean_set_size"] == 1.0
    assert ev_a1["empty_set_rate"] == 0.0
    ev_below = evaluate_conformal_prediction_sets_v12(p_grid[:10], tbl_grid, alpha=0.02, conformal_mode="exact")
    assert ev_below["mean_set_size"] == 4.0
    assert ev_below["guaranteed_finite_sample"] is True
    with pytest.raises(ValueError):
        get_conformal_q_vector_v12(tbl_grid, 4, alpha=0.02, conformal_mode="exact", on_unsupported_alpha="raise")
    qv07, _qs07, meta07 = get_conformal_q_vector_v12(
        tbl_grid, 4, alpha=0.07, specimen_id=0, conformal_mode="exact", return_metadata=True
    )
    qv05, _qs05 = get_conformal_q_vector_v12(tbl_grid, 4, alpha=0.05, specimen_id=0, conformal_mode="exact")
    assert np.allclose(qv07, qv05)
    assert "floor" in str(meta07.get("alpha_resolution", "")).lower()

    ev_005 = evaluate_conformal_prediction_sets_v12(p_grid[:25], tbl_grid, specimen_labels=s_grid[:25], alpha=0.05, conformal_mode="exact", return_mask=True)
    ev_007 = evaluate_conformal_prediction_sets_v12(p_grid[:25], tbl_grid, specimen_labels=s_grid[:25], alpha=0.07, conformal_mode="exact", return_mask=True)
    ev_010 = evaluate_conformal_prediction_sets_v12(p_grid[:25], tbl_grid, specimen_labels=s_grid[:25], alpha=0.10, conformal_mode="exact", return_mask=True)
    assert np.array_equal(ev_007["mask"], ev_005["mask"])
    assert np.all(ev_010["mask"] <= ev_005["mask"])


def test_section2_cascade_stage_partitions_and_capability_group_projection() -> None:
    rng = np.random.default_rng(99)
    n_cal = 240
    p1_cal = rng.dirichlet(np.ones(6), size=n_cal)
    p2_cal = rng.dirichlet(np.ones(6), size=n_cal)
    y_cal = rng.integers(0, 6, size=n_cal)
    s1_cal = np.array([i % 2 for i in range(n_cal)], dtype=np.int64)
    s2_cal = np.array([(i + 1) % 2 for i in range(n_cal)], dtype=np.int64)
    d_cal = np.array([f"DC_{i % 80:02d}" for i in range(n_cal)])

    c1 = fit_hierarchical_doubly_mondrian_cutoffs_v12(
        p1_cal, y_cal, s1_cal, s1_cal, d_cal, num_classes=6, alphas=(0.02, 0.05, 0.10)
    )
    c2 = fit_hierarchical_doubly_mondrian_cutoffs_v12(
        p2_cal, y_cal, s2_cal, s2_cal, d_cal, num_classes=6, alphas=(0.03, 0.05, 0.10)
    )

    p1_te = rng.dirichlet(np.ones(6), size=60)
    p2_te = rng.dirichlet(np.ones(6), size=60)
    y_te = rng.integers(0, 6, size=60)
    s1_te = np.zeros(60, dtype=np.int64)
    s2_te = np.ones(60, dtype=np.int64)

    res_casc = evaluate_cascade_mode_b_v12(
        p1_te,
        c1,
        p2_te,
        c2,
        y_te,
        specimen_labels_stage1=s1_te,
        specimen_labels_stage2=s2_te,
        alpha=0.05,
        split_mode="bonferroni",
        conformal_mode="exact",
    )
    assert res_casc["stage1_vs_stage2_specimen_disagreement_rate"] == 1.0
    assert res_casc["guaranteed_finite_sample"] is True

    ev_fine = evaluate_conformal_prediction_sets_v12(
        p2_te, c2, labels=y_te, specimen_labels=s2_te, alpha=0.05, conformal_mode="exact", return_mask=True
    )
    groups = [
        ("CD8- T Cell", [0]),
        ("CD8+ T Cell", [1]),
        ("B / NK Cell", [2, 3]),
        ("Monocyte", [4]),
        ("Granulocyte", [5]),
    ]
    fine_mask = ev_fine["mask"]
    g_mask, g_probs, g_labels = project_conformal_sets_to_groups_v12(fine_mask, p2_te, groups)
    fine_to_g = {0: 0, 1: 1, 2: 2, 3: 2, 4: 3, 5: 4}
    for i in range(len(y_te)):
        if fine_mask[i, int(y_te[i])]:
            assert g_mask[i, fine_to_g[int(y_te[i])]], "Surjective group projection lost fine-level coverage!"
    assert np.allclose(np.sum(g_probs, axis=1), 1.0, atol=1e-6)
    assert len(g_labels) == 5


def test_ontology_schema_version_and_taxonomy_names() -> None:
    assert ONTOLOGY_SCHEMA_VERSION_V12.startswith("12.1.0")
    by_id = {n["id"]: n for n in TIER5_50_TAXONOMY_TREE}
    assert by_id[48]["name"] == "CD5+ Mature B Cell"
    assert "B1a" not in by_id[48]["name"]
    assert by_id[44]["name"] == "Mature Polymorphonuclear Neutrophil"
