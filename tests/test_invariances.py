from __future__ import annotations

from pathlib import Path
import numpy as np
import pytest
import torch

from src.inference.mondrian_conformal import (
    assert_strict_temp_vs_conformal_disjointness,
    compute_hierarchical_lee2023_donor_quantile,
    compute_two_stage_donor_summary_quantile,
    evaluate_cascade_mode_b_v12,
    evaluate_conformal_prediction_sets_v12,
    fit_hierarchical_doubly_mondrian_cutoffs_v12,
)
from src.models.set_transformer import LeonoreV12
from src.preprocessing.marker_ontology import (
    CANONICAL_ANTIGENS_V12,
    K_MAX_V12,
    N_CANONICAL_V11,
    N_CANONICAL_V12,
    N_HASH_BUCKETS_V12,
    PAD_TOKEN_ID_V12,
    TIER5_50_TAXONOMY_TREE,
    V12_CANONICAL_MARKERS,
    compute_panel_identifiability_mask_v12,
    couple_hierarchical_logits_v12,
    rollup_unidentifiable_siblings_logsumexp,
    route_panel_to_expert_id_v12,
)
from src.preprocessing.multiscale_normalizer import SingleTubeMultiScaleNormalizerV12

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_ontology_and_router_invariants() -> None:
    assert N_CANONICAL_V12 == 128
    assert N_HASH_BUCKETS_V12 == 32
    assert PAD_TOKEN_ID_V12 == 160
    assert K_MAX_V12 == 48
    assert len(TIER5_50_TAXONOMY_TREE) == 50
    assert len(V12_CANONICAL_MARKERS) == 128

    assert route_panel_to_expert_id_v12([0, 2, 6]) == 11
    assert route_panel_to_expert_id_v12([0, 2, 9]) == 11
    assert route_panel_to_expert_id_v12([0, 2, 4]) == 11
    assert route_panel_to_expert_id_v12([1, 0, 2]) == 11
    assert route_panel_to_expert_id_v12([]) == 0
    assert route_panel_to_expert_id_v12([2]) == 1
    assert route_panel_to_expert_id_v12([0, 2, 3, 4, 6, 7]) == 12


def test_normalizer_4d_exact_permutation_equivariance() -> None:
    rng = np.random.default_rng(123)
    raw_col = np.round(rng.normal(1.2, 0.9, size=1024), 1).astype(np.float32)
    panel = np.column_stack([raw_col, raw_col * 1.5 - 0.3])
    mids = [2, 54]

    u_ref = SingleTubeMultiScaleNormalizerV12.normalize_panel_4d(panel, mids)
    for _ in range(10):
        perm = rng.permutation(len(raw_col))
        u_perm = SingleTubeMultiScaleNormalizerV12.normalize_panel_4d(panel[perm], mids)
        diff = float(np.max(np.abs(u_perm - u_ref[perm])))
        assert diff == 0.0, f"4D normalizer broke permutation equivariance: max diff = {diff}"


def test_whole_tube_permutation_equivariance_20_shuffles_and_gt32k() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = LeonoreV12(d_model=384, nhead=6, dropout=0.0).to(device)
    model.eval()

    rng = np.random.default_rng(42)
    n = 1500
    k = 8
    scat_np = rng.standard_normal((n, 18)).astype(np.float32)
    fl_np = rng.standard_normal((n, k, 4)).astype(np.float32)
    ids_np = np.array([[0, 1, 2, 3, 4, 54, 70, 86]], dtype=np.int64)
    obs_np = np.ones((1, 18), dtype=np.float32)

    sc_t = torch.from_numpy(scat_np).unsqueeze(0).to(device)
    fv_t = torch.from_numpy(fl_np).unsqueeze(0).to(device)
    fi_t = torch.from_numpy(ids_np).to(device)
    ob_t = torch.from_numpy(obs_np).to(device)

    with torch.no_grad():
        out_ref = model(sc_t, fv_t, fi_t, scatter_obs_mask=ob_t)

    perms_to_test = [rng.permutation(n) for _ in range(20)]
    perms_to_test.append(np.arange(n - 1, -1, -1))
    perms_to_test.append(np.roll(np.arange(n), 257))

    for p_idx, perm in enumerate(perms_to_test):
        p_t = torch.from_numpy(perm).long().to(device)
        with torch.no_grad():
            out_p = model(sc_t[:, p_t], fv_t[:, p_t], fi_t, scatter_obs_mask=ob_t)
        for head_k in ("tier1", "tier2", "tier2_5part", "tier3", "tier4_extended", "tier5_granular", "embeddings"):
            max_diff = float((out_p[head_k][0] - out_ref[head_k][0, p_t]).abs().max().item())
            assert max_diff == 0.0, f"Shuffle {p_idx} broke equivariance on {head_k}: max_diff={max_diff}"
        spec_diff = float((out_p["specimen_logits"] - out_ref["specimen_logits"]).abs().max().item())
        assert spec_diff == 0.0, f"Shuffle {p_idx} broke tube specimen invariance: {spec_diff}"

    col_perm = rng.permutation(k)
    cp_t = torch.from_numpy(col_perm).long().to(device)
    with torch.no_grad():
        out_col = model(sc_t, fv_t[:, :, cp_t, :], fi_t[:, cp_t], scatter_obs_mask=ob_t)
    col_diff = float((out_col["tier4_extended"] - out_ref["tier4_extended"]).abs().max().item())
    assert col_diff < 1e-5, f"Marker slot permutation discrepancy too high: {col_diff}"

    if device.type == "cuda":
        n_big = 36000
        sc_big = torch.from_numpy(rng.standard_normal((1, n_big, 18)).astype(np.float32)).to(device)
        fv_big = torch.from_numpy(rng.standard_normal((1, n_big, 6, 4)).astype(np.float32)).to(device)
        fi_big = torch.tensor([[0, 2, 3, 4, 6, 7]], dtype=torch.long, device=device)
        p_big = torch.from_numpy(rng.permutation(n_big)).long().to(device)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
            o_b1 = model(sc_big, fv_big, fi_big, scatter_obs_mask=ob_t)
            o_b2 = model(sc_big[:, p_big], fv_big[:, p_big], fi_big, scatter_obs_mask=ob_t)
        big_diff = float((o_b2["tier3"][0] - o_b1["tier3"][0, p_big]).abs().max().item())
        assert big_diff == 0.0, f">32K tube broke permutation equivariance: max_diff={big_diff}"


def test_hierarchical_coupling_and_logsumexp_conservation() -> None:
    l5p = torch.randn(64, 5)
    lt3 = torch.randn(64, 6)
    lt4 = torch.randn(64, 18)
    lt5 = torch.randn(64, 50)
    c4, c5 = couple_hierarchical_logits_v12(l5p, lt3, lt4, lt5, alpha_parent=0.65)
    assert c5 is not None
    assert torch.allclose(c4.exp().sum(dim=-1), torch.ones(64), atol=1e-5)
    assert torch.allclose(c5.exp().sum(dim=-1), torch.ones(64), atol=1e-5)

    id_mask = compute_panel_identifiability_mask_v12({0, 2, 3, 4})
    rolled, _ = rollup_unidentifiable_siblings_logsumexp(c5, id_mask)
    assert torch.allclose(rolled.exp().sum(dim=-1), torch.ones(64), atol=1e-4)


def test_theorem_s1_4_donor_cluster_counterexample_and_monte_carlo() -> None:
    with pytest.raises(RuntimeError):
        assert_strict_temp_vs_conformal_disjointness(["D1", "D2"], ["D2", "D3"])
    assert_strict_temp_vs_conformal_disjointness(["D1", "D2"], ["D3", "D4"])

    scores_u2 = np.concatenate([np.full(100, 0.10), np.full(100, 0.20)])
    donors_u2 = np.array(["D1"] * 100 + ["D2"] * 100)
    q_lee_u2, u_cnt, is_valid = compute_hierarchical_lee2023_donor_quantile(
        scores_u2, donors_u2, alpha=0.05, max_possible_score=1.05
    )
    assert u_cnt == 2
    assert not is_valid
    assert q_lee_u2 == 1.05, "U=2 must return trivial bound max_possible_score under strict finite-donor validity!"

    rng = np.random.default_rng(2026)
    covered_trials = []
    for _ in range(400):
        u_cal = 24
        donor_shifts = rng.uniform(0.0, 0.85, size=u_cal + 1)
        cal_scores_list = []
        cal_donors_list = []
        for u in range(u_cal):
            n_u = 2000 if donor_shifts[u] < 0.3 else 30
            s_u = np.clip(donor_shifts[u] + rng.uniform(0.0, 0.12, size=n_u), 0.0, 1.0)
            cal_scores_list.append(s_u)
            cal_donors_list.extend([f"U{u}"] * n_u)
        cal_s = np.concatenate(cal_scores_list)
        cal_d = np.array(cal_donors_list)

        q_lee, _, ok = compute_hierarchical_lee2023_donor_quantile(cal_s, cal_d, alpha=0.10, max_possible_score=1.05)
        assert ok
        s_test_cell = float(np.clip(donor_shifts[u_cal] + rng.uniform(0.0, 0.12), 0.0, 1.0))
        covered_trials.append(s_test_cell <= q_lee)

    emp_cov = float(np.mean(covered_trials))
    assert emp_cov >= 0.88, f"Lee 2023 hierarchical cluster quantile undercovered: {emp_cov:.4f} < 0.90"

    p1 = rng.dirichlet(np.ones(5), size=500)
    p2 = rng.dirichlet(np.ones(5), size=500)
    y = rng.integers(0, 5, size=500)
    d = np.array([f"D{i % 25}" for i in range(500)])
    c1 = fit_hierarchical_doubly_mondrian_cutoffs_v12(p1[:250], y[:250], donor_ids=d[:250], num_classes=5)
    c2 = fit_hierarchical_doubly_mondrian_cutoffs_v12(p2[:250], y[:250], donor_ids=d[:250], num_classes=5)
    mb = evaluate_cascade_mode_b_v12(p1[250:], c1, p2[250:], c2, y[250:], donor_ids=d[250:], alpha=0.10, split_mode="bonferroni")
    prod = mb["accepted_non_conflicting_fraction"] * mb["conditional_coverage_accepted"]
    assert abs(mb["unconditional_joint_coverage"] - prod) < 1e-4


def test_margin_rr_lac_nonemptiness_and_cascade_monotonicity_and_taxonomy() -> None:
    from src.inference.mondrian_conformal import compute_rr_lac_nonconformity_matrix
    from src.preprocessing.marker_ontology import TIER4_EXTENDED_NAMES

    p_counter = np.array([[0.6, 0.4]], dtype=np.float64)
    s_counter = compute_rr_lac_nonconformity_matrix(p_counter, lambda_reg=0.005, k_reg=1)
    assert np.isclose(s_counter[0, 0], 0.400)
    assert np.isclose(s_counter[0, 1], 0.605)
    fake_tbl = {
        "q_hat": 0.005,
        "score_type": "rr_lac",
        "lambda_reg": 0.005,
        "k_reg": 1,
        "non_empty_top1": True,
        "by_alpha": {"0.05": {"alpha": 0.05, "q_hat_marginal": 0.005, "q_hat_mondrian": [0.005, 0.005]}},
    }
    ev_c = evaluate_conformal_prediction_sets_v12(
        p_counter, fake_tbl, alpha=0.05, mondrian_mode="class_mondrian", return_mask=True
    )
    assert ev_c["empty_set_rate"] == 0.0
    assert ev_c["mask"][0, 0] and not ev_c["mask"][0, 1]

    rng = np.random.default_rng(77)
    p1 = rng.dirichlet(np.ones(4), size=1200)
    p2 = rng.dirichlet(np.ones(4), size=1200)
    y = rng.integers(0, 4, size=1200)
    d = np.array([f"DN{i % 60}" for i in range(1200)])
    c1 = fit_hierarchical_doubly_mondrian_cutoffs_v12(p1[:600], y[:600], donor_ids=d[:600], num_classes=4)
    c2 = fit_hierarchical_doubly_mondrian_cutoffs_v12(p2[:600], y[:600], donor_ids=d[:600], num_classes=4)
    covs = []
    for a_v in (0.05, 0.10, 0.15, 0.20, 0.25):
        mb = evaluate_cascade_mode_b_v12(p1[600:], c1, p2[600:], c2, y[600:], donor_ids=d[600:], alpha=a_v, split_mode="bonferroni")
        covs.append(mb["unconditional_set_coverage"])
    for i in range(len(covs) - 1):
        assert covs[i] >= covs[i + 1] - 1e-9, f"Cascade coverage broke monotonicity: {covs}"

    assert TIER4_EXTENDED_NAMES[13] == "Intermediate / Non-Classical (CD16+) Monocyte"
    by_id = {n["id"]: n for n in TIER5_50_TAXONOMY_TREE}
    assert by_id[35]["tier4_parent"] == 11 and "CD56brightCD69+ NK" in by_id[35]["name"]
    assert by_id[48]["tier4_parent"] == 8 and "CD5+ Mature B Cell" in by_id[48]["name"]
    assert by_id[49]["tier4_parent"] == 12 and "Classical Monocyte" in by_id[49]["name"]
    assert by_id[38]["tier4_parent"] == 13 and by_id[39]["tier4_parent"] == 13
