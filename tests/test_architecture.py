from __future__ import annotations

from pathlib import Path
import numpy as np
import pytest
import torch

from src.inference.clustered_mondrian import (
    compute_exact_lee2023_hcp_quantile_r2,
    fit_clustered_mondrian_cutoffs_v12,
    predict_clustered_mondrian_sets_v12,
)
from src.inference.domain_adaptation import adapt_layernorm_singleton_tta_r2, adapt_tube_priors_em_r2
from src.models.leonore import LeonoreV12R2
from src.preprocessing.marker_ontology import KEY_TO_ANTIGEN_ID_V12
from src.preprocessing.leukocyte_normalizer import SingleTubeMultiScaleNormalizerR2 as SingleTubeMultiScaleNormalizerV12

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_r2_normalizer_leukocyte_core_preserves_cd45dim_neutrophils_and_rejects_rbc_debris():
    rng = np.random.default_rng(123)
    n_rbc, n_neu, n_ly = 500, 600, 300
    n = n_rbc + n_neu + n_ly
    scat = np.zeros((n, 18), dtype=np.float32)
    scat[:n_rbc, 0] = rng.normal(-1.8, 0.3, n_rbc)
    scat[:n_rbc, 3] = rng.normal(-1.2, 0.3, n_rbc)
    scat[n_rbc:n_rbc + n_neu, 0] = rng.normal(0.9, 0.25, n_neu)
    scat[n_rbc:n_rbc + n_neu, 3] = rng.normal(1.6, 0.3, n_neu)
    scat[n_rbc + n_neu:, 0] = rng.normal(0.1, 0.2, n_ly)
    scat[n_rbc + n_neu:, 3] = rng.normal(-0.5, 0.2, n_ly)

    cd45 = np.concatenate([
        rng.normal(0.3, 0.35, n_rbc),
        rng.normal(5.2, 0.30, n_neu),
        rng.normal(6.8, 0.25, n_ly),
    ]).astype(np.float32)
    cd16 = np.concatenate([
        rng.normal(0.1, 0.25, n_rbc),
        rng.normal(4.6, 0.35, n_neu),
        rng.normal(0.3, 0.25, n_ly),
    ]).astype(np.float32)
    panel = np.stack([cd45, cd16], axis=1)
    fids = [0, 10]

    fl5, m_leuk, info = SingleTubeMultiScaleNormalizerV12.normalize_panel_5d_r2(
        panel, fids, feat_18d=scat, is_spectral=False, use_leukocyte_core=True
    )
    assert m_leuk is not None
    assert float(m_leuk[:n_rbc].mean()) < 0.05
    assert float(m_leuk[n_rbc:n_rbc + n_neu].mean()) > 0.98
    assert float(m_leuk[n_rbc + n_neu:].mean()) > 0.98
    assert info["regimes"][10] == "majority_bimodal"
    assert float(np.median(fl5[n_rbc:n_rbc + n_neu, 1, 2])) > 0.95
    assert float(np.median(fl5[n_rbc + n_neu:, 1, 2])) < 0.05

    perm = rng.permutation(n)
    inv = np.argsort(perm)
    fl5_p, _, _ = SingleTubeMultiScaleNormalizerV12.normalize_panel_5d_r2(
        panel[perm], fids, feat_18d=scat[perm], is_spectral=False, use_leukocyte_core=True
    )
    assert float(np.max(np.abs(fl5 - fl5_p[inv]))) < 1e-5


def test_r2_semantic_table_granulocyte_equivalence():
    sem_p = PROJECT_ROOT / "artifacts" / "v12_r2" / "manifests" / "marker_semantic_embeddings_r2.pt"
    if not sem_p.is_file():
        pytest.skip("Optional pretraining table not bundled.")
    tab = torch.load(sem_p, map_location="cpu", weights_only=False)["semantic_table"].float()
    assert tab.shape == (161, 64)

    def _cos(a: str, b: str) -> float:
        ia, ib = KEY_TO_ANTIGEN_ID_V12[a], KEY_TO_ANTIGEN_ID_V12[b]
        va, vb = tab[ia], tab[ib]
        return float((va @ vb) / (va.norm() * vb.norm() + 1e-9))

    assert _cos("ccr3", "siglec8") > 0.55
    assert _cos("ccr3", "fcer1a") > 0.45
    assert _cos("cd19", "cd20") > 0.50


def test_leonore_v12_r2_exact_invariances_and_stateless_tta():
    torch.manual_seed(7)
    model = LeonoreV12R2().eval()
    b, n, k = 1, 96, 10
    scat = torch.randn(b, n, 18)
    obs = torch.ones(b, 18)
    fl_vals = torch.randn(b, n, k, 5)
    fl_ids = torch.tensor([[0, 2, 3, 4, 5, 6, 7, 10, 11, 55]], dtype=torch.long)
    mask = torch.ones(b, n, dtype=torch.bool)

    with torch.no_grad():
        out0 = model(scat, fl_vals, fl_ids, scatter_obs_mask=obs, attention_mask=mask)

    perm_k = torch.randperm(k)
    with torch.no_grad():
        out_k = model(scat, fl_vals[:, :, perm_k, :], fl_ids[:, perm_k], scatter_obs_mask=obs, attention_mask=mask)
    for hk in ("tier2", "tier2_5part", "tier3", "tier4_extended", "tier5_granular"):
        assert (out0[hk] - out_k[hk]).abs().max().item() < 1e-5

    perm_n = torch.randperm(n)
    inv_n = torch.argsort(perm_n)
    with torch.no_grad():
        out_n = model(scat[:, perm_n, :], fl_vals[:, perm_n, :, :], fl_ids, scatter_obs_mask=obs, attention_mask=mask[:, perm_n])
        out_e0 = model(scat, None, None, scatter_obs_mask=obs, attention_mask=mask, force_expert_id=0)
        out_e0_p = model(scat[:, perm_n, :], None, None, scatter_obs_mask=obs, attention_mask=mask[:, perm_n], force_expert_id=0)
    assert "h0" in out0 and "h_local" in out0 and out0["h0"].shape == (b, n, model.d_model)
    for hk in ("tier2", "tier2_5part", "tier3", "tier4_extended", "tier5_granular"):
        assert (out0[hk] - out_n[hk][:, inv_n, :]).abs().max().item() < 1e-5
    assert (out_e0["tier2"] - out_e0_p["tier2"][:, inv_n, :]).abs().max().item() < 1e-5
    assert (out_e0["specimen_logits"] - out_e0_p["specimen_logits"]).abs().max().item() < 1e-5

    raw_cd3 = np.concatenate([np.full(60, 40.0), np.full(60, 6500.0)]).astype(np.float32)
    u5, ok5, meta5 = SingleTubeMultiScaleNormalizerV12.normalize_raw_or_arcsinh_5d_with_meta(raw_cd3, marker_id=2)
    assert ok5 is True and u5.shape == (120, 5) and np.all(np.isfinite(u5))
    assert "prevalence_regime" in meta5 and "cofactor" in meta5

    before_sd = {nm: p.detach().clone() for nm, p in model.named_parameters()}
    _ = adapt_layernorm_singleton_tta_r2(model, scat, fl_vals, fl_ids, scatter_obs_mask=obs, steps=2, lr=1e-3)
    for nm, p in model.named_parameters():
        assert torch.equal(before_sd[nm], p), f"Parameter {nm} mutated after stateless TTA!"


def test_exact_clustered_mondrian_conformal_contract():
    rng = np.random.default_rng(42)
    c_dim = 10
    n_val, n_cal, n_te = 3000, 4000, 2000
    val_d = np.array([f"VAL_D{i % 30}" for i in range(n_val)])
    cal_d = np.array([f"CAL_D{i % 45}" for i in range(n_cal)])
    val_y = rng.choice(c_dim, size=n_val, p=[0.16, 0.16, 0.16, 0.16, 0.14, 0.14, 0.02, 0.02, 0.02, 0.02])
    cal_y = rng.choice(c_dim, size=n_cal, p=[0.16, 0.16, 0.16, 0.16, 0.14, 0.14, 0.02, 0.02, 0.02, 0.02])
    te_y = rng.choice(c_dim, size=n_te, p=[0.16, 0.16, 0.16, 0.16, 0.14, 0.14, 0.02, 0.02, 0.02, 0.02])

    def _sim_probs(y_arr: np.ndarray) -> np.ndarray:
        lg = rng.normal(0.0, 0.8, size=(len(y_arr), c_dim))
        lg[np.arange(len(y_arr)), y_arr] += 3.2
        e = np.exp(lg - lg.max(axis=1, keepdims=True))
        return e / e.sum(axis=1, keepdims=True)

    vp, cp, tp = _sim_probs(val_y), _sim_probs(cal_y), _sim_probs(te_y)

    with pytest.raises(RuntimeError):
        fit_clustered_mondrian_cutoffs_v12(vp, val_y, val_d, cp, cal_y, val_d[:n_cal], num_classes=c_dim)

    cl_cut = fit_clustered_mondrian_cutoffs_v12(
        vp, val_y, val_d, cp, cal_y, cal_d, num_classes=c_dim, val_singleton_u_min=20, n_rare_clusters=2
    )
    res = predict_clustered_mondrian_sets_v12(tp, cl_cut, alpha=0.05)
    cov = float(res["prediction_sets"][np.arange(n_te), te_y].mean())
    mean_sz = float(res["set_sizes"].mean())
    assert res["guaranteed_finite_sample"] is True
    assert cov >= 0.94
    assert mean_sz < 3.5

    sc20 = np.concatenate([np.linspace(0.0, 0.95, 100) for _ in range(20)])
    dn20 = np.repeat(np.arange(20), 100)
    q20, u20, ok20 = compute_exact_lee2023_hcp_quantile_r2(sc20, dn20, alpha=0.05, max_possible_score=2.5)
    assert ok20 is True and u20 == 20 and q20 < 2.5
    q18, u18, ok18 = compute_exact_lee2023_hcp_quantile_r2(sc20[:1800], dn20[:1800], alpha=0.05, max_possible_score=2.5)
    assert ok18 is False and u18 == 18 and q18 == 2.5

    from src.inference.mondrian_conformal import evaluate_conformal_prediction_sets_v12, normalize_conformal_mode
    assert normalize_conformal_mode("exact_clustered") == "exact_clustered"
    wrapped = {"score_type": "rr_lac", "lambda_reg": 0.005, "k_reg": 1, "clustered_exact": cl_cut, "by_alpha": {}}
    ev_ec = evaluate_conformal_prediction_sets_v12(tp, wrapped, labels=te_y, alpha=0.05, conformal_mode="exact_clustered")
    assert ev_ec["conformal_mode"] == "exact_clustered"
    assert ev_ec["guaranteed_finite_sample"] is True
    assert ev_ec["pooled_coverage"] >= 0.94 and ev_ec["mean_set_size"] < 3.5


def test_r2_rule_a_right_skew_guard_and_em_prior_simplex():
    rng = np.random.default_rng(99)
    cd15_83 = np.concatenate([rng.normal(1.2, 0.5, 340), rng.normal(4.3, 0.65, 1660)]).astype(np.float32)
    z15, _ = SingleTubeMultiScaleNormalizerV12.normalize_marker_4d_with_regime(cd15_83, marker_id=11)
    assert float(np.median(z15[340:, 0])) > 1.2, "Majority-positive CD15 neutrophils must stay strongly positive!"

    cd14_af = np.concatenate([rng.normal(3.4, 0.35, 1800), rng.normal(5.8, 0.35, 200)]).astype(np.float32)
    z14, _ = SingleTubeMultiScaleNormalizerV12.normalize_marker_4d_with_regime(cd14_af, marker_id=5)
    assert abs(float(np.median(z14[:1800, 0]))) < 0.45, "Elevated autofluorescence negative core must center near 0!"
    assert float(np.median(z14[1800:, 0])) > 1.5, "Minority positive peak must stay strongly positive!"

    p0 = torch.softmax(torch.randn(1, 256, 3), dim=-1)
    p_em = adapt_tube_priors_em_r2(p0)
    assert p_em.shape == p0.shape
    assert float((p_em.sum(dim=-1) - 1.0).abs().max().item()) < 1e-5
