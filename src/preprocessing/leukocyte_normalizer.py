from __future__ import annotations

import math
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np
from scipy import stats
from scipy.special import ndtri

from src.preprocessing.marker_ontology import PAD_TOKEN_ID_V12
from src.preprocessing.multiscale_normalizer import (
    ID_CD45,
    ID_VIAB,
    PAN_LEUKOCYTE_LIKE_IDS,
    SingleTubeMultiScaleNormalizerV12,
    _EM_GRID_Q,
    _sigmoid_scalar,
)


NORMALIZATION_CONTRACT_VERSION_R2: str = "12.2.0-two-pass-leukocyte-5d-r2"


class SingleTubeMultiScaleNormalizerR2(SingleTubeMultiScaleNormalizerV12):

    @staticmethod
    def _fit_gmm_components(
        v_finite: np.ndarray,
        q15: float,
        q20: float,
        q88: float,
        already_anchor_norm: bool = False,
    ) -> Tuple[float, float, float, float, float, float]:
        grid = np.percentile(v_finite, _EM_GRID_Q).astype(np.float64)
        q05_g = float(grid[11])
        q80_g = float(grid[204])
        var_floor = (0.14 if already_anchor_norm else 0.20) ** 2

        inits = [
            (float(q20), float(max(q88, q20 + 0.25)), 0.25),
            (q05_g, float(max(q80_g, q05_g + 0.30)), 0.78),
        ]
        results = []
        for mu0_i, mu1_i, pi1_i in inits:
            mu0, mu1, pi1 = mu0_i, mu1_i, pi1_i
            init_sd = max(0.22 if not already_anchor_norm else 0.16, (mu1 - mu0) * 0.32)
            s0, s1 = init_sd, init_sd
            ll = -1e18
            for _ in range(10):
                inv_2v0 = 0.5 / max(s0 * s0, var_floor)
                inv_2v1 = 0.5 / max(s1 * s1, var_floor)
                log_p0 = np.log(max(1.0 - pi1, 0.015)) - np.log(max(s0, 0.10)) - ((grid - mu0) ** 2) * inv_2v0
                log_p1 = np.log(max(pi1, 0.015)) - np.log(max(s1, 0.10)) - ((grid - mu1) ** 2) * inv_2v1
                m_max = np.maximum(log_p0, log_p1)
                e0 = np.exp(log_p0 - m_max)
                e1 = np.exp(log_p1 - m_max)
                denom = np.maximum(e0 + e1, 1e-12)
                ll = float(np.sum(m_max + np.log(denom)))
                r1 = e1 / denom
                r0 = 1.0 - r1
                sum_r0 = max(float(r0.sum()), 1e-6)
                sum_r1 = max(float(r1.sum()), 1e-6)
                pi1 = float(np.clip(sum_r1 / 256.0, 0.015, 0.985))
                mu0 = float((r0 * grid).sum() / sum_r0)
                mu1 = float((r1 * grid).sum() / sum_r1)
                if mu1 < mu0:
                    mu0, mu1 = mu1, mu0
                    r0, r1 = r1, r0
                    sum_r0, sum_r1 = sum_r1, sum_r0
                    pi1 = 1.0 - pi1
                v0 = float((r0 * ((grid - mu0) ** 2)).sum() / sum_r0)
                v1 = float((r1 * ((grid - mu1) ** 2)).sum() / sum_r1)
                s0 = float(np.sqrt(max(v0, var_floor)))
                s1 = float(np.sqrt(max(v1, var_floor)))
            s_pool = float(np.sqrt(0.5 * (s0 * s0 + s1 * s1)))
            d_prime = (mu1 - mu0) / max(s_pool, 1e-4)
            results.append((ll, (pi1, mu0, s0, mu1, s1, d_prime)))

        ll0, p0 = results[0]
        ll1, p1 = results[1]
        pi1_b, mu0_b, _, mu1_b, _, dp_b = p1
        valid_maj_b = (
            (0.48 <= pi1_b <= 0.96)
            and (dp_b >= 2.25)
            and ((mu1_b - mu0_b) >= 1.45)
            and (-0.65 <= mu0_b <= 1.35)
            and (mu1_b >= 1.65)
        )
        if ll1 > ll0 or (valid_maj_b and ll1 >= ll0 - 3.0):
            return p1
        return p0

    @classmethod
    def compute_leukocyte_core_mask_v12(
        cls,
        feat_18d: np.ndarray,
        valid_scatter_mask: Optional[np.ndarray] = None,
        cd45_arcsinh: Optional[np.ndarray] = None,
        viab_arcsinh: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, Dict[str, object]]:
        n = int(len(feat_18d))
        base = (
            np.asarray(valid_scatter_mask, dtype=bool).copy()
            if (valid_scatter_mask is not None and len(valid_scatter_mask) == n)
            else np.ones(n, dtype=bool)
        )
        if n < 128:
            return base, {
                "active": False,
                "leukocyte_core_events": int(base.sum()),
                "leukocyte_core_pct": round(100.0 * float(base.mean()) if n > 0 else 100.0, 2),
                "cd45_rbc_excluded": 0,
                "viab_dead_excluded": 0,
                "subcellular_fsc_excluded": 0,
            }

        fsc_z = np.nan_to_num(feat_18d[:, 0], nan=0.0)
        ssc_z = np.nan_to_num(feat_18d[:, 3], nan=0.0)
        subcell = base & (fsc_z < -2.35)
        cand = base & (~subcell)
        sub_excl = int(subcell.sum())

        cd45_excl = 0
        if cd45_arcsinh is not None and len(cd45_arcsinh) == n:
            c_fin = cand & np.isfinite(cd45_arcsinh)
            if int(c_fin.sum()) >= 128:
                v45 = cd45_arcsinh[c_fin].astype(np.float64)
                q15, q20, q88 = np.percentile(v45, [15.0, 20.0, 88.0])
                pi1, mu0, s0, mu1, _s1, d_p = cls._fit_gmm_components(v45, float(q15), float(q20), float(q88), False)
                pi_neg = 1.0 - pi1
                if pi_neg >= 0.15 and d_p >= 1.50 and mu0 <= 2.40 and mu1 >= 2.80 and (mu1 - mu0) >= 1.30:
                    thr45 = min(mu0 + 0.50 * (mu1 - mu0), 3.60)
                    is_rbc_debris = np.isfinite(cd45_arcsinh) & (cd45_arcsinh < thr45) & (ssc_z < 0.15) & (fsc_z < 0.20)
                    keep45 = cand & (~is_rbc_debris)
                    if int(keep45.sum()) >= max(128, int(0.05 * n)):
                        cd45_excl = int(cand.sum() - keep45.sum())
                        cand = keep45

        viab_excl = 0
        if viab_arcsinh is not None and len(viab_arcsinh) == n:
            v_fin = cand & np.isfinite(viab_arcsinh)
            if int(v_fin.sum()) >= 128:
                vv = viab_arcsinh[v_fin].astype(np.float64)
                if float(np.percentile(vv, 88.0)) > 4.2 and (float(np.percentile(vv, 95.0)) - float(np.percentile(vv, 20.0))) > 1.5:
                    keep_live = cand & np.isfinite(viab_arcsinh) & (viab_arcsinh < 3.4)
                    if int(keep_live.sum()) >= max(128, int(0.05 * n)):
                        viab_excl = int(cand.sum() - keep_live.sum())
                        cand = keep_live

        if int(cand.sum()) < max(128, int(0.05 * n)):
            cand = base
            cd45_excl = 0
            viab_excl = 0
            sub_excl = 0

        return cand, {
            "active": bool((cd45_excl + viab_excl + sub_excl) > 0),
            "leukocyte_core_events": int(cand.sum()),
            "leukocyte_core_pct": round(100.0 * float(cand.mean()), 2),
            "cd45_rbc_excluded": cd45_excl,
            "viab_dead_excluded": viab_excl,
            "subcellular_fsc_excluded": sub_excl,
        }

    @classmethod
    def normalize_marker_4d_with_regime(
        cls,
        vals: np.ndarray,
        marker_id: int,
        already_anchor_norm: bool = False,
        ref_mask: Optional[np.ndarray] = None,
        adaptive_prevalence: bool = True,
    ) -> Tuple[np.ndarray, str]:
        n = vals.shape[0]
        out = np.zeros((n, 4), dtype=np.float32)
        if n == 0 or marker_id < 0 or marker_id >= PAD_TOKEN_ID_V12:
            return out, "minority"

        finite = np.isfinite(vals)
        n_fin = int(finite.sum())
        if n_fin < 16:
            z_fb = np.clip(np.where(finite, vals, 0.0), -4.0, 6.0).astype(np.float32)
            out[:, 0] = z_fb
            out[:, 1] = z_fb
            return out, "minority"

        use_sub_ref = ref_mask is not None and int((finite & ref_mask).sum()) >= 128
        ref_sel = (finite & ref_mask) if use_sub_ref else finite

        if already_anchor_norm:
            vals_eff = np.where(finite, vals.astype(np.float32, copy=False) * 2.35, 0.0)
            v_fin = vals_eff[ref_sel]
            eff_anc_flag = False
        else:
            raw_fin = vals[ref_sel].astype(np.float32, copy=False)
            in_range = raw_fin[raw_fin > -3.0]
            if marker_id in (21, 22, 23, 24) and float(np.percentile(raw_fin, 15.0)) < -2.8 and len(in_range) >= 64 and float(np.percentile(raw_fin, 90.0)) > 0.40:
                vals_eff = np.where(finite, np.maximum(vals.astype(np.float32, copy=False), -2.5), 0.0)
                v_fin = in_range
            else:
                vals_eff = vals.astype(np.float32, copy=False)
                v_fin = raw_fin
            eff_anc_flag = False

        q01, q05, q15, q20, q35, q50, q70, q88, q98, q995 = np.percentile(
            v_fin, [1.0, 5.0, 15.0, 20.0, 35.0, 50.0, 70.0, 88.0, 98.0, 99.5]
        )

        if already_anchor_norm:
            z_anc_col = np.clip(np.where(finite, vals, 0.0), -4.0, 6.0).astype(np.float32)
        else:
            z_anc_col = cls._normalize_anchor_1d_v12(vals_eff, marker_id, ref_vals=v_fin)
        out[:, 1] = z_anc_col

        mu_neg, sigma_neg = cls._estimate_neg_mode_and_mad(
            v_fin, marker_id, float(q01), float(q15), float(q35), float(q70), eff_anc_flag
        )
        regime = "minority"
        pan_blend = 0.0
        gmm_fit: Optional[Tuple[float, float, float, float, float, float]] = None

        if adaptive_prevalence and marker_id not in PAN_LEUKOCYTE_LIKE_IDS and marker_id != ID_VIAB:
            gmm_fit = cls._fit_gmm_components(
                v_fin, float(q15), float(q20), float(q88), eff_anc_flag
            )
            pi1, mu0, s0, mu1, s1, d_prime = gmm_fit
            q25_anc = float(np.percentile(z_anc_col[ref_sel], 25.0))
            cap_v = 0.65 if eff_anc_flag else 1.35
            gap_v = float(mu1 - mu0)
            min_mu1 = 0.75 if eff_anc_flag else 1.65
            min_gap = 0.75 if eff_anc_flag else 1.45

            if (
                0.48 <= pi1 <= 0.96
                and d_prime >= 2.25
                and gap_v >= min_gap
                and (-0.65 <= mu0 <= cap_v)
                and mu1 >= min_mu1
            ):
                regime = "majority_bimodal"
                low_comp = v_fin[v_fin <= (mu0 + 0.55 * s0)]
                if len(low_comp) >= 16:
                    mu_neg = float(np.clip(np.median(low_comp), -0.80, cap_v))
                    mad_c = float(np.median(np.abs(low_comp - mu_neg)))
                    sigma_neg = max(1.4826 * mad_c, 0.26)
                else:
                    mu_neg = float(np.clip(mu0, -0.80, cap_v))
                    sigma_neg = max(float(s0), 0.26)
            elif (
                (pi1 > 0.96 or (d_prime < 1.30 and float(q20) > 1.25))
                and q25_anc > 0.65
                and (float(q98) - float(q50)) < 1.15
                and (float(q995) - float(q50)) < 1.45
            ):
                regime = "pan_positive"
                pan_blend = float(_sigmoid_scalar(6.0 * (q25_anc - 0.65)))
            elif not eff_anc_flag:
                lh_spread = max(float(q50) - float(q20), 0.25)
                rh_tail = float(q995) - float(q50)
                if float(q20) > 1.35 and rh_tail >= 1.30 and (float(q50) - float(q20)) <= 0.88 and rh_tail >= 1.80 * lh_spread:
                    hi_bg = max(float(q05) + 0.10, float(q70))
                    sub_bg = v_fin[(v_fin >= float(q05)) & (v_fin <= hi_bg)]
                    if len(sub_bg) >= 32 and (hi_bg - float(q05)) > 1e-4:
                        h_bg, e_bg = np.histogram(sub_bg, bins=48, range=(float(q05), hi_bg))
                        sm_bg = np.convolve(h_bg.astype(np.float64), [0.25, 0.50, 0.25], mode="same")
                        pk_bg = int(np.argmax(sm_bg))
                        mu_neg = 0.5 * float(e_bg[pk_bg] + e_bg[pk_bg + 1])
                    else:
                        mu_neg = float(q50)
                    bg_band = v_fin[np.abs(v_fin - mu_neg) <= max(1.0, float(q70) - float(q20))]
                    if len(bg_band) >= 24:
                        sigma_neg = max(1.4826 * float(np.median(np.abs(bg_band - mu_neg))), 0.30)
                    denom_af = max((float(q995) - mu_neg) / 2.2, 1.15)
                    z_anc_col = np.clip(np.where(finite, (vals_eff - mu_neg) / denom_af, 0.0), -4.0, 6.0).astype(np.float32)
                    out[:, 1] = z_anc_col
                elif mu_neg < -0.50 and (float(q50) - mu_neg) >= 0.85 and (float(q98) - float(q50)) >= 1.80:
                    sub_b = v_fin[(v_fin >= float(q15)) & (v_fin <= float(q70))]
                    if len(sub_b) >= 32 and (float(q70) - float(q15)) > 1e-4:
                        h_b, e_b = np.histogram(sub_b, bins=36, range=(float(q15), float(q70)))
                        sm_b = np.convolve(h_b.astype(np.float64), [0.25, 0.50, 0.25], mode="same")
                        pk_b = int(np.argmax(sm_b))
                        mu_cand = 0.5 * float(e_b[pk_b] + e_b[pk_b + 1])
                        mu_neg = float(min(mu_cand, float(q50) + 0.15))
                        neg_bulk = v_fin[v_fin <= max(float(q70), mu_neg + 0.65)]
                        if len(neg_bulk) >= 24:
                            sigma_neg = max(1.4826 * float(np.median(np.abs(neg_bulk - mu_neg))), 0.38)

        z_neg = np.where(finite, (vals_eff - mu_neg) / (2.0 * sigma_neg), 0.0)
        z_neg_clipped = np.clip(z_neg, -4.0, 6.0).astype(np.float32)
        if pan_blend > 1e-3:
            out[:, 0] = ((1.0 - pan_blend) * z_neg_clipped + pan_blend * z_anc_col).astype(np.float32)
        else:
            out[:, 0] = z_neg_clipped

        if adaptive_prevalence and regime == "majority_bimodal" and gmm_fit is not None:
            pi1_g, mu0_g, s0_g, mu1_g, s1_g, d_p_g = gmm_fit
            delta_mu_g = mu1_g - mu0_g
            min_gap_g = 0.42 if eff_anc_flag else 0.65
            g_bi_g = _sigmoid_scalar(3.5 * (d_p_g - 1.60)) * _sigmoid_scalar(5.5 * (delta_mu_g - min_gap_g))
            var_fl_g = (0.14 if eff_anc_flag else 0.20) ** 2
            x_sf = np.where(finite, vals_eff.astype(np.float64), mu0_g)
            lp0_g = np.log(max(1.0 - pi1_g, 0.015)) - np.log(max(s0_g, 0.10)) - ((x_sf - mu0_g) ** 2) * (0.5 / max(s0_g * s0_g, var_fl_g))
            lp1_g = np.log(max(pi1_g, 0.015)) - np.log(max(s1_g, 0.10)) - ((x_sf - mu1_g) ** 2) * (0.5 / max(s1_g * s1_g, var_fl_g))
            p_raw_g = 1.0 / (1.0 + np.exp(-np.clip(lp1_g - lp0_g, -25.0, 25.0)))
            p_gmm = np.clip(np.where(finite, g_bi_g * p_raw_g, 0.0), 0.0, 1.0).astype(np.float32)
        elif adaptive_prevalence and marker_id in PAN_LEUKOCYTE_LIKE_IDS and float(q20) > 1.25 and not eff_anc_flag:
            x_sf = np.where(finite, vals_eff.astype(np.float64), 0.0)
            p_pan_45 = 1.0 / (1.0 + np.exp(-np.clip(1.8 * (x_sf - 0.85), -20.0, 20.0)))
            p_gmm = np.clip(np.where(finite, p_pan_45, 0.0), 0.0, 1.0).astype(np.float32)
        else:
            p_gmm = cls._fit_damped_bimodal_posterior(
                vals_eff, finite, v_fin, marker_id, float(q15), float(q20), float(q88), eff_anc_flag
            )
            if pan_blend > 1e-3:
                p_pan_anc = (1.0 / (1.0 + np.exp(-np.clip(2.2 * (z_anc_col.astype(np.float64) - 0.45), -20.0, 20.0)))).astype(np.float32)
                p_gmm = np.where(finite, (1.0 - pan_blend) * p_gmm + pan_blend * p_pan_anc, 0.0).astype(np.float32)
        out[:, 2] = p_gmm

        span_98_05 = float(q98) - float(q05)
        g_span = _sigmoid_scalar(8.0 * (span_98_05 - 0.52))
        if g_span > 1e-3:
            v_rk = vals_eff[finite]
            if use_sub_ref and len(v_fin) < n_fin:
                v_ref_sorted = np.sort(v_fin)
                left = np.searchsorted(v_ref_sorted, v_rk, side="left")
                right = np.searchsorted(v_ref_sorted, v_rk, side="right")
                ranks = (0.5 * (left + right) + 0.5) / float(len(v_ref_sorted) + 1.0)
            else:
                mid_ranks = stats.rankdata(v_rk, method="average")
                ranks = (mid_ranks - 0.5) / float(n_fin)
            u_ecdf = np.clip(ranks, 0.0003, 0.9997)
            z_rank = np.clip(ndtri(u_ecdf), -3.5, 3.5) * g_span
            if n_fin == n:
                out[:, 3] = z_rank.astype(np.float32)
            else:
                out[finite, 3] = z_rank.astype(np.float32)

        return out, regime

    @staticmethod
    def compute_hw_modality_coord_r2(
        vals: np.ndarray,
        is_spectral: bool = False,
        already_anchor_norm: bool = False,
    ) -> np.ndarray:
        finite = np.isfinite(vals)
        if already_anchor_norm:
            return np.clip(np.where(finite, (vals.astype(np.float32) - 0.45) / 1.25, 0.0), -2.0, 4.5).astype(np.float32)
        b_hw = 0.85 if is_spectral else 1.55
        s_hw = 1.65 if is_spectral else 2.20
        z_hw = np.where(finite, (vals.astype(np.float32) - b_hw) / s_hw, 0.0)
        return np.clip(z_hw, -2.0, 4.5).astype(np.float32)

    @classmethod
    def normalize_panel_5d_r2(
        cls,
        panel_matrix: np.ndarray,
        marker_ids: Sequence[int],
        feat_18d: Optional[np.ndarray] = None,
        is_spectral: bool = False,
        already_anchor_norm_mask: Optional[Sequence[bool]] = None,
        already_anchor_norm: bool = False,
        ref_mask: Optional[np.ndarray] = None,
        use_leukocyte_core: bool = True,
    ) -> Tuple[np.ndarray, Optional[np.ndarray], Dict[str, Any]]:
        n, k = panel_matrix.shape
        out = np.zeros((n, k, 5), dtype=np.float32)
        m_leuk = ref_mask
        core_meta: Dict[str, Any] = {"active": False, "leukocyte_core_pct": 100.0}

        if m_leuk is None and use_leukocyte_core and n >= 128 and not already_anchor_norm:
            cd45_col = None
            viab_col = None
            for j in range(k):
                mid = int(marker_ids[j])
                is_anc_j = bool(already_anchor_norm_mask[j]) if already_anchor_norm_mask is not None else False
                if is_anc_j:
                    continue
                if mid == ID_CD45 and cd45_col is None:
                    cd45_col = panel_matrix[:, j]
                elif mid == ID_VIAB and viab_col is None:
                    viab_col = panel_matrix[:, j]
            sc_use = feat_18d if (feat_18d is not None and len(feat_18d) == n) else np.zeros((n, 18), dtype=np.float32)
            if cd45_col is not None or viab_col is not None or feat_18d is not None:
                m_leuk, core_meta = cls.compute_leukocyte_core_mask_v12(
                    sc_use, cd45_arcsinh=cd45_col, viab_arcsinh=viab_col
                )

        regimes: Dict[int, str] = {}
        for j in range(k):
            mid = int(marker_ids[j])
            if 0 <= mid < PAD_TOKEN_ID_V12:
                is_anc = bool(already_anchor_norm_mask[j]) if already_anchor_norm_mask is not None else bool(already_anchor_norm)
                rm = m_leuk if (m_leuk is not None and mid not in (ID_VIAB, ID_CD45) and not is_anc) else None
                u4, reg = cls.normalize_marker_4d_with_regime(
                    panel_matrix[:, j],
                    mid,
                    already_anchor_norm=is_anc,
                    ref_mask=rm,
                    adaptive_prevalence=True,
                )
                out[:, j, :4] = u4
                out[:, j, 4] = cls.compute_hw_modality_coord_r2(
                    panel_matrix[:, j], is_spectral=is_spectral, already_anchor_norm=is_anc
                )
                regimes[mid] = reg

        return out, m_leuk, {"leukocyte_core": core_meta, "regimes": regimes}

    @classmethod
    def normalize_raw_or_arcsinh_5d_with_meta(
        cls,
        raw_vals: np.ndarray,
        marker_id: int,
        ref_mask: Optional[np.ndarray] = None,
        cofactor_override: str = "auto",
        is_spectral_hint: bool = False,
        adaptive_prevalence: bool = True,
    ) -> Tuple[np.ndarray, bool, Dict[str, Any]]:
        asinh_vals, ok, cof_used, pre_scaled = cls.to_arcsinh_with_cofactor(
            raw_vals,
            marker_id,
            cofactor_override=cofactor_override,
            is_spectral_hint=is_spectral_hint,
        )
        if not ok:
            return np.zeros((len(raw_vals), 5), dtype=np.float32), False, {
                "cofactor": float(cof_used),
                "pre_scaled": bool(pre_scaled),
                "prevalence_regime": "degenerate",
            }
        rm = ref_mask if (ref_mask is not None and marker_id not in (ID_VIAB, ID_CD45) and not pre_scaled) else None
        u4, regime = cls.normalize_marker_4d_with_regime(
            asinh_vals,
            marker_id,
            already_anchor_norm=bool(pre_scaled),
            ref_mask=rm,
            adaptive_prevalence=adaptive_prevalence,
        )
        eff_sp = bool(is_spectral_hint or (cof_used >= 1000.0))
        z_hw = cls.compute_hw_modality_coord_r2(
            asinh_vals, is_spectral=eff_sp, already_anchor_norm=bool(pre_scaled)
        )
        u5 = np.concatenate([u4, z_hw[:, None]], axis=1).astype(np.float32)
        return u5, True, {
            "cofactor": float(cof_used),
            "pre_scaled": bool(pre_scaled),
            "prevalence_regime": str(regime),
        }

    @classmethod
    def normalize_raw_or_arcsinh_5d(
        cls,
        raw_vals: np.ndarray,
        marker_id: int,
        ref_mask: Optional[np.ndarray] = None,
        cofactor_override: str = "auto",
        is_spectral_hint: bool = False,
        adaptive_prevalence: bool = True,
    ) -> Tuple[np.ndarray, bool]:
        u5, ok, _ = cls.normalize_raw_or_arcsinh_5d_with_meta(
            raw_vals,
            marker_id,
            ref_mask=ref_mask,
            cofactor_override=cofactor_override,
            is_spectral_hint=is_spectral_hint,
            adaptive_prevalence=adaptive_prevalence,
        )
        return u5, ok

    @staticmethod
    def restandardize_scatter_18d_on_mask_r2(
        feat_18d: np.ndarray,
        m_leuk: Optional[np.ndarray],
        trigger_max_frac: float = 0.78,
        force: bool = False,
    ) -> np.ndarray:
        if m_leuk is None or len(m_leuk) != len(feat_18d):
            if not force:
                return feat_18d
            m_use = np.ones(len(feat_18d), dtype=bool)
        else:
            m_use = m_leuk
            if (not force) and (float(np.mean(m_use)) >= trigger_max_frac or int(np.sum(m_use)) < 128):
                return feat_18d
        if int(np.sum(m_use)) < 64:
            return feat_18d
        out = feat_18d.astype(np.float32, copy=True)
        for col_i in range(6):
            v = out[:, col_i]
            v_ref = v[m_use]
            q75, q50, q25 = np.percentile(v_ref, [75.0, 50.0, 25.0])
            iqr = max(float(q75 - q25), 0.35)
            out[:, col_i] = np.clip((v - float(q50)) / iqr, -8.0, 8.0)
        for z_i, q_i in ((0, 15), (3, 16)):
            v_ref_sorted = np.sort(out[m_use, z_i])
            left = np.searchsorted(v_ref_sorted, out[:, z_i], side="left")
            right = np.searchsorted(v_ref_sorted, out[:, z_i], side="right")
            out[:, q_i] = ((0.5 * (left + right) + 0.5) / float(len(v_ref_sorted) + 1.0)).astype(np.float32)
        return out

    @staticmethod
    def adapt_tube_priors_em_r2(
        probs: np.ndarray,
        train_priors: Optional[np.ndarray] = None,
        n_iter: int = 6,
        damping: float = 0.5,
        min_prior: float = 1e-3,
    ) -> np.ndarray:
        p = np.clip(np.asarray(probs, dtype=np.float64), 1e-7, 1.0)
        p /= p.sum(axis=1, keepdims=True)
        c_dim = p.shape[1]
        pi_tr = (
            np.asarray(train_priors, dtype=np.float64)
            if train_priors is not None and len(train_priors) == c_dim
            else np.full(c_dim, 1.0 / c_dim, dtype=np.float64)
        )
        pi_tr = np.clip(pi_tr, min_prior, 1.0)
        pi_tr /= pi_tr.sum()
        pi_hat = np.clip(p.mean(axis=0), min_prior, 1.0)
        pi_hat /= pi_hat.sum()
        q = p.copy()
        for _ in range(max(1, int(n_iter))):
            ratio = (pi_hat / pi_tr)[None, :]
            q_new = p * ratio
            q_new /= np.maximum(q_new.sum(axis=1, keepdims=True), 1e-12)
            pi_next = np.clip(q_new.mean(axis=0), min_prior, 1.0)
            pi_next /= pi_next.sum()
            pi_hat = (1.0 - damping) * pi_hat + damping * pi_next
            q = q_new
        return q.astype(np.float32)
