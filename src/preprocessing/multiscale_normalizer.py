from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
from scipy import stats
from scipy.special import ndtri

from src.preprocessing.marker_ontology import (
    KEY_TO_ANTIGEN_ID_V12,
    PAD_TOKEN_ID_V12,
)

ID_CD45: int = KEY_TO_ANTIGEN_ID_V12["cd45"]
ID_VIAB: int = KEY_TO_ANTIGEN_ID_V12["viab"]
PAN_LEUKOCYTE_LIKE_IDS: Set[int] = {
    ID_CD45,
    KEY_TO_ANTIGEN_ID_V12["cd11a"],
    KEY_TO_ANTIGEN_ID_V12["cd18"],
}

_EM_GRID_Q = np.linspace(0.5, 99.5, 256, dtype=np.float64)


def _sigmoid_scalar(x: float) -> float:
    x_c = max(-30.0, min(30.0, float(x)))
    return 1.0 / (1.0 + float(np.exp(-x_c)))


class SingleTubeMultiScaleNormalizerV12:

    @staticmethod
    def compensate_and_arcsinh_fcs_v12(
        raw_events: np.ndarray,
        channel_names: List[str],
        meta: Dict[str, str],
        scatter_ranges: Sequence[float],
        cohort: str = "",
    ) -> Tuple[np.ndarray, np.ndarray, bool]:
        from src.preprocessing.label_deriver import LabelDeriver

        n_cells, n_ch = raw_events.shape
        comp = raw_events.astype(np.float32, copy=True)
        did_comp = False

        already_comp = any(
            str(c).strip().lower().startswith(("comp-", "fjcomp-")) for c in channel_names
        )
        if not already_comp:
            if "1256" in cohort.upper():
                comp = LabelDeriver.correct_sdy1256_bleed(comp, channel_names)
                did_comp = True
            else:
                spill_str = (
                    meta.get("$SPILL")
                    or meta.get("$SPILLOVER")
                    or meta.get("SPILL")
                    or meta.get("SPILLOVER")
                    or ""
                )
                if spill_str:
                    parsed = LabelDeriver.parse_spillover_matrix(spill_str)
                    if parsed is not None:
                        spill_chans, S = parsed
                        if LabelDeriver.is_spillover_populated(S):
                            name_to_idx = {c: i for i, c in enumerate(channel_names)}
                            norm_lookup = {
                                c.strip().lower().replace("-", "_").strip("<>"): i
                                for i, c in enumerate(channel_names)
                            }
                            col_indices: List[int] = []
                            valid_s_idx: List[int] = []
                            for s_i, s_ch in enumerate(spill_chans):
                                if s_ch in name_to_idx:
                                    col_indices.append(name_to_idx[s_ch])
                                    valid_s_idx.append(s_i)
                                else:
                                    k_norm = s_ch.strip().lower().replace("-", "_").strip("<>")
                                    if k_norm in norm_lookup:
                                        col_indices.append(norm_lookup[k_norm])
                                        valid_s_idx.append(s_i)
                            if len(col_indices) >= 2:
                                sub_S = (
                                    S
                                    if len(col_indices) == len(spill_chans)
                                    else S[np.ix_(valid_s_idx, valid_s_idx)]
                                )
                                try:
                                    inv_S = np.linalg.inv(sub_S)
                                except np.linalg.LinAlgError:
                                    inv_S = np.linalg.pinv(sub_S, rcond=1e-4)
                                comp[:, col_indices] = comp[:, col_indices] @ inv_S.astype(np.float32)
                                did_comp = True

        max_pnr = max(float(r) for r in scatter_ranges) if scatter_ranges else 262144.0
        cyt_str = str(meta.get("$CYT", "") or meta.get("CYT", "")).lower()
        is_spectral = (max_pnr > 500_000.0) or any(
            s in cyt_str for s in ("aurora", "cytek", "northern lights", "id7000")
        )
        cofactors = np.full(n_ch, 150.0, dtype=np.float32)
        if not is_spectral:
            out_arc = np.arcsinh(np.nan_to_num(comp, nan=0.0) / 150.0).astype(np.float32)
            return out_arc, cofactors, did_comp

        out_arc = np.zeros_like(comp, dtype=np.float32)
        for j in range(n_ch):
            col = comp[:, j]
            fin = col[np.isfinite(col)]
            if len(fin) < 16:
                cof = 1500.0
            else:
                q99_abs = float(np.percentile(np.abs(fin), 99.0))
                if q99_abs <= 25.0:
                    out_arc[:, j] = np.nan_to_num(col, nan=0.0).astype(np.float32)
                    cofactors[j] = 1.0
                    continue
                q15_raw, q55_raw = np.percentile(fin, [15.0, 55.0])
                if float(q15_raw) < 5000.0:
                    neg_sub = fin[fin <= float(q55_raw)]
                    if len(neg_sub) >= 16:
                        q25_n, q75_n = np.percentile(neg_sub, [25.0, 75.0])
                        iqr_neg = float(q75_n - q25_n)
                    else:
                        iqr_neg = 0.0
                    cof = float(np.clip(max(1500.0, 2.5 * iqr_neg), 1500.0, 5000.0))
                else:
                    cof = 1500.0
            cofactors[j] = cof
            out_arc[:, j] = np.arcsinh(np.nan_to_num(col, nan=0.0) / cof).astype(np.float32)
        return out_arc, cofactors, did_comp

    compensate_and_arcsinh_fcs = compensate_and_arcsinh_fcs_v12

    @staticmethod
    def _normalize_anchor_1d_v12(
        vals: np.ndarray,
        marker_id: int,
        ref_vals: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        finite = np.isfinite(vals)
        if int(finite.sum()) < 16:
            return np.clip(np.where(finite, (vals - 0.5) / 1.8, 0.0), -4.0, 6.0).astype(np.float32)

        v_fin = ref_vals.astype(np.float64) if (ref_vals is not None and len(ref_vals) >= 64) else vals[finite].astype(np.float64)
        q05, q15, q25, q995 = np.percentile(v_fin, [5.0, 15.0, 25.0, 99.5])
        if marker_id in PAN_LEUKOCYTE_LIKE_IDS:
            b_k = float(np.clip(q05, -1.5, 0.35))
        elif marker_id == ID_VIAB:
            b_k = float(np.clip(q25, -1.5, 1.50))
        else:
            b_k = float(np.clip(q15, -1.5, 1.15))

        denom = max((float(q995) - b_k) / 2.2, 1.15)
        z = np.where(finite, (vals - b_k) / denom, 0.0)
        return np.clip(z, -4.0, 6.0).astype(np.float32)

    @staticmethod
    def _estimate_neg_mode_and_mad(
        v_finite: np.ndarray,
        marker_id: int,
        q01: float,
        q15: float,
        q35: float,
        q70: float,
        already_anchor_norm: bool,
    ) -> Tuple[float, float]:
        sigma_floor = 0.18 if already_anchor_norm else 0.26

        if marker_id in PAN_LEUKOCYTE_LIKE_IDS:
            cap = 0.15 if already_anchor_norm else 0.35
            mu_neg = float(np.clip(q15 if q15 < cap else q01, -2.0, cap))
        elif marker_id == ID_VIAB:
            hi = max(q01 + 0.05, q70)
            sub = v_finite[(v_finite >= q01) & (v_finite <= hi)]
            if len(sub) >= 32 and (hi - q01) > 1e-4:
                hist, edges = np.histogram(sub, bins=48, range=(q01, hi))
                sm = np.convolve(hist.astype(np.float64), [0.25, 0.50, 0.25], mode="same")
                pk = int(np.argmax(sm))
                mu_neg = 0.5 * float(edges[pk] + edges[pk + 1])
            else:
                mu_neg = float(q35)
            mu_neg = float(np.clip(mu_neg, -2.0, 1.50))
        else:
            cap = 0.65 if already_anchor_norm else 1.15
            if marker_id == 7 and q15 < -0.35 and (q70 - q15) > 1.50:
                hi = max(q01 + 0.05, min(q35 + 0.25, 0.25))
            else:
                hi = max(q01 + 0.05, q70)
            sub = v_finite[(v_finite >= q01) & (v_finite <= hi)]
            if len(sub) >= 32 and (hi - q01) > 1e-4:
                hist, edges = np.histogram(sub, bins=48, range=(q01, hi))
                sm = np.convolve(hist.astype(np.float64), [0.25, 0.50, 0.25], mode="same")
                pk = int(np.argmax(sm))
                mu_neg = 0.5 * float(edges[pk] + edges[pk + 1])
            else:
                mu_neg = float(q15)
            mu_neg = float(np.clip(mu_neg, -2.0, cap))

        low_band = v_finite[v_finite <= (mu_neg + (0.35 if already_anchor_norm else 0.50))]
        if len(low_band) >= 24:
            mad = float(np.median(np.abs(low_band - mu_neg)))
            sigma_neg = max(1.4826 * mad, sigma_floor)
        else:
            sigma_neg = max(0.35 if not already_anchor_norm else 0.24, sigma_floor)

        return mu_neg, sigma_neg

    @staticmethod
    def _fit_damped_bimodal_posterior(
        vals: np.ndarray,
        finite_mask: np.ndarray,
        v_finite: np.ndarray,
        marker_id: int,
        q15: float,
        q20: float,
        q88: float,
        already_anchor_norm: bool,
    ) -> np.ndarray:
        grid = np.percentile(v_finite, _EM_GRID_Q).astype(np.float64)

        mu0 = float(q20)
        mu1 = float(max(q88, mu0 + 0.25))
        init_sd = max(0.22 if not already_anchor_norm else 0.16, (float(q88) - float(q15)) * 0.35)
        s0 = init_sd
        s1 = init_sd
        pi1 = 0.22
        var_floor = (0.14 if already_anchor_norm else 0.20) ** 2

        for _ in range(8):
            inv_2v0 = 0.5 / max(s0 * s0, var_floor)
            inv_2v1 = 0.5 / max(s1 * s1, var_floor)
            log_p0 = np.log(max(1.0 - pi1, 0.015)) - np.log(max(s0, 0.10)) - ((grid - mu0) ** 2) * inv_2v0
            log_p1 = np.log(max(pi1, 0.015)) - np.log(max(s1, 0.10)) - ((grid - mu1) ** 2) * inv_2v1
            m_max = np.maximum(log_p0, log_p1)
            e0 = np.exp(log_p0 - m_max)
            e1 = np.exp(log_p1 - m_max)
            r1 = e1 / np.maximum(e0 + e1, 1e-12)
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

        delta_mu = mu1 - mu0
        s_pool = float(np.sqrt(0.5 * (s0 * s0 + s1 * s1)))
        d_prime = delta_mu / max(s_pool, 1e-4)
        min_gap = 0.42 if already_anchor_norm else 0.65
        g_bi = _sigmoid_scalar(3.5 * (d_prime - 1.60)) * _sigmoid_scalar(5.5 * (delta_mu - min_gap))

        x_safe = np.where(finite_mask, vals.astype(np.float64), mu0)
        inv_2v0 = 0.5 / max(s0 * s0, var_floor)
        inv_2v1 = 0.5 / max(s1 * s1, var_floor)
        lp0 = np.log(max(1.0 - pi1, 0.015)) - np.log(max(s0, 0.10)) - ((x_safe - mu0) ** 2) * inv_2v0
        lp1 = np.log(max(pi1, 0.015)) - np.log(max(s1, 0.10)) - ((x_safe - mu1) ** 2) * inv_2v1
        logit_diff = np.clip(lp1 - lp0, -25.0, 25.0)
        p_raw = 1.0 / (1.0 + np.exp(-logit_diff))
        p_damped = g_bi * p_raw

        pan_thr = 0.80 if already_anchor_norm else 1.25
        max_pan_span = 0.55 if already_anchor_norm else 0.78
        if q20 > pan_thr and g_bi < 0.50 and (float(q88) - float(q15)) < max_pan_span:
            center_pan = 0.50 if already_anchor_norm else 0.85
            scale_pan = 2.5 if already_anchor_norm else 1.8
            p_pan = 1.0 / (1.0 + np.exp(-np.clip(scale_pan * (x_safe - center_pan), -20.0, 20.0)))
            w_pan = _sigmoid_scalar(5.0 * (q20 - pan_thr))
            p_damped = (1.0 - w_pan) * p_damped + w_pan * p_pan

        p_out = np.where(finite_mask, p_damped, 0.0)
        return np.clip(p_out, 0.0, 1.0).astype(np.float32)

    @staticmethod
    def _fit_gmm_components(
        v_finite: np.ndarray,
        q15: float,
        q20: float,
        q88: float,
        already_anchor_norm: bool = False,
    ) -> Tuple[float, float, float, float, float, float]:
        grid = np.percentile(v_finite, _EM_GRID_Q).astype(np.float64)
        mu0 = float(q20)
        mu1 = float(max(q88, mu0 + 0.25))
        init_sd = max(0.22 if not already_anchor_norm else 0.16, (float(q88) - float(q15)) * 0.35)
        s0, s1 = init_sd, init_sd
        pi1 = 0.22
        var_floor = (0.14 if already_anchor_norm else 0.20) ** 2
        for _ in range(8):
            inv_2v0 = 0.5 / max(s0 * s0, var_floor)
            inv_2v1 = 0.5 / max(s1 * s1, var_floor)
            log_p0 = np.log(max(1.0 - pi1, 0.015)) - np.log(max(s0, 0.10)) - ((grid - mu0) ** 2) * inv_2v0
            log_p1 = np.log(max(pi1, 0.015)) - np.log(max(s1, 0.10)) - ((grid - mu1) ** 2) * inv_2v1
            m_max = np.maximum(log_p0, log_p1)
            e0 = np.exp(log_p0 - m_max)
            e1 = np.exp(log_p1 - m_max)
            r1 = e1 / np.maximum(e0 + e1, 1e-12)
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
        return pi1, mu0, s0, mu1, s1, d_prime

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
                if pi_neg >= 0.15 and d_p >= 1.35 and (mu1 - mu0) >= 0.85 and mu1 > 0.65:
                    thr45 = mu0 + 0.55 * (mu1 - mu0)
                    keep45 = cand & np.isfinite(cd45_arcsinh) & (cd45_arcsinh >= thr45)
                    if int(keep45.sum()) >= max(128, int(0.05 * n)):
                        cd45_excl = int(cand.sum() - keep45.sum())
                        cand = keep45

        viab_excl = 0
        if viab_arcsinh is not None and len(viab_arcsinh) == n:
            v_fin = cand & np.isfinite(viab_arcsinh)
            if int(v_fin.sum()) >= 128:
                vv = viab_arcsinh[v_fin].astype(np.float64)
                if float(np.percentile(vv, 88.0)) > 3.6 and (float(np.percentile(vv, 95.0)) - float(np.percentile(vv, 20.0))) > 1.2:
                    keep_live = cand & np.isfinite(viab_arcsinh) & (viab_arcsinh < 3.0)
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

        q01, q05, q15, q20, q35, q70, q88, q98 = np.percentile(
            v_fin, [1.0, 5.0, 15.0, 20.0, 35.0, 70.0, 88.0, 98.0]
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
        if adaptive_prevalence and marker_id not in PAN_LEUKOCYTE_LIKE_IDS and marker_id != ID_VIAB:
            pi1, mu0, s0, _mu1, _s1, d_prime = cls._fit_gmm_components(
                v_fin, float(q15), float(q20), float(q88), eff_anc_flag
            )
            q25_anc = float(np.percentile(z_anc_col[ref_sel], 25.0))
            cap_v = 0.65 if eff_anc_flag else 1.15
            if (pi1 > 0.85 or (d_prime < 1.35 and float(q20) > 1.25)) and q25_anc > 0.65:
                regime = "pan_positive"
                pan_blend = float(_sigmoid_scalar(6.0 * (q25_anc - 0.65)))
            elif 0.50 <= pi1 <= 0.85 and d_prime >= 1.45 and mu0 < cap_v:
                regime = "majority_bimodal"
                low_comp = v_fin[v_fin <= (mu0 + 0.50 * s0)]
                if len(low_comp) >= 24:
                    mu_neg = float(np.clip(np.median(low_comp), -2.0, cap_v))
                    mad_c = float(np.median(np.abs(low_comp - mu_neg)))
                    sigma_neg = max(1.4826 * mad_c, 0.26)

        z_neg = np.where(finite, (vals_eff - mu_neg) / (2.0 * sigma_neg), 0.0)
        z_neg_clipped = np.clip(z_neg, -4.0, 6.0).astype(np.float32)
        if pan_blend > 1e-3:
            out[:, 0] = ((1.0 - pan_blend) * z_neg_clipped + pan_blend * z_anc_col).astype(np.float32)
        else:
            out[:, 0] = z_neg_clipped

        p_gmm = cls._fit_damped_bimodal_posterior(
            vals_eff, finite, v_fin, marker_id, float(q15), float(q20), float(q88), eff_anc_flag
        )
        if pan_blend > 1e-3:
            p_pan_anc = (1.0 / (1.0 + np.exp(-np.clip(2.2 * (z_anc_col.astype(np.float64) - 0.45), -20.0, 20.0)))).astype(np.float32)
            p_gmm = np.where(finite, (1.0 - pan_blend) * p_gmm + pan_blend * p_pan_anc, 0.0).astype(np.float32)
        out[:, 2] = p_gmm

        span_98_05 = float(q98) - float(q05)
        noise_thr = 0.52
        g_span = _sigmoid_scalar(8.0 * (span_98_05 - noise_thr))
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

    @classmethod
    def normalize_marker_4d(
        cls,
        vals: np.ndarray,
        marker_id: int,
        already_anchor_norm: bool = False,
        ref_mask: Optional[np.ndarray] = None,
        adaptive_prevalence: bool = False,
    ) -> np.ndarray:
        u4, _ = cls.normalize_marker_4d_with_regime(
            vals,
            marker_id,
            already_anchor_norm=already_anchor_norm,
            ref_mask=ref_mask,
            adaptive_prevalence=adaptive_prevalence,
        )
        return u4

    @classmethod
    def normalize_panel_4d(
        cls,
        panel_matrix: np.ndarray,
        marker_ids: Sequence[int],
        already_anchor_norm_mask: Optional[Sequence[bool]] = None,
        already_anchor_norm: bool = False,
        ref_mask: Optional[np.ndarray] = None,
        adaptive_prevalence: bool = False,
    ) -> np.ndarray:
        n, k = panel_matrix.shape
        out = np.zeros((n, k, 4), dtype=np.float32)
        live_ref_mask: Optional[np.ndarray] = ref_mask
        if live_ref_mask is None and n >= 128 and not already_anchor_norm:
            viab_cols = [
                j for j in range(k)
                if int(marker_ids[j]) == ID_VIAB
                and not (bool(already_anchor_norm_mask[j]) if already_anchor_norm_mask is not None else False)
            ]
            if viab_cols:
                v_col = panel_matrix[:, viab_cols[0]]
                v_fin = v_col[np.isfinite(v_col)]
                if len(v_fin) >= 128 and float(np.percentile(v_fin, 88.0)) > 4.2:
                    cand_live = np.isfinite(v_col) & (v_col < 3.0)
                    if int(cand_live.sum()) >= 128:
                        live_ref_mask = cand_live

        for j in range(k):
            mid = int(marker_ids[j])
            if 0 <= mid < PAD_TOKEN_ID_V12:
                is_anc = bool(already_anchor_norm_mask[j]) if already_anchor_norm_mask is not None else bool(already_anchor_norm)
                rm = live_ref_mask if (live_ref_mask is not None and mid != ID_VIAB and not is_anc) else None
                out[:, j, :] = cls.normalize_marker_4d(
                    panel_matrix[:, j],
                    mid,
                    already_anchor_norm=is_anc,
                    ref_mask=rm,
                    adaptive_prevalence=adaptive_prevalence,
                )
        return out

    @classmethod
    def to_arcsinh_with_cofactor(
        cls,
        arr: np.ndarray,
        marker_id: int,
        cofactor_override: str = "auto",
        is_spectral_hint: bool = False,
    ) -> Tuple[np.ndarray, bool, float, bool]:
        arr_f = np.asarray(arr, dtype=np.float32)
        n = len(arr_f)
        fin = np.isfinite(arr_f)
        if int(fin.sum()) < 8:
            return np.zeros(n, dtype=np.float32), False, 1.0, False

        vals = arr_f[fin]
        mode = (cofactor_override or "auto").strip().lower()
        if mode == "pre_transformed":
            return np.where(fin, arr_f, 0.0).astype(np.float32), True, 1.0, False
        if mode.startswith("custom:"):
            try:
                c_cust = max(1.0, float(mode.split(":", 1)[1]))
            except ValueError:
                c_cust = 150.0
            return np.where(fin, np.arcsinh(np.where(fin, arr_f, 0.0) / c_cust), 0.0).astype(np.float32), True, c_cust, False
        if mode == "pmt_150":
            return np.where(fin, np.arcsinh(np.where(fin, arr_f, 0.0) / 150.0), 0.0).astype(np.float32), True, 150.0, False
        if mode == "spectral_adaptive":
            p15_r, p55_r = np.percentile(vals, [15.0, 55.0])
            if float(p15_r) < 5000.0:
                low_sub = vals[vals <= float(p55_r)]
                iqr_n = float(np.percentile(low_sub, 75.0) - np.percentile(low_sub, 25.0)) if len(low_sub) >= 32 else 600.0
                cof = float(np.clip(max(1500.0, 2.5 * iqr_n), 1500.0, 5000.0))
            else:
                cof = 1500.0
            return np.where(fin, np.arcsinh(np.where(fin, arr_f, 0.0) / cof), 0.0).astype(np.float32), True, cof, False

        max_abs = float(np.max(np.abs(vals)))
        if max_abs > 28.0:
            p01_raw, p15_raw, p25_raw, p50_raw, p75_raw, p99_raw, p995_raw = np.percentile(
                vals, [1.0, 15.0, 25.0, 50.0, 75.0, 99.0, 99.5]
            )
            if float(np.min(vals)) < -15.0 and abs(p50_raw) < 40.0 and p99_raw < 280.0:
                return np.zeros(n, dtype=np.float32), False, 1.0, False
            if p01_raw > 35.0 and p995_raw < 15000.0 and not is_spectral_hint:
                bg = p01_raw if marker_id in PAN_LEUKOCYTE_LIKE_IDS else (p25_raw if marker_id == ID_VIAB else p15_raw)
                denom = max((p995_raw - bg) / 2.2, (p75_raw - p25_raw) * 1.1, 120.0)
                anc = np.clip(np.where(fin, (arr_f - bg) / denom, 0.0), -4.0, 6.0).astype(np.float32)
                return anc, True, 1.0, True
            if p995_raw > 500000.0 or is_spectral_hint:
                p55_raw = float(np.percentile(vals, 55.0))
                if float(p15_raw) < 5000.0:
                    low_sub = vals[vals <= p55_raw]
                    iqr_neg = float(np.percentile(low_sub, 75.0) - np.percentile(low_sub, 25.0)) if len(low_sub) >= 32 else 600.0
                    cofactor = float(np.clip(max(1500.0, 2.5 * iqr_neg), 1500.0, 5000.0))
                else:
                    cofactor = 1500.0
            else:
                cofactor = 150.0 if p99_raw > 500.0 else 5.0
            asinh_arr = np.where(fin, np.arcsinh(np.where(fin, arr_f, 0.0) / cofactor), 0.0).astype(np.float32)
            return asinh_arr, True, cofactor, False

        return np.where(fin, arr_f, 0.0).astype(np.float32), True, 1.0, False

    @classmethod
    def normalize_raw_or_arcsinh_4d_with_meta(
        cls,
        arr: np.ndarray,
        marker_id: int,
        ref_mask: Optional[np.ndarray] = None,
        cofactor_override: str = "auto",
        is_spectral_hint: bool = False,
        adaptive_prevalence: bool = True,
    ) -> Tuple[np.ndarray, bool, Dict[str, Any]]:
        asinh_arr, ok, cofactor, is_anc = cls.to_arcsinh_with_cofactor(
            arr, marker_id, cofactor_override=cofactor_override, is_spectral_hint=is_spectral_hint
        )
        if not ok:
            return np.zeros((len(arr), 4), dtype=np.float32), False, {"cofactor": 1.0, "prevalence_regime": "unmapped"}
        u4, regime = cls.normalize_marker_4d_with_regime(
            asinh_arr,
            marker_id,
            already_anchor_norm=is_anc,
            ref_mask=ref_mask,
            adaptive_prevalence=adaptive_prevalence,
        )
        return u4, True, {"cofactor": round(float(cofactor), 1), "prevalence_regime": regime}

    @classmethod
    def normalize_raw_or_arcsinh_4d(
        cls,
        arr: np.ndarray,
        marker_id: int,
        ref_mask: Optional[np.ndarray] = None,
        cofactor_override: str = "auto",
        is_spectral_hint: bool = False,
        adaptive_prevalence: bool = True,
    ) -> Tuple[np.ndarray, bool]:
        u4, ok, _ = cls.normalize_raw_or_arcsinh_4d_with_meta(
            arr,
            marker_id,
            ref_mask=ref_mask,
            cofactor_override=cofactor_override,
            is_spectral_hint=is_spectral_hint,
            adaptive_prevalence=adaptive_prevalence,
        )
        return u4, ok
