from dataclasses import dataclass
import re
from typing import Any, Dict, List, Optional, Set, Tuple, Union

import numpy as np
from sklearn.linear_model import TheilSenRegressor
from sklearn.mixture import GaussianMixture

from src.preprocessing.panel_inventory import (
    PanelInventoryResolver,
    ParsedPanelChannels,
    SharedCocktailChannel,
)

GATE_VERSION_V4 = "v4.0_evidence_aware"
ONTOLOGY_VERSION_V4 = "ontology_v4_3tier"

TIER1_CLASSES = {0: "Debris/Dead", 1: "Doublet", 2: "Viable Singlet"}
TIER2_CLASSES = {0: "Lymphocyte", 1: "Monocyte", 2: "Granulocyte"}
TIER3_CLASSES = {
    0: "CD4+ T Cell",
    1: "CD8+ T Cell",
    2: "B Cell",
    3: "NK Cell",
    4: "Monocyte",
    5: "Granulocyte",
}
TIER3_MERGED_CLASSES = {
    0: "T Cell",
    1: "B Cell",
    2: "NK Cell",
    3: "Monocyte",
    4: "Granulocyte",
}

STANDARD_ANNOTATION_STATES = (
    "confirmed_exact",
    "confirmed_parent_only",
    "candidate_set",
    "ambiguous_marker",
    "unresolved_conflict",
    "missing_evidence",
    "possible_out_of_scope",
)

ALL_SINGLE_MARKERS: List[str] = [
    "viability",
    "cd45",
    "cd45ra",
    "cd3",
    "cd4",
    "cd8",
    "cd19",
    "cd20",
    "cd19_20",
    "cd14",
    "cd56",
    "cd16",
    "cd66b",
    "cd15",
    "hladr",
    "tcr_gd",
    "erythroid_cd235a",
    "stromal_cd90",
    "stromal_pdpn",
    "stromal_cd31",
]


@dataclass
class MarkerGateFit:
    fit_mode: str
    threshold: float
    separation_dprime: float = 0.0
    scale: float = 0.35
    pos_comp: int = 1
    gmm: Optional[GaussianMixture] = None
    diag: Optional[Dict[str, Any]] = None
    default_val: float = 0.0
    unimodal_negative_max_q90: float = 1.80
    unimodal_positive_min_q10: float = 2.30
    iqr: float = 0.0
    q50: float = 0.0
    median_val: float = 0.0


@dataclass
class TubeGatingContext:
    parsed_panel: ParsedPanelChannels
    cofactor: float
    inv_S: Optional[np.ndarray]
    spill_col_indices: List[int]
    sdy1256_slope: Optional[float]
    sdy1256_idx_v450: Optional[int]
    sdy1256_idx_v500: Optional[int]
    marker_fits: Dict[str, MarkerGateFit]
    cocktail_fits: Dict[str, MarkerGateFit]
    singlet_med_w: float
    ssc_q85: float
    confidence_threshold: float = 0.85
    neg_posterior_threshold: float = 0.15
    gate_version: str = "v4.0_evidence_aware"
    cohort: str = ""
    file_name: str = ""

    @property
    def inv_spillover(self) -> Optional[np.ndarray]:
        return self.inv_S

    @property
    def spillover_channel_indices(self) -> List[int]:
        return self.spill_col_indices

    @property
    def med_w(self) -> float:
        return self.singlet_med_w

    @property
    def fsc_w_median(self) -> float:
        return self.singlet_med_w

    @property
    def marker_models(self) -> Dict[str, Any]:
        return self.marker_fits

    @property
    def cocktail_models(self) -> Dict[str, Any]:
        return self.cocktail_fits


class LabelDeriver:

    def __init__(
        self,
        confidence_threshold: float = 0.85,
        neg_posterior_threshold: float = 0.15,
        inventory_path: Optional[str] = None,
    ):
        self.confidence_threshold = float(confidence_threshold)
        self.neg_posterior_threshold = float(neg_posterior_threshold)
        self.panel_resolver = PanelInventoryResolver(inventory_path=inventory_path)

    @staticmethod
    def parse_spillover_matrix(
        spill_str: str,
    ) -> Optional[Tuple[List[str], np.ndarray]]:
        if "," in spill_str:
            tokens = [t.strip() for t in spill_str.strip().split(",") if t.strip()]
        else:
            tokens = [t.strip() for t in re.split(r"[, \t\r\n]+", spill_str.strip()) if t.strip()]
        if len(tokens) < 2:
            return None

        try:
            k = int(tokens[0])
        except ValueError:
            return None

        if len(tokens) < 1 + k + k * k:
            return None

        channel_names = tokens[1 : 1 + k]
        try:
            matrix_vals = [float(x) for x in tokens[1 + k : 1 + k + k * k]]
        except ValueError:
            return None

        S = np.array(matrix_vals, dtype=np.float32).reshape((k, k))
        return channel_names, S

    @staticmethod
    def is_spillover_populated(S: np.ndarray, tol: float = 1e-4) -> bool:
        off_diag = S - np.diag(np.diag(S))
        return bool(np.max(np.abs(off_diag)) > tol)

    @staticmethod
    def correct_sdy1256_bleed(
        raw_events: np.ndarray,
        channel_names: List[str],
    ) -> np.ndarray:
        compensated = raw_events.copy()
        idx_v450 = None
        idx_v500 = None
        idx_cd3 = None

        for idx, ch in enumerate(channel_names):
            ch_u = ch.upper()
            if "V450" in ch_u:
                idx_v450 = idx
            elif "V500" in ch_u:
                idx_v500 = idx
            elif "PE-TEXAS RED" in ch_u or "CD3" in ch_u:
                idx_cd3 = idx

        if idx_v450 is None or idx_v500 is None or idx_cd3 is None:
            return compensated

        v450 = compensated[:, idx_v450]
        v500 = compensated[:, idx_v500]
        cd3 = compensated[:, idx_cd3]

        cd3_thresh = np.percentile(cd3, 60)
        cd3_pos = (cd3 > cd3_thresh) & (v450 > 10.0)

        if np.sum(cd3_pos) > 50:
            sub_indices = np.where(cd3_pos)[0]
            if len(sub_indices) > 5000:
                rng = np.random.default_rng(42)
                sub_indices = rng.choice(sub_indices, size=5000, replace=False)

            x_sub = v450[sub_indices].reshape(-1, 1)
            y_sub = v500[sub_indices]

            try:
                reg = TheilSenRegressor(random_state=42, max_iter=300).fit(x_sub, y_sub)
                slope = float(reg.coef_[0])
            except Exception:
                slope = float(np.median(y_sub / np.maximum(x_sub.flatten(), 1.0)))

            slope = max(0.0, min(2.0, slope))
            compensated[:, idx_v500] = compensated[:, idx_v500] - slope * compensated[:, idx_v450]

        return compensated

    def compensate(
        self,
        raw_events: np.ndarray,
        channel_names: List[str],
        meta: Dict[str, str],
        cohort: str = "",
    ) -> Tuple[np.ndarray, Dict[str, int]]:
        name_to_idx = {name: i for i, name in enumerate(channel_names)}
        comp_events = raw_events.copy()

        if any(str(ch).strip().lower().startswith("comp-") for ch in channel_names):
            return comp_events, name_to_idx

        if cohort.upper() == "SDY1256" or "1256" in cohort:
            comp_events = self.correct_sdy1256_bleed(comp_events, channel_names)
            return comp_events, name_to_idx

        spill_str = meta.get("$SPILL") or meta.get("$SPILLOVER") or meta.get("SPILL")
        if not spill_str:
            return comp_events, name_to_idx

        parsed = self.parse_spillover_matrix(spill_str)
        if not parsed:
            return comp_events, name_to_idx

        spill_chans, S = parsed
        if not self.is_spillover_populated(S):
            return comp_events, name_to_idx

        try:
            inv_S = np.linalg.inv(S)
        except np.linalg.LinAlgError:
            inv_S = np.linalg.pinv(S)

        col_indices = []
        valid_spill_idx = []
        for i, s_ch in enumerate(spill_chans):
            if s_ch in name_to_idx:
                col_indices.append(name_to_idx[s_ch])
                valid_spill_idx.append(i)
            else:
                s_san = s_ch.strip().lower().replace("-", "_")
                for r_ch, r_idx in name_to_idx.items():
                    if r_ch.strip().lower().replace("-", "_") == s_san:
                        col_indices.append(r_idx)
                        valid_spill_idx.append(i)
                        break

        if len(col_indices) == len(spill_chans):
            Y_sub = comp_events[:, col_indices]
            comp_events[:, col_indices] = Y_sub @ inv_S
        elif len(col_indices) > 0:
            sub_S = S[np.ix_(valid_spill_idx, valid_spill_idx)]
            try:
                sub_inv = np.linalg.inv(sub_S)
                Y_sub = comp_events[:, col_indices]
                comp_events[:, col_indices] = Y_sub @ sub_inv
            except Exception:
                pass

        return comp_events, name_to_idx

    @staticmethod
    def arcsinh_transform(intensity: np.ndarray, cofactor: float = 150.0) -> np.ndarray:
        return np.arcsinh(intensity / cofactor)

    def parse_panel_channels(
        self,
        channel_names: List[str],
        channel_descriptions: List[str],
        study_id: str = "UNKNOWN",
        file_name: str = "",
    ) -> ParsedPanelChannels:
        combined = []
        for i, name in enumerate(channel_names):
            desc = channel_descriptions[i] if i < len(channel_descriptions) else ""
            combined.append(f"{name}:{desc}" if desc else str(name))
        return self.panel_resolver.parse_tube_channels(combined, study_id=study_id, file_name=file_name)

    def identify_marker_channels(
        self,
        channel_names: List[str],
        channel_descriptions: List[str],
        study_id: str = "UNKNOWN",
    ) -> Dict[str, int]:
        parsed = self.parse_panel_channels(channel_names, channel_descriptions, study_id=study_id)
        return dict(parsed.single_marker_map)

    @staticmethod
    def fit_marker_gate(
        values: np.ndarray,
        subsample_size: int = 10000,
        unimodal_negative_max_q90: float = 1.80,
        unimodal_positive_min_q10: float = 2.30,
    ) -> MarkerGateFit:
        n = len(values)
        if n == 0:
            return MarkerGateFit(
                fit_mode="empty",
                threshold=0.0,
                separation_dprime=0.0,
                unimodal_negative_max_q90=unimodal_negative_max_q90,
                unimodal_positive_min_q10=unimodal_positive_min_q10,
            )

        finite_mask = np.isfinite(values)
        if not np.any(finite_mask):
            return MarkerGateFit(
                fit_mode="all_nan",
                threshold=0.0,
                separation_dprime=0.0,
                unimodal_negative_max_q90=unimodal_negative_max_q90,
                unimodal_positive_min_q10=unimodal_positive_min_q10,
            )

        median_val = float(np.median(values[finite_mask]))
        clean_vals = np.where(finite_mask, values, median_val).astype(np.float32)
        q10, q25, q50, q75, q90, q95 = np.percentile(clean_vals, [10, 25, 50, 75, 90, 95])
        iqr = float(q75 - q25)

        if q95 <= unimodal_negative_max_q90 and (q95 - q10) < 1.50:
            return MarkerGateFit(
                fit_mode="unimodal_negative_baseline",
                threshold=float(unimodal_negative_max_q90),
                separation_dprime=0.0,
                scale=0.35,
                unimodal_negative_max_q90=unimodal_negative_max_q90,
                unimodal_positive_min_q10=unimodal_positive_min_q10,
                iqr=iqr,
                q50=float(q50),
                median_val=median_val,
            )

        if q10 >= unimodal_positive_min_q10 and (q90 - q10) < 1.50:
            return MarkerGateFit(
                fit_mode="unimodal_positive_saturated",
                threshold=float(unimodal_negative_max_q90),
                separation_dprime=0.0,
                scale=0.35,
                unimodal_negative_max_q90=unimodal_negative_max_q90,
                unimodal_positive_min_q10=unimodal_positive_min_q10,
                iqr=iqr,
                q50=float(q50),
                median_val=median_val,
            )

        rng = np.random.default_rng(42)
        if n > subsample_size:
            idx = rng.choice(n, size=subsample_size, replace=False)
            train_vals = clean_vals[idx].reshape(-1, 1)
        else:
            train_vals = clean_vals.reshape(-1, 1)

        fit_success = False
        threshold = float(q50)
        dprime = 0.0
        gmm_obj = None
        pos_comp = 1

        try:
            gmm = GaussianMixture(n_components=2, random_state=42, max_iter=100)
            gmm.fit(train_vals)
            means = gmm.means_.flatten()
            covs = gmm.covariances_.flatten()
            stds = np.sqrt(np.maximum(covs, 1e-4))
            weights = gmm.weights_.flatten()

            delta_mu = abs(float(means[1] - means[0]))
            denom = float(np.sqrt(0.5 * (stds[0] ** 2 + stds[1] ** 2)))
            dprime = delta_mu / max(denom, 1e-3)
            pos_comp = 1 if means[1] > means[0] else 0
            pos_mean = float(means[pos_comp])

            if delta_mu >= 0.50 and dprime >= 1.25 and min(weights) >= 0.01 and pos_mean >= 1.50:
                threshold = float(np.mean(means))
                fit_success = True
                gmm_obj = gmm
        except Exception:
            fit_success = False

        if fit_success:
            return MarkerGateFit(
                fit_mode="bimodal_gmm",
                threshold=threshold,
                separation_dprime=float(dprime),
                pos_comp=pos_comp,
                gmm=gmm_obj,
                unimodal_negative_max_q90=unimodal_negative_max_q90,
                unimodal_positive_min_q10=unimodal_positive_min_q10,
                iqr=iqr,
                q50=float(q50),
                median_val=median_val,
            )

        if q95 >= 2.20 and (q95 - q50) >= 1.20 and q50 <= 1.80:
            threshold = float(max(1.85, q50 + 1.25 * max(iqr, 0.45)))
            scale = max(0.35 * iqr, 0.25)
            return MarkerGateFit(
                fit_mode="rare_positive_tail_gate",
                threshold=threshold,
                separation_dprime=float(dprime),
                scale=scale,
                unimodal_negative_max_q90=unimodal_negative_max_q90,
                unimodal_positive_min_q10=unimodal_positive_min_q10,
                iqr=iqr,
                q50=float(q50),
                median_val=median_val,
            )
        else:
            return MarkerGateFit(
                fit_mode="unimodal_ambiguous_unresolved",
                threshold=float(q50),
                separation_dprime=float(dprime),
                scale=0.35,
                unimodal_negative_max_q90=unimodal_negative_max_q90,
                unimodal_positive_min_q10=unimodal_positive_min_q10,
                iqr=iqr,
                q50=float(q50),
                median_val=median_val,
            )

    @staticmethod
    def evaluate_marker_gate(
        values: np.ndarray,
        fit: MarkerGateFit,
    ) -> Tuple[np.ndarray, np.ndarray, float, Dict[str, Any]]:
        n = len(values)
        if n == 0:
            return (
                np.zeros(0, dtype=bool),
                np.zeros(0, dtype=np.float32),
                0.0,
                {"fit_mode": fit.fit_mode, "separation_dprime": float(fit.separation_dprime)},
            )

        finite_mask = np.isfinite(values)
        if not np.any(finite_mask):
            return (
                np.zeros(n, dtype=bool),
                np.full(n, 0.5, dtype=np.float32),
                0.0,
                {"fit_mode": fit.fit_mode, "separation_dprime": float(fit.separation_dprime)},
            )

        clean_vals = np.where(finite_mask, values, fit.median_val).astype(np.float32)

        if fit.fit_mode == "unimodal_negative_baseline":
            threshold = fit.threshold
            z = (clean_vals - threshold) / fit.scale
            prob_pos = np.clip(1.0 / (1.0 + np.exp(-z)), 0.0, 0.12).astype(np.float32)
        elif fit.fit_mode == "unimodal_positive_saturated":
            threshold = fit.threshold
            z = (clean_vals - threshold) / fit.scale
            prob_pos = np.clip(1.0 / (1.0 + np.exp(-z)), 0.90, 1.0).astype(np.float32)
        elif fit.fit_mode == "bimodal_gmm" and fit.gmm is not None:
            threshold = fit.threshold
            posteriors = fit.gmm.predict_proba(clean_vals.reshape(-1, 1))
            prob_pos = posteriors[:, fit.pos_comp].astype(np.float32)
        elif fit.fit_mode == "rare_positive_tail_gate":
            threshold = fit.threshold
            scale = fit.scale
            z = np.clip((clean_vals - threshold) / scale, -20.0, 20.0)
            prob_pos = (1.0 / (1.0 + np.exp(-z))).astype(np.float32)
        else:
            threshold = fit.threshold
            prob_pos = np.full(n, 0.50, dtype=np.float32)

        prob_pos[~finite_mask] = 0.50
        is_pos = prob_pos >= 0.85
        return is_pos, prob_pos, float(threshold), {
            "fit_mode": fit.fit_mode,
            "separation_dprime": float(fit.separation_dprime),
            "threshold_arcsinh": float(threshold),
            "pos_fraction": float(np.mean(is_pos)) if n > 0 else 0.0,
        }

    @classmethod
    def gate_marker_bimodal(
        cls,
        values: np.ndarray,
        subsample_size: int = 10000,
        unimodal_negative_max_q90: float = 1.80,
        unimodal_positive_min_q10: float = 2.30,
    ) -> Tuple[np.ndarray, np.ndarray, float, Dict[str, Any]]:
        fit = cls.fit_marker_gate(
            values=values,
            subsample_size=subsample_size,
            unimodal_negative_max_q90=unimodal_negative_max_q90,
            unimodal_positive_min_q10=unimodal_positive_min_q10,
        )
        return cls.evaluate_marker_gate(values=values, fit=fit)


    @staticmethod
    def apply_compensation_chunk(
        chunk_raw: np.ndarray,
        context: TubeGatingContext,
    ) -> np.ndarray:
        if context.sdy1256_slope is not None and context.sdy1256_idx_v450 is not None and context.sdy1256_idx_v500 is not None:
            chunk_comp = chunk_raw.copy()
            idx_v450 = context.sdy1256_idx_v450
            idx_v500 = context.sdy1256_idx_v500
            if idx_v450 < chunk_comp.shape[1] and idx_v500 < chunk_comp.shape[1]:
                chunk_comp[:, idx_v500] = chunk_comp[:, idx_v500] - context.sdy1256_slope * chunk_comp[:, idx_v450]
            return chunk_comp
        elif context.inv_S is not None and len(context.spill_col_indices) > 0:
            chunk_comp = chunk_raw.copy()
            valid_cols = [c for c in context.spill_col_indices if c < chunk_comp.shape[1]]
            if len(valid_cols) == len(context.spill_col_indices):
                chunk_comp[:, valid_cols] = chunk_comp[:, valid_cols] @ context.inv_S
            return chunk_comp
        else:
            return chunk_raw

    def fit_gating_context(
        self,
        clean_scatter: np.ndarray,
        raw_or_comp_events: np.ndarray,
        channel_names: List[str],
        channel_descriptions: Optional[List[str]] = None,
        scatter_ranges: Optional[List[float]] = None,
        meta: Optional[Dict[str, str]] = None,
        cohort: str = "",
        file_name: str = "",
        subsample_size: int = 10000,
        is_precompensated: bool = False,
    ) -> TubeGatingContext:
        if clean_scatter.shape[1] != 6 and raw_or_comp_events.shape[1] == 6:
            clean_scatter, raw_or_comp_events = raw_or_comp_events, clean_scatter

        if channel_descriptions is None:
            channel_descriptions = list(channel_names)
        if scatter_ranges is None:
            scatter_ranges = [262144.0] * 6
        if meta is None:
            meta = {}

        parsed_panel = self.parse_panel_channels(
            channel_names, channel_descriptions, study_id=cohort, file_name=file_name
        )
        marker_map = parsed_panel.single_marker_map

        max_pnr = max(scatter_ranges) if scatter_ranges else 262144.0
        cofactor = 500.0 if max_pnr > 500000.0 else parsed_panel.arcsinh_cofactor

        inv_S = None
        spill_col_indices: List[int] = []
        sdy1256_slope = None
        sdy1256_idx_v450 = None
        sdy1256_idx_v500 = None

        if not is_precompensated:
            name_to_idx = {name: i for i, name in enumerate(channel_names)}
            is_already_comp = any(str(ch).strip().lower().startswith("comp-") for ch in channel_names)

            if not is_already_comp:
                if cohort.upper() == "SDY1256" or "1256" in cohort:
                    idx_v450 = None
                    idx_v500 = None
                    idx_cd3 = None
                    for idx, ch in enumerate(channel_names):
                        ch_u = ch.upper()
                        if "V450" in ch_u:
                            idx_v450 = idx
                        elif "V500" in ch_u:
                            idx_v500 = idx
                        elif "PE-TEXAS RED" in ch_u or "CD3" in ch_u:
                            idx_cd3 = idx

                    if idx_v450 is not None and idx_v500 is not None and idx_cd3 is not None:
                        sdy1256_idx_v450 = idx_v450
                        sdy1256_idx_v500 = idx_v500
                        v450 = raw_or_comp_events[:, idx_v450]
                        v500 = raw_or_comp_events[:, idx_v500]
                        cd3 = raw_or_comp_events[:, idx_cd3]
                        cd3_thresh = np.percentile(cd3, 60)
                        cd3_pos = (cd3 > cd3_thresh) & (v450 > 10.0)

                        if np.sum(cd3_pos) > 50:
                            sub_indices = np.where(cd3_pos)[0]
                            if len(sub_indices) > 5000:
                                rng = np.random.default_rng(42)
                                sub_indices = rng.choice(sub_indices, size=5000, replace=False)

                            x_sub = v450[sub_indices].reshape(-1, 1)
                            y_sub = v500[sub_indices]
                            try:
                                reg = TheilSenRegressor(random_state=42, max_iter=300).fit(x_sub, y_sub)
                                slope = float(reg.coef_[0])
                            except Exception:
                                slope = float(np.median(y_sub / np.maximum(x_sub.flatten(), 1.0)))

                            slope = max(0.0, min(2.0, slope))
                            sdy1256_slope = slope
                else:
                    spill_str = meta.get("$SPILL") or meta.get("$SPILLOVER") or meta.get("SPILL")
                    if spill_str:
                        parsed = self.parse_spillover_matrix(spill_str)
                        if parsed:
                            spill_chans, S = parsed
                            if self.is_spillover_populated(S):
                                try:
                                    inv_S_cand = np.linalg.inv(S)
                                except np.linalg.LinAlgError:
                                    inv_S_cand = np.linalg.pinv(S)

                                col_indices = []
                                valid_spill_idx = []
                                for i, s_ch in enumerate(spill_chans):
                                    if s_ch in name_to_idx:
                                        col_indices.append(name_to_idx[s_ch])
                                        valid_spill_idx.append(i)
                                    else:
                                        s_san = s_ch.strip().lower().replace("-", "_")
                                        for r_ch, r_idx in name_to_idx.items():
                                            if r_ch.strip().lower().replace("-", "_") == s_san:
                                                col_indices.append(r_idx)
                                                valid_spill_idx.append(i)
                                                break

                                if len(col_indices) == len(spill_chans):
                                    inv_S = inv_S_cand
                                    spill_col_indices = col_indices
                                elif len(col_indices) > 0:
                                    sub_S = S[np.ix_(valid_spill_idx, valid_spill_idx)]
                                    try:
                                        inv_S = np.linalg.inv(sub_S)
                                        spill_col_indices = col_indices
                                    except Exception:
                                        pass

        fsc_w = clean_scatter[:, 2] if clean_scatter.shape[1] > 2 else np.zeros(0, dtype=np.float32)
        has_fsc_w = bool(np.any(fsc_w > 0.0))
        singlet_med_w = float(np.median(fsc_w)) if (has_fsc_w and len(fsc_w) >= 100) else 0.0

        ssc_a = clean_scatter[:, 3] if clean_scatter.shape[1] > 3 else np.zeros(0, dtype=np.float32)
        can_assign = (clean_scatter[:, 0] > 100.0) & (ssc_a > 100.0)
        ssc_pool = ssc_a[can_assign]
        ssc_q85 = float(np.percentile(ssc_pool, 85.0)) if len(ssc_pool) > 50 else 100000.0

        n_tot = len(raw_or_comp_events)
        if n_tot > 100000:
            rng = np.random.default_rng(42)
            sample_idx = np.sort(rng.choice(n_tot, size=100000, replace=False))
            sub_raw = raw_or_comp_events[sample_idx]
        else:
            sub_raw = raw_or_comp_events

        if not is_precompensated and (sdy1256_slope is not None or inv_S is not None):
            temp_ctx = TubeGatingContext(
                parsed_panel=parsed_panel,
                cofactor=cofactor,
                inv_S=inv_S,
                spill_col_indices=spill_col_indices,
                sdy1256_slope=sdy1256_slope,
                sdy1256_idx_v450=sdy1256_idx_v450,
                sdy1256_idx_v500=sdy1256_idx_v500,
                marker_fits={},
                cocktail_fits={},
                singlet_med_w=singlet_med_w,
                ssc_q85=ssc_q85,
                confidence_threshold=self.confidence_threshold,
                neg_posterior_threshold=self.neg_posterior_threshold,
                gate_version=GATE_VERSION_V4,
                cohort=cohort,
                file_name=file_name,
            )
            sub_comp = self.apply_compensation_chunk(sub_raw, temp_ctx)
        else:
            sub_comp = sub_raw

        arcsinh_sub = self.arcsinh_transform(sub_comp, cofactor=cofactor) if sub_comp.shape[1] > 0 else np.zeros((len(sub_comp), 0), dtype=np.float32)

        marker_fits: Dict[str, MarkerGateFit] = {}
        for mkey in ALL_SINGLE_MARKERS:
            if mkey == "cd19_20":
                continue
            if mkey in marker_map and marker_map[mkey] < arcsinh_sub.shape[1]:
                col_idx = marker_map[mkey]
                vals = arcsinh_sub[:, col_idx]
                marker_fits[mkey] = self.fit_marker_gate(vals, subsample_size=subsample_size)

        cocktail_fits: Dict[str, MarkerGateFit] = {}
        for c_info in parsed_panel.shared_cocktails:
            if c_info.channel_index < arcsinh_sub.shape[1]:
                vals = arcsinh_sub[:, c_info.channel_index]
                cocktail_fits[c_info.canonical_name] = self.fit_marker_gate(vals, subsample_size=subsample_size)

        return TubeGatingContext(
            parsed_panel=parsed_panel,
            cofactor=cofactor,
            inv_S=inv_S,
            spill_col_indices=spill_col_indices,
            sdy1256_slope=sdy1256_slope,
            sdy1256_idx_v450=sdy1256_idx_v450,
            sdy1256_idx_v500=sdy1256_idx_v500,
            marker_fits=marker_fits,
            cocktail_fits=cocktail_fits,
            singlet_med_w=singlet_med_w,
            ssc_q85=ssc_q85,
            confidence_threshold=self.confidence_threshold,
            neg_posterior_threshold=self.neg_posterior_threshold,
            gate_version=GATE_VERSION_V4,
            cohort=cohort,
            file_name=file_name,
        )

    def derive_labels_chunk(
        self,
        clean_scatter: np.ndarray,
        comp_events: np.ndarray,
        context: Optional[TubeGatingContext] = None,
        channel_names: Optional[List[str]] = None,
        channel_descriptions: Optional[List[str]] = None,
        scatter_ranges: Optional[List[float]] = None,
        cohort: str = "",
        file_name: str = "",
    ) -> Dict[str, Any]:
        if clean_scatter.shape[1] != 6 and comp_events.shape[1] == 6:
            clean_scatter, comp_events = comp_events, clean_scatter

        if context is None:
            context = self.fit_gating_context(
                clean_scatter=clean_scatter,
                raw_or_comp_events=comp_events,
                channel_names=channel_names or [],
                channel_descriptions=channel_descriptions,
                scatter_ranges=scatter_ranges,
                cohort=cohort,
                file_name=file_name,
                is_precompensated=False,
            )

        n_cells = clean_scatter.shape[0]
        pos_thresh = context.confidence_threshold
        neg_thresh = context.neg_posterior_threshold
        parsed_panel = context.parsed_panel
        marker_map = parsed_panel.single_marker_map
        cofactor = context.cofactor

        comp_events = self.apply_compensation_chunk(comp_events, context)

        if comp_events.shape[1] > 0:
            arcsinh_events = self.arcsinh_transform(comp_events, cofactor=cofactor)
        else:
            arcsinh_events = np.zeros((n_cells, 0), dtype=np.float32)

        ALL_SINGLE_MARKERS = [
            "viability",
            "cd45",
            "cd45ra",
            "cd3",
            "cd4",
            "cd8",
            "cd19",
            "cd20",
            "cd19_20",
            "cd14",
            "cd56",
            "cd16",
            "cd66b",
            "cd15",
            "hladr",
            "tcr_gd",
            "erythroid_cd235a",
            "stromal_cd90",
            "stromal_pdpn",
            "stromal_cd31",
        ]
        marker_states: Dict[str, np.ndarray] = {}
        gate_probs: Dict[str, np.ndarray] = {}
        gate_diagnostics: Dict[str, Dict[str, Any]] = {}

        for mkey in ALL_SINGLE_MARKERS:
            if mkey == "cd19_20":
                continue
            if mkey in marker_map and marker_map[mkey] < arcsinh_events.shape[1]:
                col_idx = marker_map[mkey]
                vals = arcsinh_events[:, col_idx]
                if context is not None and mkey in context.marker_fits:
                    _, p_pos, _, diag = self.evaluate_marker_gate(vals, context.marker_fits[mkey])
                else:
                    _, p_pos, _, diag = self.gate_marker_bimodal(vals)
                gate_probs[mkey] = p_pos
                gate_diagnostics[mkey] = diag

                states = np.full(n_cells, "ambiguous", dtype="<U10")
                states[p_pos >= pos_thresh] = "positive"
                states[p_pos <= neg_thresh] = "negative"
                marker_states[mkey] = states

        has_single_cd19 = "cd19" in marker_map
        has_single_cd20 = "cd20" in marker_map
        if has_single_cd19 and has_single_cd20:
            p19 = gate_probs["cd19"]
            p20 = gate_probs["cd20"]
            p_b = np.maximum(p19, p20)
            gate_probs["cd19_20"] = p_b
            st_b = np.full(n_cells, "ambiguous", dtype="<U10")
            st_b[(marker_states["cd19"] == "positive") | (marker_states["cd20"] == "positive")] = "positive"
            st_b[(marker_states["cd19"] == "negative") & (marker_states["cd20"] == "negative")] = "negative"
            marker_states["cd19_20"] = st_b
        elif has_single_cd19:
            gate_probs["cd19_20"] = gate_probs["cd19"]
            marker_states["cd19_20"] = marker_states["cd19"]
        elif has_single_cd20:
            gate_probs["cd19_20"] = gate_probs["cd20"]
            marker_states["cd19_20"] = marker_states["cd20"]

        cocktail_states: Dict[str, np.ndarray] = {}
        cocktail_probs: Dict[str, np.ndarray] = {}
        shared_neg_exclusion: Dict[str, np.ndarray] = {}
        shared_neg_evidence: Dict[str, np.ndarray] = {}

        for c_info in parsed_panel.shared_cocktails:
            if c_info.channel_index < arcsinh_events.shape[1]:
                vals = arcsinh_events[:, c_info.channel_index]
                if context is not None and c_info.canonical_name in context.cocktail_fits:
                    _, p_pos, _, diag = self.evaluate_marker_gate(vals, context.cocktail_fits[c_info.canonical_name])
                else:
                    _, p_pos, _, diag = self.gate_marker_bimodal(vals)
                cocktail_probs[c_info.canonical_name] = p_pos
                gate_diagnostics[c_info.canonical_name] = diag

                c_st = np.full(n_cells, "ambiguous", dtype="<U16")
                c_st[p_pos >= pos_thresh] = "positive"
                c_st[p_pos <= neg_thresh] = "negative"
                cocktail_states[c_info.canonical_name] = c_st

                if c_info.documented_constituents:
                    is_c_neg = c_st == "negative"
                    neg_ev_c = (1.0 - p_pos).astype(np.float32)
                    for constituent in c_info.constituents:
                        if constituent in shared_neg_exclusion:
                            shared_neg_exclusion[constituent] = shared_neg_exclusion[constituent] | is_c_neg
                            shared_neg_evidence[constituent] = np.maximum(
                                shared_neg_evidence[constituent], np.where(is_c_neg, neg_ev_c, 0.0)
                            )
                        else:
                            shared_neg_exclusion[constituent] = is_c_neg.copy()
                            shared_neg_evidence[constituent] = np.where(is_c_neg, neg_ev_c, 0.0).astype(np.float32)

        for b_m in ("cd19", "cd20"):
            if b_m in shared_neg_exclusion and "cd19_20" not in shared_neg_exclusion:
                shared_neg_exclusion["cd19_20"] = shared_neg_exclusion[b_m].copy()
                shared_neg_evidence["cd19_20"] = shared_neg_evidence[b_m].copy()

        def is_pos(m: str) -> np.ndarray:
            if m not in marker_states:
                return np.zeros(n_cells, dtype=bool)
            return marker_states[m] == "positive"

        def is_neg_or_excluded(m: str) -> np.ndarray:
            single_neg = marker_states[m] == "negative" if m in marker_states else np.zeros(n_cells, dtype=bool)
            if m in shared_neg_exclusion:
                return single_neg | shared_neg_exclusion[m]
            return single_neg

        def is_ambig(m: str) -> np.ndarray:
            if m not in marker_states:
                return np.zeros(n_cells, dtype=bool)
            return marker_states[m] == "ambiguous"

        def is_measured_or_excluded(m: str) -> bool:
            has_single = (m in marker_map) or (m == "cd19_20" and (has_single_cd19 or has_single_cd20))
            return bool(has_single or (m in shared_neg_exclusion))

        def get_pos_evidence(m: str) -> np.ndarray:
            if m in gate_probs:
                return gate_probs[m].astype(np.float32)
            return np.zeros(n_cells, dtype=np.float32)

        def get_neg_evidence(m: str) -> np.ndarray:
            ev = np.zeros(n_cells, dtype=np.float32)
            if m in gate_probs:
                ev = np.maximum(ev, (1.0 - gate_probs[m]).astype(np.float32))
            if m in shared_neg_evidence:
                ev = np.maximum(ev, shared_neg_evidence[m])
            return ev

        fsc_a = clean_scatter[:, 0] if clean_scatter.shape[1] > 0 else np.zeros(n_cells, dtype=np.float32)
        fsc_h = clean_scatter[:, 1] if clean_scatter.shape[1] > 1 else np.zeros(n_cells, dtype=np.float32)
        fsc_w = clean_scatter[:, 2] if clean_scatter.shape[1] > 2 else np.zeros(n_cells, dtype=np.float32)
        ssc_a = clean_scatter[:, 3] if clean_scatter.shape[1] > 3 else np.zeros(n_cells, dtype=np.float32)

        technical_invalid = ~np.all(np.isfinite(clean_scatter), axis=1) | (fsc_a <= 0.0) | (ssc_a <= 0.0)

        subcellular_debris = (fsc_a < 100.0) | (ssc_a < 100.0)

        viability_state = np.full(n_cells, "unverified", dtype="<U16")
        if "viability" in marker_map:
            viability_state[is_pos("viability")] = "dead_dye_pos"
            viability_state[marker_states["viability"] == "negative"] = "viable_dye_neg"

        erythroid_pos = is_pos("erythroid_cd235a")
        known_dead = (viability_state == "dead_dye_pos") | subcellular_debris | erythroid_pos

        has_fsc_h = bool(np.any(fsc_h > 0.0))
        has_fsc_w = bool(np.any(fsc_w > 0.0))
        singlet_state = np.full(n_cells, "unverified", dtype="<U16")
        known_doublet = np.zeros(n_cells, dtype=bool)
        if has_fsc_h or has_fsc_w:
            if has_fsc_h:
                ratio_ah = fsc_a / np.maximum(fsc_h, 1.0)
                known_doublet |= ratio_ah > 1.30
            if has_fsc_w:
                med_w = context.singlet_med_w if (context is not None and context.singlet_med_w > 0.0) else (float(np.median(fsc_w)) if n_cells >= 100 else 0.0)
                if med_w > 0.0:
                    known_doublet |= fsc_w > (1.4 * med_w)
            known_doublet &= ~known_dead
            singlet_state[known_doublet] = "scatter_doublet"
            singlet_state[~known_doublet & ~known_dead] = "scatter_singlet"

        tier1 = np.full(n_cells, -1, dtype=np.int32)
        verified_viable_singlet = (singlet_state == "scatter_singlet") & (viability_state == "viable_dye_neg")
        tier1[verified_viable_singlet] = 2
        tier1[known_doublet] = 1
        tier1[known_dead] = 0
        tier1[technical_invalid] = -1

        cd45_state = marker_states.get("cd45")
        cd45ra_state = marker_states.get("cd45ra")

        can_assign_identity = ~known_dead & ~known_doublet & ~technical_invalid

        undoc_dump_pos = np.zeros(n_cells, dtype=bool)
        undoc_dump_ambig = np.zeros(n_cells, dtype=bool)
        for c_info in parsed_panel.shared_cocktails:
            if not c_info.documented_constituents and c_info.canonical_name in cocktail_states:
                undoc_dump_pos |= cocktail_states[c_info.canonical_name] == "positive"
                undoc_dump_ambig |= cocktail_states[c_info.canonical_name] == "ambiguous"

        has_cd3 = "cd3" in marker_map
        has_cd4 = "cd4" in marker_map
        has_cd8 = "cd8" in marker_map
        has_cd19_20 = has_single_cd19 or has_single_cd20
        has_cd14 = "cd14" in marker_map
        has_cd56 = "cd56" in marker_map
        has_cd16 = "cd16" in marker_map
        has_cd66b = "cd66b" in marker_map
        has_cd15 = "cd15" in marker_map
        has_gran_ab = has_cd66b or has_cd15

        pos_cd3 = is_pos("cd3")
        pos_cd19_20 = is_pos("cd19_20")
        pos_cd14 = is_pos("cd14")
        pos_gran_ab = is_pos("cd66b") | is_pos("cd15")

        lineage_pos_count = (
            pos_cd3.astype(np.int32)
            + pos_cd19_20.astype(np.int32)
            + pos_cd14.astype(np.int32)
            + pos_gran_ab.astype(np.int32)
        )
        unresolved_conflict = can_assign_identity & (lineage_pos_count >= 2)
        eligible_clean = can_assign_identity & ~unresolved_conflict & ~undoc_dump_pos & ~undoc_dump_ambig

        tier2 = np.full(n_cells, -1, dtype=np.int32)
        tier3 = np.full(n_cells, -1, dtype=np.int32)
        tier3_merged = np.full(n_cells, -1, dtype=np.int32)
        candidate_mask_tier3_merged = np.zeros((n_cells, 5), dtype=bool)
        conf_scores = np.zeros(n_cells, dtype=np.float32)
        annotation_state = np.full(n_cells, "missing_evidence", dtype="<U22")
        label_source = np.full(n_cells, "unassigned", dtype="<U24")
        observed_phenotype = np.full(n_cells, "unassigned", dtype="<U36")
        is_cd56_pos_attr = is_pos("cd56")

        annotation_state[technical_invalid] = "technical_invalid"
        annotation_state[unresolved_conflict] = "unresolved_conflict"
        observed_phenotype[unresolved_conflict] = "multi_lineage_coexpression_conflict"

        def compute_rule_directional_confidence(
            pos_markers: List[str],
            neg_markers: List[str],
        ) -> np.ndarray:
            ev_list: List[np.ndarray] = []
            for pm in pos_markers:
                ev_list.append(get_pos_evidence(pm))
            for nm in neg_markers:
                if is_measured_or_excluded(nm):
                    ev_list.append(get_neg_evidence(nm))
            if not ev_list:
                return np.zeros(n_cells, dtype=np.float32)
            return np.minimum.reduce(ev_list).astype(np.float32)

        def passes_measured_exclusions(exclusions: List[str]) -> np.ndarray:
            ok = np.ones(n_cells, dtype=bool)
            for ex in exclusions:
                if is_measured_or_excluded(ex):
                    ok &= is_neg_or_excluded(ex)
            return ok

        scatter_assisted_gran_mask = np.zeros(n_cells, dtype=bool)
        if has_gran_ab:
            gran_marker = "cd66b" if has_cd66b else "cd15"
            gran_exclusions = ["cd3", "cd19_20", "cd14"]
            gran_mask = eligible_clean & is_pos(gran_marker) & passes_measured_exclusions(gran_exclusions)
            if np.any(gran_mask):
                tier2[gran_mask] = 2
                tier3[gran_mask] = 5
                tier3_merged[gran_mask] = 4
                conf_scores[gran_mask] = compute_rule_directional_confidence([gran_marker], gran_exclusions)[gran_mask]
                annotation_state[gran_mask] = "confirmed_exact"
                label_source[gran_mask] = "automated_marker_gate"
                observed_phenotype[gran_mask] = f"{gran_marker.upper()}+_granulocyte"
        elif parsed_panel.scatter_assisted_granulocyte and has_cd16 and has_cd14 and has_cd3:
            ssc_pool = ssc_a[can_assign_identity]
            ssc_q85 = context.ssc_q85 if context is not None else (float(np.percentile(ssc_pool, 85.0)) if len(ssc_pool) > 50 else 100000.0)
            gran_exclusions = ["cd3", "cd19_20", "cd14"]
            req_pos = ["cd16", "cd45"] if "cd45" in marker_map else ["cd16"]
            pos_ok = is_pos("cd16") & (is_pos("cd45") if "cd45" in marker_map else True)
            gran_mask = eligible_clean & pos_ok & passes_measured_exclusions(gran_exclusions) & (ssc_a > ssc_q85)
            if np.any(gran_mask):
                scatter_assisted_gran_mask = gran_mask
                tier2[gran_mask] = 2
                tier3[gran_mask] = 5
                tier3_merged[gran_mask] = 4
                conf_scores[gran_mask] = compute_rule_directional_confidence(req_pos, gran_exclusions)[gran_mask]
                annotation_state[gran_mask] = "confirmed_exact"
                label_source[gran_mask] = "scatter_assisted_weak"
                observed_phenotype[gran_mask] = "CD16+CD14-SSC_high_scatter_assisted_granulocyte"
        else:
            gran_mask = np.zeros(n_cells, dtype=bool)

        mono_mask = np.zeros(n_cells, dtype=bool)
        if has_cd14:
            mono_exclusions = ["cd3", "cd19_20", "cd66b", "cd15"]
            cd14_clean = eligible_clean & ~gran_mask & is_pos("cd14") & passes_measured_exclusions(mono_exclusions)
            if parsed_panel.allow_tissue_cd14_as_blood_monocyte:
                mono_mask = cd14_clean
                if np.any(mono_mask):
                    tier2[mono_mask] = 1
                    tier3[mono_mask] = 4
                    tier3_merged[mono_mask] = 3
                    conf_scores[mono_mask] = compute_rule_directional_confidence(["cd14"], mono_exclusions)[mono_mask]
                    annotation_state[mono_mask] = "confirmed_exact"
                    label_source[mono_mask] = "automated_marker_gate"
                    observed_phenotype[mono_mask] = "CD14+_monocyte"
            else:
                if np.any(cd14_clean):
                    annotation_state[cd14_clean] = "possible_out_of_scope"
                    label_source[cd14_clean] = "specimen_qualified_tissue_myeloid"
                    observed_phenotype[cd14_clean] = "tissue_myeloid_cd14_pos"
                    conf_scores[cd14_clean] = compute_rule_directional_confidence(["cd14"], mono_exclusions)[cd14_clean]

        b_mask = np.zeros(n_cells, dtype=bool)
        if has_cd19_20:
            b_exclusions = ["cd3", "cd14", "cd66b", "cd15"]
            b_mask = eligible_clean & ~gran_mask & ~mono_mask & is_pos("cd19_20") & passes_measured_exclusions(b_exclusions)
            if np.any(b_mask):
                tier2[b_mask] = 0
                tier3[b_mask] = 2
                tier3_merged[b_mask] = 1
                conf_scores[b_mask] = compute_rule_directional_confidence(["cd19_20"], b_exclusions)[b_mask]
                annotation_state[b_mask] = "confirmed_exact"
                label_source[b_mask] = "automated_marker_gate"
                observed_phenotype[b_mask] = "CD19_or_CD20+_B_cell_restricted"

        nk_mask = np.zeros(n_cells, dtype=bool)
        if is_measured_or_excluded("cd3") and (has_cd56 or has_cd16):
            nk_exclusions = ["cd3", "cd19_20", "cd14", "cd66b", "cd15", "tcr_gd"]
            base_nk_excl = (
                eligible_clean
                & ~gran_mask
                & ~mono_mask
                & ~b_mask
                & is_neg_or_excluded("cd3")
                & passes_measured_exclusions(nk_exclusions)
            )
            nk_cd56 = base_nk_excl & is_pos("cd56") if has_cd56 else np.zeros(n_cells, dtype=bool)
            if has_cd16 and parsed_panel.nk_cd16_only_allowed:
                nk_cd16_only = base_nk_excl & ~nk_cd56 & is_pos("cd16") & (
                    is_neg_or_excluded("cd56") if has_cd56 else np.ones(n_cells, dtype=bool)
                )
            else:
                nk_cd16_only = np.zeros(n_cells, dtype=bool)
                if has_cd16 and not parsed_panel.nk_cd16_only_allowed:
                    presumptive_nk = base_nk_excl & ~nk_cd56 & is_pos("cd16") & ~scatter_assisted_gran_mask
                    if np.any(presumptive_nk):
                        annotation_state[presumptive_nk] = "missing_evidence"
                        observed_phenotype[presumptive_nk] = "presumptive_nk_cd16_pos_missing_gran_exclusion"

            nk_mask = nk_cd56 | nk_cd16_only
            if np.any(nk_cd56):
                tier2[nk_cd56] = 0
                tier3[nk_cd56] = 3
                tier3_merged[nk_cd56] = 2
                conf_scores[nk_cd56] = compute_rule_directional_confidence(["cd56"], nk_exclusions)[nk_cd56]
                annotation_state[nk_cd56] = "confirmed_exact"
                label_source[nk_cd56] = "automated_marker_gate"
                observed_phenotype[nk_cd56] = "CD3-CD56+_NK_cell"
            if np.any(nk_cd16_only):
                tier2[nk_cd16_only] = 0
                tier3[nk_cd16_only] = 3
                tier3_merged[nk_cd16_only] = 2
                conf_scores[nk_cd16_only] = compute_rule_directional_confidence(["cd16"], nk_exclusions)[nk_cd16_only]
                annotation_state[nk_cd16_only] = "confirmed_exact"
                label_source[nk_cd16_only] = "automated_marker_gate"
                observed_phenotype[nk_cd16_only] = "CD3-CD56-CD16+_NK_cell"

        t_mask = np.zeros(n_cells, dtype=bool)
        if has_cd3:
            t_exclusions = ["cd19_20", "cd14", "cd66b", "cd15"]
            t_mask = (
                eligible_clean
                & ~gran_mask
                & ~mono_mask
                & ~b_mask
                & ~nk_mask
                & is_pos("cd3")
                & passes_measured_exclusions(t_exclusions)
            )
            if np.any(t_mask):
                tier2[t_mask] = 0
                tier3_merged[t_mask] = 0
                label_source[t_mask] = "automated_marker_gate"
                t_parent_conf = compute_rule_directional_confidence(["cd3"], t_exclusions)
                conf_scores[t_mask] = t_parent_conf[t_mask]
                annotation_state[t_mask] = "confirmed_parent_only"
                observed_phenotype[t_mask] = np.where(is_cd56_pos_attr[t_mask], "CD3+CD56+_T_cell", "CD3+_T_cell")

                if has_cd4 and has_cd8:
                    cd4_sp = t_mask & is_pos("cd4") & is_neg_or_excluded("cd8")
                    cd8_sp = t_mask & is_pos("cd8") & is_neg_or_excluded("cd4")
                    dp_t = t_mask & is_pos("cd4") & is_pos("cd8")
                    dn_t = t_mask & is_neg_or_excluded("cd4") & is_neg_or_excluded("cd8")
                    ambig_sub_t = t_mask & ~cd4_sp & ~cd8_sp & ~dp_t & ~dn_t

                    if np.any(cd4_sp):
                        tier3[cd4_sp] = 0
                        conf_scores[cd4_sp] = compute_rule_directional_confidence(
                            ["cd3", "cd4"], ["cd8"] + t_exclusions
                        )[cd4_sp]
                        annotation_state[cd4_sp] = "confirmed_exact"
                        observed_phenotype[cd4_sp] = np.where(
                            is_cd56_pos_attr[cd4_sp], "CD3+CD4+CD8-CD56+", "CD3+CD4+CD8-"
                        )
                    if np.any(cd8_sp):
                        tier3[cd8_sp] = 1
                        conf_scores[cd8_sp] = compute_rule_directional_confidence(
                            ["cd3", "cd8"], ["cd4"] + t_exclusions
                        )[cd8_sp]
                        annotation_state[cd8_sp] = "confirmed_exact"
                        observed_phenotype[cd8_sp] = np.where(
                            is_cd56_pos_attr[cd8_sp], "CD3+CD4-CD8+CD56+", "CD3+CD4-CD8+"
                        )
                    if np.any(dp_t):
                        tier3[dp_t] = -1
                        annotation_state[dp_t] = "confirmed_parent_only"
                        observed_phenotype[dp_t] = "CD3+CD4+CD8+_DP"
                    if np.any(dn_t):
                        tier3[dn_t] = -1
                        annotation_state[dn_t] = "confirmed_parent_only"
                        observed_phenotype[dn_t] = "CD3+CD4-CD8-_DN"
                    if np.any(ambig_sub_t):
                        tier3[ambig_sub_t] = -1
                        annotation_state[ambig_sub_t] = "confirmed_parent_only"
                        observed_phenotype[ambig_sub_t] = "CD3+_T_subtype_ambiguous"
                elif has_cd4 and not has_cd8:
                    cd4_pos_unmeasured_cd8 = t_mask & is_pos("cd4")
                    cd4_neg_unmeasured_cd8 = t_mask & is_neg_or_excluded("cd4")
                    if np.any(cd4_pos_unmeasured_cd8):
                        observed_phenotype[cd4_pos_unmeasured_cd8] = "CD3+CD4+_CD8_unmeasured"
                    if np.any(cd4_neg_unmeasured_cd8):
                        observed_phenotype[cd4_neg_unmeasured_cd8] = "CD3+CD4-_CD8_unmeasured"
                elif has_cd8 and not has_cd4:
                    cd8_pos_unmeasured_cd4 = t_mask & is_pos("cd8")
                    if np.any(cd8_pos_unmeasured_cd4):
                        observed_phenotype[cd8_pos_unmeasured_cd4] = "CD3+CD8+_CD4_unmeasured"

        assigned_any = gran_mask | mono_mask | b_mask | nk_mask | t_mask
        for c_info in parsed_panel.shared_cocktails:
            if c_info.canonical_name not in cocktail_states:
                continue
            c_pos = cocktail_states[c_info.canonical_name] == "positive"
            c_prob = cocktail_probs[c_info.canonical_name]

            if c_info.validated_candidate_set_tier3_merged:
                cand_cls_set = set(c_info.validated_candidate_set_tier3_merged)
                cand_excl = []
                if 0 not in cand_cls_set:
                    cand_excl.append("cd3")
                if 1 not in cand_cls_set:
                    cand_excl.append("cd19_20")
                if 2 not in cand_cls_set:
                    cand_excl.extend(["cd56", "cd16"])
                if 3 not in cand_cls_set:
                    cand_excl.append("cd14")
                if 4 not in cand_cls_set:
                    cand_excl.extend(["cd66b", "cd15"])

                cand_cells = eligible_clean & ~assigned_any & c_pos & passes_measured_exclusions(cand_excl)
                if np.any(cand_cells):
                    tier2[cand_cells] = 0 if cand_cls_set <= {0, 1, 2} else -1
                    tier3[cand_cells] = -1
                    tier3_merged[cand_cells] = -1
                    for cls_idx in c_info.validated_candidate_set_tier3_merged:
                        candidate_mask_tier3_merged[cand_cells, cls_idx] = True
                    excl_conf = compute_rule_directional_confidence([], cand_excl)
                    conf_scores[cand_cells] = np.minimum(c_prob[cand_cells], excl_conf[cand_cells])
                    annotation_state[cand_cells] = "candidate_set"
                    label_source[cand_cells] = "validated_cocktail_candidate_gate"
                    observed_phenotype[cand_cells] = f"{c_info.canonical_name}_pos_candidate"
                    assigned_any |= cand_cells
            elif c_info.is_pure_lymphoid and c_info.documented_constituents:
                lymph_excl = ["cd14", "cd66b", "cd15"]
                pure_lymph_cells = eligible_clean & ~assigned_any & c_pos & passes_measured_exclusions(lymph_excl)
                if np.any(pure_lymph_cells):
                    tier2[pure_lymph_cells] = 0
                    tier3[pure_lymph_cells] = -1
                    tier3_merged[pure_lymph_cells] = -1
                    excl_conf = compute_rule_directional_confidence([], lymph_excl)
                    conf_scores[pure_lymph_cells] = np.minimum(c_prob[pure_lymph_cells], excl_conf[pure_lymph_cells])
                    annotation_state[pure_lymph_cells] = "confirmed_parent_only"
                    label_source[pure_lymph_cells] = "automated_marker_gate"
                    observed_phenotype[pure_lymph_cells] = f"{c_info.canonical_name}_pos_lymphocyte_parent"
                    assigned_any |= pure_lymph_cells

        unassigned_clean = can_assign_identity & ~unresolved_conflict & ~assigned_any & (
            annotation_state == "missing_evidence"
        )
        if np.any(unassigned_clean):
            stromal_pos = is_pos("stromal_cd90") | is_pos("stromal_pdpn") | is_pos("stromal_cd31")
            stromal_cells = unassigned_clean & stromal_pos & (cd45_state == "negative" if cd45_state is not None else False)
            if np.any(stromal_cells):
                annotation_state[stromal_cells] = "possible_out_of_scope"
                observed_phenotype[stromal_cells] = "CD45-_stromal_non_hematopoietic"

            any_lineage_ambig = (
                is_ambig("cd3")
                | is_ambig("cd19_20")
                | is_ambig("cd14")
                | is_ambig("cd56")
                | is_ambig("cd16")
                | is_ambig("cd66b")
                | is_ambig("cd15")
                | undoc_dump_ambig
            )
            ambig_cells = unassigned_clean & ~stromal_cells & any_lineage_ambig
            if np.any(ambig_cells):
                annotation_state[ambig_cells] = "ambiguous_marker"
                observed_phenotype[ambig_cells] = "ambiguous_primary_lineage_marker"

        for c_idx in range(5):
            candidate_mask_tier3_merged[tier3_merged == c_idx, c_idx] = True

        unspecified_lymph = (tier2 == 0) & (tier3_merged == -1) & ~np.any(candidate_mask_tier3_merged, axis=1)
        if np.any(unspecified_lymph):
            candidate_mask_tier3_merged[unspecified_lymph, 0] = True
            candidate_mask_tier3_merged[unspecified_lymph, 1] = True
            candidate_mask_tier3_merged[unspecified_lymph, 2] = True

        is_high_conf = conf_scores >= pos_thresh
        low_conf_assigned = assigned_any & ~is_high_conf
        if np.any(low_conf_assigned):
            tier2[low_conf_assigned] = -1
            tier3[low_conf_assigned] = -1
            tier3_merged[low_conf_assigned] = -1
            candidate_mask_tier3_merged[low_conf_assigned] = False
            annotation_state[low_conf_assigned] = "ambiguous_marker"

        candidate_mask_tier3_merged[known_dead | known_doublet | technical_invalid] = False

        identity_evidence_supported = np.isin(
            annotation_state, ["confirmed_exact", "confirmed_parent_only", "candidate_set"]
        ) & is_high_conf
        eligible_identity_training = (
            identity_evidence_supported
            & ~known_dead
            & ~known_doublet
            & ~technical_invalid
        )

        eligible_tier1_qc = (tier1 >= 0) & ~technical_invalid

        reference_eligible = (
            eligible_identity_training
            & (annotation_state == "confirmed_exact")
            & (tier3 >= 0)
            & (label_source != "scatter_assisted_weak")
        )

        verified_viable_singlet_eval = (
            reference_eligible
            & (viability_state == "viable_dye_neg")
            & (singlet_state == "scatter_singlet")
        )

        label_parent_lineage = tier2.copy()
        label_parent_5class = tier3_merged.copy()
        label_fine = tier3.copy()
        assert np.array_equal(tier3, label_fine), "tier3_labels and label_fine must be identical!"

        legacy_status_map = {
            "confirmed_exact": "confirmed",
            "confirmed_parent_only": "partial",
            "candidate_set": "partial",
            "ambiguous_marker": "ambiguous",
            "unresolved_conflict": "unresolved_conflict",
            "missing_evidence": "unavailable",
            "possible_out_of_scope": "unavailable",
            "technical_invalid": "unavailable",
        }
        label_status = np.full(n_cells, "unavailable", dtype="<U20")
        for k_st, v_st in legacy_status_map.items():
            label_status[annotation_state == k_st] = v_st

        single_keys = sorted(k for k in marker_map.keys() if k != "cd19_20")
        if not single_keys:
            supporting_markers = np.full(n_cells, "none", dtype="<U42")
        else:
            bit_codes = np.zeros(n_cells, dtype=np.int32)
            for k_idx, m in enumerate(single_keys):
                pos_m = is_pos(m)
                if np.any(pos_m):
                    bit_codes += pos_m.astype(np.int32) << k_idx
            unique_codes = np.unique(bit_codes)
            code_to_str = {
                code: (",".join([single_keys[k] for k in range(len(single_keys)) if (code & (1 << k))]) or "none")
                for code in unique_codes
            }
            supporting_markers = np.full(n_cells, "none", dtype="<U42")
            for code, s_val in code_to_str.items():
                supporting_markers[bit_codes == code] = s_val

        if has_cd3 and has_cd4 and has_cd8 and has_cd19_20 and has_cd14 and (has_cd56 or has_cd16) and has_gran_ab:
            coverage_scope = "full_6class"
        elif has_cd3 and has_cd4 and has_cd8 and has_cd19_20 and has_cd14 and (has_cd56 or has_cd16):
            coverage_scope = "pbmc_5class_restricted_b"
        elif has_cd3 and not (has_cd4 and has_cd8):
            coverage_scope = "parent_t_only_partial_panel"
        else:
            coverage_scope = "partial_panel"

        label_status_tier1 = np.where(
            (tier1 >= 0) & ~technical_invalid,
            "confirmed",
            "unavailable"
        ).astype("<U12")

        label_status_tier2 = np.where(
            np.isin(annotation_state, ["confirmed_exact", "confirmed_parent_only"]) & (tier2 >= 0),
            "confirmed",
            np.where(
                annotation_state == "candidate_set",
                "partial",
                np.where(annotation_state == "ambiguous_marker", "ambiguous", "unavailable")
            )
        ).astype("<U12")

        label_status_tier3 = np.where(
            (annotation_state == "confirmed_exact") & (tier3 >= 0),
            "confirmed",
            np.where(
                np.isin(annotation_state, ["confirmed_parent_only", "candidate_set"]),
                "partial",
                np.where(annotation_state == "ambiguous_marker", "ambiguous", "unavailable")
            )
        ).astype("<U12")

        eligible_tier2_lineage = (
            eligible_identity_training
            & (label_source != "scatter_assisted_weak")
            & np.isin(tier2, [0, 1, 2])
            & np.isin(annotation_state, ["confirmed_exact", "confirmed_parent_only"])
        )

        eligible_tier3_merged = (
            eligible_identity_training
            & (label_source != "scatter_assisted_weak")
            & np.isin(tier3_merged, [0, 1, 2, 3, 4])
            & np.isin(annotation_state, ["confirmed_exact", "confirmed_parent_only"])
        )

        eligible_tier3_fine = reference_eligible.copy()

        fl_targets: Dict[str, np.ndarray] = {}
        fl_masks: Dict[str, np.ndarray] = {}
        marker_avail: Dict[str, np.ndarray] = {}

        def _get_marker_channel(m_key: str) -> Optional[np.ndarray]:
            if m_key == "cd19_20":
                if "cd19_20" in marker_map and marker_map["cd19_20"] < arcsinh_events.shape[1]:
                    return arcsinh_events[:, marker_map["cd19_20"]]
                has19 = "cd19" in marker_map and marker_map["cd19"] < arcsinh_events.shape[1]
                has20 = "cd20" in marker_map and marker_map["cd20"] < arcsinh_events.shape[1]
                if has19 and has20:
                    return np.maximum(arcsinh_events[:, marker_map["cd19"]], arcsinh_events[:, marker_map["cd20"]])
                elif has19:
                    return arcsinh_events[:, marker_map["cd19"]]
                elif has20:
                    return arcsinh_events[:, marker_map["cd20"]]
                return None
            elif m_key == "viability":
                if "viability" in marker_map and marker_map["viability"] < arcsinh_events.shape[1]:
                    return arcsinh_events[:, marker_map["viability"]]
                return None
            elif m_key == "cd66b":
                if "cd66b" in marker_map and marker_map["cd66b"] < arcsinh_events.shape[1]:
                    return arcsinh_events[:, marker_map["cd66b"]]
                return None
            elif m_key == "cd15":
                if "cd15" in marker_map and marker_map["cd15"] < arcsinh_events.shape[1]:
                    return arcsinh_events[:, marker_map["cd15"]]
                return None
            else:
                if m_key in marker_map and marker_map[m_key] < arcsinh_events.shape[1]:
                    return arcsinh_events[:, marker_map[m_key]]
                return None

        target_marker_mapping = {
            "fl_cd3": "cd3",
            "fl_cd4": "cd4",
            "fl_cd8": "cd8",
            "fl_cd14": "cd14",
            "fl_cd19_20": "cd19_20",
            "fl_cd56": "cd56",
            "fl_cd16": "cd16",
            "fl_cd66b": "cd66b",
            "fl_cd15": "cd15",
            "fl_cd45": "cd45",
            "fl_hladr": "hladr",
            "fl_viab": "viability",
        }

        for fl_col, m_token in target_marker_mapping.items():
            vals = _get_marker_channel(m_token)
            m_suf = fl_col[3:]
            if vals is not None:
                fl_targets[fl_col] = vals.astype(np.float32)
                fin_m = np.isfinite(vals)
                fl_masks[f"fl_mask_{m_suf}"] = fin_m
                marker_avail[f"marker_avail_{m_suf}"] = np.full(n_cells, True, dtype=bool)
            else:
                fl_targets[fl_col] = np.full(n_cells, np.nan, dtype=np.float32)
                fl_masks[f"fl_mask_{m_suf}"] = np.full(n_cells, False, dtype=bool)
                marker_avail[f"marker_avail_{m_suf}"] = np.full(n_cells, False, dtype=bool)

        return {
            "tier1_labels": tier1,
            "tier1_label": tier1,
            "tier2_labels": tier2,
            "tier2_label": tier2,
            "tier3_labels": tier3,
            "tier3_label": tier3,
            "tier3_merged_t": tier3_merged,
            "tier3_merged_labels": tier3_merged,
            "label_parent": label_parent_lineage,
            "label_parent_lineage": label_parent_lineage,
            "label_parent_5class": label_parent_5class,
            "label_fine": label_fine,
            "candidate_mask_tier3_merged": candidate_mask_tier3_merged,
            "annotation_state": annotation_state,
            "label_status": label_status,
            "label_status_tier1": label_status_tier1,
            "label_status_tier2": label_status_tier2,
            "label_status_tier3": label_status_tier3,
            "label_source": label_source,
            "observed_phenotype": observed_phenotype,
            "is_cd56_pos": is_cd56_pos_attr,
            "viability_state": viability_state,
            "singlet_state": singlet_state,
            "cd45_state": cd45_state if cd45_state is not None else np.full(n_cells, "unavailable", dtype="<U12"),
            "cd45ra_state": cd45ra_state if cd45ra_state is not None else np.full(n_cells, "unavailable", dtype="<U12"),
            "coverage_scope": coverage_scope,
            "panel_id": parsed_panel.panel_id,
            "gate_version": context.gate_version if context is not None else GATE_VERSION_V4,
            "gate_review_status": parsed_panel.gate_review_status,
            "supporting_markers": supporting_markers,
            "eligible_identity_training": eligible_identity_training,
            "eligible_tier1_qc": eligible_tier1_qc,
            "eligible_tier2_lineage": eligible_tier2_lineage,
            "eligible_tier3_merged": eligible_tier3_merged,
            "eligible_tier3_fine": eligible_tier3_fine,
            "reference_eligible": reference_eligible,
            "verified_viable_singlet_eval": verified_viable_singlet_eval,
            "gate_confidence": conf_scores,
            "is_high_confidence": is_high_conf,
            "marker_states": marker_states,
            "cocktail_states": cocktail_states,
            "gate_diagnostics": gate_diagnostics,
            "fl_targets": fl_targets,
            "fl_masks": fl_masks,
            "marker_avail": marker_avail,
        }

    def derive_labels(
        self,
        clean_scatter: np.ndarray,
        comp_events: np.ndarray,
        channel_names: List[str],
        channel_descriptions: List[str],
        scatter_ranges: List[float],
        cohort: str = "",
        file_name: str = "",
    ) -> Dict[str, Any]:
        context = self.fit_gating_context(
            clean_scatter=clean_scatter,
            raw_or_comp_events=comp_events,
            channel_names=channel_names,
            channel_descriptions=channel_descriptions,
            scatter_ranges=scatter_ranges,
            cohort=cohort,
            file_name=file_name,
            is_precompensated=True,
        )
        return self.derive_labels_chunk(
            clean_scatter=clean_scatter,
            comp_events=comp_events,
            context=context,
            channel_names=channel_names,
            channel_descriptions=channel_descriptions,
            scatter_ranges=scatter_ranges,
            cohort=cohort,
            file_name=file_name,
        )


def fit_gating_context(
    clean_scatter: np.ndarray,
    raw_or_comp_events: np.ndarray,
    channel_names: List[str],
    channel_descriptions: Optional[List[str]] = None,
    scatter_ranges: Optional[List[float]] = None,
    meta: Optional[Dict[str, str]] = None,
    cohort: str = "",
    file_name: str = "",
    subsample_size: int = 10000,
    is_precompensated: bool = False,
    confidence_threshold: float = 0.85,
    neg_posterior_threshold: float = 0.15,
) -> TubeGatingContext:
    deriver = LabelDeriver(
        confidence_threshold=confidence_threshold,
        neg_posterior_threshold=neg_posterior_threshold,
    )
    return deriver.fit_gating_context(
        clean_scatter=clean_scatter,
        raw_or_comp_events=raw_or_comp_events,
        channel_names=channel_names,
        channel_descriptions=channel_descriptions,
        scatter_ranges=scatter_ranges,
        meta=meta,
        cohort=cohort,
        file_name=file_name,
        subsample_size=subsample_size,
        is_precompensated=is_precompensated,
    )


def derive_labels_chunk(
    clean_scatter: np.ndarray,
    comp_events: np.ndarray,
    context: Optional[TubeGatingContext] = None,
    channel_names: Optional[List[str]] = None,
    channel_descriptions: Optional[List[str]] = None,
    scatter_ranges: Optional[List[float]] = None,
    cohort: str = "",
    file_name: str = "",
    confidence_threshold: float = 0.85,
    neg_posterior_threshold: float = 0.15,
) -> Dict[str, Any]:
    deriver = LabelDeriver(
        confidence_threshold=confidence_threshold,
        neg_posterior_threshold=neg_posterior_threshold,
    )
    return deriver.derive_labels_chunk(
        clean_scatter=clean_scatter,
        comp_events=comp_events,
        context=context,
        channel_names=channel_names,
        channel_descriptions=channel_descriptions,
        scatter_ranges=scatter_ranges,
        cohort=cohort,
        file_name=file_name,
    )


gate_marker_bimodal = LabelDeriver.gate_marker_bimodal
fit_marker_gate = LabelDeriver.fit_marker_gate
evaluate_marker_gate = LabelDeriver.evaluate_marker_gate
