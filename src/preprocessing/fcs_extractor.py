import ctypes
from dataclasses import dataclass
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from scipy import special, stats
from scipy.spatial import cKDTree

from src.preprocessing.channel_mapper import CANONICAL_SCATTER_CHANNELS, ChannelMapper
from src.preprocessing.manifest_builder import compute_full_file_sha256
from src.preprocessing.scatter_transforms import (
    compute_area_height_contrast_omega,
    compute_width_height_contrast_omega,
)

try:
    _libc = ctypes.CDLL("libc.so.6")
    _libc_madvise = _libc.madvise
    _MADV_DONTNEED = 4
except Exception:
    _libc_madvise = None
    _MADV_DONTNEED = 4

SCHEMA_6D_RAW_V1 = "schema_6d_raw_v1"
SCHEMA_18D_ENGINEERED_V1 = "schema_18d_engineered_v1"
SCHEMA_19D_OMEGA_V4 = "schema_19d_omega_v4"


FEATURE_NAMES_12D = [
    "z_fsc_a",
    "z_fsc_h",
    "z_fsc_w",
    "z_ssc_a",
    "z_ssc_h",
    "z_ssc_w",
    "r_fsc_ah",
    "r_ssc_ah",
    "r_fsc_wh",
    "r_ssc_fsc_a",
    "a_fsc_a",
    "a_ssc_a",
]

FEATURE_NAMES_18D = [
    "z_fsc_a",
    "z_fsc_h",
    "z_fsc_w",
    "z_ssc_a",
    "z_ssc_h",
    "z_ssc_w",
    "delta_singlet_fsc",
    "delta_singlet_ssc",
    "w_norm_fsc",
    "w_norm_ssc",
    "r_fsc_ah",
    "r_ssc_ah",
    "r_ssc_fsc_a",
    "rho_gran",
    "eta_nc",
    "q_fsc",
    "q_ssc",
    "log_rho_k",
]

FEATURE_NAMES_19D = FEATURE_NAMES_18D + ["omega"]


CANONICAL_NORMALIZATION_METHOD = "log10_robust_iqr"


@dataclass
class TubePreprocessingContext:
    medians: np.ndarray
    scales: np.ndarray
    singlet_alpha_fsc: float
    singlet_beta_fsc: float
    singlet_alpha_ssc: float
    singlet_beta_ssc: float
    w_median_fsc: float
    w_median_ssc: float
    sorted_fsc: np.ndarray
    sorted_ssc: np.ndarray
    tree: Optional[cKDTree]
    n_cells: int
    k_eff: int = 32
    scatter_ranges: Optional[List[float]] = None
    include_omega_feature: bool = False

    @property
    def singlet_params(self) -> List[Tuple[float, float]]:
        return [
            (self.singlet_alpha_fsc, self.singlet_beta_fsc),
            (self.singlet_alpha_ssc, self.singlet_beta_ssc),
        ]

    @property
    def singlet_ridge_fsc(self) -> Tuple[float, float]:
        return (self.singlet_alpha_fsc, self.singlet_beta_fsc)

    @property
    def singlet_ridge_ssc(self) -> Tuple[float, float]:
        return (self.singlet_alpha_ssc, self.singlet_beta_ssc)

    @property
    def w_medians(self) -> List[float]:
        return [self.w_median_fsc, self.w_median_ssc]

    @property
    def med_w_fsc(self) -> float:
        return self.w_median_fsc

    @property
    def med_w_ssc(self) -> float:
        return self.w_median_ssc

    @property
    def med_w(self) -> float:
        return self.w_median_fsc

    @property
    def sorted_fsc_a(self) -> np.ndarray:
        return self.sorted_fsc

    @property
    def sorted_ssc_a(self) -> np.ndarray:
        return self.sorted_ssc

    @property
    def fsc_sorted(self) -> np.ndarray:
        return self.sorted_fsc

    @property
    def ssc_sorted(self) -> np.ndarray:
        return self.sorted_ssc

    @property
    def ckdtree_2d(self) -> Optional[cKDTree]:
        return self.tree

    @property
    def total_tube_events(self) -> int:
        return self.n_cells

    @property
    def n_total_events(self) -> int:
        return self.n_cells

    @property
    def k_neighbors(self) -> int:
        return self.k_eff


class FCSExtractor:

    def __init__(
        self,
        channel_mapper: Optional[ChannelMapper] = None,
        use_rank_gauss: bool = False,
        normalization_method: str = "log10_robust_iqr",
    ):
        if "arcsinh" in normalization_method.lower():
            raise ValueError(
                f"Unauthorized normalization method '{normalization_method}'. "
                "Canonical 18D scatter features strictly require log10 transformation followed "
                "by robust median/IQR normalization (R6)."
            )
        self.channel_mapper = channel_mapper or ChannelMapper()
        self.use_rank_gauss = use_rank_gauss
        self.normalization_method = normalization_method

    @staticmethod
    def parse_header_and_text(
        file_path: Union[str, Path]
    ) -> Tuple[Dict[str, str], int, int, int, int]:
        path = str(file_path)
        with open(path, "rb") as f:
            header = f.read(58)
            if len(header) < 58:
                raise ValueError(f"File {path} is too small to be a valid FCS file ({len(header)} bytes)")

            version = header[:6].decode("ascii", errors="ignore").strip()
            if not version.startswith("FCS"):
                raise ValueError(f"File {path} is not an FCS file (header: {version})")

            try:
                text_start = int(header[10:18].strip())
                text_end = int(header[18:26].strip())
                data_start = int(header[26:34].strip())
                data_end = int(header[34:42].strip())
            except ValueError as e:
                raise ValueError(f"Corrupt FCS header byte offsets in {path}: {e}")

            f.seek(text_start)
            text_bytes = f.read(text_end - text_start + 1)
            if len(text_bytes) == 0:
                raise ValueError(f"Empty TEXT segment in {path}")

            delim = text_bytes[0:1]
            raw_tokens = text_bytes.split(delim)

            tokens = raw_tokens[1:] if (len(raw_tokens) > 0 and raw_tokens[0] == b"") else raw_tokens

            meta: Dict[str, str] = {}
            for i in range(0, len(tokens) - 1, 2):
                key = tokens[i].decode("latin1", errors="replace").strip().upper()
                val = tokens[i + 1].decode("latin1", errors="replace").strip()
                meta[key] = val

            tot = int(meta.get("$TOT", 0))
            par = int(meta.get("$PAR", 0))

            if data_start == 0 or data_end == 0:
                begin_str = meta.get("$BEGINDATA", "0").strip()
                end_str = meta.get("$ENDDATA", "0").strip()
                data_start = int(begin_str) if begin_str else 0
                data_end = int(end_str) if end_str else 0

            return meta, data_start, data_end, tot, par

    def parse_fcs(
        self, file_path: Union[str, Path]
    ) -> Tuple[np.ndarray, List[str], List[str], List[float], Dict[str, Any]]:
        path = str(file_path)
        meta, data_start, data_end, tot, par = self.parse_header_and_text(path)

        if tot <= 0 or par <= 0:
            raise ValueError(f"Invalid FCS dimension: $TOT={tot}, $PAR={par} in {path}")

        datatype = meta.get("$DATATYPE", "F").strip().upper()
        byteord = meta.get("$BYTEORD", "4,3,2,1").strip()

        endian = "<" if byteord.startswith("1") else ">"

        if datatype == "F":
            dt = np.dtype(f"{endian}f4")
        elif datatype == "D":
            dt = np.dtype(f"{endian}f8")
        elif datatype == "I":
            p1b = int(meta.get("$P1B", 16))
            if p1b == 16:
                dt = np.dtype(f"{endian}u2")
            elif p1b == 32:
                dt = np.dtype(f"{endian}u4")
            else:
                dt = np.dtype(f"{endian}u2")
        else:
            raise ValueError(f"Unsupported FCS $DATATYPE '{datatype}' in {path}")

        channel_names: List[str] = []
        channel_descriptions: List[str] = []
        channel_ranges: List[float] = []

        for p in range(1, par + 1):
            name = meta.get(f"$P{p}N", f"P{p}").strip()
            desc = meta.get(f"$P{p}S", "").strip()
            pnr_str = meta.get(f"$P{p}R", "262144").strip()
            try:
                pnr = float(pnr_str)
            except ValueError:
                pnr = 262144.0

            channel_names.append(name)
            channel_descriptions.append(desc)
            channel_ranges.append(pnr)

        file_size = os.path.getsize(path)
        expected_bytes = tot * par * dt.itemsize
        if file_size < data_start + expected_bytes:
            raise ValueError(
                f"Truncated data in {path}: file size {file_size} bytes, expected at least {data_start + expected_bytes}"
            )

        raw_events = np.memmap(
            path,
            dtype=dt,
            mode="r",
            offset=data_start,
            shape=(tot, par),
        )

        return raw_events, channel_names, channel_descriptions, channel_ranges, meta

    def extract_canonical_scatter(
        self,
        raw_events: np.ndarray,
        channel_names: List[str],
        channel_ranges: List[float],
        allow_5ch: bool = False,
        allow_missing_scatter: bool = False,
    ) -> Tuple[np.ndarray, List[float]]:
        indices = self.channel_mapper.get_canonical_indices(
            channel_names, allow_5ch=allow_5ch, allow_missing_scatter=allow_missing_scatter
        )
        n_events = raw_events.shape[0]
        scatter = np.zeros((n_events, 6), dtype=np.float32)
        scatter_ranges: List[float] = []

        valid_col_pairs = [(col_idx, raw_idx) for col_idx, raw_idx in enumerate(indices) if raw_idx is not None]
        for col_idx, raw_idx in enumerate(indices):
            if raw_idx is not None:
                scatter_ranges.append(channel_ranges[raw_idx])
            else:
                scatter[:, col_idx] = np.nan
                scatter_ranges.append(262144.0)

        if isinstance(raw_events, np.memmap) and n_events > 50000:
            chunk_size = 500000
            pagesize = 4096
            raw_indices = [raw_idx for _, raw_idx in valid_col_pairs]
            out_indices = [col_idx for col_idx, _ in valid_col_pairs]
            itemsize = raw_events.dtype.itemsize
            n_cols = raw_events.shape[1]

            for start in range(0, n_events, chunk_size):
                end = min(start + chunk_size, n_events)
                scatter[start:end, out_indices] = raw_events[start:end, raw_indices]

                if _libc_madvise is not None:
                    try:
                        byte_start = start * n_cols * itemsize
                        byte_end = end * n_cols * itemsize
                        page_start = (byte_start // pagesize) * pagesize
                        page_end = ((byte_end + pagesize - 1) // pagesize) * pagesize
                        page_len = page_end - page_start
                        addr = raw_events.ctypes.data + page_start
                        _libc_madvise(ctypes.c_void_p(addr), ctypes.c_size_t(page_len), _MADV_DONTNEED)
                    except Exception:
                        pass
        else:
            for col_idx, raw_idx in valid_col_pairs:
                scatter[:, col_idx] = raw_events[:, raw_idx]

        return scatter, scatter_ranges

    @staticmethod
    def validate_scatter_matrix(
        raw_scatter: np.ndarray,
        allow_5ch: bool = False,
        allow_missing_scatter: bool = False,
    ) -> None:
        if allow_missing_scatter:
            return
        n_events, n_channels = raw_scatter.shape
        if n_channels != 6:
            raise ValueError(f"Expected 6 canonical scatter channels, got {n_channels}")

        for c in range(n_channels):
            if c == 5 and allow_5ch:
                continue

            ch_name = CANONICAL_SCATTER_CHANNELS[c]
            finite_count = int(np.sum(np.isfinite(raw_scatter[:, c])))
            if finite_count == 0:
                raise ValueError(
                    f"Missing required canonical scatter channel '{ch_name}' (column {c}): "
                    f"entire column contains zero finite events across {n_events} rows. "
                    f"Cannot perform feature extraction."
                )

    @staticmethod
    def filter_hardware_artifacts(
        raw_scatter: np.ndarray,
        scatter_ranges: List[float],
        min_events_remaining: int = 100,
        allow_5ch: bool = False,
        return_counts: bool = False,
    ) -> Union[Tuple[np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray, Dict[str, int]]]:
        n_events, n_channels = raw_scatter.shape
        FCSExtractor.validate_scatter_matrix(raw_scatter, allow_5ch=allow_5ch)

        cutout_mask = (raw_scatter[:, 0] <= 0.0) | (raw_scatter[:, 3] <= 0.0)

        rail_mask = np.zeros(n_events, dtype=bool)
        for c in range(n_channels):
            col = raw_scatter[:, c]
            not_nan = ~np.isnan(col)
            rail_thresh = 0.995 * scatter_ranges[c]
            rail_mask |= (not_nan & (col >= rail_thresh))

        nonfinite_mask = np.zeros(n_events, dtype=bool)
        for c in range(n_channels):
            if c == 5 and allow_5ch:
                continue
            nonfinite_mask |= ~np.isfinite(raw_scatter[:, c])

        invalid_mask = cutout_mask | rail_mask | nonfinite_mask
        valid_mask = ~invalid_mask

        counts = {
            "total_events": n_events,
            "cutout_events": int(np.sum(cutout_mask)),
            "saturation_rail_events": int(np.sum(rail_mask)),
            "nonfinite_events": int(np.sum(nonfinite_mask)),
            "total_invalid_events": int(np.sum(invalid_mask)),
            "valid_events": int(np.sum(valid_mask)),
        }

        remaining = counts["valid_events"]
        if remaining < min_events_remaining:
            raise ValueError(
                f"Too few events remaining after hardware filtering: {remaining} < {min_events_remaining} "
                f"(artifacts: {counts['total_invalid_events']} filtered; cutout={counts['cutout_events']}, "
                f"saturation={counts['saturation_rail_events']}, nonfinite={counts['nonfinite_events']})"
            )

        filtered_scatter = raw_scatter[valid_mask]
        if return_counts:
            return valid_mask, filtered_scatter, counts
        return valid_mask, filtered_scatter

    def compute_12d_features(
        self,
        scatter_events: np.ndarray,
        scatter_ranges: List[float],
    ) -> np.ndarray:
        n_cells, n_channels = scatter_events.shape
        if n_channels != 6:
            raise ValueError(f"Expected 6 scatter channels, got {n_channels}")

        if n_cells < 1:
            raise ValueError("Insufficient usable events: cell count must be >= 1")

        if not np.isfinite(scatter_events).all():
            nan_count = int(np.isnan(scatter_events).sum())
            inf_count = int(np.isinf(scatter_events).sum())
            raise ValueError(
                f"Uncleaned scatter inputs passed directly to compute_12d_features contain non-finite values: "
                f"NaNs={nan_count}, Infs={inf_count}. Raw inputs must be filtered with "
                f"filter_hardware_artifacts before computing features."
            )

        pos_scatter = np.maximum(scatter_events, 1.0)

        log_scatter = np.log10(pos_scatter)


        features = np.zeros((n_cells, 12), dtype=np.float32)

        if self.use_rank_gauss:
            for c in range(6):
                ranks = stats.rankdata(pos_scatter[:, c], method="average")
                quantiles = (ranks - 0.5) / n_cells
                quantiles = np.clip(quantiles, 1e-6, 1.0 - 1e-6)
                z = special.erfinv(2.0 * quantiles - 1.0) * np.sqrt(2.0)
                features[:, c] = np.clip(z, -12.0, 12.0)
        else:
            for c in range(6):
                col_log = log_scatter[:, c]
                q25, med, q75 = np.percentile(col_log, [25, 50, 75])
                iqr = float(q75 - q25)
                scale = iqr if iqr >= 0.05 else 0.25
                z = (col_log - med) / scale
                features[:, c] = np.clip(z, -12.0, 12.0)


        features[:, 6] = log_scatter[:, 0] - log_scatter[:, 1]
        features[:, 7] = log_scatter[:, 3] - log_scatter[:, 4]
        features[:, 8] = log_scatter[:, 2] - log_scatter[:, 1]
        features[:, 9] = log_scatter[:, 3] - log_scatter[:, 0]

        r_fsc = float(scatter_ranges[0]) if scatter_ranges[0] > 0 else 262144.0
        r_ssc = float(scatter_ranges[3]) if scatter_ranges[3] > 0 else 262144.0
        features[:, 10] = log_scatter[:, 0] - np.log10(r_fsc)
        features[:, 11] = log_scatter[:, 3] - np.log10(r_ssc)

        if np.isnan(features).any() or np.isinf(features).any():
            nan_count = int(np.isnan(features).sum())
            inf_count = int(np.isinf(features).sum())
            raise ValueError(
                f"Feature extraction produced invalid numerical values: NaNs={nan_count}, Infs={inf_count}"
            )

        return features

    def fit_preprocessing_context(
        self,
        clean_scatter: np.ndarray,
        scatter_ranges: Optional[List[float]] = None,
        k_neighbors: int = 32,
        include_omega_feature: bool = False,
        normalization_method: str = "log10_robust_iqr",
    ) -> TubePreprocessingContext:
        if "arcsinh" in normalization_method.lower():
            raise ValueError(
                f"Unauthorized normalization method '{normalization_method}'. "
                "Canonical 18D scatter features strictly require log10 transformation followed "
                "by robust median/IQR normalization (R6)."
            )

        n_cells, n_channels = clean_scatter.shape
        if n_channels != 6:
            raise ValueError(f"Expected 6 scatter channels, got {n_channels}")

        if n_cells < 1:
            raise ValueError("Insufficient usable events: cell count must be >= 1")

        if not np.isfinite(clean_scatter).all():
            nan_count = int(np.isnan(clean_scatter).sum())
            inf_count = int(np.isinf(clean_scatter).sum())
            raise ValueError(
                f"Uncleaned scatter inputs passed directly to compute_18d_features contain non-finite values: "
                f"NaNs={nan_count}, Infs={inf_count}. Raw inputs must be filtered with "
                f"filter_hardware_artifacts before computing features."
            )

        if scatter_ranges is None:
            scatter_ranges = [262144.0] * 6

        pos_scatter = np.maximum(clean_scatter, 1.0)
        log_scatter = np.log10(pos_scatter)

        medians = np.zeros(6, dtype=np.float32)
        scales = np.zeros(6, dtype=np.float32)
        for c in range(6):
            col_log = log_scatter[:, c]
            q25, med, q75 = np.percentile(col_log, [25, 50, 75])
            iqr = float(q75 - q25)
            scale = iqr if iqr >= 0.05 else 0.25
            medians[c] = float(med)
            scales[c] = float(scale)

        x_h_fsc = log_scatter[:, 1]
        y_a_fsc = log_scatter[:, 0]
        med_h_fsc = float(medians[1])
        med_a_fsc = float(medians[0])
        diff_h_fsc = x_h_fsc - med_h_fsc
        diff_a_fsc = y_a_fsc - med_a_fsc
        var_h_fsc = np.sum(diff_h_fsc ** 2)
        alpha_fsc = float(np.sum(diff_h_fsc * diff_a_fsc) / var_h_fsc) if var_h_fsc > 1e-8 else 1.0
        beta_fsc = float(med_a_fsc - alpha_fsc * med_h_fsc)

        x_h_ssc = log_scatter[:, 4]
        y_a_ssc = log_scatter[:, 3]
        med_h_ssc = float(medians[4])
        med_a_ssc = float(medians[3])
        diff_h_ssc = x_h_ssc - med_h_ssc
        diff_a_ssc = y_a_ssc - med_a_ssc
        var_h_ssc = np.sum(diff_h_ssc ** 2)
        alpha_ssc = float(np.sum(diff_h_ssc * diff_a_ssc) / var_h_ssc) if var_h_ssc > 1e-8 else 1.0
        beta_ssc = float(med_a_ssc - alpha_ssc * med_h_ssc)

        w_median_fsc = float(np.median(pos_scatter[:, 2]))
        w_median_ssc = float(np.median(pos_scatter[:, 5]))

        sorted_fsc = np.sort(pos_scatter[:, 0]).astype(np.float32)
        sorted_ssc = np.sort(pos_scatter[:, 3]).astype(np.float32)

        z_fsc_a = np.clip((log_scatter[:, 0] - medians[0]) / scales[0], -12.0, 12.0)
        z_ssc_a = np.clip((log_scatter[:, 3] - medians[3]) / scales[3], -12.0, 12.0)
        coords_2d = np.column_stack([z_fsc_a, z_ssc_a]).astype(np.float32)

        k_eff = min(max(2, k_neighbors), n_cells)
        tree = cKDTree(coords_2d) if n_cells > 1 else None

        return TubePreprocessingContext(
            medians=medians,
            scales=scales,
            singlet_alpha_fsc=alpha_fsc,
            singlet_beta_fsc=beta_fsc,
            singlet_alpha_ssc=alpha_ssc,
            singlet_beta_ssc=beta_ssc,
            w_median_fsc=w_median_fsc,
            w_median_ssc=w_median_ssc,
            sorted_fsc=sorted_fsc,
            sorted_ssc=sorted_ssc,
            tree=tree,
            n_cells=n_cells,
            k_eff=k_eff,
            scatter_ranges=scatter_ranges,
            include_omega_feature=include_omega_feature,
        )

    build_preprocessing_context = fit_preprocessing_context
    extract_tube_preprocessing_context = fit_preprocessing_context

    def compute_18d_features_chunk(
        self,
        chunk_scatter: np.ndarray,
        context: TubePreprocessingContext,
        scatter_ranges: Optional[List[float]] = None,
        k_neighbors: Optional[int] = None,
        include_omega_feature: Optional[bool] = None,
    ) -> np.ndarray:
        n_chunk, n_channels = chunk_scatter.shape
        if n_channels != 6:
            raise ValueError(f"Expected 6 scatter channels, got {n_channels}")

        use_omega = context.include_omega_feature if include_omega_feature is None else include_omega_feature
        num_out = 19 if use_omega else 18

        if n_chunk < 1:
            return np.zeros((0, num_out), dtype=np.float32)

        if not np.isfinite(chunk_scatter).all():
            nan_count = int(np.isnan(chunk_scatter).sum())
            inf_count = int(np.isinf(chunk_scatter).sum())
            raise ValueError(
                f"Uncleaned scatter inputs passed directly to compute_18d_features contain non-finite values: "
                f"NaNs={nan_count}, Infs={inf_count}. Raw inputs must be filtered with "
                f"filter_hardware_artifacts before computing features."
            )

        pos_scatter = np.maximum(chunk_scatter, 1.0)
        log_scatter = np.log10(pos_scatter)

        features = np.zeros((n_chunk, num_out), dtype=np.float32)

        for c in range(6):
            z = (log_scatter[:, c] - context.medians[c]) / context.scales[c]
            features[:, c] = np.clip(z, -12.0, 12.0)

        features[:, 6] = log_scatter[:, 0] - (context.singlet_alpha_fsc * log_scatter[:, 1] + context.singlet_beta_fsc)
        features[:, 7] = log_scatter[:, 3] - (context.singlet_alpha_ssc * log_scatter[:, 4] + context.singlet_beta_ssc)

        features[:, 8] = np.log10(pos_scatter[:, 2] / (context.w_median_fsc + 1e-6))
        features[:, 9] = np.log10(pos_scatter[:, 5] / (context.w_median_ssc + 1e-6))

        features[:, 10] = log_scatter[:, 0] - log_scatter[:, 1]
        features[:, 11] = log_scatter[:, 3] - log_scatter[:, 4]
        features[:, 12] = log_scatter[:, 3] - log_scatter[:, 0]

        features[:, 13] = np.log10(pos_scatter[:, 3] / (np.power(pos_scatter[:, 0], 1.5) + 1e-6))

        features[:, 14] = np.log10(pos_scatter[:, 4] / (pos_scatter[:, 1] + 1e-6))

        left_fsc = np.searchsorted(context.sorted_fsc, pos_scatter[:, 0], side="left")
        right_fsc = np.searchsorted(context.sorted_fsc, pos_scatter[:, 0], side="right")
        features[:, 15] = (left_fsc + right_fsc) / (2.0 * context.n_cells)

        left_ssc = np.searchsorted(context.sorted_ssc, pos_scatter[:, 3], side="left")
        right_ssc = np.searchsorted(context.sorted_ssc, pos_scatter[:, 3], side="right")
        features[:, 16] = (left_ssc + right_ssc) / (2.0 * context.n_cells)

        if context.n_cells > 1 and context.tree is not None:
            chunk_coords = features[:, [0, 3]]
            k_eff = context.k_eff if k_neighbors is None else min(max(2, k_neighbors), context.n_cells)
            if n_chunk > 25000:
                mean_dist = np.empty(n_chunk, dtype=np.float32)
                q_block = 25000
                for q_start in range(0, n_chunk, q_block):
                    q_end = min(q_start + q_block, n_chunk)
                    d_block, _ = context.tree.query(chunk_coords[q_start:q_end], k=k_eff, workers=1)
                    if d_block.ndim > 1 and d_block.shape[1] > 1:
                        mean_dist[q_start:q_end] = np.mean(d_block[:, 1:], axis=1)
                    else:
                        mean_dist[q_start:q_end] = d_block.flatten()
            else:
                dists, _ = context.tree.query(chunk_coords, k=k_eff, workers=1)
                if dists.ndim > 1 and dists.shape[1] > 1:
                    mean_dist = np.mean(dists[:, 1:], axis=1)
                else:
                    mean_dist = dists.flatten()
            features[:, 17] = -np.log10(mean_dist + 1e-6)
        else:
            features[:, 17] = 0.0

        if use_omega:
            features[:, 18] = compute_width_height_contrast_omega(
                pos_scatter[:, 2], pos_scatter[:, 1], pos_scatter[:, 5], pos_scatter[:, 4]
            )

        if np.isnan(features).any() or np.isinf(features).any():
            nan_count = int(np.isnan(features).sum())
            inf_count = int(np.isinf(features).sum())
            raise ValueError(
                f"{num_out}-D chunk feature extraction produced invalid numerical values: NaNs={nan_count}, Infs={inf_count}"
            )

        return features

    def compute_18d_features(
        self,
        scatter_events: np.ndarray,
        scatter_ranges: Optional[List[float]] = None,
        k_neighbors: int = 32,
        include_omega_feature: bool = False,
        normalization_method: str = "log10_robust_iqr",
    ) -> np.ndarray:
        if "arcsinh" in normalization_method.lower():
            raise ValueError(
                f"Unauthorized normalization method '{normalization_method}'. "
                "Canonical 18D scatter features strictly require log10 transformation followed "
                "by robust median/IQR normalization (R6)."
            )

        n_cells, n_channels = scatter_events.shape
        if n_channels != 6:
            raise ValueError(f"Expected 6 scatter channels, got {n_channels}")

        if n_cells < 1:
            raise ValueError("Insufficient usable events: cell count must be >= 1")

        if not np.isfinite(scatter_events).all():
            nan_count = int(np.isnan(scatter_events).sum())
            inf_count = int(np.isinf(scatter_events).sum())
            raise ValueError(
                f"Uncleaned scatter inputs passed directly to compute_18d_features contain non-finite values: "
                f"NaNs={nan_count}, Infs={inf_count}. Raw inputs must be filtered with "
                f"filter_hardware_artifacts before computing features."
            )

        if not self.use_rank_gauss:
            context = self.fit_preprocessing_context(
                clean_scatter=scatter_events,
                scatter_ranges=scatter_ranges,
                k_neighbors=k_neighbors,
                include_omega_feature=include_omega_feature,
                normalization_method=normalization_method,
            )
            return self.compute_18d_features_chunk(
                chunk_scatter=scatter_events,
                context=context,
                scatter_ranges=scatter_ranges,
                k_neighbors=k_neighbors,
                include_omega_feature=include_omega_feature,
            )

        if scatter_ranges is None:
            scatter_ranges = [262144.0] * 6

        pos_scatter = np.maximum(scatter_events, 1.0)
        log_scatter = np.log10(pos_scatter)

        num_out = 19 if include_omega_feature else 18
        features = np.zeros((n_cells, num_out), dtype=np.float32)

        if self.use_rank_gauss:
            for c in range(6):
                ranks = stats.rankdata(pos_scatter[:, c], method="average")
                quantiles = (ranks - 0.5) / n_cells
                quantiles = np.clip(quantiles, 1e-6, 1.0 - 1e-6)
                z = special.erfinv(2.0 * quantiles - 1.0) * np.sqrt(2.0)
                features[:, c] = np.clip(z, -12.0, 12.0)
        else:
            for c in range(6):
                col_log = log_scatter[:, c]
                q25, med, q75 = np.percentile(col_log, [25, 50, 75])
                iqr = float(q75 - q25)
                scale = iqr if iqr >= 0.05 else 0.25
                z = (col_log - med) / scale
                features[:, c] = np.clip(z, -12.0, 12.0)

        for i, (col_a, col_h, out_idx) in enumerate([(0, 1, 6), (3, 4, 7)]):
            x_h = log_scatter[:, col_h]
            y_a = log_scatter[:, col_a]
            med_h = float(np.median(x_h))
            med_a = float(np.median(y_a))
            diff_h = x_h - med_h
            diff_a = y_a - med_a
            var_h = np.sum(diff_h ** 2)
            if var_h > 1e-8:
                alpha = float(np.sum(diff_h * diff_a) / var_h)
            else:
                alpha = 1.0
            beta = med_a - alpha * med_h
            residual = y_a - (alpha * x_h + beta)
            features[:, out_idx] = residual

        for i, (col_w, out_idx) in enumerate([(2, 8), (5, 9)]):
            med_w = float(np.median(pos_scatter[:, col_w]))
            features[:, out_idx] = np.log10(pos_scatter[:, col_w] / (med_w + 1e-6))

        features[:, 10] = log_scatter[:, 0] - log_scatter[:, 1]
        features[:, 11] = log_scatter[:, 3] - log_scatter[:, 4]
        features[:, 12] = log_scatter[:, 3] - log_scatter[:, 0]

        features[:, 13] = np.log10(pos_scatter[:, 3] / (np.power(pos_scatter[:, 0], 1.5) + 1e-6))

        features[:, 14] = np.log10(pos_scatter[:, 4] / (pos_scatter[:, 1] + 1e-6))

        for i, (col_idx, out_idx) in enumerate([(0, 15), (3, 16)]):
            ranks = stats.rankdata(pos_scatter[:, col_idx], method="average")
            features[:, out_idx] = (ranks - 0.5) / n_cells

        k_eff = min(max(2, k_neighbors), n_cells)
        coords = features[:, [0, 3]]
        if n_cells > 1:
            tree = cKDTree(coords)
            if n_cells > 50000:
                mean_dist = np.empty(n_cells, dtype=np.float32)
                q_block = 25000
                for q_start in range(0, n_cells, q_block):
                    q_end = min(q_start + q_block, n_cells)
                    d_block, _ = tree.query(coords[q_start:q_end], k=k_eff, workers=1)
                    if d_block.ndim > 1 and d_block.shape[1] > 1:
                        mean_dist[q_start:q_end] = np.mean(d_block[:, 1:], axis=1)
                    else:
                        mean_dist[q_start:q_end] = d_block.flatten()
            else:
                dists, _ = tree.query(coords, k=k_eff, workers=1)
                if dists.ndim > 1 and dists.shape[1] > 1:
                    mean_dist = np.mean(dists[:, 1:], axis=1)
                else:
                    mean_dist = dists.flatten()
            features[:, 17] = -np.log10(mean_dist + 1e-6)
        else:
            features[:, 17] = 0.0

        if include_omega_feature:
            features[:, 18] = compute_width_height_contrast_omega(
                pos_scatter[:, 2], pos_scatter[:, 1], pos_scatter[:, 5], pos_scatter[:, 4]
            )

        if np.isnan(features).any() or np.isinf(features).any():
            nan_count = int(np.isnan(features).sum())
            inf_count = int(np.isinf(features).sum())
            raise ValueError(
                f"{num_out}-D feature extraction produced invalid numerical values: NaNs={nan_count}, Infs={inf_count}"
            )

        return features


    def extract_file(
        self,
        file_path: Union[str, Path],
        allow_5ch: bool = False,
        allow_missing_scatter: bool = False,
        include_omega_feature: bool = False,
    ) -> Dict[str, Any]:
        raw_events, ch_names, ch_descs, ch_ranges, meta = self.parse_fcs(file_path)
        raw_scatter, scat_ranges = self.extract_canonical_scatter(
            raw_events, ch_names, ch_ranges, allow_5ch=allow_5ch, allow_missing_scatter=allow_missing_scatter
        )
        valid_mask, clean_scatter = self.filter_hardware_artifacts(
            raw_scatter, scat_ranges, allow_5ch=allow_5ch
        )
        feat_12d = self.compute_12d_features(clean_scatter, scat_ranges)
        feat_18d = self.compute_18d_features(
            clean_scatter, scat_ranges, include_omega_feature=include_omega_feature
        )

        valid_original_indices = np.flatnonzero(valid_mask)
        raw_file_hash = compute_full_file_sha256(Path(file_path))

        res = {
            "raw_events": raw_events,
            "channel_names": ch_names,
            "channel_descriptions": ch_descs,
            "channel_ranges": ch_ranges,
            "meta": meta,
            "valid_mask": valid_mask,
            "clean_scatter": clean_scatter,
            "features_12d": feat_12d,
            "features_18d": feat_18d,
            "scatter_ranges": scat_ranges,
            "original_event_indices": valid_original_indices,
            "raw_file_hash": raw_file_hash,
        }
        if include_omega_feature:
            res["features_19d"] = feat_18d
        return res

    def extract_with_coordinates(
        self,
        file_path: Union[str, Path],
        allow_5ch: bool = False,
        allow_missing_scatter: bool = False,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, str]:
        raw_events, ch_names, ch_desc, ch_ranges, meta = self.parse_fcs(file_path)
        raw_scatter, scat_ranges = self.extract_canonical_scatter(
            raw_events, ch_names, ch_ranges, allow_5ch=allow_5ch, allow_missing_scatter=allow_missing_scatter
        )
        valid_mask, clean_scatter = self.filter_hardware_artifacts(
            raw_scatter, scat_ranges, allow_5ch=allow_5ch
        )
        original_event_indices = np.flatnonzero(valid_mask).astype(np.int64)
        raw_file_hash = compute_full_file_sha256(Path(file_path))
        return clean_scatter, original_event_indices, valid_mask, raw_file_hash


def compute_18d_features(
    scatter_events: np.ndarray,
    scatter_ranges: Optional[List[float]] = None,
    k_neighbors: int = 32,
    use_rank_gauss: bool = False,
    include_omega_feature: bool = False,
) -> np.ndarray:
    extractor = FCSExtractor(use_rank_gauss=use_rank_gauss)
    return extractor.compute_18d_features(
        scatter_events=scatter_events,
        scatter_ranges=scatter_ranges,
        k_neighbors=k_neighbors,
        include_omega_feature=include_omega_feature,
    )


def fit_preprocessing_context(
    clean_scatter: np.ndarray,
    scatter_ranges: Optional[List[float]] = None,
    k_neighbors: int = 32,
    include_omega_feature: bool = False,
    normalization_method: str = "log10_robust_iqr",
) -> TubePreprocessingContext:
    extractor = FCSExtractor(normalization_method=normalization_method)
    return extractor.fit_preprocessing_context(
        clean_scatter=clean_scatter,
        scatter_ranges=scatter_ranges,
        k_neighbors=k_neighbors,
        include_omega_feature=include_omega_feature,
        normalization_method=normalization_method,
    )


def compute_18d_features_chunk(
    chunk_scatter: np.ndarray,
    context: TubePreprocessingContext,
    scatter_ranges: Optional[List[float]] = None,
    k_neighbors: Optional[int] = None,
    include_omega_feature: Optional[bool] = None,
) -> np.ndarray:
    extractor = FCSExtractor()
    return extractor.compute_18d_features_chunk(
        chunk_scatter=chunk_scatter,
        context=context,
        scatter_ranges=scatter_ranges,
        k_neighbors=k_neighbors,
        include_omega_feature=include_omega_feature,
    )


build_preprocessing_context = fit_preprocessing_context
extract_tube_preprocessing_context = fit_preprocessing_context


def compute_19d_features(
    scatter_events: np.ndarray,
    scatter_ranges: Optional[List[float]] = None,
    k_neighbors: int = 32,
    use_rank_gauss: bool = False,
) -> np.ndarray:
    extractor = FCSExtractor(use_rank_gauss=use_rank_gauss)
    return extractor.compute_18d_features(
        scatter_events=scatter_events,
        scatter_ranges=scatter_ranges,
        k_neighbors=k_neighbors,
        include_omega_feature=True,
    )


def reconstruct_event_coordinates_fail_closed(
    df: pd.DataFrame,
    fcs_file_path: Union[str, Path],
    tolerance: float = 1e-4,
) -> np.ndarray:
    from src.training.provenance import ProvenanceValidationError

    path = Path(fcs_file_path)
    if not path.exists():
        raise ProvenanceValidationError(f"FCS binary missing on disk: {path}")

    raw_hash = compute_full_file_sha256(path)
    df_hashes = set(df["raw_file_hash"].dropna().unique())
    if df_hashes and raw_hash not in df_hashes:
        raise ProvenanceValidationError(
            f"SHA-256 mismatch for {path.name}: file hash {raw_hash} not in DataFrame {df_hashes}"
        )

    extractor = FCSExtractor()
    clean_scatter, orig_indices, valid_mask, _ = extractor.extract_with_coordinates(path)

    if "event_id" in df.columns:
        ext_clean = df["event_id"].str.extract(r"_evt_(\d+)$")[0]
        if ext_clean.notna().all():
            clean_idx = ext_clean.astype(np.int64).to_numpy()
            if (clean_idx >= len(clean_scatter)).any() or (clean_idx < 0).any():
                raise ProvenanceValidationError(f"Invalid clean event index in event_id for {path.name}")
            fsc_diff = np.abs(df["fsc_a"].to_numpy() - clean_scatter[clean_idx, 0])
            if np.max(fsc_diff) > tolerance:
                raise ProvenanceValidationError(
                    f"Numerical divergence ({np.max(fsc_diff):.6f} > {tolerance}) between df and FCS binary for {path.name}"
                )
            return orig_indices[clean_idx]

    raise ProvenanceValidationError(
        f"Cannot reconstruct verified binary event coordinates for {path.name}: fail-closed"
    )


