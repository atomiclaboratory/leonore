from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from torch.utils.data import Dataset

from src.preprocessing.fcs_extractor import FEATURE_NAMES_18D
from src.preprocessing.marker_ontology import (
    K_MAX_V12,
    N_CANONICAL_V11,
    N_CANONICAL_V12,
    PAD_TOKEN_ID_V12,
)
from src.preprocessing.multiscale_normalizer import SingleTubeMultiScaleNormalizerV12
from src.preprocessing.leukocyte_normalizer import SingleTubeMultiScaleNormalizerR2
from src.preprocessing.flowjo_gating import uint32_to_scatter_mask

SCAT_INT16_SCALE: float = 2000.0
ARCSINH_INT16_SCALE: float = 1000.0

CANONICAL_9_LEGACY: Tuple[str, ...] = (
    "cd45",
    "viab",
    "cd3",
    "cd4",
    "cd8",
    "cd14",
    "cd19_20",
    "cd56",
    "hladr",
)


def map_cytometer_to_fluidics_group_v12(cytometer_str: str) -> int:
    s = (cytometer_str or "").lower()
    if any(k in s for k in ("attune", "acoustic")):
        return 1
    if any(k in s for k in ("cytek", "aurora", "northern lights", "id7000", "spectral")):
        return 3
    if any(k in s for k in ("beckman", "navios", "gallios", "cytoflex", "fc500", "fc 500")):
        return 2
    if any(k in s for k in ("lsr", "fortessa", "canto", "aria", "symphony", "facs", "bd ", "calibur", "celesta")):
        return 0
    return -1


def translate_v11_mid_to_v12(mid_legacy: int) -> int:
    m = int(mid_legacy)
    if m < 0 or m >= 64:
        return PAD_TOKEN_ID_V12
    if m < N_CANONICAL_V11:
        return m
    return N_CANONICAL_V12 + (m - N_CANONICAL_V11)


class V12StandaloneMmapDataset(Dataset):

    def __init__(
        self,
        mmap_dir: Path,
        context_cells: int = 2048,
        seed: int = 42,
        return_arcsinh: bool = False,
        exclude_blocked_accessions: bool = True,
    ):
        from src.data.accession_guardrail import filter_blocked_tube_df

        self.mmap_dir = Path(mmap_dir)
        self.context_cells = int(context_cells)
        self.rng = np.random.default_rng(seed)
        self.return_arcsinh = bool(return_arcsinh)

        raw_tube_df = pd.read_parquet(self.mmap_dir / "tube_index.parquet").reset_index(drop=True)
        # Preserve raw mmap cell count before filtering so start_cell offsets stay exact.
        self.total_cells = int(raw_tube_df["n_cells"].sum()) if len(raw_tube_df) > 0 else 0
        if exclude_blocked_accessions:
            self.tube_df, self.n_blocked_tubes = filter_blocked_tube_df(raw_tube_df)
            if self.n_blocked_tubes > 0:
                print(
                    f"  [Guardrail] Excluded {self.n_blocked_tubes} blocked non-human/non-leukocyte tube(s) from {self.mmap_dir.name}",
                    flush=True,
                )
        else:
            self.tube_df = raw_tube_df
            self.n_blocked_tubes = 0
        self.n_tubes = len(self.tube_df)

        self.scatter_mm = np.memmap(
            self.mmap_dir / "scatter_18d.mmap", dtype=np.int16, mode="r", shape=(self.total_cells, 18)
        )
        self.fl_arc_mm = np.memmap(
            self.mmap_dir / "fl_arcsinh_k48.mmap", dtype=np.int16, mode="r", shape=(self.total_cells, K_MAX_V12)
        )
        self.labels_mm = np.memmap(
            self.mmap_dir / "labels_7tier.mmap", dtype=np.int8, mode="r", shape=(self.total_cells, 7)
        )
        self.elig_mm = np.memmap(
            self.mmap_dir / "elig_u16.mmap", dtype=np.uint16, mode="r", shape=(self.total_cells,)
        )

        self.starts = self.tube_df["start_cell"].to_numpy(dtype=np.int64)
        self.counts = self.tube_df["n_cells"].to_numpy(dtype=np.int64)
        self.scat_u32 = self.tube_df["scatter_mask_u32"].to_numpy(dtype=np.uint32)
        self.spec_labels = self.tube_df["specimen_label"].to_numpy(dtype=np.int64)
        self.fluidics_groups = np.array(
            [map_cytometer_to_fluidics_group_v12(str(c)) for c in self.tube_df["cytometer"].tolist()],
            dtype=np.int64,
        )

        self.fl_ids_mat = np.full((self.n_tubes, K_MAX_V12), PAD_TOKEN_ID_V12, dtype=np.int64)
        for ti, js in enumerate(self.tube_df["fl_ids_json"].tolist()):
            arr = json.loads(js)
            k_take = min(len(arr), K_MAX_V12)
            if k_take > 0:
                self.fl_ids_mat[ti, :k_take] = np.asarray(arr[:k_take], dtype=np.int64)

    def __len__(self) -> int:
        return self.n_tubes

    def sample_tube(
        self,
        idx: int,
        target_n: Optional[int] = None,
        rng: Optional[np.random.Generator] = None,
    ) -> Dict[str, Any]:
        g_rng = rng if rng is not None else self.rng
        n_tgt = int(target_n or self.context_cells)

        st = int(self.starts[idx])
        nc = int(self.counts[idx])
        fl_ids_48 = self.fl_ids_mat[idx].copy()
        obs_mask = uint32_to_scatter_mask(int(self.scat_u32[idx]))

        if nc >= n_tgt:
            if nc <= n_tgt * 2:
                rel = g_rng.choice(nc, size=n_tgt, replace=False)
                rel.sort()
            else:
                rel = np.sort(g_rng.choice(nc, size=n_tgt, replace=False))
            abs_idx = st + rel
            scat = self.scatter_mm[abs_idx].astype(np.float32) / SCAT_INT16_SCALE
            arc_48 = self.fl_arc_mm[abs_idx].astype(np.float32) / ARCSINH_INT16_SCALE
            lab7 = self.labels_mm[abs_idx].astype(np.int64)
            eb = self.elig_mm[abs_idx].astype(np.uint16)
            valid_mask = np.ones(n_tgt, dtype=bool)
            n_v = n_tgt
        else:
            pad = n_tgt - nc
            sc_raw = self.scatter_mm[st : st + nc].astype(np.float32) / SCAT_INT16_SCALE
            ar_raw = self.fl_arc_mm[st : st + nc].astype(np.float32) / ARCSINH_INT16_SCALE
            lb_raw = self.labels_mm[st : st + nc].astype(np.int64)
            eb_raw = self.elig_mm[st : st + nc].astype(np.uint16)

            scat = np.pad(sc_raw, ((0, pad), (0, 0)))
            arc_48 = np.pad(ar_raw, ((0, pad), (0, 0)))
            lab7 = np.pad(lb_raw, ((0, pad), (0, 0)), constant_values=-1)
            eb = np.pad(eb_raw, (0, pad), constant_values=0)
            valid_mask = np.concatenate([np.ones(nc, dtype=bool), np.zeros(pad, dtype=bool)])
            n_v = nc

        k_act_pos = np.where(fl_ids_48 < PAD_TOKEN_ID_V12)[0]
        fl_4d = np.zeros((n_tgt, K_MAX_V12, 4), dtype=np.float32)
        if n_v > 0 and len(k_act_pos) > 0:
            k_hi = int(k_act_pos.max()) + 1
            fl_4d[:n_v, :k_hi, :] = SingleTubeMultiScaleNormalizerV12.normalize_panel_4d(
                arc_48[:n_v, :k_hi], fl_ids_48[:k_hi]
            )

        elig7 = np.stack([
            ((eb >> 2) & 1).astype(bool) & valid_mask,
            ((eb >> 3) & 1).astype(bool) & valid_mask,
            ((eb >> 4) & 1).astype(bool) & valid_mask,
            ((eb >> 5) & 1).astype(bool) & valid_mask,
            ((eb >> 6) & 1).astype(bool) & valid_mask,
            ((eb >> 7) & 1).astype(bool) & valid_mask,
            ((eb >> 9) & 1).astype(bool) & valid_mask,
        ], axis=1)
        is_gold = (((eb >> 8) & 1).astype(bool)) & valid_mask

        out: Dict[str, Any] = {
            "scatter_18d": scat,
            "scatter_obs_mask": obs_mask,
            "fl_vals": fl_4d,
            "fl_ids": fl_ids_48,
            "labels": lab7,
            "elig": elig7,
            "is_gold": is_gold,
            "attention_mask": valid_mask,
            "specimen_label": int(self.spec_labels[idx]),
            "fluidics_group": int(self.fluidics_groups[idx]),
            "study_id": str(self.tube_df.at[idx, "study_id"]),
            "donor_id": str(self.tube_df.at[idx, "donor_id"]),
        }
        if self.return_arcsinh:
            out["fl_arcsinh"] = arc_48
        return out

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        return self.sample_tube(idx)


V12UnifiedWholeTubeDataset = V12StandaloneMmapDataset


class V12R2CompositeMmapDataset(Dataset):

    def __init__(
        self,
        base_mmap_dir: Path,
        addon_mmap_dir: Optional[Path] = None,
        paired_unstained_npz: Optional[Path] = None,
        context_cells: int = 2048,
        seed: int = 42,
        return_arcsinh: bool = False,
        use_r2_norm: bool = True,
        addon_mmap_dirs: Optional[Sequence[Path]] = None,
        paired_unstained_npzs: Optional[Sequence[Path]] = None,
    ):
        self.base_ds = V12StandaloneMmapDataset(
            base_mmap_dir, context_cells=context_cells, seed=seed, return_arcsinh=True
        )
        all_addon_dirs: List[Path] = []
        if addon_mmap_dir is not None:
            all_addon_dirs.append(Path(addon_mmap_dir))
        if addon_mmap_dirs is not None:
            for d_p in addon_mmap_dirs:
                p_obj = Path(d_p)
                if p_obj not in all_addon_dirs:
                    all_addon_dirs.append(p_obj)

        self.addon_datasets: List[V12StandaloneMmapDataset] = []
        for idx_a, d_p in enumerate(all_addon_dirs):
            if (d_p / "tube_index.parquet").is_file():
                self.addon_datasets.append(
                    V12StandaloneMmapDataset(
                        d_p, context_cells=context_cells, seed=seed + 13 * (idx_a + 1), return_arcsinh=True
                    )
                )
        self.addon_ds: Optional[V12StandaloneMmapDataset] = self.addon_datasets[0] if self.addon_datasets else None
        self.context_cells = int(context_cells)
        self.rng = np.random.default_rng(seed)
        self.return_arcsinh = bool(return_arcsinh)
        self.use_r2_norm = bool(use_r2_norm)

        all_unst_npzs: List[Path] = []
        if paired_unstained_npz is not None:
            all_unst_npzs.append(Path(paired_unstained_npz))
        if paired_unstained_npzs is not None:
            for u_p in paired_unstained_npzs:
                u_obj = Path(u_p)
                if u_obj not in all_unst_npzs:
                    all_unst_npzs.append(u_obj)

        self.unstained_scatters: Dict[int, np.ndarray] = {}
        unst_offsets_by_shard: List[int] = []
        cur_unst_off = 0
        for u_p in all_unst_npzs:
            unst_offsets_by_shard.append(cur_unst_off)
            if u_p.is_file():
                npz = np.load(u_p)
                max_k = -1
                for k in npz.files:
                    if k.startswith("scat_"):
                        ki = int(k.split("_")[1])
                        self.unstained_scatters[cur_unst_off + ki] = npz[k]
                        if ki > max_k:
                            max_k = ki
                if max_k >= 0:
                    cur_unst_off += max_k + 1

        base_df = self.base_ds.tube_df.copy()
        base_df["is_addon"] = False
        if "is_spectral" not in base_df.columns:
            base_df["is_spectral"] = base_df["cytometer"].astype(str).str.lower().str.contains("aurora|cytek|spectral|id7000")
        if "paired_unstained_idx" not in base_df.columns:
            base_df["paired_unstained_idx"] = -1

        common_cols = list(base_df.columns)
        frames = [base_df[common_cols]]
        self._sub_datasets: List[V12StandaloneMmapDataset] = [self.base_ds] + self.addon_datasets
        self._shard_starts: List[int] = [0]
        running_n = len(self.base_ds)

        for a_i, a_ds in enumerate(self.addon_datasets):
            self._shard_starts.append(running_n)
            running_n += len(a_ds)
            add_df = a_ds.tube_df.copy()
            add_df["is_addon"] = True
            if "is_spectral" not in add_df.columns:
                add_df["is_spectral"] = add_df["cytometer"].astype(str).str.lower().str.contains("aurora|cytek|spectral|id7000")
            if "paired_unstained_idx" not in add_df.columns:
                add_df["paired_unstained_idx"] = -1
            elif a_i < len(unst_offsets_by_shard) and unst_offsets_by_shard[a_i] > 0:
                off = unst_offsets_by_shard[a_i]
                p_u = add_df["paired_unstained_idx"].to_numpy(dtype=np.int64)
                add_df["paired_unstained_idx"] = np.where(p_u >= 0, p_u + off, -1)
            for c in common_cols:
                if c not in add_df.columns:
                    add_df[c] = False if base_df[c].dtype == bool else (-1 if np.issubdtype(base_df[c].dtype, np.number) else "")
            frames.append(add_df[common_cols])

        self.tube_df = pd.concat(frames, ignore_index=True) if len(frames) > 1 else base_df.reset_index(drop=True)
        self.n_base = len(self.base_ds)
        self.n_tubes = len(self.tube_df)
        self.spec_labels = self.tube_df["specimen_label"].to_numpy(dtype=np.int64)
        self.fluidics_groups = np.array(
            [map_cytometer_to_fluidics_group_v12(str(c)) for c in self.tube_df["cytometer"].tolist()],
            dtype=np.int64,
        )
        self.is_spectral = self.tube_df["is_spectral"].to_numpy(dtype=bool)
        self.is_addon = self.tube_df["is_addon"].to_numpy(dtype=bool)
        self.paired_unstained_idx = self.tube_df["paired_unstained_idx"].to_numpy(dtype=np.int64)

    def __len__(self) -> int:
        return self.n_tubes

    def sample_paired_unstained_scatter(
        self,
        unstained_idx: int,
        target_n: int,
        rng: Optional[np.random.Generator] = None,
    ) -> Optional[np.ndarray]:
        arr_i16 = self.unstained_scatters.get(int(unstained_idx))
        if arr_i16 is None or len(arr_i16) < 32:
            return None
        g = rng if rng is not None else self.rng
        nc = len(arr_i16)
        sel = g.choice(nc, size=target_n, replace=(nc < target_n))
        return arr_i16[sel].astype(np.float32) / SCAT_INT16_SCALE

    def sample_tube(
        self,
        idx: int,
        target_n: Optional[int] = None,
        rng: Optional[np.random.Generator] = None,
        extra_distractor_fl: bool = False,
    ) -> Dict[str, Any]:
        g_rng = rng if rng is not None else self.rng
        n_tgt = int(target_n or self.context_cells)
        shard_i = len(self._shard_starts) - 1
        while shard_i > 0 and idx < self._shard_starts[shard_i]:
            shard_i -= 1
        sub_ds = self._sub_datasets[shard_i]
        sub_idx = idx - self._shard_starts[shard_i]

        st = int(sub_ds.starts[sub_idx])
        nc = int(sub_ds.counts[sub_idx])
        fl_ids_48 = sub_ds.fl_ids_mat[sub_idx].copy()
        obs_mask = uint32_to_scatter_mask(int(sub_ds.scat_u32[sub_idx]))
        is_spec = bool(self.is_spectral[idx])

        if nc >= n_tgt:
            rel = np.sort(g_rng.choice(nc, size=n_tgt, replace=False))
            abs_idx = st + rel
            scat = sub_ds.scatter_mm[abs_idx].astype(np.float32) / SCAT_INT16_SCALE
            arc_48 = sub_ds.fl_arc_mm[abs_idx].astype(np.float32) / ARCSINH_INT16_SCALE
            lab7 = sub_ds.labels_mm[abs_idx].astype(np.int64)
            eb = sub_ds.elig_mm[abs_idx].astype(np.uint16)
            valid_mask = np.ones(n_tgt, dtype=bool)
            n_v = n_tgt
        else:
            pad = n_tgt - nc
            sc_raw = sub_ds.scatter_mm[st : st + nc].astype(np.float32) / SCAT_INT16_SCALE
            ar_raw = sub_ds.fl_arc_mm[st : st + nc].astype(np.float32) / ARCSINH_INT16_SCALE
            lb_raw = sub_ds.labels_mm[st : st + nc].astype(np.int64)
            eb_raw = sub_ds.elig_mm[st : st + nc].astype(np.uint16)

            scat = np.pad(sc_raw, ((0, pad), (0, 0)))
            arc_48 = np.pad(ar_raw, ((0, pad), (0, 0)))
            lab7 = np.pad(lb_raw, ((0, pad), (0, 0)), constant_values=-1)
            eb = np.pad(eb_raw, (0, pad), constant_values=0)
            valid_mask = np.concatenate([np.ones(nc, dtype=bool), np.zeros(pad, dtype=bool)])
            n_v = nc

        k_act_pos = np.where(fl_ids_48 < PAD_TOKEN_ID_V12)[0]
        fl_5d = np.zeros((n_tgt, K_MAX_V12, 5), dtype=np.float32)
        if n_v > 0 and len(k_act_pos) > 0:
            k_hi = int(k_act_pos.max()) + 1
            if self.use_r2_norm:
                fl5_sub, m_leuk, _ = SingleTubeMultiScaleNormalizerR2.normalize_panel_5d_r2(
                    arc_48[:n_v, :k_hi],
                    fl_ids_48[:k_hi],
                    feat_18d=scat[:n_v],
                    is_spectral=is_spec,
                    use_leukocyte_core=True,
                )
                fl_5d[:n_v, :k_hi, :] = fl5_sub
                scat[:n_v] = SingleTubeMultiScaleNormalizerR2.restandardize_scatter_18d_on_mask_r2(
                    scat[:n_v], m_leuk
                )
            else:
                fl4_sub = SingleTubeMultiScaleNormalizerV12.normalize_panel_4d(
                    arc_48[:n_v, :k_hi], fl_ids_48[:k_hi]
                )
                fl_5d[:n_v, :k_hi, :4] = fl4_sub

        elig7 = np.stack([
            ((eb >> 2) & 1).astype(bool) & valid_mask,
            ((eb >> 3) & 1).astype(bool) & valid_mask,
            ((eb >> 4) & 1).astype(bool) & valid_mask,
            ((eb >> 5) & 1).astype(bool) & valid_mask,
            ((eb >> 6) & 1).astype(bool) & valid_mask,
            ((eb >> 7) & 1).astype(bool) & valid_mask,
            ((eb >> 9) & 1).astype(bool) & valid_mask,
        ], axis=1)
        is_gold = (((eb >> 8) & 1).astype(bool)) & valid_mask

        out: Dict[str, Any] = {
            "scatter_18d": scat,
            "scatter_obs_mask": obs_mask,
            "fl_vals": fl_5d,
            "fl_ids": fl_ids_48,
            "labels": lab7,
            "elig": elig7,
            "is_gold": is_gold,
            "attention_mask": valid_mask,
            "specimen_label": int(self.spec_labels[idx]),
            "fluidics_group": int(self.fluidics_groups[idx]),
            "is_spectral": is_spec,
            "paired_unstained_idx": int(self.paired_unstained_idx[idx]),
            "study_id": str(self.tube_df.at[idx, "study_id"]),
            "donor_id": str(self.tube_df.at[idx, "donor_id"]),
        }
        if self.return_arcsinh:
            out["fl_arcsinh"] = arc_48
        return out

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        return self.sample_tube(idx)


def parquet_to_v12_whole_tubes(parquet_path: Path, use_r2_norm: bool = False) -> List[Dict[str, Any]]:
    df = pd.read_parquet(parquet_path)
    group_cols = [c for c in ("study_id", "donor_id", "tube_id") if c in df.columns]
    if not group_cols:
        group_cols = ["file_name"] if "file_name" in df.columns else ["donor_id"]

    has_v12 = "v12_mid_0" in df.columns
    has_v11 = "v11_mid_0" in df.columns
    has_v10 = "v10_mid_0" in df.columns

    tubes: List[Dict[str, Any]] = []
    for _, g in df.groupby(group_cols, sort=False):
        n = len(g)
        if n < 8:
            continue
        scat = g[FEATURE_NAMES_18D].to_numpy(dtype=np.float32)
        np.nan_to_num(scat, copy=False, nan=0.0, posinf=12.0, neginf=-12.0)

        if "scatter_mask_u32" in g.columns and pd.notna(g["scatter_mask_u32"].iloc[0]):
            obs = uint32_to_scatter_mask(int(g["scatter_mask_u32"].iloc[0])).astype(np.float32)
        else:
            obs = np.ones(18, dtype=np.float32)

        fl_ids_vec: Optional[np.ndarray] = None
        fl_vals_4d: Optional[np.ndarray] = None

        def _norm_fl(arc_mat: np.ndarray, fids_v: np.ndarray, anc_mask: Optional[List[bool]] = None) -> np.ndarray:
            if use_r2_norm:
                is_sp = False
                if "cytometer" in g.columns and pd.notna(g["cytometer"].iloc[0]):
                    is_sp = map_cytometer_to_fluidics_group_v12(str(g["cytometer"].iloc[0])) == 3
                fl5, m_lk, _ = SingleTubeMultiScaleNormalizerR2.normalize_panel_5d_r2(
                    arc_mat,
                    fids_v,
                    feat_18d=scat,
                    is_spectral=is_sp,
                    already_anchor_norm_mask=anc_mask,
                    use_leukocyte_core=True,
                )
                return fl5
            return SingleTubeMultiScaleNormalizerV12.normalize_panel_4d(
                arc_mat, fids_v, already_anchor_norm_mask=anc_mask
            )

        if has_v12 and pd.notna(g["v12_mid_0"].iloc[0]):
            k_cols = [j for j in range(K_MAX_V12) if f"v12_mid_{j}" in g.columns and pd.notna(g[f"v12_mid_{j}"].iloc[0])]
            kept = [j for j in k_cols if 0 <= int(g[f"v12_mid_{j}"].iloc[0]) < PAD_TOKEN_ID_V12]
            if kept:
                fl_ids_vec = np.array([int(g[f"v12_mid_{j}"].iloc[0]) for j in kept], dtype=np.int64)
                arc_m = np.stack([np.nan_to_num(g[f"v12_fl_arc_{j}"].to_numpy(dtype=np.float32), nan=0.0) for j in kept], axis=1)
                fl_vals_4d = _norm_fl(arc_m, fl_ids_vec)
        elif has_v11 and pd.notna(g["v11_mid_0"].iloc[0]):
            k_cols = [j for j in range(24) if f"v11_mid_{j}" in g.columns and pd.notna(g[f"v11_mid_{j}"].iloc[0])]
            kept = [j for j in k_cols if 0 <= int(g[f"v11_mid_{j}"].iloc[0]) < 64]
            if kept:
                fl_ids_vec = np.array([translate_v11_mid_to_v12(int(g[f"v11_mid_{j}"].iloc[0])) for j in kept], dtype=np.int64)
                arc_m = np.stack([np.nan_to_num(g[f"v11_fl_arc_{j}"].to_numpy(dtype=np.float32), nan=0.0) for j in kept], axis=1)
                fl_vals_4d = _norm_fl(arc_m, fl_ids_vec)
        elif has_v10 and pd.notna(g["v10_mid_0"].iloc[0]):
            k_cols = [j for j in range(24) if f"v10_mid_{j}" in g.columns and pd.notna(g[f"v10_mid_{j}"].iloc[0])]
            kept = [j for j in k_cols if 0 <= int(g[f"v10_mid_{j}"].iloc[0]) < 64]
            if kept:
                fl_ids_vec = np.array([translate_v11_mid_to_v12(int(g[f"v10_mid_{j}"].iloc[0])) for j in kept], dtype=np.int64)
                cols_l, anc_f = [], []
                for j in kept:
                    mid0 = int(g[f"v10_mid_{j}"].iloc[0])
                    if 0 <= mid0 < len(CANONICAL_9_LEGACY) and f"fl_{CANONICAL_9_LEGACY[mid0]}" in g.columns and bool(g[f"fl_{CANONICAL_9_LEGACY[mid0]}"].notna().any()):
                        cols_l.append(np.nan_to_num(g[f"fl_{CANONICAL_9_LEGACY[mid0]}"].to_numpy(dtype=np.float32), nan=0.0))
                        anc_f.append(False)
                    else:
                        cols_l.append(np.nan_to_num(g[f"v10_fl_norm_{j}"].to_numpy(dtype=np.float32), nan=0.0))
                        anc_f.append(True)
                fl_vals_4d = _norm_fl(np.stack(cols_l, axis=1), fl_ids_vec, anc_mask=anc_f)
        else:
            ids_l, arc_l = [], []
            for m_i, m_name in enumerate(CANONICAL_9_LEGACY):
                fl_c = f"fl_{m_name}"
                av_c = f"marker_avail_{m_name}"
                if fl_c in g.columns and (bool(g[av_c].any()) if av_c in g.columns else bool(g[fl_c].notna().any())):
                    ids_l.append(m_i)
                    arc_l.append(np.nan_to_num(g[fl_c].to_numpy(dtype=np.float32), nan=0.0))
            if ids_l:
                fl_ids_vec = np.array(ids_l, dtype=np.int64)
                fl_vals_4d = _norm_fl(np.stack(arc_l, axis=1), fl_ids_vec)

        def _lbl(col_candidates: Sequence[str], elig_col: Optional[str] = None) -> np.ndarray:
            for cc in col_candidates:
                if cc in g.columns:
                    arr = np.nan_to_num(g[cc].to_numpy(dtype=np.float64), nan=-1.0).astype(np.int64)
                    if elig_col and elig_col in g.columns:
                        el_b = np.array([True if pd.isna(x) else bool(x) for x in g[elig_col].tolist()], dtype=bool)
                        arr = np.where(el_b, arr, -1)
                    return arr
            return np.full(n, -1, dtype=np.int64)

        labels = {
            "tier1": _lbl(("tier1_label", "tier1"), "eligible_tier1_qc"),
            "tier2": _lbl(("tier2_label", "tier2"), "eligible_tier2_lineage"),
            "tier2_5part": _lbl(("tier2_5part_label", "tier2_5part"), "eligible_tier2_5part"),
            "tier3_merged": _lbl(("tier3_merged_t", "tier3_merged_label", "tier3_merged"), "eligible_tier3_merged"),
            "tier3": _lbl(("tier3_label", "tier3"), "eligible_tier3_fine"),
            "tier4_extended": _lbl(("tier4_extended_label", "tier4_extended"), "eligible_tier4_extended"),
            "tier5_granular": _lbl(("tier5_granular_label", "tier5_granular"), "eligible_tier5_granular"),
        }
        sp_lbl = int(g["specimen_label"].iloc[0]) if "specimen_label" in g.columns and pd.notna(g["specimen_label"].iloc[0]) else -1

        tubes.append({
            "study_id": str(g["study_id"].iloc[0]) if "study_id" in g.columns else "study",
            "donor_id": str(g["donor_id"].iloc[0]) if "donor_id" in g.columns else "donor",
            "tube_id": str(g["tube_id"].iloc[0]) if "tube_id" in g.columns else "tube",
            "n_cells": n,
            "scatter_18d": scat,
            "scatter_obs_mask": obs,
            "fl_vals": fl_vals_4d,
            "fl_ids": fl_ids_vec,
            "labels": labels,
            "specimen_label": sp_lbl,
        })
    return tubes
