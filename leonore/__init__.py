from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

try:
    import fcsparser
except Exception:
    fcsparser = None
import numpy as np
import pandas as pd
from scipy import stats
from scipy.spatial import cKDTree
import torch

from leonore._runtime import (
    CONFORMAL_CONTRACT_VERSION_V12,
    K_MAX_V12,
    LeonoreV12,
    LeonoreV12R2,
    MultiTierBalancedTemperatureScalerV12,
    N_CANONICAL_V12,
    NORMALIZATION_CONTRACT_VERSION_R2,
    NUM_V12_EXPERTS,
    ONTOLOGY_SCHEMA_VERSION_V12,
    SingleTubeMultiScaleNormalizerR2,
    TIER2_5PART_NAMES,
    TIER3_FINE_NAMES,
    TIER4_EXTENDED_NAMES,
    apply_spillover_compensation,
    infer_scatter_obs_mask_from_18d,
    predict_conformal_sets,
    resolve_v12_marker,
    route_panel_to_expert_id_v12,
    sha256_file,
)

from leonore._vault import (
    DEFAULT_VAULT_SERVER_URL,
    VAULT_V1_MAGIC,
    VAULT_V2_MAGIC,
    decrypt_vault_v1_with_key,
    decrypt_vault_v2_with_dek,
    request_and_unwrap_vault_lease,
    resolve_vault_credentials,
)

__version__ = "12.3.0-r3"

TIER2_LABELS: Dict[int, str] = {
    0: "Lymphocyte",
    1: "Monocyte",
    2: "Granulocyte",
}

def _coerce_label_map(names: Union[Dict[int, str], Tuple[str, ...], List[str]]) -> Dict[int, str]:
    if isinstance(names, dict):
        return {int(k): str(v) for k, v in names.items()}
    return {int(i): str(v) for i, v in enumerate(names)}


TIER3_LABELS: Dict[int, str] = _coerce_label_map(TIER3_FINE_NAMES)
TIER4_LABELS: Dict[int, str] = _coerce_label_map(TIER4_EXTENDED_NAMES)

TIER_LABELS_BY_HEAD: Dict[str, Dict[int, str]] = {
    "tier2": TIER2_LABELS,
    "tier2_5part": _coerce_label_map(TIER2_5PART_NAMES),
    "tier3": TIER3_LABELS,
    "tier4_extended": TIER4_LABELS,
}

LINEAGE_CODE_NAMES: Dict[int, str] = {
    0: "Artifact / Excluded",
    1: "CD4+ T / Pan-T Cell",
    2: "CD8+ T Cell",
    3: "B Cell",
    4: "NK Cell",
    5: "Monocyte",
    6: "Granulocyte",
}

_SCATTER_ALIASES: Dict[str, Tuple[str, ...]] = {
    "FSC-A": ("fsc-a", "fsca", "fsc_a", "forward scatter", "fsc"),
    "FSC-H": ("fsc-h", "fsch", "fsc_h"),
    "FSC-W": ("fsc-w", "fscw", "fsc_w"),
    "SSC-A": ("ssc-a", "ssca", "ssc_a", "side scatter", "ssc"),
    "SSC-H": ("ssc-h", "ssch", "ssc_h"),
    "SSC-W": ("ssc-w", "sscw", "ssc_w"),
}

_WHOLE_BLOOD_CONF_THRESHOLD = 0.80


def _detect_spectral_hint(meta: Dict[str, Any]) -> bool:
    cyt = str(meta.get("$CYT", "") or "").lower()
    if any(tok in cyt for tok in ("aurora", "northern lights", "id7000", "cytek", "bigfoot", "spectral")):
        return True
    try:
        n_par = int(meta.get("$PAR", 0))
    except Exception:
        n_par = 0
    for idx in range(1, n_par + 1):
        try:
            if float(meta.get(f"$P{idx}R", 0) or 0) > 1_000_000.0:
                return True
        except Exception:
            continue
    return False


def compute_scatter_features(scatter_6ch: np.ndarray, k_neighbors: int = 32) -> np.ndarray:
    n_cells = len(scatter_6ch)
    pos_scatter = np.maximum(scatter_6ch, 1.0).astype(np.float64)
    log_scatter = np.log10(pos_scatter)
    features = np.zeros((n_cells, 18), dtype=np.float32)

    for c in range(6):
        col_log = log_scatter[:, c]
        q25, med, q75 = np.percentile(col_log, [25, 50, 75])
        iqr = float(q75 - q25)
        scale = iqr if iqr >= 0.05 else 0.25
        features[:, c] = np.clip((col_log - med) / scale, -12.0, 12.0)

    for col_a, col_h, out_idx in [(0, 1, 6), (3, 4, 7)]:
        x_h, y_a = log_scatter[:, col_h], log_scatter[:, col_a]
        med_h, med_a = float(np.median(x_h)), float(np.median(y_a))
        dh, da = x_h - med_h, y_a - med_a
        var_h = float(np.sum(dh ** 2))
        slope = float(np.sum(dh * da) / var_h) if var_h > 1e-8 else 1.0
        features[:, out_idx] = (y_a - (slope * x_h + (med_a - slope * med_h))).astype(np.float32)

    for col_w, out_idx in [(2, 8), (5, 9)]:
        med_w = float(np.median(pos_scatter[:, col_w]))
        features[:, out_idx] = np.log10(pos_scatter[:, col_w] / (med_w + 1e-6)).astype(np.float32)

    features[:, 10] = (log_scatter[:, 0] - log_scatter[:, 1]).astype(np.float32)
    features[:, 11] = (log_scatter[:, 3] - log_scatter[:, 4]).astype(np.float32)
    features[:, 12] = (log_scatter[:, 3] - log_scatter[:, 0]).astype(np.float32)
    features[:, 13] = np.log10(pos_scatter[:, 3] / (np.power(pos_scatter[:, 0], 1.5) + 1e-6)).astype(np.float32)
    features[:, 14] = np.log10(pos_scatter[:, 4] / (pos_scatter[:, 1] + 1e-6)).astype(np.float32)

    for col_idx, out_idx in [(0, 15), (3, 16)]:
        ranks = stats.rankdata(pos_scatter[:, col_idx], method="average")
        features[:, out_idx] = ((ranks - 0.5) / n_cells).astype(np.float32)

    if n_cells > 1:
        k_eff = min(max(2, k_neighbors), n_cells)
        coords = features[:, [0, 3]].astype(np.float64)
        tree = cKDTree(coords)
        dists, _ = tree.query(coords, k=k_eff, workers=1)
        mean_dist = np.mean(dists[:, 1:], axis=1) if (dists.ndim > 1 and dists.shape[1] > 1) else dists.flatten()
        features[:, 17] = -np.log10(mean_dist + 1e-6).astype(np.float32)

    return features


def _load_fcs_table(fcs_path: Union[str, Path]) -> Tuple[Dict[str, Any], pd.DataFrame]:
    if fcsparser is not None:
        return fcsparser.parse(str(fcs_path), channel_naming="$PnN")
    from src.preprocessing.fcs_extractor import FCSExtractor
    ev, ch_n, ch_d, _ch_r, meta = FCSExtractor().parse_fcs(Path(fcs_path))
    meta_out = dict(meta)
    for idx, (pn, ps) in enumerate(zip(ch_n, ch_d), start=1):
        meta_out.setdefault(f"$P{idx}N", str(pn))
        if ps:
            meta_out.setdefault(f"$P{idx}S", str(ps))
    meta_out.setdefault("$PAR", str(len(ch_n)))
    return meta_out, pd.DataFrame(ev, columns=list(ch_n))


def _parse_fcs_channels(
    fcs_path: Union[str, Path],
    max_events: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray], Optional[np.ndarray], List[str]]:
    meta, df_pnn = _load_fcs_table(fcs_path)
    if max_events is not None and len(df_pnn) > max_events:
        df_pnn = df_pnn.iloc[:max_events].reset_index(drop=True)

    pnn_cols = list(df_pnn.columns)
    ev_raw = df_pnn.to_numpy(dtype=np.float32, copy=False)
    ev_comp, comp_applied = apply_spillover_compensation(ev_raw, meta, channel_names=pnn_cols)
    if comp_applied:
        df_pnn = pd.DataFrame(ev_comp, columns=pnn_cols)

    is_spectral = _detect_spectral_hint(meta)
    n_params = int(meta.get("$PAR", len(pnn_cols)))
    pns_map: Dict[str, str] = {}
    for idx in range(1, n_params + 1):
        n_val = str(meta.get(f"$P{idx}N", "")).strip()
        s_val = str(meta.get(f"$P{idx}S", "")).strip()
        if n_val:
            pns_map[n_val] = s_val

    lower_to_col = {c.strip().lower(): c for c in pnn_cols}
    scat_cols: Dict[str, Optional[str]] = {}
    used_cols: set[str] = set()
    for canon, aliases in _SCATTER_ALIASES.items():
        found = None
        for al in aliases:
            if al in lower_to_col:
                found = lower_to_col[al]
                break
        scat_cols[canon] = found
        if found:
            used_cols.add(found)

    if not scat_cols["FSC-A"] or not scat_cols["SSC-A"]:
        raise ValueError(f"FCS file '{fcs_path}' must contain at least FSC-A and SSC-A scatter channels.")

    fsc_a = df_pnn[scat_cols["FSC-A"]].to_numpy(dtype=np.float32)
    ssc_a = df_pnn[scat_cols["SSC-A"]].to_numpy(dtype=np.float32)
    fsc_h = df_pnn[scat_cols["FSC-H"]].to_numpy(dtype=np.float32) if scat_cols["FSC-H"] else fsc_a.copy()
    fsc_w = df_pnn[scat_cols["FSC-W"]].to_numpy(dtype=np.float32) if scat_cols["FSC-W"] else np.ones_like(fsc_a) * 65000.0
    ssc_h = df_pnn[scat_cols["SSC-H"]].to_numpy(dtype=np.float32) if scat_cols["SSC-H"] else ssc_a.copy()
    ssc_w = df_pnn[scat_cols["SSC-W"]].to_numpy(dtype=np.float32) if scat_cols["SSC-W"] else np.ones_like(ssc_a) * 65000.0

    raw_6 = np.column_stack([fsc_a, fsc_h, fsc_w, ssc_a, ssc_h, ssc_w])
    valid_mask = np.all(np.isfinite(raw_6), axis=1) & (fsc_a > 0) & (ssc_a > 0)
    clean_6 = raw_6[valid_mask]
    feat_18d = compute_scatter_features(clean_6)
    obs_18 = infer_scatter_obs_mask_from_18d(feat_18d)
    if not scat_cols["FSC-H"]:
        obs_18[[1, 6, 10, 14]] = 0.0
    if not scat_cols["FSC-W"]:
        obs_18[[2, 8]] = 0.0
    if not scat_cols["SSC-H"]:
        obs_18[[4, 7, 11, 14]] = 0.0
    if not scat_cols["SSC-W"]:
        obs_18[[5, 9]] = 0.0

    raw_candidates: List[Tuple[int, str, np.ndarray]] = []
    seen_mids: set[int] = set()

    for col in pnn_cols:
        if col in used_cols or col.startswith("SSC_LeoCore_") or col.lower() in ("time", "event_id"):
            continue
        stain = pns_map.get(col, "")
        resolved = resolve_v12_marker(pnn=col, pns=stain, allow_open_vocab_hash=False)
        if resolved is None and stain:
            resolved = resolve_v12_marker(pnn="", pns=stain, allow_open_vocab_hash=True)
        if resolved is None:
            continue
        mid, canon_key = resolved
        if mid in seen_mids:
            continue
        seen_mids.add(mid)
        vec = df_pnn[col].to_numpy(dtype=np.float32)[valid_mask]
        raw_candidates.append((mid, canon_key, vec))

    raw_candidates.sort(key=lambda t: (0 if t[0] < N_CANONICAL_V12 else 1, t[0]))
    raw_candidates = raw_candidates[:K_MAX_V12]

    eff_spectral = is_spectral or (len(raw_candidates) >= 22)
    if not eff_spectral:
        for _m, _ck, r_arr in raw_candidates:
            fin_r = np.isfinite(r_arr)
            if np.any(fin_r) and float(np.percentile(r_arr[fin_r], 99.5)) > 300_000.0:
                eff_spectral = True
                break

    cd45_asinh = None
    viab_asinh = None
    for mid, _ck, vec in raw_candidates:
        if mid == 0 and cd45_asinh is None:
            a45, ok45, _, _ = SingleTubeMultiScaleNormalizerR2.to_arcsinh_with_cofactor(
                vec, 0, is_spectral_hint=eff_spectral
            )
            if ok45:
                cd45_asinh = a45
        elif mid == 1 and viab_asinh is None:
            av, okv, _, _ = SingleTubeMultiScaleNormalizerR2.to_arcsinh_with_cofactor(
                vec, 1, is_spectral_hint=eff_spectral
            )
            if okv:
                viab_asinh = av

    leuk_mask, _ = SingleTubeMultiScaleNormalizerR2.compute_leukocyte_core_mask_v12(
        feat_18d,
        valid_scatter_mask=np.ones(len(feat_18d), dtype=bool),
        cd45_arcsinh=cd45_asinh,
        viab_arcsinh=viab_asinh,
    )
    feat_18d = SingleTubeMultiScaleNormalizerR2.restandardize_scatter_18d_on_mask_r2(feat_18d, leuk_mask)

    fl_cols: List[np.ndarray] = []
    fl_mids: List[int] = []
    detected_markers: List[str] = []
    for mid, canon_key, vec in raw_candidates:
        u5, ok, _ = SingleTubeMultiScaleNormalizerR2.normalize_raw_or_arcsinh_5d_with_meta(
            vec,
            mid,
            ref_mask=leuk_mask,
            is_spectral_hint=eff_spectral,
            adaptive_prevalence=True,
        )
        if ok:
            fl_cols.append(u5)
            fl_mids.append(mid)
            detected_markers.append(canon_key.upper())

    event_ids = np.flatnonzero(valid_mask).astype(np.int64)
    if fl_cols:
        fl_5d = np.stack(fl_cols, axis=1).astype(np.float32)
        fl_id_arr = np.array([fl_mids], dtype=np.int64)
    else:
        fl_5d, fl_id_arr = None, None

    return event_ids, feat_18d, obs_18, fl_5d, fl_id_arr, detected_markers


def extract_fcs_tensors(
    fcs_path: Union[str, Path],
    device: Union[str, torch.device] = "cpu",
    max_events: Optional[int] = None,
) -> Dict[str, Optional[torch.Tensor]]:
    dev = torch.device(device)
    _, feat_18d, obs_18, fl_4d, fl_ids, _ = _parse_fcs_channels(fcs_path, max_events=max_events)
    return {
        "scatter_18d": torch.from_numpy(feat_18d).to(dev).unsqueeze(0),
        "fl_vals": torch.from_numpy(fl_4d).to(dev).unsqueeze(0) if fl_4d is not None else None,
        "fl_ids": torch.from_numpy(fl_ids).to(dev) if fl_ids is not None else None,
        "scatter_obs_mask": torch.from_numpy(obs_18).to(dev).unsqueeze(0),
    }


def read_annotated_fcs(fcs_path: Union[str, Path]) -> pd.DataFrame:
    _, df = _load_fcs_table(fcs_path)
    if "SSC_LeoCore_Lineage_ID" in df.columns:
        raw_lin = df["SSC_LeoCore_Lineage_ID"].to_numpy(dtype=np.float64)
        lin_step = 40000.0
        pos_vals = raw_lin[raw_lin > 1000.0]
        if len(pos_vals) > 0:
            rem40 = float(np.median(np.abs((pos_vals / 40000.0) - np.rint(pos_vals / 40000.0))))
            rem44 = float(np.median(np.abs((pos_vals / 44000.0) - np.rint(pos_vals / 44000.0))))
            if rem44 < 0.02 and rem40 > 0.05:
                lin_step = 44000.0
        codes = np.rint(raw_lin / lin_step).astype(int)
        df["LeoCore_Lineage_Code"] = codes
        df["LeoCore_Cell_Type"] = pd.Series(codes, index=df.index).map(LINEAGE_CODE_NAMES)
    if "SSC_LeoCore_Conformal_Clean" in df.columns:
        df["LeoCore_Core_Singlet"] = np.isclose(df["SSC_LeoCore_Conformal_Clean"], 60000.0, atol=5000.0)
    if "SSC_LeoCore_Confidence_Pct" in df.columns:
        df["LeoCore_Confidence_Pct"] = np.round(df["SSC_LeoCore_Confidence_Pct"] / 2500.0, 2)
    if "SSC_LeoCore_Conformal_Set_Size" in df.columns:
        df["LeoCore_Set_Size"] = np.rint(df["SSC_LeoCore_Conformal_Set_Size"] / 40000.0).astype(int)
    return df


def _pick_first_existing(base: Path, candidates: Tuple[str, ...]) -> Path:
    for name in candidates:
        p = base / name
        if p.is_file():
            return p
    return base / candidates[0]


def _resolve_v12_artifact_paths(model_dir: Optional[Union[str, Path]]) -> Tuple[Path, Path, Path, Optional[Path]]:
    repo_root = Path(__file__).resolve().parents[1]
    ckpt_names = ("model.pt", "leonore_v12_unified.pt", "model.pt", "leonore_v12_unified_best.pt")
    temp_names = ("temperature.pt", "temperature_v12.pt", "temperature.pt", "temperature_v12_r1.pt")
    cut_names = ("conformal_cutoffs.json", "conformal_rr_lac_v12.json", "conformal_cutoffs.json", "conformal_cutoffs_v12_r1.json")
    bundle_names = ("bundle_manifest.json", "release_bundle.json", "leonore_v12_bundle.json")

    if model_dir is not None:
        base = Path(model_dir).expanduser()
        if (base / "leonore_v12" / "leonore_v12_unified.pt").is_file():
            base = base / "leonore_v12"
        ckpt = _pick_first_existing(base, ckpt_names)
        temp = _pick_first_existing(base, temp_names)
        cut = _pick_first_existing(base, cut_names)
        bundle = _pick_first_existing(base, bundle_names)
        return ckpt, temp, cut, (bundle if bundle.is_file() else None)

    default_ckpt_dir = repo_root / "artifacts" / "checkpoints"
    ckpt = _pick_first_existing(default_ckpt_dir, ckpt_names)
    if ckpt.is_file():
        temp = _pick_first_existing(default_ckpt_dir, temp_names)
        cut = _pick_first_existing(default_ckpt_dir, cut_names)
        bundle = _pick_first_existing(default_ckpt_dir, bundle_names)
        return ckpt, temp, cut, (bundle if bundle.is_file() else None)

    return (
        default_ckpt_dir / "model.pt",
        default_ckpt_dir / "temperature.pt",
        default_ckpt_dir / "conformal_cutoffs.json",
        None,
    )


class LeonoreModel:
    """Local inference wrapper for the Leonore single-cell flow cytometry foundation model."""

    def __init__(
        self,
        model_dir: Optional[Union[str, Path]] = None,
        device: Optional[Union[str, torch.device]] = None,
        verify_hashes: bool = True,
        vault_path: Optional[Union[str, Path]] = None,
        api_key: Optional[str] = None,
        enc_key: Optional[str] = None,
        server_url: str = DEFAULT_VAULT_SERVER_URL,
    ):
        self.device = torch.device(device) if device is not None else torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.vault_lease_metadata: Dict[str, Any] = {}

        resolved_vault: Optional[Path] = None
        if vault_path is not None:
            resolved_vault = Path(vault_path).expanduser()
        elif model_dir is not None and str(model_dir).lower().endswith(".leoenc"):
            resolved_vault = Path(model_dir).expanduser()
            model_dir = resolved_vault.parent
        elif model_dir is not None:
            cand_dir = Path(model_dir).expanduser()
            if cand_dir.is_dir() and not (cand_dir / "model.pt").is_file() and not (cand_dir / "leonore_v12_unified.pt").is_file():
                for v_name in ("leonore.leoenc", "leonore_v12.leoenc", "leonore_v12_unified.leoenc", "leonore_unified.leoenc"):
                    if (cand_dir / v_name).is_file():
                        resolved_vault = cand_dir / v_name
                        break

        bundle_meta: Dict[str, Any] = {}
        temp_sd: Any = None
        cutoffs_obj: Optional[Dict[str, Any]] = None

        if resolved_vault is not None:
            if not resolved_vault.is_file():
                raise FileNotFoundError(f"Missing encrypted Leonore model vault: {resolved_vault}")
            resolved_api, resolved_enc = resolve_vault_credentials(api_key=api_key, enc_key=enc_key)
            raw_vault = resolved_vault.read_bytes()
            if raw_vault.startswith(VAULT_V2_MAGIC):
                lease = request_and_unwrap_vault_lease(
                    server_url=server_url,
                    api_key=resolved_api,
                    enc_key=resolved_enc,
                    model_version=f"leonore-{__version__}",
                )
                model_dek = lease.pop("model_dek")
                try:
                    decrypted_bytes = decrypt_vault_v2_with_dek(raw_vault, model_dek)
                finally:
                    del model_dek
                self.vault_lease_metadata = {
                    "vault_format": "LEOCORV2",
                    "lease_id": lease.get("lease_id"),
                    "email": lease.get("email"),
                    "expires_at_utc": lease.get("expires_at_utc"),
                    "model_version": lease.get("model_version"),
                }
            elif raw_vault.startswith(VAULT_V1_MAGIC):
                if not resolved_enc:
                    raise PermissionError(
                        "Encrypted .leoenc vault requires your personal ENC key (pass enc_key=... or set LEONORE_ENC_KEY)."
                    )
                decrypted_bytes = decrypt_vault_v1_with_key(raw_vault, resolved_enc)
                self.vault_lease_metadata = {"vault_format": "LEOCORV1"}
            else:
                raise ValueError(f"Unrecognized .leoenc vault header in {resolved_vault}.")

            buf = io.BytesIO(decrypted_bytes)
            ckpt = torch.load(buf, map_location=self.device, weights_only=False)
            del decrypted_bytes
            buf.close()

            self.model_dir = Path(model_dir).expanduser() if model_dir is not None else resolved_vault.parent
            self.artifact_hashes = {"vault_sha256": sha256_file(resolved_vault)}

            if isinstance(ckpt, dict):
                if "temperature_state_dict" in ckpt:
                    temp_sd = ckpt["temperature_state_dict"]
                if "conformal_cutoffs" in ckpt and isinstance(ckpt["conformal_cutoffs"], dict):
                    cutoffs_obj = ckpt["conformal_cutoffs"]

            if temp_sd is None or cutoffs_obj is None:
                _, temp_path, cut_path, bundle_path = _resolve_v12_artifact_paths(self.model_dir)
                if bundle_path is not None and bundle_path.is_file():
                    bundle_meta = json.loads(bundle_path.read_text(encoding="utf-8"))
                if temp_sd is None:
                    if not temp_path.is_file():
                        raise FileNotFoundError(
                            f"Missing temperature scaler alongside vault ({temp_path}) and not bundled inside .leoenc."
                        )
                    self.artifact_hashes["temperature_scaler_sha256"] = sha256_file(temp_path)
                    temp_sd = torch.load(temp_path, map_location=self.device, weights_only=False)
                if cutoffs_obj is None:
                    if not cut_path.is_file():
                        raise FileNotFoundError(
                            f"Missing conformal cutoffs alongside vault ({cut_path}) and not bundled inside .leoenc."
                        )
                    self.artifact_hashes["conformal_cutoffs_sha256"] = sha256_file(cut_path)
                    cutoffs_obj = json.loads(cut_path.read_text(encoding="utf-8"))
        else:
            ckpt_path, temp_path, cut_path, bundle_path = _resolve_v12_artifact_paths(model_dir)
            for req_p, label in (
                (ckpt_path, "checkpoint"),
                (temp_path, "temperature scaler"),
                (cut_path, "conformal cutoffs"),
            ):
                if not req_p.is_file():
                    raise FileNotFoundError(f"Missing required Leonore v12 {label} artifact: {req_p}")

            self.artifact_hashes = {
                "checkpoint_sha256": sha256_file(ckpt_path),
                "temperature_scaler_sha256": sha256_file(temp_path),
                "conformal_cutoffs_sha256": sha256_file(cut_path),
            }
            if bundle_path is not None:
                bundle_meta = json.loads(bundle_path.read_text(encoding="utf-8"))
            if verify_hashes and bundle_path is not None:
                b_sha = bundle_meta.get("artifact_sha256", {})
                checks = [
                    ("checkpoint_sha256", b_sha.get(ckpt_path.name) or b_sha.get("model.pt") or b_sha.get("leonore_v12_unified.pt")),
                    ("temperature_scaler_sha256", b_sha.get(temp_path.name) or b_sha.get("temperature.pt") or b_sha.get("temperature_v12.pt")),
                    ("conformal_cutoffs_sha256", b_sha.get(cut_path.name) or b_sha.get("conformal_cutoffs.json") or b_sha.get("conformal_rr_lac_v12.json")),
                ]
                for key, expected in checks:
                    if expected and expected != self.artifact_hashes[key]:
                        raise RuntimeError(
                            f"Fail-closed SHA-256 mismatch for {key}: expected {expected}, got {self.artifact_hashes[key]}"
                        )

            self.model_dir = ckpt_path.parent
            ckpt = torch.load(ckpt_path, map_location=self.device, weights_only=False)
            temp_sd = torch.load(temp_path, map_location=self.device, weights_only=False)
            cutoffs_obj = json.loads(cut_path.read_text(encoding="utf-8"))

        state_dict = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
        is_r2 = (
            (isinstance(ckpt, dict) and str(ckpt.get("arch_version", "")).lower() == "v12_r2")
            or str(bundle_meta.get("arch_version", "")).lower() == "v12_r2"
            or (
                isinstance(state_dict, dict)
                and (
                    "tokenizer.sem_priors" in state_dict
                    or "tokenizer.sem_table" in state_dict
                    or "ant_skip_core.weight" in state_dict
                )
            )
        )
        if is_r2:
            cfg = dict(ckpt.get("model_config", {})) if isinstance(ckpt, dict) else {}
            cfg["dropout"] = 0.0
            self.net = LeonoreV12R2(**cfg).to(self.device)
        else:
            self.net = LeonoreV12(
                d_model=int(ckpt.get("d_model", 384)) if isinstance(ckpt, dict) else 384,
                nhead=int(ckpt.get("nhead", 6)) if isinstance(ckpt, dict) else 6,
                dropout=0.0,
            ).to(self.device)
        self.net.load_state_dict(state_dict, strict=True)
        self.net.apply_heuristic_nk_cd3_rule = False
        self.net.eval()

        self.calibrator = MultiTierBalancedTemperatureScalerV12(num_experts=NUM_V12_EXPERTS).to(self.device)
        self.calibrator.load_state_dict(
            temp_sd["model_state_dict"] if isinstance(temp_sd, dict) and "model_state_dict" in temp_sd else temp_sd,
            strict=False,
        )
        self.calibrator.eval()

        self.cutoffs: Dict[str, Any] = cutoffs_obj
        self.last_run_metadata: Dict[str, Any] = {}

    def predict_fcs(
        self,
        fcs_path: Union[str, Path],
        alpha: float = 0.05,
        max_events: Optional[int] = None,
        chunk_size: int = 32768,
        conformal_mode: str = "exact_clustered",
        target_tier: str = "tier3",
        allow_unsupported_whole_blood: bool = False,
        apply_heuristic_nk_cd3_rule: bool = False,
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Run single-cell phenotyping and hierarchical conformal prediction on an FCS file."""
        if target_tier not in TIER_LABELS_BY_HEAD:
            raise ValueError(f"Unsupported target_tier '{target_tier}'. Choose from {sorted(TIER_LABELS_BY_HEAD)}.")

        event_ids, feat_18d, obs_18, fl_4d, fl_ids, detected_markers = _parse_fcs_channels(
            fcs_path, max_events=max_events
        )
        n_cells = len(feat_18d)
        obs_t = torch.from_numpy(obs_18).to(self.device).unsqueeze(0)
        fi_t = torch.from_numpy(fl_ids).to(self.device) if fl_ids is not None else None
        routed_eid = route_panel_to_expert_id_v12(fl_ids[0].tolist() if fl_ids is not None else [])

        probs_chunks: List[np.ndarray] = []
        spec_logits_accum = np.zeros(2, dtype=np.float64)
        with torch.no_grad():
            for st in range(0, n_cells, chunk_size):
                en = min(st + chunk_size, n_cells)
                sc_t = torch.from_numpy(feat_18d[st:en]).to(self.device).unsqueeze(0)
                fv_t = torch.from_numpy(fl_4d[st:en]).to(self.device).unsqueeze(0) if fl_4d is not None else None
                out = self.net(
                    sc_t,
                    fl_vals=fv_t,
                    fl_ids=fi_t,
                    scatter_obs_mask=obs_t,
                    force_expert_id=routed_eid,
                    apply_heuristic_nk_cd3_rule=apply_heuristic_nk_cd3_rule,
                )
                p_chunk = self.calibrator.predict_proba_head(
                    target_tier, out[target_tier].squeeze(0).float(), expert_id=routed_eid
                ).cpu().numpy()
                probs_chunks.append(p_chunk)
                if "specimen_logits" in out:
                    s_log = out["specimen_logits"].squeeze(0)[:2].float()
                    t_spec = float(self.calibrator.get_temp("specimen_logits", expert_id=routed_eid).item())
                    spec_logits_accum += (s_log / max(t_spec, 1e-4)).cpu().numpy() * float(en - st)

        spec_logits_mean = spec_logits_accum / max(float(n_cells), 1.0)
        ex = np.exp(spec_logits_mean - np.max(spec_logits_mean))
        spec_probs = ex / np.sum(ex)
        specimen_pred = int(np.argmax(spec_probs))
        specimen_conf = float(spec_probs[specimen_pred])
        specimen_label = "PBMC" if specimen_pred == 1 else "Whole Blood"

        if specimen_pred == 0 and specimen_conf >= _WHOLE_BLOOD_CONF_THRESHOLD and not allow_unsupported_whole_blood:
            raise ValueError(
                f"Whole-blood sample detected (confidence={specimen_conf:.3f} >= {_WHOLE_BLOOD_CONF_THRESHOLD:.2f}). "
                "Leonore v12_r3 keeps PBMC/lymphocyte/monocyte research-use workflows as the default clinical guardrail. "
                "Pass allow_unsupported_whole_blood=True to explicitly enable Whole Blood 5-part granulocyte phenotyping "
                "(OMIP-077 pure neural 5-part accuracy 92.15% / Macro-F1 77.36%; Zenodo-23950826 98.41% accuracy)."
            )

        probs = np.vstack(probs_chunks)
        pred_sets, conf_meta = predict_conformal_sets(
            probs=probs,
            cutoffs_payload=self.cutoffs,
            tier_name=target_tier,
            expert_id=routed_eid,
            specimen_pred=specimen_pred,
            alpha=alpha,
            conformal_mode=conformal_mode,
            return_raw_empty_mask=True,
        )
        raw_empty_mask = np.asarray(conf_meta.pop("raw_empty_mask", np.zeros(n_cells, dtype=bool)), dtype=bool)

        label_map = TIER_LABELS_BY_HEAD[target_tier]
        top_idx = probs.argmax(axis=1)
        top_conf = np.round(probs[np.arange(n_cells), top_idx] * 100.0, 2)
        set_sizes = np.array([len(s) for s in pred_sets], dtype=np.int32)
        candidate_labels = ["; ".join(label_map[int(i)] for i in s) for s in pred_sets]
        labels = [label_map[int(i)] for i in top_idx]
        quality = np.where((set_sizes == 1) & (~raw_empty_mask), "Core Singlet", "Borderline Review")

        cells_df = pd.DataFrame({
            "event_id": event_ids,
            "cell_type": labels,
            "confidence_pct": top_conf,
            "quality": quality,
            "set_size": set_sizes,
            "candidate_labels": candidate_labels,
            "raw_empty_set": raw_empty_mask,
        })

        summary_rows = []
        for cls_name in label_map.values():
            sub = cells_df[cells_df["cell_type"] == cls_name]
            if len(sub) == 0:
                continue
            summary_rows.append({
                "cell_type": cls_name,
                "total_cells": int(len(sub)),
                "core_singlets": int(((sub["set_size"] == 1) & (~sub["raw_empty_set"])).sum()),
                "raw_empty_cells": int(sub["raw_empty_set"].sum()),
                "pct_of_sample": round(100.0 * len(sub) / max(n_cells, 1), 2),
                "mean_confidence_pct": round(float(sub["confidence_pct"].mean()), 1),
            })
        summary_df = pd.DataFrame(summary_rows).sort_values("total_cells", ascending=False).reset_index(drop=True)

        self.last_run_metadata = {
            "software_version": f"leonore-{__version__}",
            "ontology_schema_version": ONTOLOGY_SCHEMA_VERSION_V12,
            "conformal_contract_version": CONFORMAL_CONTRACT_VERSION_V12,
            "normalization_contract_version": NORMALIZATION_CONTRACT_VERSION_R2,
            "routed_expert_id": int(routed_eid),
            "target_tier": target_tier,
            "detected_specimen_matrix": specimen_label,
            "specimen_confidence": round(specimen_conf, 4),
            "detected_markers": detected_markers,
            "apply_heuristic_nk_cd3_rule": bool(apply_heuristic_nk_cd3_rule),
            **conf_meta,
        }
        return cells_df, summary_df

    def embed_fcs(
        self,
        fcs_path: Union[str, Path],
        max_events: Optional[int] = None,
        chunk_size: int = 32768,
    ) -> np.ndarray:
        """Extract 384-dimensional contextual per-cell embeddings from an FCS file."""
        _, feat_18d, obs_18, fl_4d, fl_ids, _ = _parse_fcs_channels(fcs_path, max_events=max_events)
        obs_t = torch.from_numpy(obs_18).to(self.device).unsqueeze(0)
        fi_t = torch.from_numpy(fl_ids).to(self.device) if fl_ids is not None else None
        embs: List[np.ndarray] = []
        with torch.no_grad():
            for st in range(0, len(feat_18d), chunk_size):
                en = min(st + chunk_size, len(feat_18d))
                sc_t = torch.from_numpy(feat_18d[st:en]).to(self.device).unsqueeze(0)
                fv_t = torch.from_numpy(fl_4d[st:en]).to(self.device).unsqueeze(0) if fl_4d is not None else None
                out = self.net(sc_t, fl_vals=fv_t, fl_ids=fi_t, scatter_obs_mask=obs_t)
                embs.append(out["embeddings"].squeeze(0).float().cpu().numpy())
        return np.vstack(embs)

    @classmethod
    def from_pretrained(
        cls,
        repo_id: str = "atomiclab/leonore-12.3.0-r3",
        revision: Optional[str] = None,
        cache_dir: Optional[Union[str, Path]] = None,
        local_dir: Optional[Union[str, Path]] = None,
        token: Optional[Union[str, bool]] = None,
        device: Optional[Union[str, torch.device]] = None,
        verify_hashes: bool = True,
    ) -> "LeonoreModel":
        """Download and initialize pretrained Leonore weights from Hugging Face Hub."""
        try:
            from huggingface_hub import snapshot_download
        except ImportError as exc:
            raise ImportError(
                "LeonoreModel.from_pretrained() requires `huggingface_hub` (`pip install huggingface_hub`)."
            ) from exc

        allow_patterns = [
            "model.pt",
            "temperature.pt",
            "conformal_cutoffs.json",
            "bundle_manifest.json",
            "release_manifest.json",
        ]
        resolved_dir = snapshot_download(
            repo_id=repo_id,
            revision=revision,
            cache_dir=str(cache_dir) if cache_dir is not None else None,
            local_dir=str(local_dir) if local_dir is not None else None,
            token=token,
            allow_patterns=allow_patterns,
        )
        return cls(model_dir=resolved_dir, device=device, verify_hashes=verify_hashes)


__all__ = [
    "__version__",
    "LeonoreModel",
    "compute_scatter_features",
    "extract_fcs_tensors",
    "read_annotated_fcs",
    "TIER2_LABELS",
    "TIER3_LABELS",
    "TIER4_LABELS",
    "LINEAGE_CODE_NAMES",
]
