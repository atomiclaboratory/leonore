from __future__ import annotations

import json
import os
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple
import urllib.parse
import xml.etree.ElementTree as ET

from matplotlib.path import Path as MplPath
import numpy as np

from src.preprocessing.channel_mapper import CANONICAL_SCATTER_CHANNELS, ChannelMapper
from src.preprocessing.fcs_extractor import FCSExtractor
from src.preprocessing.label_deriver import LabelDeriver
from src.preprocessing.marker_ontology import (
    CANONICAL_ANTIGENS_V12,
    K_MAX_V12,
    N_CANONICAL_V12,
    PAD_TOKEN_ID_V12,
    TFH_ICS_CHANNEL_MAP,
    TIER5_TO_5PART_PARENT,
    TIER5_TO_T2_PARENT,
    TIER5_TO_TIER3_PARENT,
    TIER5_TO_TIER4_PARENT,
    V12_CANONICAL_MARKERS,
    compute_panel_identifiability_mask_v12,
    compute_tier4_identifiability_mask_v12,
    resolve_v12_marker,
)
from src.preprocessing.multiscale_normalizer import SingleTubeMultiScaleNormalizerV12

_FMO_FILE_REGEX_V12 = re.compile(r"\bfmo\s*[-_]\s*([A-Za-z0-9]+)", re.IGNORECASE)


def map_unique_scatter_indices(
    channel_names: List[str],
    mapper: Optional[ChannelMapper] = None,
) -> Tuple[List[Optional[int]], np.ndarray]:
    cm = mapper or ChannelMapper()
    priority_order = [
        (0, "FSC-A"),
        (3, "SSC-A"),
        (1, "FSC-H"),
        (4, "SSC-H"),
        (2, "FSC-W"),
        (5, "SSC-W"),
    ]
    raw_matches: Dict[str, List[Tuple[int, int]]] = {c: [] for c in CANONICAL_SCATTER_CHANNELS}
    for col_idx, raw_name in enumerate(channel_names):
        san = cm.sanitize(raw_name)
        if san in cm.priority_lookup:
            canon, rank = cm.priority_lookup[san]
            raw_matches[canon].append((rank, col_idx))
        else:
            no_punct = san.replace("-", "").replace("_", "")
            for syn, (canon, rank) in cm.priority_lookup.items():
                if syn.replace("-", "").replace("_", "") == no_punct:
                    raw_matches[canon].append((rank, col_idx))
                    break

    used_cols: Set[int] = set()
    indices_6: List[Optional[int]] = [None] * 6
    for slot_idx, canon in priority_order:
        for _, col_idx in sorted(raw_matches[canon], key=lambda x: x[0]):
            if col_idx not in used_cols:
                indices_6[slot_idx] = col_idx
                used_cols.add(col_idx)
                break

    avail_6 = np.array([idx is not None for idx in indices_6], dtype=bool)
    return indices_6, avail_6


def scatter_18d_obs_mask_from_6ch(avail_6: np.ndarray) -> np.ndarray:
    fa, fh, fw, sa, sh, sw = [bool(avail_6[i]) for i in range(6)]
    return np.array(
        [
            fa,
            fh,
            fw,
            sa,
            sh,
            sw,
            fa and fh,
            sa and sh,
            fw,
            sw,
            fa and fh,
            sa and sh,
            fa and sa,
            fa and sa,
            fh and sh,
            fa,
            sa,
            fa and sa,
        ],
        dtype=bool,
    )


def scatter_mask_to_uint32(obs_18: np.ndarray) -> int:
    bits = 0
    for i in range(18):
        if bool(obs_18[i]):
            bits |= (1 << i)
    return bits


def uint32_to_scatter_mask(bits: int) -> np.ndarray:
    return np.array([bool((bits >> i) & 1) for i in range(18)], dtype=bool)


def extract_and_filter_variable_scatter(
    raw_events: np.ndarray,
    channel_names: List[str],
    channel_ranges: List[float],
    extractor: FCSExtractor,
) -> Optional[Tuple[np.ndarray, np.ndarray, List[float], np.ndarray, np.ndarray]]:
    indices_6, avail_6 = map_unique_scatter_indices(channel_names, extractor.channel_mapper)
    if not (avail_6[0] and avail_6[3]):
        return None

    n_raw = raw_events.shape[0]
    scatter_6 = np.full((n_raw, 6), 1000.0, dtype=np.float32)
    ranges_6: List[float] = [262144.0] * 6
    valid_mask = np.ones(n_raw, dtype=bool)

    for slot_i, col_idx in enumerate(indices_6):
        if col_idx is not None:
            col_vals = raw_events[:, col_idx].astype(np.float32)
            scatter_6[:, slot_i] = col_vals
            r_max = float(channel_ranges[col_idx]) if col_idx < len(channel_ranges) else 262144.0
            if not np.isfinite(r_max) or r_max <= 100.0:
                r_max = max(262144.0, float(np.nanmax(col_vals)) * 1.05 if len(col_vals) > 0 else 262144.0)
            finite_c = np.isfinite(col_vals)
            if np.any(finite_c):
                obs_p99 = float(np.percentile(col_vals[finite_c], 99.0))
                if obs_p99 > r_max * 0.995:
                    r_max = max(r_max, float(np.max(col_vals[finite_c])) * 1.01)
            ranges_6[slot_i] = r_max
            valid_mask &= finite_c & (col_vals > 0.0) & (col_vals < 0.995 * r_max)

    clean_scatter_6 = scatter_6[valid_mask]
    obs_18 = scatter_18d_obs_mask_from_6ch(avail_6)
    return valid_mask, clean_scatter_6, ranges_6, avail_6, obs_18


def compute_variable_scatter_18d(
    clean_scatter_6: np.ndarray,
    ranges_6: List[float],
    avail_6: np.ndarray,
    extractor: FCSExtractor,
) -> Tuple[np.ndarray, np.ndarray]:
    obs_18 = scatter_18d_obs_mask_from_6ch(avail_6)
    if clean_scatter_6.shape[0] == 0:
        return np.zeros((0, 18), dtype=np.float32), obs_18

    work_6 = clean_scatter_6.copy()
    for slot_i in range(6):
        if not avail_6[slot_i]:
            work_6[:, slot_i] = 1000.0

    prep_ctx = extractor.fit_preprocessing_context(work_6, ranges_6)
    feat_18d = extractor.compute_18d_features_chunk(work_6, prep_ctx).astype(np.float32)
    np.nan_to_num(feat_18d, copy=False, nan=0.0, posinf=12.0, neginf=-12.0)
    if not np.all(obs_18):
        feat_18d[:, ~obs_18] = 0.0
    return feat_18d, obs_18


def _norm_chan_key(name: str) -> str:
    s = (name or "").strip().strip("<>").lower()
    if s.startswith("fjcomp-"):
        s = s[7:]
    elif s.startswith("comp-"):
        s = s[5:]
    return re.sub(r"[\s\-_]+", "", s)


def _cohort_folder_key(path_obj: Path) -> str:
    p = path_obj.resolve()
    parent = p.parent
    while parent.name.lower() in ("data", "fcs", "files", "compensation controls", "controls") and parent.parent != parent:
        parent = parent.parent
    return parent.name.strip().lower()


def detect_fmo_omitted_marker_v12(file_name: str) -> Optional[str]:
    m = _FMO_FILE_REGEX_V12.search(file_name)
    if not m:
        return None
    res = resolve_v12_marker(pnn="", pns=m.group(1), allow_open_vocab_hash=False)
    return res[1] if res is not None else None


class FMOGateCalibratorV12:

    def __init__(self, thresholds: Optional[Dict[Tuple[str, str], float]] = None):
        self.thresholds: Dict[Tuple[str, str], float] = thresholds or {}

    @classmethod
    def fit_from_directory(
        cls,
        root_dir: Path,
        allowed_donors: Optional[Set[str]] = None,
        extractor: Optional[FCSExtractor] = None,
    ) -> "FMOGateCalibratorV12":
        ext = extractor or FCSExtractor()
        mapping_path = root_dir / "channel_mapping.json"
        explicit_map: Dict[str, str] = {}
        if mapping_path.is_file():
            with open(mapping_path, "r", encoding="utf-8") as f:
                explicit_map = json.load(f).get("channel_marker_mapping", {})

        allowed_up = {d.strip().upper() for d in allowed_donors} if allowed_donors is not None else None
        accum: Dict[Tuple[str, str], List[float]] = {}
        if not root_dir.is_dir():
            return cls({})

        for r_dir, _, files in os.walk(root_dir):
            for fn in sorted(files):
                if not fn.lower().endswith(".fcs"):
                    continue
                omitted = detect_fmo_omitted_marker_v12(fn)
                if not omitted:
                    continue
                m_don = re.search(r"\b(HD\d+|VD\d+)\b", fn.upper())
                donor_id = m_don.group(1) if m_don else "COHORT"
                if allowed_up is not None and donor_id != "COHORT" and donor_id not in allowed_up:
                    continue
                fpath = os.path.join(r_dir, fn)
                try:
                    raw_ev, ch_n, ch_d, ch_r, meta = ext.parse_fcs(fpath)
                    vf = extract_and_filter_variable_scatter(raw_ev, ch_n, ch_r, ext)
                    if vf is not None:
                        raw_ev = raw_ev[vf[0]]
                    arcsinh_ev, _, _ = SingleTubeMultiScaleNormalizerV12.compensate_and_arcsinh_fcs_v12(
                        raw_ev, ch_n, meta, ch_r
                    )
                    live_mask = np.ones(arcsinh_ev.shape[0], dtype=bool)
                    for c_j, pnn_j in enumerate(ch_n):
                        pns_j = ch_d[c_j] if c_j < len(ch_d) else ""
                        res_j = resolve_v12_marker(pnn_j, pns_j, explicit_mapping=explicit_map, allow_open_vocab_hash=False)
                        if res_j is not None and res_j[1] == "viab":
                            v_col = arcsinh_ev[:, c_j]
                            v_fin = v_col[np.isfinite(v_col)]
                            if len(v_fin) >= 100:
                                live_mask &= np.isfinite(v_col) & (v_col < float(np.percentile(v_fin, 75.0)))
                        elif pnn_j.upper() == "FSC-A":
                            f_col = raw_ev[:, c_j]
                            f_fin = f_col[np.isfinite(f_col)]
                            if len(f_fin) >= 100:
                                live_mask &= np.isfinite(f_col) & (f_col > float(np.percentile(f_fin, 10.0)))

                    for c_i, pnn in enumerate(ch_n):
                        pns = ch_d[c_i] if c_i < len(ch_d) else ""
                        resolved = resolve_v12_marker(pnn, pns, explicit_mapping=explicit_map, allow_open_vocab_hash=False)
                        if resolved is not None and resolved[1] == omitted:
                            col_v = arcsinh_ev[live_mask, c_i]
                            fin = col_v[np.isfinite(col_v)]
                            if len(fin) >= 200:
                                accum.setdefault((donor_id, omitted), []).append(float(np.percentile(fin, 99.5)))
                            break
                except Exception:
                    continue

        thresholds = {k: float(np.median(v)) for k, v in accum.items() if v}
        return cls(thresholds)

    def get_cutoff(self, donor_id: str, canonical_marker: str) -> Optional[float]:
        d_clean = re.sub(r"^FLU_", "", donor_id.strip().upper())
        m_clean = canonical_marker.strip().lower()
        if (d_clean, m_clean) in self.thresholds:
            return self.thresholds[(d_clean, m_clean)]
        vals = [v for (_, m), v in self.thresholds.items() if m == m_clean]
        return float(np.median(vals)) if vals else None


class WSPGateParserV12:

    def __init__(
        self,
        by_folder_fil: Optional[Dict[Tuple[str, str], ET.Element]] = None,
        by_basename: Optional[Dict[str, ET.Element]] = None,
        by_folder_tot_btim: Optional[Dict[Tuple[str, int, str], ET.Element]] = None,
    ):
        self.by_folder_fil = by_folder_fil or {}
        self.by_basename = by_basename or {}
        self.by_folder_tot_btim = by_folder_tot_btim or {}

    @staticmethod
    def _pop_richness(samp: ET.Element) -> int:
        return len(samp.findall(".//Population"))

    @classmethod
    def from_wsp_files(cls, wsp_paths: Sequence[Path]) -> "WSPGateParserV12":
        by_ff: Dict[Tuple[str, str], ET.Element] = {}
        by_base: Dict[str, ET.Element] = {}
        by_ftb: Dict[Tuple[str, int, str], ET.Element] = {}

        for wp in wsp_paths:
            wp_path = Path(wp)
            if not wp_path.is_file():
                continue
            cohort_key = _cohort_folder_key(wp_path)
            try:
                root = ET.parse(str(wp_path)).getroot()
                for samp in root.findall(".//Sample"):
                    n_pops = cls._pop_richness(samp)
                    if n_pops < 3:
                        continue
                    ds = samp.find(".//DataSet")
                    uri_base = ""
                    if ds is not None:
                        uri = ds.attrib.get("uri", "")
                        if uri:
                            uri_base = urllib.parse.unquote(uri.split("/")[-1].split("\\")[-1]).strip().lower()

                    kws: Dict[str, str] = {}
                    for kw in samp.findall(".//Keyword"):
                        kn = (kw.attrib.get("name") or "").strip().upper()
                        kv = (kw.attrib.get("value") or "").strip()
                        if kn and kv:
                            kws[kn] = kv

                    fil_kw = kws.get("$FIL", "").strip().lower()
                    tot_s = kws.get("$TOT", "").strip()
                    btim_s = kws.get("$BTIM", "").strip()

                    for b_cand in {uri_base, fil_kw}:
                        if b_cand and (b_cand.endswith(".fcs") or b_cand.endswith(".lmd")):
                            ff_key = (cohort_key, b_cand)
                            if ff_key not in by_ff or n_pops > cls._pop_richness(by_ff[ff_key]):
                                by_ff[ff_key] = samp
                            stem = os.path.splitext(b_cand)[0]
                            if not stem.isdigit():
                                if b_cand not in by_base or n_pops > cls._pop_richness(by_base[b_cand]):
                                    by_base[b_cand] = samp

                    if tot_s.isdigit() and int(tot_s) > 0 and btim_s:
                        ftb_key = (cohort_key, int(tot_s), btim_s)
                        if ftb_key not in by_ftb or n_pops > cls._pop_richness(by_ftb[ftb_key]):
                            by_ftb[ftb_key] = samp
            except Exception:
                continue

        return cls(by_ff, by_base, by_ftb)

    def match_sample(self, file_path: str, meta: Dict[str, Any], n_raw_rows: int) -> Optional[ET.Element]:
        p = Path(file_path)
        cohort_key = _cohort_folder_key(p)
        fname_low = p.name.strip().lower()
        fname_stripped = re.sub(r"\.\d+(\.fcs)$", r"\1", fname_low)
        fil_low = str(meta.get("$FIL", "") or "").strip().lower()
        btim_s = str(meta.get("$BTIM", "") or "").strip()
        tot_m = str(meta.get("$TOT", "") or "").strip()
        tot_int = int(tot_m) if tot_m.isdigit() else int(n_raw_rows)

        for cand in (fname_low, fname_stripped, fil_low):
            if cand and (cohort_key, cand) in self.by_folder_fil:
                samp = self.by_folder_fil[(cohort_key, cand)]
                s_tot = next(
                    (
                        int(kw.attrib["value"].strip())
                        for kw in samp.findall(".//Keyword")
                        if kw.attrib.get("name") == "$TOT" and kw.attrib.get("value", "").strip().isdigit()
                    ),
                    None,
                )
                if s_tot is None or s_tot == n_raw_rows:
                    return samp

        if btim_s and (cohort_key, tot_int, btim_s) in self.by_folder_tot_btim:
            return self.by_folder_tot_btim[(cohort_key, tot_int, btim_s)]

        for cand in (fname_low, fname_stripped, fil_low):
            if cand and cand in self.by_basename:
                samp = self.by_basename[cand]
                s_tot = next(
                    (
                        int(kw.attrib["value"].strip())
                        for kw in samp.findall(".//Keyword")
                        if kw.attrib.get("name") == "$TOT" and kw.attrib.get("value", "").strip().isdigit()
                    ),
                    None,
                )
                if s_tot is None or s_tot == n_raw_rows:
                    return samp
        return None

    @staticmethod
    def _compute_workspace_comp_events(
        samp: ET.Element,
        raw_events: np.ndarray,
        channel_names: Sequence[str],
    ) -> Optional[np.ndarray]:
        sm = next((x for x in samp.iter() if x.tag.endswith("spilloverMatrix")), None)
        if sm is None:
            return None
        params_el = next((c for c in sm if c.tag.endswith("parameters")), None)
        if params_el is None:
            return None

        param_names = [
            next((v for k, v in p_el.attrib.items() if k.endswith("name")), "").strip()
            for p_el in params_el
        ]
        param_names = [nm for nm in param_names if nm]
        m = len(param_names)
        if m < 2:
            return None

        p_idx_map = {_norm_chan_key(nm): idx for idx, nm in enumerate(param_names)}
        S = np.eye(m, dtype=np.float64)
        for sp_el in sm:
            if not sp_el.tag.endswith("spillover"):
                continue
            r_nm = next((v for k, v in sp_el.attrib.items() if k.endswith("parameter")), "")
            ri = p_idx_map.get(_norm_chan_key(r_nm))
            if ri is None:
                continue
            for cf_el in sp_el:
                if not cf_el.tag.endswith("coefficient"):
                    continue
                c_nm = next((v for k, v in cf_el.attrib.items() if k.endswith("parameter")), "")
                val_s = next((v for k, v in cf_el.attrib.items() if k.endswith("value")), None)
                ci = p_idx_map.get(_norm_chan_key(c_nm))
                if ci is not None and val_s is not None:
                    S[ri, ci] = float(val_s)

        raw_norm_lookup = {_norm_chan_key(ch): i for i, ch in enumerate(channel_names)}
        col_indices, s_indices = [], []
        for si, p_nm in enumerate(param_names):
            nk = _norm_chan_key(p_nm)
            if nk in raw_norm_lookup:
                col_indices.append(raw_norm_lookup[nk])
                s_indices.append(si)

        if len(col_indices) < 2:
            return None
        sub_S = S if len(s_indices) == m else S[np.ix_(s_indices, s_indices)]
        try:
            inv_S = np.linalg.inv(sub_S)
        except np.linalg.LinAlgError:
            inv_S = np.linalg.pinv(sub_S, rcond=1e-5)

        comp = raw_events.astype(np.float32, copy=True)
        comp[:, col_indices] = (raw_events[:, col_indices].astype(np.float64) @ inv_S).astype(np.float32)
        return comp

    @staticmethod
    def _extract_sample_linear_ranges(samp: ET.Element) -> Dict[str, Tuple[float, float]]:
        ranges: Dict[str, Tuple[float, float]] = {}
        tr_el = samp.find(".//Transformations")
        if tr_el is None:
            return ranges
        for ch in tr_el:
            if not ch.tag.endswith("linear"):
                continue
            vmin = next((float(v) for k, v in ch.attrib.items() if k.endswith("minRange")), 0.0)
            vmax = next((float(v) for k, v in ch.attrib.items() if k.endswith("maxRange")), 262144.0)
            p_el = next((x for x in ch.iter() if x.tag.endswith("parameter")), None)
            if p_el is not None:
                p_nm = next((v for k, v in p_el.attrib.items() if k.endswith("name")), "").strip()
                if p_nm and vmax > vmin:
                    ranges[_norm_chan_key(p_nm)] = (vmin, vmax)
        return ranges

    @staticmethod
    def _eval_single_gate_v12(
        gate_el: ET.Element,
        raw_events: np.ndarray,
        comp_events: np.ndarray,
        norm_lookup: Dict[str, int],
        linear_ranges: Optional[Dict[str, Tuple[float, float]]] = None,
    ) -> Optional[np.ndarray]:
        children = list(gate_el)
        if not children:
            return None
        g_inner = children[0]
        g_type = g_inner.tag.split("}")[-1]
        n = raw_events.shape[0]

        def _get_col_values(dim_name: str) -> Optional[np.ndarray]:
            dn = (dim_name or "").strip()
            col = norm_lookup.get(_norm_chan_key(dn))
            if col is None:
                return None
            wants_comp = dn.lower().startswith("comp-") or dn.lower().startswith("fjcomp-")
            return comp_events[:, col] if wants_comp else raw_events[:, col]

        if g_type == "RectangleGate":
            mask = np.ones(n, dtype=bool)
            matched_any = False
            for ch in g_inner:
                if not ch.tag.endswith("dimension"):
                    continue
                fcs_d = next((x for x in ch.iter() if x.tag.endswith("fcs-dimension")), None)
                if fcs_d is None:
                    return None
                d_name = next((v for k, v in fcs_d.attrib.items() if k.endswith("name")), "")
                if d_name.upper() in ("PEACOQC", "TIME"):
                    continue
                vals = _get_col_values(d_name)
                if vals is None:
                    return None
                vmin = next((float(v) for k, v in ch.attrib.items() if k.endswith("min")), -np.inf)
                vmax = next((float(v) for k, v in ch.attrib.items() if k.endswith("max")), np.inf)
                mask &= (vals >= vmin) & (vals <= vmax)
                matched_any = True
            return mask if matched_any else np.ones(n, dtype=bool)

        if g_type == "PolygonGate":
            dims = [x for x in g_inner.findall("./*") if x.tag.endswith("dimension")]
            if len(dims) != 2:
                return None
            col_vecs: List[np.ndarray] = []
            for d_el in dims:
                fcs_d = next((x for x in d_el.iter() if x.tag.endswith("fcs-dimension")), None)
                if fcs_d is None:
                    return None
                d_name = next((v for k, v in fcs_d.attrib.items() if k.endswith("name")), "")
                vals = _get_col_values(d_name)
                if vals is None:
                    return None
                col_vecs.append(vals)

            verts: List[Tuple[float, float]] = []
            for v_el in g_inner:
                if v_el.tag.endswith("vertex"):
                    coords = [
                        float(next(val for k, val in c_el.attrib.items() if k.endswith("value")))
                        for c_el in v_el
                        if c_el.tag.endswith("coordinate")
                    ]
                    if len(coords) >= 2:
                        verts.append((coords[0], coords[1]))
            if len(verts) < 3:
                return None
            pts = np.column_stack([col_vecs[0], col_vecs[1]])
            return MplPath(np.array(verts, dtype=np.float64)).contains_points(pts)

        if g_type == "EllipsoidGate":
            dims = [x for x in g_inner.findall("./*") if x.tag.endswith("dimension")]
            if len(dims) != 2:
                return None
            col_vecs = []
            dim_names = []
            for d_el in dims:
                fcs_d = next((x for x in d_el.iter() if x.tag.endswith("fcs-dimension")), None)
                if fcs_d is None:
                    return None
                d_name = next((v for k, v in fcs_d.attrib.items() if k.endswith("name")), "")
                vals = _get_col_values(d_name)
                if vals is None:
                    return None
                col_vecs.append(vals)
                dim_names.append(d_name)

            foci_el = next((x for x in g_inner if x.tag.endswith("foci")), None)
            dist_attr = next((float(v) for k, v in g_inner.attrib.items() if k.endswith("distance")), None)
            if foci_el is not None and dist_attr is not None and dist_attr > 0:
                foci_pts: List[Tuple[float, float]] = []
                for v_el in foci_el:
                    if v_el.tag.endswith("vertex"):
                        cs = [
                            float(next(val for k, val in c_el.attrib.items() if k.endswith("value")))
                            for c_el in v_el
                            if c_el.tag.endswith("coordinate")
                        ]
                        if len(cs) >= 2:
                            foci_pts.append((cs[0], cs[1]))
                if len(foci_pts) == 2:
                    lr = linear_ranges or {}
                    disp_cols = []
                    for d_nm, v_arr in zip(dim_names, col_vecs):
                        lo_r, hi_r = lr.get(_norm_chan_key(d_nm), (0.0, 262144.0))
                        disp_cols.append(256.0 * (v_arr.astype(np.float64) - lo_r) / max(hi_r - lo_r, 1e-9))
                    dx1 = disp_cols[0] - foci_pts[0][0]
                    dy1 = disp_cols[1] - foci_pts[0][1]
                    dx2 = disp_cols[0] - foci_pts[1][0]
                    dy2 = disp_cols[1] - foci_pts[1][1]
                    d_sum = np.hypot(dx1, dy1) + np.hypot(dx2, dy2)
                    return d_sum <= float(dist_attr)

            mean_el = next((x for x in g_inner if x.tag.endswith("mean")), None)
            cov_el = next((x for x in g_inner if x.tag.endswith("covarianceMatrix")), None)
            dsq_el = next((x for x in g_inner if x.tag.endswith("distanceSquare")), None)
            if mean_el is None or cov_el is None or dsq_el is None:
                return None
            mu = np.array([float(next(v for k, v in c.attrib.items() if k.endswith("value"))) for c in mean_el], dtype=np.float64)
            rows_cov = [[float(next(v for k, v in c.attrib.items() if k.endswith("value"))) for c in r] for r in cov_el]
            cov = np.array(rows_cov, dtype=np.float64)
            dsq = float(next(v for k, v in dsq_el.attrib.items() if k.endswith("value")))
            inv_cov = np.linalg.pinv(cov)
            diff = np.column_stack([col_vecs[0], col_vecs[1]]).astype(np.float64) - mu[None, :]
            return np.einsum("ni,ij,nj->n", diff, inv_cov, diff) <= dsq

        return None

    def evaluate_sample_on_raw(
        self,
        file_path: str,
        raw_events: np.ndarray,
        channel_names: Sequence[str],
        meta: Dict[str, Any],
        fallback_comp_events: Optional[np.ndarray] = None,
        min_count_parity: float = 0.94,
    ) -> Optional[Dict[str, Any]]:
        n = raw_events.shape[0]
        samp = self.match_sample(file_path, meta, n)
        if samp is None:
            return None

        wsp_comp = self._compute_workspace_comp_events(samp, raw_events, channel_names)
        if wsp_comp is None:
            wsp_comp = fallback_comp_events if fallback_comp_events is not None else raw_events

        norm_lookup = {_norm_chan_key(c): i for i, c in enumerate(channel_names)}
        linear_ranges = self._extract_sample_linear_ranges(samp)
        verified_masks: Dict[str, np.ndarray] = {}
        parity_stats: Dict[str, Tuple[int, int, float]] = {}

        def _walk(node: ET.Element, parent_mask: np.ndarray, prefix: str) -> None:
            sub_cont = next((ch for ch in node if ch.tag.endswith("Subpopulations")), None)
            children = list(sub_cont) if sub_cont is not None else [
                ch for ch in node if ch.tag.endswith("Population")
            ]
            for pop in children:
                if not pop.tag.endswith("Population"):
                    continue
                p_name = (pop.attrib.get("name") or "").strip()
                if not p_name:
                    continue
                full_path = f"{prefix}/{p_name}"
                gate_el = next((ch for ch in pop if ch.tag.endswith("Gate")), None)
                if gate_el is None:
                    continue
                g_mask = self._eval_single_gate_v12(gate_el, raw_events, wsp_comp, norm_lookup, linear_ranges=linear_ranges)
                if g_mask is None:
                    continue
                cur_mask = parent_mask & g_mask
                eval_cnt = int(cur_mask.sum())
                cnt_attr = (pop.attrib.get("count") or "").strip()
                fj_cnt = int(cnt_attr) if cnt_attr.lstrip("-").isdigit() else -1

                is_verified = True
                ratio = 1.0
                if fj_cnt >= 25:
                    ratio = float(eval_cnt) / float(fj_cnt)
                    if not (min_count_parity <= ratio <= (2.0 - min_count_parity + 0.02)):
                        is_verified = False
                elif 0 <= fj_cnt < 25:
                    if abs(eval_cnt - fj_cnt) > 6:
                        is_verified = False

                if is_verified:
                    verified_masks[full_path] = verified_masks.get(full_path, np.zeros(n, dtype=bool)) | cur_mask
                    parity_stats[full_path] = (eval_cnt, fj_cnt, round(ratio, 4))
                    _walk(pop, cur_mask, full_path)

        start_node = next((ch for ch in samp if ch.tag.endswith("SampleNode")), samp)
        _walk(start_node, np.ones(n, dtype=bool), "")
        if not verified_masks:
            return None
        return {
            "verified_path_masks": verified_masks,
            "parity_stats": parity_stats,
            "n_verified_gates": len(verified_masks),
        }


def extract_open_vocab_panel_and_gates_v12(
    raw_events: np.ndarray,
    channel_names: List[str],
    channel_descriptions: List[str],
    scatter_ranges: List[float],
    meta: Dict[str, str],
    study_id: str = "",
    file_name: str = "",
    donor_id: str = "",
    explicit_mapping: Optional[Dict[str, str]] = None,
    fmo_calibrator: Optional[FMOGateCalibratorV12] = None,
    k_max: int = K_MAX_V12,
) -> Dict[str, Any]:
    n_cells = raw_events.shape[0]
    omitted_fmo = detect_fmo_omitted_marker_v12(file_name)

    arcsinh_ev, cofactors, did_comp = SingleTubeMultiScaleNormalizerV12.compensate_and_arcsinh_fcs_v12(
        raw_events, channel_names, meta, scatter_ranges, cohort=study_id
    )

    cand_by_mid: Dict[int, Tuple[int, str, float]] = {}
    for col_i, pnn in enumerate(channel_names):
        pns = channel_descriptions[col_i] if col_i < len(channel_descriptions) else ""
        res = resolve_v12_marker(pnn, pns, explicit_mapping=explicit_mapping, allow_open_vocab_hash=True)
        if res is None:
            continue
        mid, cname = res
        if omitted_fmo is not None and cname == omitted_fmo:
            continue
        col_v = arcsinh_ev[:, col_i]
        fin = col_v[np.isfinite(col_v)]
        iqr_span = float(np.percentile(fin, 98) - np.percentile(fin, 10)) if len(fin) >= 32 else 0.0
        if mid not in cand_by_mid or iqr_span > cand_by_mid[mid][2]:
            cand_by_mid[mid] = (col_i, cname, iqr_span)

    sorted_mids = sorted(
        cand_by_mid.keys(),
        key=lambda m: (0 if m < 21 else (1 if m < 54 else (2 if m < 128 else 3)), m),
    )[:k_max]

    fl_ids = np.full(k_max, PAD_TOKEN_ID_V12, dtype=np.uint16)
    fl_arcsinh = np.zeros((n_cells, k_max), dtype=np.float32)

    for slot_j, mid in enumerate(sorted_mids):
        col_i, _, _ = cand_by_mid[mid]
        fl_ids[slot_j] = np.uint16(mid)
        fl_arcsinh[:, slot_j] = np.nan_to_num(arcsinh_ev[:, col_i], nan=0.0, posinf=12.0, neginf=-4.0)

    fl_4d = SingleTubeMultiScaleNormalizerV12.normalize_panel_4d(fl_arcsinh, fl_ids)

    marker_p_pos: Dict[str, np.ndarray] = {}
    for slot_j, mid in enumerate(sorted_mids):
        if mid >= N_CANONICAL_V12:
            continue
        cname = CANONICAL_ANTIGENS_V12[mid]
        vals = fl_arcsinh[:, slot_j]
        fmo_cut = fmo_calibrator.get_cutoff(donor_id, cname) if fmo_calibrator is not None else None
        if fmo_cut is not None:
            z = np.clip((vals - (fmo_cut + 0.10)) / 0.25, -20.0, 20.0)
            marker_p_pos[cname] = (1.0 / (1.0 + np.exp(-z))).astype(np.float32)
        else:
            try:
                _, p_ld, _, _ = LabelDeriver.gate_marker_bimodal(vals, subsample_size=8000)
                marker_p_pos[cname] = (0.55 * p_ld.astype(np.float32) + 0.45 * fl_4d[:, slot_j, 2]).astype(np.float32)
            except Exception:
                marker_p_pos[cname] = fl_4d[:, slot_j, 2].copy()

    return {
        "fl_ids": fl_ids,
        "fl_arcsinh": fl_arcsinh,
        "fl_4d": fl_4d,
        "cofactors": cofactors,
        "marker_p_pos": marker_p_pos,
        "active_mids": set(int(m) for m in sorted_mids),
        "omitted_fmo": omitted_fmo,
        "did_compensate": did_comp,
    }


def apply_full_path_wsp_masks_to_7tier_v12(
    wsp_path_masks: Dict[str, np.ndarray],
    t1: np.ndarray,
    t2: np.ndarray,
    t2_5p: np.ndarray,
    t3m: np.ndarray,
    t3f: np.ndarray,
    t4: np.ndarray,
    el_t1: np.ndarray,
    el_t2: np.ndarray,
    el_5p: np.ndarray,
    el_t3m: np.ndarray,
    el_t3f: np.ndarray,
    el_t4: np.ndarray,
    is_gold: np.ndarray,
    has_height_or_width: bool = True,
) -> None:
    sorted_items = sorted(wsp_path_masks.items(), key=lambda kv: kv[0].count("/"))
    for full_path, mask in sorted_items:
        if not np.any(mask):
            continue
        segs = [re.sub(r"\s+", " ", s.strip().lower()) for s in full_path.split("/") if s.strip()]
        if not segs:
            continue
        leaf = segs[-1]
        ancestors = segs[:-1]

        if has_height_or_width and leaf in ("live", "live cells", "live_cells", "fsc-a, l_d subset", "viable", "alive") and any(
            "single" in a for a in ancestors
        ):
            t1[mask], el_t1[mask], is_gold[mask] = 2, True, True
            continue

        if leaf in ("cd16+ sschi", "neutrophils", "neutrophil"):
            t2[mask], el_t2[mask] = 2, True
            t2_5p[mask], el_5p[mask] = 2, True
            t3m[mask], el_t3m[mask] = 4, True
            t3f[mask], el_t3f[mask] = 5, True
            t4[mask], el_t4[mask] = 15, True
            is_gold[mask] = True
            continue

        if leaf in ("cd16- sschi", "eosinophils", "eosinophil"):
            t2[mask], el_t2[mask] = 2, True
            t2_5p[mask], el_5p[mask] = 3, True
            t3m[mask], el_t3m[mask] = 4, True
            t3f[mask], el_t3f[mask] = 5, True
            t4[mask], el_t4[mask] = 16, True
            is_gold[mask] = True
            continue

        if leaf in ("cd16- cd14hi", "classical monocytes"):
            t2[mask], el_t2[mask] = 1, True
            t2_5p[mask], el_5p[mask] = 1, True
            t3m[mask], el_t3m[mask] = 3, True
            t3f[mask], el_t3f[mask] = 4, True
            t4[mask], el_t4[mask] = 12, True
            is_gold[mask] = True
            continue

        if leaf in ("cd16+ cd14low", "non-classical monocytes"):
            t2[mask], el_t2[mask] = 1, True
            t2_5p[mask], el_5p[mask] = 1, True
            t3m[mask], el_t3m[mask] = 3, True
            t3f[mask], el_t3f[mask] = 4, True
            t4[mask], el_t4[mask] = 13, True
            is_gold[mask] = True
            continue

        if leaf in ("cd56+ nk cells", "nk cells"):
            t2[mask], el_t2[mask] = 0, True
            t2_5p[mask], el_5p[mask] = 0, True
            t3m[mask], el_t3m[mask] = 2, True
            t3f[mask], el_t3f[mask] = 3, True
            is_gold[mask] = True
            continue

        if leaf in ("cd3+ cd56+", "nkt", "cd3+ tcrgd+"):
            t2[mask], el_t2[mask] = 0, True
            t2_5p[mask], el_5p[mask] = 0, True
            t3m[mask], el_t3m[mask] = 0, True
            t3f[mask], el_t3f[mask] = 1, True
            t4[mask], el_t4[mask] = 7, True
            is_gold[mask] = True
            continue

        in_t_branch = any(
            a in ("cd3", "cd3+", "cd3 cells", "cd3+ cells", "cd3+dump-", "cd14-cd3+", "cd19-cd3+", "cd4", "cd4+", "cd8-cd4+", "cd8", "cd8+", "cd8 t cells", "cd4, cd3 subset")
            for a in ancestors
        )
        if not in_t_branch and leaf in ("cd19+", "cd19", "cd19, cd20 subset", "b cells", "bcells", "cd20", "cd20+"):
            if leaf in ("cd20", "cd20+") and not any("cd3-" in a or "cd19" in a or "non-t" in a for a in ancestors):
                continue
            t2[mask], el_t2[mask] = 0, True
            t2_5p[mask], el_5p[mask] = 0, True
            t3m[mask], el_t3m[mask] = 1, True
            t3f[mask], el_t3f[mask] = 2, True
            is_gold[mask] = True
            continue

        if not in_t_branch and leaf in ("non-spike mbcs", "spike mbcs", "activated mbcs", "classical mbcs", "atypical mbcs"):
            t2[mask], el_t2[mask] = 0, True
            t2_5p[mask], el_5p[mask] = 0, True
            t3m[mask], el_t3m[mask] = 1, True
            t3f[mask], el_t3f[mask] = 2, True
            t4[mask], el_t4[mask] = 9, True
            is_gold[mask] = True
            continue

        if leaf in ("cd3", "cd3+", "cd3 cells", "cd3+ cells", "cd3+dump-", "cd14-cd3+", "cd19-cd3+", "t cells", "tcells"):
            t2[mask], el_t2[mask] = 0, True
            t2_5p[mask], el_5p[mask] = 0, True
            t3m[mask], el_t3m[mask] = 0, True
            is_gold[mask] = True
            continue

        if leaf in ("cd4", "cd4+", "cd8-cd4+", "cd4+ tcells", "cd4+ t cells", "cd4 t cells", "cd4, cd3 subset"):
            t2[mask], el_t2[mask] = 0, True
            t2_5p[mask], el_5p[mask] = 0, True
            t3m[mask], el_t3m[mask] = 0, True
            t3f[mask], el_t3f[mask] = 0, True
            is_gold[mask] = True
            continue

        if leaf in ("cd8", "cd8+", "cd4-cd8+", "cd8+ tcells", "cd8+ t cells", "cd8 t cells"):
            t2[mask], el_t2[mask] = 0, True
            t2_5p[mask], el_5p[mask] = 0, True
            t3m[mask], el_t3m[mask] = 0, True
            t3f[mask], el_t3f[mask] = 1, True
            is_gold[mask] = True
            continue

        in_cd4 = any(a in ("cd4", "cd4+", "cd8-cd4+", "cd4+ tcells", "cd4+ t cells", "cd4, cd3 subset") for a in ancestors)
        in_cd8 = any(a in ("cd8", "cd8+", "cd4-cd8+", "cd8+ tcells", "cd8+ t cells", "cd8 t cells") for a in ancestors)
        if in_cd4 and not in_cd8:
            if leaf in ("naive", "1 tn", "tn", "tscm"):
                t4[mask], el_t4[mask], is_gold[mask] = 0, True, True
            elif leaf in ("cm", "central memory", "2 tcm", "tcm"):
                t4[mask], el_t4[mask], is_gold[mask] = 1, True, True
            elif leaf in ("em", "effector memory", "temra", "3 tem", "tem", "4 temra", "12 cxcr5+", "cxcr5+"):
                t4[mask], el_t4[mask], is_gold[mask] = 2, True, True
            elif leaf in ("treg", "tregs", "foxp3+"):
                t4[mask], el_t4[mask], is_gold[mask] = 3, True, True
        elif in_cd8 and not in_cd4:
            if leaf in ("naive", "1 tn", "tn", "tscm"):
                t4[mask], el_t4[mask], is_gold[mask] = 4, True, True
            elif leaf in ("cm", "em", "central memory", "effector memory", "2 tcm", "tcm", "3 tem", "tem"):
                t4[mask], el_t4[mask], is_gold[mask] = 5, True, True
            elif leaf in ("temra", "4 temra", "cd57", "cd57+", "cd107a", "cd107a+"):
                t4[mask], el_t4[mask], is_gold[mask] = 6, True, True


def _p(marker_p_pos: Dict[str, np.ndarray], key: str, n: int, default: float = 0.0) -> np.ndarray:
    arr = marker_p_pos.get(key)
    if arr is not None and len(arr) == n:
        return arr
    return np.full(n, default, dtype=np.float32)


def derive_tier5_granular_and_rare_wbc_v12(
    labels_6t: np.ndarray,
    elig_u16: np.ndarray,
    feat_18d: np.ndarray,
    marker_p_pos: Dict[str, np.ndarray],
    active_mids: Set[int],
    aux_p_pos: Optional[Dict[str, np.ndarray]] = None,
    is_whole_blood: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    n = feat_18d.shape[0]
    t1, t2, t2_5p, t3m, t3f, t4 = [labels_6t[:, i].copy() for i in range(6)]
    t5 = np.full(n, -1, dtype=np.int8)

    el_id = ((elig_u16 >> 1) & 1).astype(bool)
    el_t1 = ((elig_u16 >> 2) & 1).astype(bool)
    el_t2 = ((elig_u16 >> 3) & 1).astype(bool)
    el_5p = ((elig_u16 >> 4) & 1).astype(bool)
    el_t3m = ((elig_u16 >> 5) & 1).astype(bool)
    el_t3f = ((elig_u16 >> 6) & 1).astype(bool)
    el_t4 = ((elig_u16 >> 7) & 1).astype(bool)
    is_gold = ((elig_u16 >> 8) & 1).astype(bool)
    el_t5 = np.zeros(n, dtype=bool)

    live_singlet = ((t1 == 2) & el_t1) | el_id
    active_keys = {CANONICAL_ANTIGENS_V12[m] for m in active_mids if m in CANONICAL_ANTIGENS_V12}
    id_mask_4 = compute_tier4_identifiability_mask_v12(active_mids).numpy().astype(bool)
    id_mask_50 = compute_panel_identifiability_mask_v12(active_mids).numpy().astype(bool)

    ssc_z = feat_18d[:, 3]
    q_ssc = feat_18d[:, 16]

    non_gold_t4 = el_t4 & (~is_gold) & (t4 >= 0)
    if np.any(non_gold_t4):
        bad_id4 = non_gold_t4 & (~id_mask_4[np.clip(t4, 0, 17)])
        if np.any(bad_id4):
            t4[bad_id4] = -1
            el_t4[bad_id4] = False

    if "cd66b_15" in active_keys and "cd16" in active_keys:
        p_66b_n = _p(marker_p_pos, "cd66b_15", n, 0.0)
        p_16_n = _p(marker_p_pos, "cd16", n, 0.0)
        p_14_n = _p(marker_p_pos, "cd14", n, 0.0)
        p_3_n = _p(marker_p_pos, "cd3", n, 0.0)
        neut_st = (
            live_singlet
            & (p_66b_n >= 0.78)
            & (p_16_n >= 0.78)
            & (p_14_n <= 0.22)
            & (p_3_n <= 0.20)
            & ((ssc_z > 0.15) | (q_ssc > 0.55))
            & (~is_gold)
        )
        if int(neut_st.sum()) >= 5:
            t2[neut_st], el_t2[neut_st] = 2, True
            t2_5p[neut_st], el_5p[neut_st] = 2, True
            t3m[neut_st], el_t3m[neut_st] = 4, True
            t3f[neut_st], el_t3f[neut_st] = 5, True
            t4[neut_st], el_t4[neut_st] = 15, True
            el_id[neut_st] = True

    aux_map = aux_p_pos or {}
    has_cd203c_baso = ("cd203c" in aux_map) and ("cd123" in active_keys) and ("hladr" in active_keys)
    has_baso_stain = (
        has_cd203c_baso
        or ("fcer1a" in active_keys and ("cd123" in active_keys or "hladr" in active_keys))
        or ("cd123" in active_keys and "hladr" in active_keys and ("cd14" in active_keys or "fcer1a" in active_keys))
    )
    if has_baso_stain:
        p_fcer = _p(marker_p_pos, "fcer1a", n, 0.0)
        p_123 = _p(marker_p_pos, "cd123", n, 0.0)
        p_dr = _p(marker_p_pos, "hladr", n, 0.0)
        p_203c = _p(aux_map, "cd203c", n, 0.0)
        p_dump = _p(aux_map, "dump", n, 0.0)
        p_lin = np.maximum.reduce([
            _p(marker_p_pos, "cd3", n, 0.0),
            _p(marker_p_pos, "cd19", n, 0.0),
            _p(marker_p_pos, "cd20", n, 0.0),
            _p(marker_p_pos, "cd14", n, 0.0),
            _p(marker_p_pos, "cd56", n, 0.0),
            p_dump,
        ])
        if has_cd203c_baso:
            baso_m = live_singlet & (p_203c >= 0.80) & (p_123 >= 0.78) & (p_dr <= 0.22) & (p_lin <= 0.20) & (ssc_z < 0.65)
        elif "fcer1a" in active_keys and "cd123" in active_keys:
            baso_m = live_singlet & (p_fcer >= 0.80) & (p_123 >= 0.78) & (p_dr <= 0.22) & (p_lin <= 0.20) & (ssc_z < 0.65)
        elif "fcer1a" in active_keys:
            baso_m = live_singlet & (p_fcer >= 0.85) & (p_dr <= 0.20) & (p_lin <= 0.20) & (ssc_z < 0.65)
        else:
            baso_m = live_singlet & (p_123 >= 0.85) & (p_dr <= 0.18) & (p_lin <= 0.20) & (ssc_z < 0.50) & (t3f != 0) & (t3f != 1) & (t3f != 2)

        if int(baso_m.sum()) >= 3:
            t2[baso_m], el_t2[baso_m] = 2, True
            t2_5p[baso_m], el_5p[baso_m] = 4, True
            t3m[baso_m], el_t3m[baso_m] = 4, True
            t3f[baso_m], el_t3f[baso_m] = 5, True
            t4[baso_m], el_t4[baso_m] = 17, True
            el_id[baso_m] = True

    has_eos_stain = (
        ("siglec8" in active_keys)
        or ("ccr3" in active_keys and "cd16" in active_keys)
        or ("cd66b_15" in active_keys and "cd16" in active_keys)
        or (is_whole_blood and "crth2" in active_keys and "cd16" in active_keys)
    )
    if has_eos_stain:
        p_sig8 = _p(marker_p_pos, "siglec8", n, 0.0)
        p_ccr3 = _p(marker_p_pos, "ccr3", n, 0.0)
        p_crth2 = _p(marker_p_pos, "crth2", n, 0.0)
        p_66b = _p(marker_p_pos, "cd66b_15", n, 0.0)
        p_16 = _p(marker_p_pos, "cd16", n, 0.0)
        p_14 = _p(marker_p_pos, "cd14", n, 0.0)
        p_3e = _p(marker_p_pos, "cd3", n, 0.0)
        high_ssc = (ssc_z > 0.70) | (q_ssc > 0.80)
        if "siglec8" in active_keys:
            eos_m = live_singlet & (p_sig8 >= 0.80) & high_ssc & (p_14 <= 0.22)
        elif "ccr3" in active_keys and "cd16" in active_keys:
            eos_m = live_singlet & (p_ccr3 >= 0.80) & (p_16 <= 0.20) & high_ssc & (p_14 <= 0.22)
        elif is_whole_blood and "crth2" in active_keys and "cd16" in active_keys:
            eos_m = live_singlet & (p_crth2 >= 0.80) & (p_16 <= 0.20) & (p_3e <= 0.20) & high_ssc & (p_14 <= 0.22)
        else:
            eos_m = live_singlet & (p_66b >= 0.80) & (p_16 <= 0.18) & ((ssc_z > 0.80) | (q_ssc > 0.84)) & (p_14 <= 0.20)

        if int(eos_m.sum()) >= 3:
            t2[eos_m], el_t2[eos_m] = 2, True
            t2_5p[eos_m], el_5p[eos_m] = 3, True
            t3m[eos_m], el_t3m[eos_m] = 4, True
            t3f[eos_m], el_t3f[eos_m] = 5, True
            t4[eos_m], el_t4[eos_m] = 16, True
            el_id[eos_m] = True

    p_ra = _p(marker_p_pos, "cd45ra", n, 0.0)
    p_ro = _p(marker_p_pos, "cd45ro", n, 0.0)
    p_ccr7 = _p(marker_p_pos, "ccr7", n, 0.0)
    p_27 = _p(marker_p_pos, "cd27", n, 0.0)
    p_28 = _p(marker_p_pos, "cd28", n, 0.5)
    p_57 = _p(marker_p_pos, "cd57", n, 0.0)
    p_klrg = _p(marker_p_pos, "klrg1", n, 0.0)
    p_cxcr5 = _p(marker_p_pos, "cxcr5", n, 0.0)
    p_th1 = np.maximum.reduce([_p(marker_p_pos, "cxcr3", n, 0.0), _p(marker_p_pos, "tbet", n, 0.0), _p(marker_p_pos, "ifng", n, 0.0)])
    p_th17 = np.maximum.reduce([_p(marker_p_pos, "ccr6", n, 0.0), _p(marker_p_pos, "rorgt", n, 0.0), _p(marker_p_pos, "il17a", n, 0.0)])
    p_th2 = np.maximum.reduce([_p(marker_p_pos, "ccr4", n, 0.0), _p(marker_p_pos, "crth2", n, 0.0), _p(marker_p_pos, "gata3", n, 0.0), _p(marker_p_pos, "il4", n, 0.0)])

    m_t4_0 = el_t4 & (t4 == 0)
    if id_mask_50[0] and np.any(m_t4_0):
        t5[m_t4_0], el_t5[m_t4_0] = 0, True

    m_t4_1 = el_t4 & (t4 == 1)
    if id_mask_50[1] and np.any(m_t4_1):
        t5[m_t4_1], el_t5[m_t4_1] = 1, True

    m_t4_2 = el_t4 & (t4 == 2)
    if np.any(m_t4_2):
        has_sub_t4_2 = any(id_mask_50[j] for j in (3, 4, 5, 6, 7))
        if not has_sub_t4_2:
            if id_mask_50[2]:
                t5[m_t4_2], el_t5[m_t4_2] = 2, True
        else:
            ra_neg = (p_ra <= 0.22) if "cd45ra" in active_keys else (p_ro >= 0.78)
            ra_pos = (p_ra >= 0.78) if "cd45ra" in active_keys else (p_ro <= 0.22)
            if id_mask_50[2]:
                unpol = m_t4_2 & ra_neg
                if id_mask_50[4]:
                    unpol = unpol & (p_cxcr5 <= 0.20)
                if id_mask_50[5]:
                    unpol = unpol & (p_th1 <= 0.20)
                if id_mask_50[6]:
                    unpol = unpol & (p_th17 <= 0.20)
                if id_mask_50[7]:
                    unpol = unpol & (p_th2 <= 0.20)
                t5[unpol], el_t5[unpol] = 2, True
            if id_mask_50[3]:
                temra4 = m_t4_2 & ra_pos & ((p_57 >= 0.78) | (p_klrg >= 0.78) | (("cd28" in active_keys) & (p_28 <= 0.20)))
                t5[temra4], el_t5[temra4] = 3, True
            if id_mask_50[7]:
                th2_m = m_t4_2 & ra_neg & (p_th2 >= 0.80) & (p_th1 <= 0.22) & (p_th17 <= 0.22) & (p_cxcr5 <= 0.22)
                t5[th2_m], el_t5[th2_m] = 7, True
            if id_mask_50[6]:
                th17_m = m_t4_2 & ra_neg & (p_th17 >= 0.80) & (p_th1 <= 0.22) & (p_cxcr5 <= 0.22)
                t5[th17_m], el_t5[th17_m] = 6, True
            if id_mask_50[5]:
                th1_m = m_t4_2 & ra_neg & (p_th1 >= 0.80) & (p_th17 <= 0.22) & (p_cxcr5 <= 0.22)
                t5[th1_m], el_t5[th1_m] = 5, True
            if id_mask_50[4]:
                tfh_m = m_t4_2 & ra_neg & (p_cxcr5 >= 0.80)
                t5[tfh_m], el_t5[tfh_m] = 4, True

    m_t4_3 = el_t4 & (t4 == 3)
    if np.any(m_t4_3):
        if id_mask_50[8] and ("cd45ra" in active_keys or "cd45ro" in active_keys):
            ra_hi = (p_ra >= 0.78) if "cd45ra" in active_keys else (p_ro <= 0.22)
            ra_lo = (p_ra <= 0.22) if "cd45ra" in active_keys else (p_ro >= 0.78)
            t5[m_t4_3 & ra_hi], el_t5[m_t4_3 & ra_hi] = 8, True
            if id_mask_50[9]:
                t5[m_t4_3 & ra_lo], el_t5[m_t4_3 & ra_lo] = 9, True
        elif id_mask_50[9]:
            t5[m_t4_3], el_t5[m_t4_3] = 9, True

    m_t4_4 = el_t4 & (t4 == 4)
    if id_mask_50[10] and np.any(m_t4_4):
        t5[m_t4_4], el_t5[m_t4_4] = 10, True

    m_t4_5 = el_t4 & (t4 == 5)
    if np.any(m_t4_5):
        nav_pos = (p_ccr7 >= 0.78) if "ccr7" in active_keys else (p_27 >= 0.78)
        nav_neg = (p_ccr7 <= 0.22) if "ccr7" in active_keys else (p_27 <= 0.22)
        p_pd1 = _p(marker_p_pos, "pd1", n, 0.0)
        p_tcf = np.maximum(_p(marker_p_pos, "tcf1", n, 0.0), _p(marker_p_pos, "cxcr5", n, 0.0))
        p_tex = np.maximum.reduce([
            _p(marker_p_pos, "tim3", n, 0.0),
            _p(marker_p_pos, "tigit", n, 0.0),
            _p(marker_p_pos, "lag3", n, 0.0),
            _p(marker_p_pos, "tox", n, 0.0),
            _p(marker_p_pos, "cd39", n, 0.0),
        ])
        non_ex = (p_pd1 <= 0.22) if (id_mask_50[15] or id_mask_50[16]) else np.ones(n, dtype=bool)
        non_trm = (_p(marker_p_pos, "cd103", n, 0.0) <= 0.22) if id_mask_50[14] else np.ones(n, dtype=bool)

        if id_mask_50[11]:
            cm8 = m_t4_5 & nav_pos & non_ex & non_trm
            t5[cm8], el_t5[cm8] = 11, True
        if id_mask_50[12]:
            em1 = m_t4_5 & nav_neg & non_ex & non_trm
            if id_mask_50[13]:
                if "cd28" in active_keys:
                    em1 = em1 & (p_28 >= 0.75)
                if "cd57" in active_keys:
                    em1 = em1 & (p_57 <= 0.20)
                if "klrg1" in active_keys:
                    em1 = em1 & (p_klrg <= 0.20)
            t5[em1], el_t5[em1] = 12, True
        if id_mask_50[13]:
            sen_pos = (("cd28" in active_keys) & (p_28 <= 0.20)) | (p_57 >= 0.80) | (p_klrg >= 0.80)
            tem2 = m_t4_5 & nav_neg & non_ex & non_trm & sen_pos
            t5[tem2], el_t5[tem2] = 13, True
        if id_mask_50[14]:
            trm8 = m_t4_5 & (_p(marker_p_pos, "cd69", n, 0.0) >= 0.80) & (_p(marker_p_pos, "cd103", n, 0.0) >= 0.80)
            t5[trm8], el_t5[trm8] = 14, True
        if id_mask_50[15]:
            tpex = m_t4_5 & (p_pd1 >= 0.80) & (p_tcf >= 0.78) & (p_tex <= 0.22)
            t5[tpex], el_t5[tpex] = 15, True
        if id_mask_50[16]:
            tex = m_t4_5 & (p_pd1 >= 0.80) & (p_tex >= 0.80)
            t5[tex], el_t5[tex] = 16, True

    m_t4_6 = el_t4 & (t4 == 6)
    if id_mask_50[17] and np.any(m_t4_6):
        t5[m_t4_6], el_t5[m_t4_6] = 17, True

    m_t4_7 = el_t4 & (t4 == 7)
    if np.any(m_t4_7):
        p_gd = np.maximum(_p(marker_p_pos, "tcrgd", n, 0.0), _p(marker_p_pos, "tcr_vd2", n, 0.0))
        p_56_u = _p(marker_p_pos, "cd56", n, 0.0)
        if id_mask_50[20]:
            nkt = m_t4_7 & (p_56_u >= 0.80) & ((p_gd <= 0.20) if id_mask_50[18] else True)
            t5[nkt], el_t5[nkt] = 20, True
        if id_mask_50[18]:
            gd2 = m_t4_7 & (p_gd >= 0.80) & ((_p(marker_p_pos, "tcr_vd1", n, 0.0) <= 0.20) if id_mask_50[19] else True)
            t5[gd2], el_t5[gd2] = 18, True
        if id_mask_50[19]:
            gd1 = m_t4_7 & (_p(marker_p_pos, "tcr_vd1", n, 0.0) >= 0.80)
            t5[gd1], el_t5[gd1] = 19, True
        if id_mask_50[21]:
            mait = m_t4_7 & (_p(marker_p_pos, "cd161", n, 0.0) >= 0.80) & ((p_gd <= 0.20) if id_mask_50[18] else True)
            if "tcr_va7_2" in active_keys:
                mait = mait & (_p(marker_p_pos, "tcr_va7_2", n, 0.0) >= 0.78)
            t5[mait], el_t5[mait] = 21, True
        if id_mask_50[22]:
            inkt = m_t4_7 & (_p(marker_p_pos, "tcr_va24", n, 0.0) >= 0.80)
            t5[inkt], el_t5[inkt] = 22, True

    m_t4_8 = el_t4 & (t4 == 8)
    p_igd = _p(marker_p_pos, "igd", n, 0.5)
    p_igm = _p(marker_p_pos, "igm", n, 0.0)
    p_24 = _p(marker_p_pos, "cd24", n, 0.0)
    p_38 = _p(marker_p_pos, "cd38", n, 0.0)
    if np.any(m_t4_8):
        non_trb = (~((p_24 >= 0.50) & (p_38 >= 0.50))) if id_mask_50[23] else np.ones(n, dtype=bool)
        if id_mask_50[24]:
            nb = m_t4_8 & (p_igd >= 0.78) & (p_27 <= 0.22) & non_trb
            t5[nb], el_t5[nb] = 24, True
        if id_mask_50[25]:
            mzb = m_t4_8 & (p_igm >= 0.78) & (p_27 >= 0.75)
            t5[mzb], el_t5[mzb] = 25, True
        if id_mask_50[23]:
            trb = m_t4_8 & (p_24 >= 0.80) & (p_38 >= 0.80) & (p_27 <= 0.22)
            t5[trb], el_t5[trb] = 23, True

    m_t4_9 = el_t4 & (t4 == 9)
    if np.any(m_t4_9):
        p_pc = np.maximum(_p(marker_p_pos, "cd138", n, 0.0), _p(marker_p_pos, "bcma", n, 0.0))
        is_pb = ((p_38 >= 0.85) & (p_27 >= 0.78)) | (p_pc >= 0.80)
        non_pb = (~((p_38 >= 0.55) | (p_pc >= 0.45))) if id_mask_50[29] else np.ones(n, dtype=bool)
        if id_mask_50[26]:
            unsw = m_t4_9 & (p_igd >= 0.78) & (p_27 >= 0.78) & non_pb
            t5[unsw], el_t5[unsw] = 26, True
        if id_mask_50[27]:
            swb = m_t4_9 & (p_igd <= 0.22) & (p_27 >= 0.78) & non_pb
            t5[swb], el_t5[swb] = 27, True
        if id_mask_50[28]:
            dnb = m_t4_9 & (p_igd <= 0.22) & (p_27 <= 0.22) & non_pb
            t5[dnb], el_t5[dnb] = 28, True
        if id_mask_50[29]:
            pb = m_t4_9 & is_pb
            t5[pb], el_t5[pb] = 29, True

    if id_mask_50[48]:
        m_t4_8_cd5 = (el_t4 & (t4 == 8)) & (_p(marker_p_pos, "igd", n, 0.0) >= 0.65) & (_p(marker_p_pos, "cd5", n, 0.0) >= 0.78)
        if int(m_t4_8_cd5.sum()) >= 3:
            t5[m_t4_8_cd5], el_t5[m_t4_8_cd5] = 48, True

    m_t4_10 = el_t4 & (t4 == 10)
    p_56 = _p(marker_p_pos, "cd56", n, 0.5)
    p_16 = _p(marker_p_pos, "cd16", n, 0.5)
    if np.any(m_t4_10):
        p_ad = np.maximum(p_57, _p(marker_p_pos, "nkg2c", n, 0.0))
        if id_mask_50[30]:
            mat_nk = m_t4_10 & (p_56 >= 0.65) & (p_16 >= 0.78)
            if id_mask_50[31]:
                mat_nk = mat_nk & (p_ad <= 0.22)
            t5[mat_nk], el_t5[mat_nk] = 30, True
        if id_mask_50[32]:
            unk = m_t4_10 & (p_56 <= 0.22) & (p_16 >= 0.80)
            t5[unk], el_t5[unk] = 32, True
        if id_mask_50[31]:
            ad_nk = m_t4_10 & (p_56 >= 0.65) & (p_ad >= 0.80)
            t5[ad_nk], el_t5[ad_nk] = 31, True

    m_t4_11 = el_t4 & (t4 == 11)
    if np.any(m_t4_11):
        if id_mask_50[33]:
            br_nk = m_t4_11 & (p_16 <= 0.20) & (p_56 >= 0.85)
            t5[br_nk], el_t5[br_nk] = 33, True
        if id_mask_50[34]:
            tr_nk = m_t4_11 & (p_16 >= 0.65) & (p_56 >= 0.88)
            t5[tr_nk], el_t5[tr_nk] = 34, True
        if id_mask_50[35]:
            cd69_nk = m_t4_11 & (p_56 >= 0.85) & (p_16 <= 0.20) & (_p(marker_p_pos, "cd69", n, 0.0) >= 0.78)
            t5[cd69_nk], el_t5[cd69_nk] = 35, True

    m_t4_12 = el_t4 & (t4 == 12)
    p_14 = _p(marker_p_pos, "cd14", n, 0.5)
    p_dr = _p(marker_p_pos, "hladr", n, 0.5)
    if np.any(m_t4_12):
        if id_mask_50[37] and "hladr" in active_keys:
            if id_mask_50[36]:
                cl_mo = m_t4_12 & (p_14 >= 0.78) & (p_dr >= 0.78)
                t5[cl_mo], el_t5[cl_mo] = 36, True
            p_my = np.maximum(_p(marker_p_pos, "cd11b", n, 0.0), np.maximum(_p(marker_p_pos, "cd33", n, 0.0), p_14))
            mdsc = m_t4_12 & (p_14 >= 0.80) & (p_dr <= 0.15) & (p_my >= 0.80)
            t5[mdsc], el_t5[mdsc] = 37, True
        elif id_mask_50[36]:
            t5[m_t4_12], el_t5[m_t4_12] = 36, True
        if id_mask_50[49]:
            p_act_mo = np.maximum(_p(marker_p_pos, "cd64", n, 0.0), _p(marker_p_pos, "cd86", n, 0.0))
            act_mo = m_t4_12 & (p_14 >= 0.78) & (p_dr >= 0.78) & (p_act_mo >= 0.80)
            if int(act_mo.sum()) >= 3:
                t5[act_mo], el_t5[act_mo] = 49, True

    m_t4_13 = el_t4 & (t4 == 13)
    if np.any(m_t4_13):
        if id_mask_50[38]:
            int_mo = m_t4_13 & (p_14 >= 0.78) & (p_16 >= 0.78)
            t5[int_mo], el_t5[int_mo] = 38, True
        if id_mask_50[39]:
            nc_mo = m_t4_13 & (p_14 <= 0.22) & (p_16 >= 0.80)
            t5[nc_mo], el_t5[nc_mo] = 39, True

    m_t4_14 = el_t4 & (t4 == 14)
    if np.any(m_t4_14):
        p_pdc = np.maximum(_p(marker_p_pos, "cd123", n, 0.0), _p(marker_p_pos, "cd303_304", n, 0.0))
        p_1c = _p(marker_p_pos, "cd1c", n, 0.0)
        p_141 = _p(marker_p_pos, "cd141", n, 0.0)
        p_11c = _p(marker_p_pos, "cd11c", n, 0.0)
        if id_mask_50[42]:
            pdc = m_t4_14 & (p_pdc >= 0.80) & ((p_11c <= 0.22) if "cd11c" in active_keys else True) & ((p_1c <= 0.22) if "cd1c" in active_keys else True)
            t5[pdc], el_t5[pdc] = 42, True
        if id_mask_50[41]:
            cdc2 = m_t4_14 & (p_1c >= 0.80) & ((p_141 <= 0.22) if "cd141" in active_keys else True)
            t5[cdc2], el_t5[cdc2] = 41, True
        if id_mask_50[40]:
            cdc1 = m_t4_14 & (p_141 >= 0.80) & ((p_1c <= 0.22) if "cd1c" in active_keys else True)
            t5[cdc1], el_t5[cdc1] = 40, True
        if id_mask_50[43]:
            idc = m_t4_14 & (p_11c >= 0.80) & (p_16 >= 0.80) & (p_14 <= 0.22) & ((p_1c <= 0.22) if "cd1c" in active_keys else True)
            t5[idc], el_t5[idc] = 43, True

    m_t4_15 = el_t4 & (t4 == 15)
    if np.any(m_t4_15):
        if id_mask_50[45] and "cd10" in active_keys:
            p_10 = _p(marker_p_pos, "cd10", n, 0.5)
            mat_neu = m_t4_15 & (p_16 >= 0.78) & (p_10 >= 0.75)
            imm_neu = m_t4_15 & (p_16 <= 0.25) & (p_10 <= 0.22)
            if id_mask_50[44]:
                t5[mat_neu], el_t5[mat_neu] = 44, True
            t5[imm_neu], el_t5[imm_neu] = 45, True
        elif id_mask_50[44]:
            t5[m_t4_15], el_t5[m_t4_15] = 44, True

    m_t4_16 = el_t4 & (t4 == 16)
    if id_mask_50[46] and np.any(m_t4_16):
        t5[m_t4_16], el_t5[m_t4_16] = 46, True

    m_t4_17 = el_t4 & (t4 == 17)
    if id_mask_50[47] and np.any(m_t4_17):
        t5[m_t4_17], el_t5[m_t4_17] = 47, True

    labels_7t = np.stack([t1, t2, t2_5p, t3m, t3f, t4, t5], axis=1).astype(np.int8)
    eb_out = (
        np.ones(n, dtype=np.uint16)
        | (el_id.astype(np.uint16) << 1)
        | (el_t1.astype(np.uint16) << 2)
        | (el_t2.astype(np.uint16) << 3)
        | (el_5p.astype(np.uint16) << 4)
        | (el_t3m.astype(np.uint16) << 5)
        | (el_t3f.astype(np.uint16) << 6)
        | (el_t4.astype(np.uint16) << 7)
        | (is_gold.astype(np.uint16) << 8)
        | (el_t5.astype(np.uint16) << 9)
    )
    return labels_7t, eb_out


def derive_extended_7tier_labels_v12(
    base_labels: Dict[str, Any],
    feat_18d: np.ndarray,
    avail_6: np.ndarray,
    marker_p_pos: Dict[str, np.ndarray],
    active_mids: Set[int],
    biosample_type: str = "",
    wsp_path_masks: Optional[Dict[str, np.ndarray]] = None,
    sorter_info: Optional[Dict[str, Any]] = None,
    force_enriched_specimen: bool = False,
    aux_p_pos: Optional[Dict[str, np.ndarray]] = None,
) -> Dict[str, Any]:
    n = feat_18d.shape[0]
    t1 = base_labels["tier1_labels"].astype(np.int8).copy()
    t2 = base_labels["tier2_labels"].astype(np.int8).copy()
    t3f = base_labels["tier3_labels"].astype(np.int8).copy()
    t3m = base_labels["tier3_merged_t"].astype(np.int8).copy()

    el_id = base_labels["eligible_identity_training"].astype(bool).copy()
    el_t1 = base_labels["eligible_tier1_qc"].astype(bool).copy()
    el_t2 = base_labels["eligible_tier2_lineage"].astype(bool).copy()
    el_t3m = base_labels["eligible_tier3_merged"].astype(bool).copy()
    el_t3f = (base_labels["eligible_tier3_fine"].astype(bool) & (t3f >= 0)).copy()

    has_hw = bool(avail_6[1] or avail_6[2] or avail_6[4] or avail_6[5])
    if not has_hw:
        el_t1[:] = False
        t1[:] = -1

    t2_5p = np.full(n, -1, dtype=np.int8)
    t4 = np.full(n, -1, dtype=np.int8)
    el_5p = np.zeros(n, dtype=bool)
    el_t4 = np.zeros(n, dtype=bool)
    is_gold = np.zeros(n, dtype=bool)

    def _pos(m: str, thr: float = 0.80) -> np.ndarray:
        return marker_p_pos[m] >= thr if m in marker_p_pos else np.zeros(n, dtype=bool)

    def _neg(m: str, thr: float = 0.20) -> np.ndarray:
        return marker_p_pos[m] <= thr if m in marker_p_pos else np.zeros(n, dtype=bool)

    def _has(m: str) -> bool:
        return m in marker_p_pos

    z_fsc_a = feat_18d[:, 0]
    z_ssc_a = feat_18d[:, 3]
    q_ssc = feat_18d[:, 16]
    bio_low = biosample_type.strip().lower()
    is_wb = ("whole blood" in bio_low) or ("bone marrow" in bio_low)

    if _has("cd20") and _has("cd3") and not _has("cd19"):
        b_cd20 = el_id & _pos("cd20", 0.85) & _neg("cd3", 0.15) & (z_ssc_a < 0.70)
        if _has("cd14"):
            b_cd20 &= _neg("cd14", 0.20)
        t2[b_cd20], el_t2[b_cd20] = 0, True
        t3m[b_cd20], el_t3m[b_cd20] = 1, True
        if _has("cd4") and _has("cd8"):
            t3f[b_cd20], el_t3f[b_cd20] = 2, True

    if _has("cd3") and _has("cd4") and _has("cd8"):
        viable_or_id = el_id | ((t1 == 2) & el_t1)
        t_pos = viable_or_id & _pos("cd3", 0.85) & (z_ssc_a < 0.70)
        for ex_m in ("cd14", "cd19", "cd20"):
            if _has(ex_m):
                t_pos &= _neg(ex_m, 0.18)
        cd4_only = t_pos & _pos("cd4", 0.85) & _neg("cd8", 0.18) & (~el_t3f)
        cd8_only = t_pos & _pos("cd8", 0.85) & _neg("cd4", 0.18) & (~el_t3f)
        for m_t, fine_cls in ((cd4_only, 0), (cd8_only, 1)):
            el_id[m_t] = True
            t2[m_t], el_t2[m_t] = 0, True
            t3m[m_t], el_t3m[m_t] = 0, True
            t3f[m_t], el_t3f[m_t] = fine_cls, True

    lymph_m = el_t2 & (t2 == 0)
    mono_m = el_t2 & (t2 == 1)
    t2_5p[lymph_m], el_5p[lymph_m] = 0, True
    t2_5p[mono_m], el_5p[mono_m] = 1, True

    if _has("cd123") and _has("hladr"):
        baso_m = el_id & (z_ssc_a < 0.45) & _pos("cd123", 0.85) & _neg("hladr", 0.18)
        for lin_m in ("cd3", "cd19", "cd20", "cd14", "cd56"):
            if _has(lin_m):
                baso_m &= _neg(lin_m, 0.18)
        t2[baso_m], el_t2[baso_m] = 2, True
        t2_5p[baso_m], el_5p[baso_m] = 4, True
        t3m[baso_m], el_t3m[baso_m] = 4, True
        t3f[baso_m], el_t3f[baso_m] = 5, True
        t4[baso_m], el_t4[baso_m] = 17, True

    gran_m = el_t2 & (t2 == 2) & (t2_5p < 0)
    if _has("cd16"):
        neut_m = gran_m & _pos("cd16", 0.80)
        eos_m = gran_m & _neg("cd16", 0.18) & ((z_ssc_a > 0.70) | (q_ssc > 0.78))
        t2_5p[neut_m], el_5p[neut_m] = 2, True
        t4[neut_m], el_t4[neut_m] = 15, True
        t2_5p[eos_m], el_5p[eos_m] = 3, True
        t4[eos_m], el_t4[eos_m] = 16, True

    cd4_m = el_t3f & (t3f == 0)
    if np.any(cd4_m):
        if _has("foxp3") or (_has("cd25") and _has("cd127")):
            treg_m = cd4_m & (_pos("foxp3", 0.85) if _has("foxp3") else (_pos("cd25", 0.82) & _neg("cd127", 0.20)))
            t4[treg_m], el_t4[treg_m] = 3, True
        rem_cd4 = cd4_m & (~el_t4)
        if (_has("cd45ra") or _has("cd45ro")) and (_has("ccr7") or _has("cd27")):
            is_ra = _pos("cd45ra", 0.78) if _has("cd45ra") else _neg("cd45ro", 0.22)
            is_not_ra = _neg("cd45ra", 0.22) if _has("cd45ra") else _pos("cd45ro", 0.78)
            is_hom = _pos("ccr7", 0.78) if _has("ccr7") else _pos("cd27", 0.78)
            is_not_hom = _neg("ccr7", 0.22) if _has("ccr7") else _neg("cd27", 0.22)
            t4[rem_cd4 & is_ra & is_hom], el_t4[rem_cd4 & is_ra & is_hom] = 0, True
            t4[rem_cd4 & is_not_ra & is_hom], el_t4[rem_cd4 & is_not_ra & is_hom] = 1, True
            t4[rem_cd4 & (is_not_ra | is_ra) & is_not_hom], el_t4[rem_cd4 & (is_not_ra | is_ra) & is_not_hom] = 2, True

    cd8_m = el_t3f & (t3f == 1)
    if np.any(cd8_m):
        if (_has("cd45ra") or _has("cd45ro")) and (_has("ccr7") or _has("cd27") or _has("cd28")):
            is_ra = _pos("cd45ra", 0.78) if _has("cd45ra") else _neg("cd45ro", 0.22)
            is_not_ra = _neg("cd45ra", 0.22) if _has("cd45ra") else _pos("cd45ro", 0.78)
            hom_m = "ccr7" if _has("ccr7") else ("cd27" if _has("cd27") else "cd28")
            is_hom = _pos(hom_m, 0.78)
            is_not_hom = _neg(hom_m, 0.22)
            t4[cd8_m & is_ra & is_hom], el_t4[cd8_m & is_ra & is_hom] = 4, True
            t4[cd8_m & is_not_ra], el_t4[cd8_m & is_not_ra] = 5, True
            t4[cd8_m & is_ra & is_not_hom], el_t4[cd8_m & is_ra & is_not_hom] = 6, True
        elif _has("cd57"):
            eff_8 = cd8_m & (_pos("cd57", 0.85) | (_pos("cd107a", 0.85) if _has("cd107a") else False))
            t4[eff_8], el_t4[eff_8] = 6, True

    if _has("cd3") and (_has("tcrgd") or _has("cd56")):
        nkt_gd = el_id & _pos("cd3", 0.85) & (
            (_pos("tcrgd", 0.85) if _has("tcrgd") else False)
            | (_pos("cd56", 0.85) if _has("cd56") else False)
        )
        t3m[nkt_gd], el_t3m[nkt_gd] = 0, True
        t3f[nkt_gd], el_t3f[nkt_gd] = 1, True
        t4[nkt_gd], el_t4[nkt_gd] = 7, True

    b_m = el_t3m & (t3m == 1)
    if np.any(b_m) and (_has("cd27") or _has("igd") or (_has("cd38") and _has("cd20"))):
        if _has("cd27") and _has("igd"):
            mem_b = b_m & _pos("cd27", 0.80)
            naive_b = b_m & _neg("cd27", 0.20) & _pos("igd", 0.78)
        elif _has("cd27"):
            mem_b = b_m & _pos("cd27", 0.80)
            naive_b = b_m & _neg("cd27", 0.20)
        elif _has("igd"):
            naive_b = b_m & _pos("igd", 0.80)
            mem_b = b_m & _neg("igd", 0.20)
        else:
            mem_b = b_m & _pos("cd38", 0.85) & _neg("cd20", 0.22)
            naive_b = b_m & _pos("cd20", 0.80) & _neg("cd38", 0.25)
        t4[naive_b], el_t4[naive_b] = 8, True
        t4[mem_b], el_t4[mem_b] = 9, True

    nk_m = el_t3m & (t3m == 2)
    if np.any(nk_m) and _has("cd56") and _has("cd16"):
        nk_dim = nk_m & _pos("cd16", 0.78)
        nk_brt = nk_m & _neg("cd16", 0.20) & _pos("cd56", 0.88)
        t4[nk_dim], el_t4[nk_dim] = 10, True
        t4[nk_brt], el_t4[nk_brt] = 11, True

    if _has("cd14") and _has("cd16"):
        c_mono = mono_m & _pos("cd14", 0.80) & _neg("cd16", 0.22)
        t4[c_mono], el_t4[c_mono] = 12, True

        if _has("hladr") and (not is_wb or (_has("cd66b_15") and _has("cd56"))):
            nc_mono = (
                el_id
                & (z_fsc_a > -0.20)
                & (z_ssc_a > -0.45)
                & (z_ssc_a < 0.65)
                & _pos("cd16", 0.82)
                & _neg("cd14", 0.22)
                & _pos("hladr", 0.80)
            )
            for lin_m in ("cd3", "cd19", "cd20", "cd56", "cd66b_15"):
                if _has(lin_m):
                    nc_mono &= _neg(lin_m, 0.18)
            t2[nc_mono], el_t2[nc_mono] = 1, True
            t2_5p[nc_mono], el_5p[nc_mono] = 1, True
            t3m[nc_mono], el_t3m[nc_mono] = 3, True
            t3f[nc_mono], el_t3f[nc_mono] = 4, True
            t4[nc_mono], el_t4[nc_mono] = 13, True

    has_b_excl = _has("cd19") or _has("cd20")
    has_lin_dc_guard = _has("cd14") and has_b_excl
    if _has("hladr") and (
        _has("cd141")
        or _has("cd303_304")
        or (_has("cd1c") and has_b_excl)
        or ((_has("cd11c") or _has("cd123")) and has_lin_dc_guard)
    ):
        dc_m = el_id & _pos("hladr", 0.82) & (z_ssc_a < 0.70)
        for lin_m in ("cd3", "cd19", "cd20", "cd14", "cd56", "cd66b_15"):
            if _has(lin_m):
                dc_m &= _neg(lin_m, 0.18)
        dc_spec = np.zeros(n, dtype=bool)
        for dm in ("cd141", "cd303_304"):
            if _has(dm):
                dc_spec |= _pos(dm, 0.82)
        if _has("cd1c") and has_b_excl:
            dc_spec |= _pos("cd1c", 0.82)
        if has_lin_dc_guard:
            for dm in ("cd11c", "cd123"):
                if _has(dm):
                    dc_spec |= _pos(dm, 0.82)
        dc_m &= dc_spec
        t2[dc_m], el_t2[dc_m] = 1, True
        t2_5p[dc_m], el_5p[dc_m] = 1, True
        t3m[dc_m], el_t3m[dc_m] = 3, True
        t3f[dc_m], el_t3f[dc_m] = 4, True
        t4[dc_m], el_t4[dc_m] = 14, True

    if wsp_path_masks:
        apply_full_path_wsp_masks_to_7tier_v12(
            wsp_path_masks=wsp_path_masks,
            t1=t1, t2=t2, t2_5p=t2_5p, t3m=t3m, t3f=t3f, t4=t4,
            el_t1=el_t1, el_t2=el_t2, el_5p=el_5p, el_t3m=el_t3m, el_t3f=el_t3f, el_t4=el_t4,
            is_gold=is_gold, has_height_or_width=has_hw,
        )
        el_id |= el_t2 | el_5p | el_t3m | el_t3f | el_t4

    if force_enriched_specimen or (sorter_info and bool(sorter_info.get("is_sorted_or_enriched", False))):
        specimen_label = -1
    elif is_wb:
        specimen_label = 0
    elif "pbmc" in bio_low or "cord blood" in bio_low:
        specimen_label = 1
    else:
        specimen_label = -1

    labels_6t = np.stack([t1, t2, t2_5p, t3m, t3f, t4], axis=1).astype(np.int8)
    eb_6 = (
        np.ones(n, dtype=np.uint16)
        | (el_id.astype(np.uint16) << 1)
        | (el_t1.astype(np.uint16) << 2)
        | (el_t2.astype(np.uint16) << 3)
        | (el_5p.astype(np.uint16) << 4)
        | (el_t3m.astype(np.uint16) << 5)
        | (el_t3f.astype(np.uint16) << 6)
        | (el_t4.astype(np.uint16) << 7)
        | (is_gold.astype(np.uint16) << 8)
    )

    labels_7t, elig_u16 = derive_tier5_granular_and_rare_wbc_v12(
        labels_6t=labels_6t,
        elig_u16=eb_6,
        feat_18d=feat_18d,
        marker_p_pos=marker_p_pos,
        active_mids=active_mids,
        aux_p_pos=aux_p_pos,
        is_whole_blood=is_wb,
    )
    return {
        "labels_7t": labels_7t,
        "labels_6t": labels_7t[:, :6],
        "elig_u16": elig_u16,
        "specimen_label": int(specimen_label),
    }
