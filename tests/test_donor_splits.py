from __future__ import annotations

import json
from pathlib import Path
import re

import numpy as np
import pandas as pd
import pytest

from src.preprocessing.marker_ontology import (
    KEY_TO_ANTIGEN_ID_V12,
    resolve_v12_marker,
)
from src.preprocessing.flowjo_gating import derive_tier5_granular_and_rare_wbc_v12

PROJECT_ROOT = Path(__file__).resolve().parents[1]
R3_ROOT = PROJECT_ROOT / "artifacts"
R1_PROV_CSV = PROJECT_ROOT / "artifacts" / "v12_r1" / "manifests" / "per_file_provenance_manifest_v12_r1.csv"
ATLAS_LEDGER = PROJECT_ROOT / "artifacts" / "manifests" / "exclusion_ledger.json"


def test_r3_ontology_dump_guards_spaces_and_viability_aliases():
    for pns in ("CD14/19", "CD14/CD19", "CD3/19/14", "CD14_TCRgd", "CD3_IgD", "DUMP"):
        assert resolve_v12_marker("PerCP-Cy5.5-A", pns, allow_open_vocab_hash=True) is None, f"Leak on {pns}"

    assert resolve_v12_marker("FL1-A", "CD19/20")[1] == "cd19"
    assert resolve_v12_marker("FL1-A", "CD15/66b")[1] == "cd66b_15"
    assert resolve_v12_marker("FL1-A", "CD303/304")[1] == "cd303_304"

    assert resolve_v12_marker("PE-Cy5-A", "CD 123")[1] == "cd123"
    assert resolve_v12_marker("APC-Cy7-A", "CD 69")[1] == "cd69"
    assert resolve_v12_marker("PE-A", "gd")[1] == "tcrgd"

    for pns in ("LD", "L/D", "LDY", "LD_Aqua", "LD_Yellow"):
        res = resolve_v12_marker("APC-Cy7-A", pns)
        assert res is not None and res[1] == "viab", f"Failed viab alias {pns}: {res}"


def test_r3_cd203c_basophil_and_crth2_eosinophil_gating_rules():
    n = 100
    feat_18d = np.zeros((n, 18), dtype=np.float32)
    feat_18d[:20, 3] = 0.0
    feat_18d[20:40, 3] = 1.6
    feat_18d[20:40, 16] = 0.92

    labels_6t = np.full((n, 6), -1, dtype=np.int8)
    labels_6t[:, 0] = 2
    elig_u16 = (np.ones(n, dtype=np.uint16) | (1 << 1) | (1 << 2)).astype(np.uint16)

    mp_baso = {
        "cd123": np.where(np.arange(n) < 20, 0.95, 0.05).astype(np.float32),
        "hladr": np.full(n, 0.05, dtype=np.float32),
    }
    aux_baso = {
        "cd203c": np.where(np.arange(n) < 20, 0.95, 0.05).astype(np.float32),
        "dump": np.full(n, 0.05, dtype=np.float32),
    }
    mids_baso = {KEY_TO_ANTIGEN_ID_V12["cd123"], KEY_TO_ANTIGEN_ID_V12["hladr"]}
    l7_b, eb_b = derive_tier5_granular_and_rare_wbc_v12(
        labels_6t, elig_u16, feat_18d, mp_baso, mids_baso, aux_p_pos=aux_baso, is_whole_blood=True
    )
    assert int((l7_b[:20, 2] == 4).sum()) == 20
    assert int((l7_b[:20, 5] == 17).sum()) == 20
    assert int((l7_b[:20, 6] == 47).sum()) == 20
    assert int((l7_b[20:, 2] == 4).sum()) == 0

    mp_eos = {
        "crth2": np.where((np.arange(n) >= 20) & (np.arange(n) < 40), 0.95, 0.05).astype(np.float32),
        "cd16": np.where((np.arange(n) >= 20) & (np.arange(n) < 40), 0.05, 0.90).astype(np.float32),
        "cd3": np.full(n, 0.05, dtype=np.float32),
    }
    mids_eos = {KEY_TO_ANTIGEN_ID_V12["crth2"], KEY_TO_ANTIGEN_ID_V12["cd16"], KEY_TO_ANTIGEN_ID_V12["cd3"]}
    l7_e, eb_e = derive_tier5_granular_and_rare_wbc_v12(
        labels_6t, elig_u16, feat_18d, mp_eos, mids_eos, is_whole_blood=True
    )
    assert int((l7_e[20:40, 2] == 3).sum()) == 20
    assert int((l7_e[20:40, 5] == 16).sum()) == 20
    assert int((l7_e[20:40, 6] == 46).sum()) == 20
    assert int((l7_e[40:, 2] == 3).sum()) == 0


def test_r3_split_manifest_zero_leakage_and_cal_donor_power():
    man_p = R3_ROOT / "manifests" / "immport_split_manifest.json"
    if not man_p.is_file():
        pytest.skip("immport_split_manifest.json not yet curated")

    man = json.loads(man_p.read_text(encoding="utf-8"))
    assert man["zero_pretrain_sub_overlap_verified"] is True
    assert man["zero_pretrain_hash_overlap_verified"] is True
    assert man["zero_4way_donor_overlap_verified"] is True

    splits = {k: set(v) for k, v in man["donors_by_split"].items()}
    assert set(splits.keys()) == {"train", "val", "cal", "test"}
    for a in ("train", "val", "cal", "test"):
        for b in ("train", "val", "cal", "test"):
            if a < b:
                assert not (splits[a] & splits[b]), f"Donor leak between {a} and {b}!"

    if ATLAS_LEDGER.is_file():
        led = json.loads(ATLAS_LEDGER.read_text(encoding="utf-8"))
        blocked = set(led.get("leonore_train_val_cal_sub_donors", []))
        for sp_name, s_set in splits.items():
            assert not (s_set & blocked), f"Pretrain SUB donor leaked into {sp_name}!"

    if R1_PROV_CSV.is_file():
        pdf = pd.read_csv(R1_PROV_CSV, low_memory=False)
        prov_subs = set()
        for col in ("biological_donor_id", "recorded_legacy_donor_id"):
            if col in pdf.columns:
                for v in pdf[col].dropna().astype(str):
                    prov_subs.update(re.findall(r"SUB\d+", v))
        for sp_name, s_set in splits.items():
            assert not (s_set & prov_subs), f"v12_r1 provenance SUB donor leaked into {sp_name}: {sorted(s_set & prov_subs)}!"

    sum_p = R3_ROOT / "data" / "mmap_r3_immport" / "curation_summary.json"
    if sum_p.is_file():
        s = json.loads(sum_p.read_text(encoding="utf-8"))
        cal_aud = s.get("cal_r3_addon", {}).get("donor_counts_by_head", {})
        if "tier2_5part" in cal_aud:
            wb_5p = cal_aud["tier2_5part"]["wb"]
            assert wb_5p[0] >= 25 and wb_5p[1] >= 25 and wb_5p[2] >= 25 and wb_5p[3] >= 25, f"WB 5part Cal_r3 underpowered: {wb_5p}"
            assert wb_5p[4] >= 8, f"WB Basophil Cal_r3 underpowered: {wb_5p}"
