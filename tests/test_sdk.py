from __future__ import annotations

import json
import os
from pathlib import Path
import shutil

import numpy as np
import pytest
import torch

import leonore
from leonore import LeonoreModel, extract_fcs_tensors

REPO_ROOT = Path(__file__).resolve().parents[1]
def _resolve_bundle_dir() -> Path:
    env_dir = os.environ.get("LEONORE_WEIGHTS_DIR")
    if env_dir:
        return Path(env_dir).expanduser().resolve()
    return REPO_ROOT / "artifacts" / "checkpoints"


BUNDLE_DIR = _resolve_bundle_dir()
FIXTURE_DIR = REPO_ROOT / "tests" / "fixtures"


@pytest.mark.skipif(
    not (BUNDLE_DIR / "model.pt").is_file(),
    reason="Model weights not present locally.",
)
def test_leonore_sdk_pbmc_exact_and_embeddings():
    assert leonore.__version__ == "12.3.0-r3"
    model = LeonoreModel(BUNDLE_DIR, device="cpu", verify_hashes=True)
    pbmc_fcs = FIXTURE_DIR / "pbmc_fixture.fcs"
    assert pbmc_fcs.is_file()

    cells_df, summary_df = model.predict_fcs(pbmc_fcs, alpha=0.05)
    assert len(cells_df) > 100
    assert {
        "event_id",
        "cell_type",
        "confidence_pct",
        "quality",
        "set_size",
        "candidate_labels",
        "raw_empty_set",
    }.issubset(cells_df.columns)
    assert (cells_df["set_size"] >= 1).all()
    assert cells_df["raw_empty_set"].dtype == bool
    for c_lbl, s_sz, c_str in zip(cells_df["cell_type"], cells_df["set_size"], cells_df["candidate_labels"]):
        parts = [p.strip() for p in c_str.split(";")]
        assert len(parts) == int(s_sz)
        assert c_lbl in parts
    assert len(summary_df) >= 1
    assert "raw_empty_cells" in summary_df.columns
    assert model.last_run_metadata["conformal_mode"] == "exact_clustered"
    assert abs(model.last_run_metadata["raw_empty_rate"] - float(cells_df["raw_empty_set"].mean())) < 1e-4
    assert model.last_run_metadata["finite_sample_guarantee_preserved"] is True
    assert model.last_run_metadata["detected_specimen_matrix"] == "PBMC"
    assert model.last_run_metadata["apply_heuristic_nk_cd3_rule"] is False

    cells_ex, _ = model.predict_fcs(pbmc_fcs, alpha=0.05, conformal_mode="exact")
    assert len(cells_ex) == len(cells_df)
    assert model.last_run_metadata["conformal_mode"] == "exact"
    assert model.last_run_metadata["finite_sample_guarantee_preserved"] is True

    embs = model.embed_fcs(pbmc_fcs, max_events=64)
    assert embs.shape == (64, 384)
    assert np.all(np.isfinite(embs))

    tensors = extract_fcs_tensors(pbmc_fcs, device="cpu", max_events=32)
    with torch.no_grad():
        out = model.net(**tensors)
    assert out["tier3"].shape == (1, 32, 6)
    assert out["embeddings"].shape == (1, 32, 384)


@pytest.mark.skipif(
    not (BUNDLE_DIR / "model.pt").is_file(),
    reason="Model weights not present locally.",
)
def test_leonore_sdk_whole_blood_guardrail_and_hash_tamper(tmp_path: Path):
    model = LeonoreModel(BUNDLE_DIR, device="cpu", verify_hashes=True)
    wb_fcs = FIXTURE_DIR / "whole_blood_fixture.fcs"
    assert wb_fcs.is_file()

    with pytest.raises(ValueError, match="Whole-blood sample detected"):
        model.predict_fcs(wb_fcs, alpha=0.05, allow_unsupported_whole_blood=False)

    cells_df, _ = model.predict_fcs(wb_fcs, alpha=0.05, allow_unsupported_whole_blood=True)
    assert len(cells_df) > 100
    assert model.last_run_metadata["detected_specimen_matrix"] == "Whole Blood"

    tampered_dir = tmp_path / "tampered_bundle"
    tampered_dir.mkdir()
    for fn in ("model.pt", "temperature.pt", "conformal_cutoffs.json"):
        (tampered_dir / fn).symlink_to(BUNDLE_DIR / fn)
    bundle = json.loads((BUNDLE_DIR / "bundle_manifest.json").read_text(encoding="utf-8"))
    bundle["artifact_sha256"]["conformal_cutoffs.json"] = "0" * 64
    (tampered_dir / "bundle_manifest.json").write_text(json.dumps(bundle), encoding="utf-8")

    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        LeonoreModel(tampered_dir, device="cpu", verify_hashes=True)


def test_leonore_sdk_spillover_compensation_and_per_expert_cutoff_lookup():
    from leonore._runtime import _extract_head_cutoff_dict, apply_spillover_compensation

    rng = np.random.default_rng(7)
    true_fl = rng.uniform(100.0, 50000.0, size=(200, 3)).astype(np.float64)
    s_mat = np.array([[1.0, 0.25, 0.05], [0.10, 1.0, 0.18], [0.02, 0.12, 1.0]], dtype=np.float64)
    obs_fl = (true_fl @ s_mat).astype(np.float32)
    ev_raw = np.column_stack([rng.uniform(1e4, 1e5, 200), obs_fl]).astype(np.float32)
    ev_raw.flags.writeable = False

    meta_sp = {
        "$P1N": "FSC-A",
        "$P2N": "FL1-A",
        "$P3N": "FL2-A",
        "$P4N": "FL3-A",
        "$SPILLOVER": "3,FL1-A,FL2-A,FL3-A," + ",".join(f"{v:.6f}" for v in s_mat.ravel()),
    }
    ev_comp, applied = apply_spillover_compensation(ev_raw, meta_sp, channel_names=["FSC-A", "FL1-A", "FL2-A", "FL3-A"])
    assert applied is True
    assert float(np.max(np.abs(ev_comp[:, 1:] - true_fl))) < 0.05

    _, ap_comp = apply_spillover_compensation(ev_raw, {**meta_sp, "$P2N": "Comp-FL1-A"})
    assert ap_comp is False
    ev_id, ap_id = apply_spillover_compensation(ev_raw, {**meta_sp, "$SPILLOVER": "3,FL1-A,FL2-A,FL3-A,1,0,0,0,1,0,0,0,1"})
    assert ap_id is False and ev_id is ev_raw
    _, ap_sing = apply_spillover_compensation(ev_raw, {**meta_sp, "$SPILLOVER": "3,FL1-A,FL2-A,FL3-A,1,1,1,1,1,1,1,1,1"})
    assert ap_sing is False

    cut_path = BUNDLE_DIR / "conformal_cutoffs.json"
    if cut_path.is_file():
        cutoffs = json.loads(cut_path.read_text(encoding="utf-8"))
        c_e0 = _extract_head_cutoff_dict(cutoffs, tier_name="tier3", expert_id=0)
        c_e12 = _extract_head_cutoff_dict(cutoffs, tier_name="tier3", expert_id=12)
        assert c_e0["q_hat_alpha_0_05"] != c_e12["q_hat_alpha_0_05"]
        assert "clustered_exact" in c_e0 and "clustered_exact" in c_e12


@pytest.mark.skipif(
    not (BUNDLE_DIR / "model.pt").is_file(),
    reason="Model weights not present locally.",
)
def test_leonore_sdk_encrypted_leoenc_v2_vault_in_ram(tmp_path: Path, monkeypatch):
    import io
    import sys

    from leonore import _vault as sdk_vault

    test_dek = b"\x42" * 32
    sample_blob = b"leonore-v2-roundtrip-check" * 37
    ct_sdk = sdk_vault.encrypt_bytes_to_vault_v2(sample_blob, test_dek)
    assert sdk_vault.decrypt_vault_v2_with_dek(ct_sdk, test_dek) == sample_blob

    ckpt_obj = torch.load(BUNDLE_DIR / "model.pt", map_location="cpu", weights_only=False)
    temp_obj = torch.load(BUNDLE_DIR / "temperature.pt", map_location="cpu", weights_only=False)
    cut_obj = json.loads((BUNDLE_DIR / "conformal_cutoffs.json").read_text(encoding="utf-8"))
    packed = dict(ckpt_obj) if isinstance(ckpt_obj, dict) else {"model_state_dict": ckpt_obj}
    packed["temperature_state_dict"] = temp_obj
    packed["conformal_cutoffs"] = cut_obj

    buf = io.BytesIO()
    torch.save(packed, buf)
    vault_dir = tmp_path / "vault_only"
    vault_dir.mkdir()
    vault_file = vault_dir / "leonore.leoenc"
    vault_file.write_bytes(sdk_vault.encrypt_bytes_to_vault_v2(buf.getvalue(), test_dek))

    monkeypatch.delenv("LEONORE_API_KEY", raising=False)
    monkeypatch.delenv("LEONORE_ENC_KEY", raising=False)
    monkeypatch.setattr(sdk_vault, "load_saved_credentials", lambda: ("", ""))
    with pytest.raises(PermissionError, match="Personal API Key"):
        LeonoreModel(vault_path=vault_file, device="cpu")

    def _fake_lease(server_url: str, api_key: str, enc_key: str, model_version: str = "leonore-12.3.0-r3", timeout_seconds: float = 20.0):
        assert api_key == "leo_api_v1_test_key_123456"
        assert enc_key == "leo_enc_v1_test_key_123456"
        return {
            "model_dek": test_dek,
            "lease_id": "lease-test-001",
            "email": "researcher@example.edu",
            "expires_at_utc": "2099-01-01T00:00:00Z",
            "model_version": model_version,
        }

    monkeypatch.setattr(leonore, "request_and_unwrap_vault_lease", _fake_lease)

    model = LeonoreModel(
        vault_path=vault_file,
        api_key="leo_api_v1_test_key_123456",
        enc_key="leo_enc_v1_test_key_123456",
        device="cpu",
    )
    assert model.vault_lease_metadata["vault_format"] == "LEOCORV2"
    assert model.vault_lease_metadata["lease_id"] == "lease-test-001"
    assert sorted(p.name for p in vault_dir.iterdir()) == ["leonore.leoenc"]

    pbmc_fcs = FIXTURE_DIR / "pbmc_fixture.fcs"
    cells_df, summary_df = model.predict_fcs(pbmc_fcs, alpha=0.05)
    assert len(cells_df) > 100
    assert len(summary_df) >= 1
    embs = model.embed_fcs(pbmc_fcs, max_events=32)
    assert embs.shape == (32, 384)
