from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.verify_bundle import verify
from src.preprocessing.leukocyte_normalizer import SingleTubeMultiScaleNormalizerR2


def test_r2_5d_normalizer_honors_prescaled_flowjo_logicle():
    rng = np.random.default_rng(123)
    neg = rng.normal(450.0, 90.0, size=1400)
    pos = rng.normal(2800.0, 260.0, size=600)
    binned = np.clip(np.concatenate([neg, pos]), 60.0, 4096.0).astype(np.float32)

    asinh_v, ok, _cof, pre_scaled = SingleTubeMultiScaleNormalizerR2.to_arcsinh_with_cofactor(
        binned, marker_id=2, is_spectral_hint=False
    )
    assert ok is True and pre_scaled is True

    u5_single, ok_s, meta_s = SingleTubeMultiScaleNormalizerR2.normalize_raw_or_arcsinh_5d_with_meta(
        binned, marker_id=2, ref_mask=None, is_spectral_hint=False
    )
    assert ok_s is True and meta_s["pre_scaled"] is True

    u5_panel, _, _ = SingleTubeMultiScaleNormalizerR2.normalize_panel_5d_r2(
        asinh_v[:, None],
        [2],
        is_spectral=False,
        already_anchor_norm_mask=[True],
        use_leukocyte_core=False,
    )
    assert np.allclose(u5_single, u5_panel[:, 0, :], atol=1e-5)


def test_release_manifest_and_fixture_checksums():
    errs = verify(weights_dir=None, check_fixture=True)
    assert errs == [], f"Bundle verification errors: {errs}"
