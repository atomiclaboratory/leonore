#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
from typing import List, Optional

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.inference.mondrian_conformal import CONFORMAL_CONTRACT_VERSION_V12
from src.preprocessing.leukocyte_normalizer import NORMALIZATION_CONTRACT_VERSION_R2
from src.preprocessing.marker_ontology import ONTOLOGY_SCHEMA_VERSION_V12

MANIFEST_PATH = PROJECT_ROOT / "artifacts" / "reproducibility" / "release_manifest.json"
FIXTURE_DIR = PROJECT_ROOT / "tests" / "fixtures"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify(weights_dir: Optional[Path], check_fixture: bool) -> List[str]:
    errors: List[str] = []
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))

    contracts = manifest["contracts"]
    checks = [
        ("conformal_contract_version", CONFORMAL_CONTRACT_VERSION_V12),
        ("ontology_schema_version", ONTOLOGY_SCHEMA_VERSION_V12),
        ("normalization_contract_version", NORMALIZATION_CONTRACT_VERSION_R2),
    ]
    for key, live_val in checks:
        if contracts.get(key) != live_val:
            errors.append(f"Contract mismatch {key}: {contracts.get(key)} != {live_val}")

    for rel_mod, meta in manifest["source_modules"].items():
        fpath = PROJECT_ROOT / "src" / rel_mod
        if not fpath.is_file():
            errors.append(f"Missing pinned module: {fpath}")
            continue
        if sha256_file(fpath) != meta["sha256"]:
            errors.append(f"SHA-256 mismatch src/{rel_mod}")

    if check_fixture:
        fmeta = json.loads((FIXTURE_DIR / "fixture_metadata.json").read_text(encoding="utf-8"))
        for fname, exp_sha in fmeta["files_sha256"].items():
            fpath = FIXTURE_DIR / fname
            if not fpath.is_file() or sha256_file(fpath) != exp_sha:
                errors.append(f"Fixture mismatch: {fname}")

    if weights_dir is not None:
        arts = manifest["artifacts"]
        candidates = [
            ("checkpoint", ("model.pt", "leonore_v12_unified.pt"), arts["checkpoint"]["sha256"]),
            ("temperature_scaler", ("temperature.pt", "temperature_v12.pt"), arts["temperature_scaler"]["sha256"]),
            ("conformal_cutoffs", ("conformal_cutoffs.json", "conformal_rr_lac_v12.json"), arts["conformal_cutoffs"]["sha256"]),
        ]
        for label, names, exp_sha in candidates:
            found = next((weights_dir / n for n in names if (weights_dir / n).is_file()), None)
            if found is None or sha256_file(found) != exp_sha:
                errors.append(f"Weight mismatch or missing: {label} in {weights_dir}")

    return errors


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights-dir", type=Path, default=None)
    parser.add_argument("--check-fixture", action="store_true")
    args = parser.parse_args()

    errs = verify(weights_dir=args.weights_dir, check_fixture=args.check_fixture)
    if errs:
        for e in errs:
            print(f"[FAIL] {e}", file=sys.stderr)
        return 1
    print("[PASS] Bundle verification succeeded.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
