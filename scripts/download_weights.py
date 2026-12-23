#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tarfile
import tempfile
import urllib.request
from typing import Dict

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = PROJECT_ROOT / "artifacts" / "reproducibility" / "release_manifest.json"
DEFAULT_OUT_DIR = PROJECT_ROOT / "artifacts" / "checkpoints"

CANONICAL_FILES = (
    "model.pt",
    "temperature.pt",
    "conformal_cutoffs.json",
    "bundle_manifest.json",
    "release_manifest.json",
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_expected_hashes(manifest_path: Path) -> Dict[str, str]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    arts = manifest["artifacts"]
    return {
        "model.pt": arts["checkpoint"]["sha256"],
        "temperature.pt": arts["temperature_scaler"]["sha256"],
        "conformal_cutoffs.json": arts["conformal_cutoffs"]["sha256"],
    }


def verify_out_dir(out_dir: Path, expected: Dict[str, str]) -> None:
    for fname, exp_sha in expected.items():
        fpath = out_dir / fname
        if not fpath.is_file():
            raise FileNotFoundError(f"Missing expected weight file: {fpath}")
        got_sha = sha256_file(fpath)
        if got_sha != exp_sha:
            raise RuntimeError(f"SHA-256 mismatch for {fname}: got {got_sha}, expected {exp_sha}")


def download_from_hf(
    repo_id: str,
    revision: str | None,
    out_dir: Path,
    include_safetensors: bool,
    token: str | None,
) -> None:
    from huggingface_hub import snapshot_download

    patterns = list(CANONICAL_FILES)
    if include_safetensors:
        patterns.extend(["model.safetensors", "temperature.safetensors", "SHA256SUMS.txt"])
    snapshot_download(
        repo_id=repo_id,
        revision=revision,
        local_dir=str(out_dir),
        allow_patterns=patterns,
        token=token,
    )


def download_from_url(url: str, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    if url.endswith((".tar.gz", ".tgz", ".tar")):
        with tempfile.TemporaryDirectory() as td:
            arc = Path(td) / "bundle.tar.gz"
            urllib.request.urlretrieve(url, arc)
            with tarfile.open(arc, "r:*") as tf:
                wanted = set(CANONICAL_FILES)
                for member in tf.getmembers():
                    if member.isfile() and Path(member.name).name in wanted:
                        src_fh = tf.extractfile(member)
                        if src_fh is not None:
                            with (out_dir / Path(member.name).name).open("wb") as dst_fh:
                                shutil.copyfileobj(src_fh, dst_fh)
    else:
        base_url = url.rstrip("/")
        for fname in CANONICAL_FILES:
            urllib.request.urlretrieve(f"{base_url}/{fname}", out_dir / fname)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-id", default="atomiclab/leonore-12.3.0-r3")
    parser.add_argument("--revision", default="v12.3.0-r3")
    parser.add_argument("--url", default=None)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--include-safetensors", action="store_true")
    parser.add_argument("--token", default=None)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    expected = load_expected_hashes(MANIFEST_PATH)

    if not args.verify_only:
        if args.url:
            download_from_url(args.url, out_dir)
        else:
            download_from_hf(
                repo_id=args.repo_id,
                revision=args.revision,
                out_dir=out_dir,
                include_safetensors=args.include_safetensors,
                token=args.token,
            )

    verify_out_dir(out_dir, expected)
    print(f"[PASS] Verified weights in {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
