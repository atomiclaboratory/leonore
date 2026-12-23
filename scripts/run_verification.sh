#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export LEONORE_ROOT="${LEONORE_ROOT:-$(cd "${SCRIPT_DIR}/.." && pwd)}"
cd "${LEONORE_ROOT}"
if [[ -z "${LEONORE_PYTHON:-}" ]]; then
  if [[ -x "${LEONORE_ROOT}/.venv/bin/python" ]]; then
    export LEONORE_PYTHON="${LEONORE_ROOT}/.venv/bin/python"
  else
    export LEONORE_PYTHON="$(command -v python3 || command -v python)"
  fi
fi
export PYTHONPATH="${LEONORE_ROOT}:${PYTHONPATH:-}"

MODE="model-integrated"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --mode)
      MODE="$2"
      shift 2
      ;;
    *)
      exit 2
      ;;
  esac
done

if [[ "${MODE}" == "smoke-light" ]]; then
  "${LEONORE_PYTHON}" -m pytest \
    "${LEONORE_ROOT}/tests/test_conformal.py" \
    "${LEONORE_ROOT}/tests/test_invariances.py" \
    "${LEONORE_ROOT}/tests/test_architecture.py" \
    "${LEONORE_ROOT}/tests/test_donor_splits.py" \
    "${LEONORE_ROOT}/tests/test_contracts.py" \
    -q
  exit 0
fi

if [[ "${MODE}" == "model-integrated" || "${MODE}" == "smoke" ]]; then
  WEIGHTS_DIR="${LEONORE_WEIGHTS_DIR:-${LEONORE_ROOT}/artifacts/checkpoints}"
  "${LEONORE_PYTHON}" "${LEONORE_ROOT}/scripts/verify_bundle.py" \
    --weights-dir "${WEIGHTS_DIR}" \
    --check-fixture

  LEONORE_WEIGHTS_DIR="${WEIGHTS_DIR}" "${LEONORE_PYTHON}" -m pytest \
    "${LEONORE_ROOT}/tests/" \
    -q

  LEONORE_WEIGHTS_DIR="${WEIGHTS_DIR}" "${LEONORE_PYTHON}" - <<'PYEOF'
import os
from pathlib import Path
from leonore import LeonoreModel

root = Path(os.environ["LEONORE_ROOT"])
wdir = Path(os.environ["LEONORE_WEIGHTS_DIR"])
fdir = root / "tests" / "fixtures"

model = LeonoreModel(wdir, verify_hashes=True)
cells_df, _ = model.predict_fcs(fdir / "pbmc_fixture.fcs", alpha=0.05)
embs = model.embed_fcs(fdir / "pbmc_fixture.fcs")
assert len(cells_df) > 0 and embs.shape == (len(cells_df), 384)

wb_blocked = False
try:
    model.predict_fcs(fdir / "whole_blood_fixture.fcs", alpha=0.05)
except Exception:
    wb_blocked = True
assert wb_blocked

wb_cells, _ = model.predict_fcs(
    fdir / "whole_blood_fixture.fcs", alpha=0.05, allow_unsupported_whole_blood=True
)
assert len(wb_cells) > 0
PYEOF
  exit 0
fi

exit 2
