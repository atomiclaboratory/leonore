PYTHON ?= $(shell if [ -x "$(CURDIR)/.venv/bin/python" ]; then echo "$(CURDIR)/.venv/bin/python"; else command -v python3 || command -v python; fi)
PYTEST ?= $(PYTHON) -m pytest
WEIGHTS_DIR ?= $(CURDIR)/artifacts/checkpoints
HF_REPO ?= atomiclab/leonore-12.3.0-r3
HF_REVISION ?= v12.3.0-r3

.PHONY: check download-weights smoke-light smoke test test-sdk

check:
	$(PYTHON) -c "import src, leonore; from src.models.leonore import LeonoreV12R2; print('Leonore', leonore.__version__, 'OK')"
	$(PYTHON) scripts/verify_bundle.py --check-fixture

download-weights:
	$(PYTHON) scripts/download_weights.py --repo-id $(HF_REPO) --revision $(HF_REVISION) --out-dir $(WEIGHTS_DIR)

smoke-light:
	LEONORE_PYTHON=$(PYTHON) bash scripts/run_verification.sh --mode smoke-light

smoke:
	LEONORE_PYTHON=$(PYTHON) LEONORE_WEIGHTS_DIR=$(WEIGHTS_DIR) bash scripts/run_verification.sh --mode model-integrated

test:
	$(PYTEST) tests/ -v

test-sdk:
	$(PYTEST) tests/test_sdk.py -v
