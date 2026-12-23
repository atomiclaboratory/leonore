<p align="center">
  <a href="https://leonore.atomic-lab.org">
    <img src="assets/leonore-logo.png" alt="Leonore" width="128" height="128" />
  </a>
</p>

<h1 align="center">Leonore</h1>

<p align="center">
  Single-tube cytometry foundation model for identifying human immune cells across studies.
</p>

<p align="center">
  <a href="https://leonore.atomic-lab.org">Website</a> ·
  <a href="https://huggingface.co/atomiclab/leonore-12.3.0-r3">Weights</a>
</p>

## Install

Requires Python `>=3.11` and PyTorch `>=2.1` on Linux or macOS (CPU or GPU):

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

## Quickstart

```python
from leonore import LeonoreModel

model = LeonoreModel.from_pretrained("atomiclab/leonore-12.3.0-r3", revision="v12.3.0-r3")
cells_df, summary_df = model.predict_fcs("tests/fixtures/pbmc_fixture.fcs", alpha=0.05)
embeddings = model.embed_fcs("tests/fixtures/pbmc_fixture.fcs")
```

```bash
pytest
```

## License

Code: AGPL-3.0 ([`LICENSE`](LICENSE)) · Fixtures: MIT ([`tests/fixtures/LICENSE`](tests/fixtures/LICENSE)) · Weights: Academic & Non-Commercial Research v1.0 ([`MODEL_WEIGHTS_LICENSE.md`](MODEL_WEIGHTS_LICENSE.md)). Research Use Only (RUO).
