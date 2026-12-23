"""Denylist guardrail preventing non-human or non-leukocyte public accessions
from being downloaded, curated, or sampled in future Leonore training runs.

NOTE: Added after release ``leonore-12.3.0-r3`` as a forward-looking ingestion
and training-sampler safeguard. It does not alter frozen on-disk ``.mmap``
arrays, historical provenance manifests, or released model checkpoints.
"""
from __future__ import annotations

import re
from typing import Dict, FrozenSet, Tuple

import pandas as pd

# Canonical lowercase accession key -> verified reason for exclusion.
BLOCKED_NON_HUMAN_OR_NON_LEUKOCYTE_ACCESSIONS: Dict[str, str] = {
    # Strictly non-human Zenodo deposits (9)
    "zenodo/8164396": "Rotifer (Brachionus) chemostat DNA content (Stelzer et al., 2023)",
    "zenodo/8167225": "Rotifer (Brachionus) clone triplets DNA content (Stelzer et al., 2023)",
    "zenodo/7390697": "Rotifer (Brachionus asplanchnoidis) DNA content (Stelzer & Blommaert, 2022)",
    "zenodo/8089418": "Bovine frozen-thawed semen purification for IVF (Herbicht et al., 2023)",
    "zenodo/5174952": "Escherichia coli toehold riboregulators (Wang & Simmel, 2021)",
    "zenodo/10829181": "Salmonella Typhimurium STm_PsicA-gfp (Ernst, 2024)",
    "zenodo/34843": "Mouse thymic epithelial cells / mTORC1 (Wang et al., 2015)",
    "zenodo/4962057": "Mouse thymic epithelial cells / miR-181 (Stefanski et al., 2019)",
    "zenodo/7714308": "Mouse brain AAV2-SYN BAM depletion T cells (Schonhoff, 2023)",
    # Non-leukocyte / cell-line / synthetic-reporter / antimicrobial Zenodo deposits (6)
    "zenodo/7971252": "Antimicrobial molecular machines assay, non-PBMC (Santos, 2023)",
    "zenodo/3885608": "Cre-loxP stop-cassette reporter assay (Wenger et al., 2020)",
    "zenodo/377035": "Core histone H2B / nuclear mobility thesis FCS, cell line (Pinto, 2017)",
    "zenodo/7370529": "iPSC GFP sorting data, non-leukocyte (Albalakhi & Xia, 2022)",
    "zenodo/7370540": "SH-SY5Y neuroblastoma sorting data, non-leukocyte (Albalakhi & Xia, 2022)",
    "zenodo/4151380": "Anti-SARS-CoV-2 peptide-fusion degradation cell-line assay (Chatterjee et al., 2020)",
    # Non-human / environmental FlowRepository accessions previously misreferenced (2)
    "fr-fcm-z2s9": "Guanabara Bay historical marine virus data (non-human)",
    "flowrepository/fr-fcm-z2s9": "Guanabara Bay historical marine virus data (non-human)",
    "fr-fcm-zy6a": "Mouse B16BL6 checkpoint blockade melanoma (non-human)",
    "flowrepository/fr-fcm-zy6a": "Mouse B16BL6 checkpoint blockade melanoma (non-human)",
}

BLOCKED_ZENODO_RECORD_IDS: FrozenSet[str] = frozenset(
    k.split("/", 1)[1] for k in BLOCKED_NON_HUMAN_OR_NON_LEUKOCYTE_ACCESSIONS if k.startswith("zenodo/")
)

# Boundary-delimited lowercase substrings safe for filesystem paths (avoid matching arbitrary decimals).
BLOCKED_ACCESSION_SUBSTRINGS: Tuple[str, ...] = tuple(
    sorted(
        {
            tok
            for zid in BLOCKED_ZENODO_RECORD_IDS
            for tok in (f"zenodo/{zid}", f"zenodo_{zid}", f"zenodo-{zid}", f"zen_{zid}_", f"/{zid}/")
        }
        | {"fr-fcm-z2s9", "fr-fcm-zy6a"}
    )
)

_SLASH_IDS_RE = "|".join(rf"/{re.escape(zid)}/" for zid in sorted(BLOCKED_ZENODO_RECORD_IDS))
_NAMED_TOKS_RE = "|".join(re.escape(s) for s in BLOCKED_ACCESSION_SUBSTRINGS if not s.startswith("/"))
_BLOCKED_RE = re.compile(
    rf"(?:{_SLASH_IDS_RE})|(?:(?:^|[^0-9a-z])(?:{_NAMED_TOKS_RE})(?:$|[^0-9]))",
    re.IGNORECASE,
)


def is_blocked_training_accession(value: object) -> bool:
    """Return True if a study accession, Zenodo record ID, tube ID, or path matches the denylist."""
    s = str(value or "").strip().lower()
    if not s:
        return False
    if s in BLOCKED_NON_HUMAN_OR_NON_LEUKOCYTE_ACCESSIONS or s in BLOCKED_ZENODO_RECORD_IDS:
        return True
    return bool(_BLOCKED_RE.search(s))


def filter_blocked_tube_df(tube_df: pd.DataFrame) -> Tuple[pd.DataFrame, int]:
    """Filter out rows referencing any blocked non-human/non-leukocyte accession.

    Preserves ``start_cell`` / ``n_cells`` columns so callers that map full
    ``.mmap`` shards using the pre-filter cell total keep valid row offsets.
    """
    if tube_df.empty:
        return tube_df, 0
    check_cols = [c for c in ("study_id", "accession", "tube_id", "file_or_tube_id", "source_path") if c in tube_df.columns]
    if not check_cols:
        return tube_df, 0
    blocked = pd.Series(False, index=tube_df.index)
    for col in check_cols:
        blocked = blocked | tube_df[col].map(is_blocked_training_accession)
    n_dropped = int(blocked.sum())
    if n_dropped == 0:
        return tube_df, 0
    return tube_df.loc[~blocked].reset_index(drop=True), n_dropped
