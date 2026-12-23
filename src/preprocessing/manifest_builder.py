import glob
import hashlib
import json
import os
import re
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple, Union

import pandas as pd
import pyarrow.parquet as pq

def normalize_cohort_key(cohort_id: str) -> str:
    c = str(cohort_id).strip()
    m_sdy = re.match(r"(?i)^(sdy\d+)", c)
    if m_sdy:
        return m_sdy.group(1).upper()
    m_zenodo = re.search(r"(?i)zenodo[^\d]+(\d+)", c)
    if m_zenodo:
        return f"zenodo/{m_zenodo.group(1)}"
    return c


def compute_full_file_sha256(file_path: Union[str, Path], chunk_size: int = 65536) -> str:
    p = Path(file_path)
    if not p.is_file():
        raise FileNotFoundError(f"File not found for SHA-256 hashing: {file_path}")

    hasher = hashlib.sha256()
    with open(p, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


def resolve_donor(row: Any) -> Tuple[str, str]:
    if isinstance(row, dict):
        sub = str(row.get("subject_accession") or "").strip()
        study = str(row.get("study_accession") or "").strip()
    else:
        sub = str(row["subject_accession"] if "subject_accession" in row and pd.notna(row["subject_accession"]) else "").strip()
        study = str(row["study_accession"] if "study_accession" in row and pd.notna(row["study_accession"]) else "").strip()

    if sub.startswith("CCIT_") or study == "ccit.ub.edu":
        return "unknown", "unverified"
    if sub.startswith("SUB"):
        return sub, "verified"
    if study in ["zenodo/3987326", "zenodo/5523274"] and (sub.startswith("ZEN39_") or sub.startswith("ZEN55_")):
        return sub, "unverified_file_derived"
    if sub and sub != "unknown":
        return sub, "unverified_file_derived"
    return "unknown", "unverified"


def normalize_cytometer_model(fcs_meta: Dict[str, Any], file_path: str = "") -> str:
    cyt = str(fcs_meta.get("$CYT", fcs_meta.get("CYT", ""))).strip()
    creator = str(fcs_meta.get("CREATOR", fcs_meta.get("$SYS", ""))).strip()
    cfg = str(fcs_meta.get("CYTOMETER CONFIG NAME", "")).strip()

    cyt_upper = cyt.upper()
    creator_upper = creator.upper()
    path_upper = file_path.upper()

    if "CYTOFLEX" in cyt_upper:
        if "SRT" in cyt_upper:
            return "Beckman Coulter CytoFLEX SRT (Sorter)"
        return "Beckman Coulter CytoFLEX"

    if "CYTOF" in cyt_upper or "DVSSCIENCES" in cyt_upper or "FLUIDIGM" in cyt_upper:
        if "HELIOS" in cyt_upper or "7.0" in cyt or "6.7" in cyt:
            return "CyTOF Helios (Fluidigm)"
        return "CyTOF 2 / Mass Cytometer (DVS Sciences/Fluidigm)"

    if "CYTOF" in creator_upper and "CYTOFLEX" not in creator_upper:
        return "CyTOF Helios (Fluidigm)"

    if "AURORA" in cyt_upper:
        return "Cytek Aurora (Spectral)"

    if "SA3800" in cyt_upper:
        return "Sony SA3800 (Spectral)"

    if "ATTUNE" in cyt_upper:
        return "Attune NxT (Thermo Fisher)"

    if "YETI" in cyt_upper or "ZE5" in cyt_upper:
        return "Bio-Rad ZE5 / YETI"

    if "GALLIOS" in cyt_upper:
        return "Beckman Coulter Gallios"

    if "NAVIOS" in cyt_upper:
        return "Beckman Coulter Navios"

    if "FC 500" in cyt_upper or "FC500" in cyt_upper:
        return "Beckman Coulter FC 500"

    if "CYAN" in cyt_upper:
        return "Beckman Coulter CyAn ADP"

    if "MOFLO" in cyt_upper or "ASTRIOS" in cyt_upper or "MOFLOASTRIOS" in path_upper:
        return "Beckman Coulter MoFlo Astrios (Sorter)"

    if "MACSQUANT" in cyt_upper:
        return "Miltenyi MACSQuant"

    if "ACCURI" in cyt_upper:
        return "BD Accuri C6"

    if "FACSMELODY" in cyt_upper:
        return "BD FACSMelody (Sorter)"

    if "FACSVERSE" in cyt_upper:
        return "BD FACSVerse"

    if "FACSCANTO" in cyt_upper or "CANTO" in cyt_upper:
        return "BD FACSCanto II"

    if "FORTESSA" in cyt_upper:
        return "BD LSRFortessa"

    if "LSRII" in cyt_upper or "LSR II" in cyt_upper or "LSR" in cyt_upper:
        return "BD LSRII"

    if "FACSCAN" in cyt_upper:
        return "BD FACScan"

    if "FACSCALIBUR" in cyt_upper or "CALIBUR" in cyt_upper:
        return "BD FACSCalibur"

    if "FACSARIA" in cyt_upper or "ARIA" in cyt_upper:
        return "BD FACSAria (Sorter)"

    if "DXP" in cyt_upper:
        return "Cytek DxP10"

    if "FACSDiva" in creator:
        if "MOFLOASTRIOS" in path_upper:
            return "Beckman Coulter MoFlo Astrios (Sorter)"
        if "FACSCanto" in cfg:
            return "BD FACSCanto II"
        return "BD LSRII / FACSDiva Cytometer"

    if "MOFLOASTRIOS" in path_upper:
        return "Beckman Coulter MoFlo Astrios (Sorter)"

    if cyt:
        return cyt
    if creator:
        return creator

    return "unknown"


class DocumentedMetadataIngester:

    def __init__(
        self,
        csm_path: Optional[Union[str, Path]] = None,
        catalog_path: Optional[Union[str, Path]] = None,
        inventory_path: Optional[Union[str, Path]] = None,
    ):
        project_root = Path(__file__).resolve().parent.parent.parent
        self.csm_path = Path(csm_path or (project_root / "artifacts" / "manifests" / "canonical_specimen_manifest.parquet"))
        self.catalog_path = Path(catalog_path or (project_root / "artifacts" / "manifests" / "master_fcs_catalog.parquet"))
        self.inventory_path = Path(inventory_path or (project_root / "artifacts" / "manifests" / "system_fcs_inventory.json"))

        self.by_path: Dict[str, Dict[str, Any]] = {}
        self.by_study_tube: Dict[Tuple[str, str], Dict[str, Any]] = {}
        self.by_tube: Dict[str, Dict[str, Any]] = {}
        self.by_hash: Dict[str, Dict[str, Any]] = {}
        self.cohort_cytometers: Dict[str, str] = {}

        self._load_and_index()

    def _load_and_index(self) -> None:
        if not self.csm_path.exists():
            raise FileNotFoundError(f"Missing canonical specimen manifest at {self.csm_path}")

        csm_schema = pq.read_schema(self.csm_path)
        csm_cols = [
            "study_id", "site_id", "donor_id", "visit_id", "specimen_id",
            "tube_id", "instrument_model", "instrument_id", "panel_id",
            "preparation_protocol", "acquisition_date", "raw_file_hash",
            "donor_identity_status", "split",
        ]
        if "file_id" in csm_schema.names:
            csm_cols.append("file_id")

        csm_df = pq.read_table(
            self.csm_path,
            columns=csm_cols,
        ).to_pandas()

        if "file_id" not in csm_df.columns:
            csm_df["file_id"] = csm_df["tube_id"].astype(str)

        if self.catalog_path.exists():
            cat_schema = pq.read_schema(self.catalog_path)
            cat_cols = ["file_id", "raw_file_hash", "file_name", "file_path"]
            valid_cat_cols = [c for c in cat_cols if c in cat_schema.names]
            cat_df = pq.read_table(self.catalog_path, columns=valid_cat_cols).to_pandas()
            if "raw_file_hash" in cat_df.columns:
                if "file_id" not in cat_df.columns and "file_name" in cat_df.columns:
                    cat_df["file_id"] = cat_df["file_name"].astype(str)
                elif "file_id" not in cat_df.columns:
                    cat_df["file_id"] = cat_df["file_path"].apply(lambda p: os.path.basename(str(p)))

                merged = pd.merge(
                    csm_df,
                    cat_df[["file_id", "raw_file_hash", "file_path"]],
                    on=["raw_file_hash", "file_id"],
                    how="left",
                )
                if len(merged) == len(csm_df):
                    csm_df = merged
                    csm_df["file_path"] = csm_df["file_path"].fillna("unknown")
                else:
                    csm_df["file_path"] = "unknown"
            else:
                if len(cat_df) == len(csm_df):
                    csm_df["file_path"] = cat_df["file_path"]
                else:
                    csm_df["file_path"] = "unknown"
        else:
            csm_df["file_path"] = "unknown"

        if self.inventory_path.exists():
            try:
                with open(self.inventory_path, "r", encoding="utf-8") as f:
                    inv = json.load(f)
                cohorts = inv.get("sft_roadmap", {}).get("cohorts", [])
                for c in cohorts:
                    cid = str(c.get("cohort_id", ""))
                    cyt = str(c.get("primary_cytometer", ""))
                    if cid and cyt and cyt.lower() != "unknown":
                        self.cohort_cytometers[cid] = cyt
            except Exception:
                pass

        for row in csm_df.itertuples(index=False):
            d = row._asdict()
            fp = d.get("file_path")
            if fp and fp != "unknown":
                norm_p = os.path.normpath(str(fp))
                self.by_path[norm_p] = d
                try:
                    rel_p = os.path.relpath(norm_p, "data/immport")
                    self.by_path[rel_p] = d
                except Exception:
                    pass

            std_id = str(d["study_id"])
            t_id = str(d["tube_id"])

            st_key = (std_id, t_id)
            if st_key not in self.by_study_tube:
                self.by_study_tube[st_key] = d

            if t_id not in self.by_tube:
                self.by_tube[t_id] = d

            h_key = str(d.get("raw_file_hash", ""))
            if h_key and h_key != "unknown" and h_key not in self.by_hash:
                self.by_hash[h_key] = d

    def lookup(
        self,
        file_path: Optional[Union[str, Path]] = None,
        study_id: Optional[str] = None,
        tube_id: Optional[str] = None,
        raw_file_hash: Optional[str] = None,
        fcs_meta: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        match: Optional[Dict[str, Any]] = None

        if file_path:
            norm_p = os.path.normpath(str(file_path))
            match = self.by_path.get(norm_p)
            if not match:
                try:
                    rel_p = os.path.relpath(norm_p, "data/immport")
                    match = self.by_path.get(rel_p)
                except Exception:
                    pass

        if not match and study_id and tube_id:
            match = self.by_study_tube.get((study_id, tube_id))
            if not match and tube_id.startswith(f"{study_id}_"):
                match = self.by_study_tube.get((study_id, tube_id[len(study_id) + 1 :]))
            if not match and not tube_id.endswith(".fcs"):
                match = self.by_study_tube.get((study_id, f"{tube_id}.fcs"))

        if not match and tube_id:
            match = self.by_tube.get(tube_id)
            if not match and study_id and tube_id.startswith(f"{study_id}_"):
                match = self.by_tube.get(tube_id[len(study_id) + 1 :])
            if not match and not tube_id.endswith(".fcs"):
                match = self.by_tube.get(f"{tube_id}.fcs")

        if not match and raw_file_hash and raw_file_hash != "unknown":
            match = self.by_hash.get(raw_file_hash)

        cytometer = "unknown"
        if fcs_meta:
            norm_cyt = normalize_cytometer_model(fcs_meta, str(file_path or ""))
            if norm_cyt != "unknown":
                cytometer = norm_cyt
        if cytometer == "unknown" and study_id and study_id in self.cohort_cytometers:
            cytometer = self.cohort_cytometers[study_id]

        if match:
            doc_prep = str(match.get("preparation_protocol", "unknown")).strip()
            if not doc_prep or doc_prep.lower() in ["", "none", "unknown"]:
                doc_prep = "unknown"
            doc_donor = str(match.get("donor_id", "unknown")).strip()
            if not doc_donor or doc_donor.lower() in ["", "none"]:
                doc_donor = "unknown"
            doc_study = str(match.get("study_id", study_id or "unknown")).strip()
            doc_status = str(match.get("donor_identity_status", "unverified")).strip()
            canonical_tube = str(match.get("tube_id", tube_id or "unknown")).strip()

            return {
                "study_id": doc_study,
                "site_id": str(match.get("site_id", "unknown")),
                "donor_id": doc_donor,
                "donor_identity_status": doc_status,
                "tube_id": canonical_tube,
                "preparation_protocol": doc_prep,
                "cytometer": cytometer,
                "specimen_id": str(match.get("specimen_id", "unknown")),
                "visit_id": str(match.get("visit_id", "unknown")),
                "split": str(match.get("split", "unknown")),
                "matched": True,
            }
        else:
            return {
                "study_id": str(study_id or "unknown"),
                "site_id": "unknown",
                "donor_id": "unknown",
                "donor_identity_status": "unverified",
                "tube_id": str(tube_id or "unknown"),
                "preparation_protocol": "unknown",
                "cytometer": cytometer,
                "specimen_id": "unknown",
                "visit_id": "unknown",
                "split": "unknown",
                "matched": False,
            }


_DEFAULT_INGESTER: Optional[DocumentedMetadataIngester] = None


def get_canonical_metadata_ingester() -> DocumentedMetadataIngester:
    global _DEFAULT_INGESTER
    if _DEFAULT_INGESTER is None:
        _DEFAULT_INGESTER = DocumentedMetadataIngester()
    return _DEFAULT_INGESTER


HELD_OUT_COHORTS: Dict[str, str] = {
    "SDY984": "held_out_test_1",
    "zenodo/3987326": "held_out_test_2",
    "zenodo/5523274": "held_out_test_3",
    "SDY1886": "held_out_test_4",
    "SDY1256": "held_out_test_5",
    "SDY998": "held_out_test_6",
    "SDY1324": "held_out_test_7",
    "SDY80": "held_out_test_8",
    "SDY311": "held_out_test_9",
    "SDY296": "held_out_test_10",
    "SDY305": "held_out_test_11",
}

SSL_PRETRAIN_COHORTS: Dict[str, str] = {
    "ccit.ub.edu": "ssl_pretrain",
    "SDY1302": "ssl_pretrain",
    "SDY1335": "ssl_pretrain",
}

TRAIN_VAL_COHORTS: Dict[str, str] = {
    "SDY56": "train_internal_val",
    "SDY38": "train_internal_val",
    "SDY404": "train_internal_val",
    "SDY1086": "train_internal_val",
    "SDY1655": "train_internal_val",
}

COMP_PAT = re.compile(
    r"(?i)(comp|control|ctrl|unstained|fmo|beads|setup|calibration|rainbow|\.duplicate$)"
)


class ManifestBuilder:

    def __init__(
        self,
        immport_root: str = "data/immport",
        output_catalog_path: str = str(Path(__file__).resolve().parents[2] / "artifacts") + "/manifests/master_fcs_catalog.parquet",
        curated_catalog_path: str = str(Path(__file__).resolve().parents[2] / "artifacts") + "/manifests/master_fcs_catalog.parquet",
        output_canonical_path: str = str(Path(__file__).resolve().parents[2] / "artifacts") + "/manifests/canonical_specimen_manifest.parquet",
        candidate_subset_json: str = str(Path(__file__).resolve().parents[2] / "artifacts") + "/manifests/candidate_benchmark_subset.json",
    ):
        self.immport_root = immport_root
        self.output_catalog_path = output_catalog_path
        self.curated_catalog_path = curated_catalog_path
        self.output_canonical_path = output_canonical_path
        self.candidate_subset_json = candidate_subset_json

    def load_candidate_benchmark_files(self) -> Set[str]:
        if not os.path.exists(self.candidate_subset_json):
            return set()
        with open(self.candidate_subset_json, "r") as f:
            candidates = json.load(f)
        paths: Set[str] = set()
        for c in candidates:
            fp = os.path.normpath(c.get("file_path", ""))
            if fp:
                paths.add(fp)
                if fp.startswith(self.immport_root):
                    paths.add(os.path.relpath(fp, self.immport_root))
        return paths

    def load_manifest_lookup(self) -> Dict[Any, Dict[str, Any]]:
        manifest_files = sorted(glob.glob(os.path.join(self.immport_root, "manifest_SDY*.json")))
        lookup: Dict[Any, Dict[str, Any]] = {}

        for mf in manifest_files:
            study = os.path.basename(mf).replace("manifest_", "").replace(".json", "")
            try:
                with open(mf, "r") as f:
                    data = json.load(f)
                if isinstance(data, list):
                    for r in data:
                        fn = r.get("fileName") or ""
                        ofn = r.get("originalFileName") or ""
                        rp = (r.get("filePath") or "").lstrip("/")
                        if rp:
                            lookup[rp] = r
                        if fn:
                            lookup[(study, fn)] = r
                            lookup[fn] = r
                        if ofn:
                            lookup[(study, ofn)] = r
            except Exception as e:
                print(f"Warning: Failed to load manifest {mf}: {e}")

        return lookup

    def scan_all_directories(self) -> pd.DataFrame:
        manifest_lookup = self.load_manifest_lookup()
        candidate_paths = self.load_candidate_benchmark_files()

        records: List[Dict[str, Any]] = []
        immport_path = Path(self.immport_root)

        for entry in sorted(immport_path.iterdir()):
            if not entry.is_dir():
                continue

            for dirpath, _, filenames in os.walk(entry):
                for f in sorted(filenames):
                    ext = os.path.splitext(f)[1]
                    if ext.lower() not in [".fcs", ".lmd"]:
                        continue

                    full_path = os.path.join(dirpath, f)
                    rel_path = os.path.relpath(full_path, self.immport_root)
                    parts = rel_path.split(os.sep)
                    top = parts[0]

                    if top.startswith("SDY"):
                        study_accession = top
                        r = (
                            manifest_lookup.get(rel_path)
                            or manifest_lookup.get((top, f))
                            or manifest_lookup.get(f)
                            or {}
                        )
                        orig_fname = r.get("originalFileName") or f
                        subject = r.get("subjectAccession") or f"{top}_{os.path.splitext(f)[0]}"
                        species = r.get("species") or "Homo sapiens"
                        biosample = r.get("biosampleType") or "Unknown"
                        file_detail = r.get("fileDetail") or "Flow cytometry result"
                        mt = (r.get("measurementTechnique") or "").lower()
                        is_cytof = (
                            "cytof" in mt
                            or "mass" in mt
                            or "cytof" in file_detail.lower()
                        )
                    elif top == "ccit.ub.edu":
                        study_accession = "ccit.ub.edu"
                        orig_fname = f
                        subject = f"CCIT_{os.path.splitext(f)[0]}"
                        species = "Homo sapiens"
                        biosample = "Clinical Sorting"
                        file_detail = "Flow cytometry result"
                        is_cytof = False
                    elif top == "zenodo":
                        subdir = parts[1] if len(parts) > 1 else "unknown"
                        study_accession = f"zenodo/{subdir}"
                        orig_fname = f
                        sub = os.path.splitext(f)[0]
                        if subdir == "3987326":
                            subject = f"ZEN39_{sub}"
                        elif subdir == "5523274":
                            subject = f"ZEN55_{sub}"
                        else:
                            subject = f"ZEN_{subdir}_{sub}"
                        species = "Homo sapiens"
                        biosample = "Human PBMC"
                        file_detail = "Flow cytometry result"
                        is_cytof = False
                    elif top == "datadryad":
                        subdir = parts[1] if len(parts) > 1 else "unknown"
                        study_accession = f"datadryad/{subdir}"
                        orig_fname = f
                        sub = os.path.splitext(f)[0]
                        subject = f"DRYAD_{subdir}_{sub}"
                        species = "Homo sapiens"
                        biosample = "External Flow"
                        file_detail = "Flow cytometry result"
                        is_cytof = False
                    elif top == "flowrepository":
                        subdir = parts[1] if len(parts) > 1 else "unknown"
                        study_accession = f"flowrepository/{subdir}"
                        orig_fname = f
                        sub = os.path.splitext(f)[0]
                        subject = f"FLOWREPO_{subdir}_{sub}"
                        species = "Homo sapiens"
                        biosample = "External Flow"
                        file_detail = "Flow cytometry result"
                        is_cytof = False
                    elif top == "code.stanford.edu":
                        study_accession = "code.stanford.edu"
                        orig_fname = f
                        sub = os.path.splitext(f)[0]
                        subject = f"STAN_{sub}"
                        species = "Homo sapiens"
                        biosample = "External Flow"
                        file_detail = "Flow cytometry result"
                        is_cytof = False
                    elif top == "pride-archive":
                        study_accession = "pride-archive"
                        orig_fname = f
                        sub = os.path.splitext(f)[0]
                        subject = f"PRIDE_{sub}"
                        species = "Homo sapiens"
                        biosample = "External Flow"
                        file_detail = "Flow cytometry result"
                        is_cytof = False
                    else:
                        study_accession = top
                        orig_fname = f
                        sub = os.path.splitext(f)[0]
                        subject = f"{top}_{sub}"
                        species = "Homo sapiens"
                        biosample = "Unknown"
                        file_detail = "Flow cytometry result"
                        is_cytof = False

                    modality = "mass_cytometry" if is_cytof else "flow_cytometry"
                    is_comp = bool(
                        COMP_PAT.search(f)
                        or (orig_fname and COMP_PAT.search(orig_fname))
                        or (file_detail == "Flow cytometry compensation or control")
                    )

                    if ext.lower() == ".lmd":
                        file_format = "LMD"
                    else:
                        try:
                            with open(full_path, "rb") as fp:
                                hdr = fp.read(6).decode("ascii", errors="ignore")
                            if hdr.startswith("FCS2.0"):
                                file_format = "FCS2.0"
                            elif hdr.startswith("FCS3.1"):
                                file_format = "FCS3.1"
                            else:
                                file_format = "FCS3.0"
                        except Exception:
                            file_format = "FCS3.0"

                    try:
                        sz = os.path.getsize(full_path)
                    except OSError:
                        sz = 0

                    records.append({
                        "file_path": full_path,
                        "file_name": f,
                        "original_file_name": orig_fname,
                        "study_accession": study_accession,
                        "subject_accession": subject,
                        "species": species,
                        "biosample_type": biosample,
                        "filesize_bytes": sz,
                        "file_detail": file_detail,
                        "exists_on_disk": True,
                        "is_candidate_benchmark": (
                            full_path in candidate_paths or rel_path in candidate_paths
                        ),
                        "file_format": file_format,
                        "is_comp_control": is_comp,
                        "modality": modality,
                    })

        df = pd.DataFrame(records)
        return df

    def build_master_catalog(self) -> pd.DataFrame:
        print("Starting full lakehouse automated scan across disk...")
        df = self.scan_all_directories()
        print(f"Total cytometry files indexed from disk: {len(df)}")

        df = df.drop_duplicates(subset=["file_path"]).reset_index(drop=True)

        norm_studies = df["study_accession"].astype(str).map(normalize_cohort_key)
        norm_held_out_keys = {normalize_cohort_key(k) for k in HELD_OUT_COHORTS.keys()}
        held_out_mask = (
            norm_studies.isin(norm_held_out_keys)
            & ~df["is_comp_control"]
            & (df["species"] == "Homo sapiens")
            & (df["modality"] == "flow_cytometry")
        )
        held_out_donors: Set[str] = set(
            df.loc[held_out_mask, "subject_accession"].dropna().unique()
        )
        held_out_donors.discard("UNKNOWN")
        held_out_donors.discard("")
        print(f"Identified {len(held_out_donors)} unique donors across {len(HELD_OUT_COHORTS)} held-out benchmark and reserve cohorts.")

        def assign_role(row: pd.Series) -> str:
            if row["is_comp_control"]:
                return "excluded_comp_control"

            if row["species"] != "Homo sapiens":
                return "excluded_non_human"

            if row["modality"] == "mass_cytometry":
                return "excluded_cytof"

            study = row["study_accession"]
            norm_study = normalize_cohort_key(study)
            sub = row["subject_accession"]

            if norm_study in HELD_OUT_COHORTS:
                return HELD_OUT_COHORTS[norm_study]

            if study == "SDY1655":
                if sub in held_out_donors:
                    return "excluded_sdy1886_shared_donor"
                return "train_internal_val"

            if study in TRAIN_VAL_COHORTS:
                if sub in held_out_donors:
                    return "excluded_held_out_overlap"
                return "train_internal_val"

            if study in SSL_PRETRAIN_COHORTS:
                return SSL_PRETRAIN_COHORTS[study]

            if (
                study.startswith("flowrepository")
                or study.startswith("datadryad")
                or (norm_study.startswith("zenodo") and norm_study not in HELD_OUT_COHORTS)
                or study in ["code.stanford.edu", "pride-archive"]
            ):
                return "ssl_pretrain"

            if sub in held_out_donors:
                return "excluded_held_out_overlap"
            return "train_auxiliary"

        df["split_role"] = df.apply(assign_role, axis=1)

        df["is_held_out"] = df["split_role"].str.startswith("held_out_test")
        df["is_donor_disjoint"] = ~df["subject_accession"].isin(held_out_donors) | df["is_held_out"]

        training_roles = ["train_internal_val", "train_auxiliary"]
        train_donors = set(
            df.loc[df["split_role"].isin(training_roles), "subject_accession"].dropna().unique()
        )
        train_donors.discard("UNKNOWN")
        train_donors.discard("")

        overlap = train_donors.intersection(held_out_donors)
        if len(overlap) > 0:
            raise ValueError(
                f"FATAL: Cross-split donor contamination detected! Overlapping donors: {overlap}"
            )

        print(f"\nAudited Master FCS Catalog: {len(df)} total verified files across {df['study_accession'].nunique()} cohorts.")
        print(f"  SSL Pretrain files: {sum(df['split_role'] == 'ssl_pretrain')}")
        print(f"  Train Auxiliary files: {sum(df['split_role'] == 'train_auxiliary')}")
        print(f"  Train/Val files: {sum(df['split_role'] == 'train_internal_val')}")
        print(f"  Excluded Comp Controls: {sum(df['split_role'] == 'excluded_comp_control')}")
        print(f"  Excluded Non-Human: {sum(df['split_role'] == 'excluded_non_human')}")
        print(f"  Excluded CyTOF: {sum(df['split_role'] == 'excluded_cytof')}")
        print(f"  Excluded SDY1886 Shared Donors: {sum(df['split_role'] == 'excluded_sdy1886_shared_donor')}")
        for ho_key, ho_role in HELD_OUT_COHORTS.items():
            print(f"  {ho_role} ({ho_key}) files: {sum(df['split_role'] == ho_role)}")
        print(f"  Benchmark candidates found in catalog: {df['is_candidate_benchmark'].sum()}")
        print(f"  Donor overlap between Train/Val and Held-Out Test: {len(overlap)} (Verified 0!)")

        missing_on_disk = [p for p in df["file_path"] if not os.path.exists(p)]
        if missing_on_disk:
            raise FileNotFoundError(
                f"FATAL: {len(missing_on_disk)} paths in catalog do not exist on disk! First missing: {missing_on_disk[0]}"
            )

        n_bench = int(df["is_candidate_benchmark"].sum())
        if n_bench != 85:
            raise ValueError(
                f"FATAL: Expected exactly 85 candidate benchmark files, got {n_bench}!"
            )

        import concurrent.futures

        def _hash_file(fp: str) -> str:
            return compute_full_file_sha256(fp, chunk_size=65536)

        with concurrent.futures.ThreadPoolExecutor(max_workers=32) as executor:
            df["raw_file_hash"] = list(executor.map(_hash_file, df["file_path"]))

        df["file_id"] = df["file_name"].astype(str)

        for col in df.select_dtypes(include=["object"]).columns:
            df[col] = df[col].astype(str).apply(
                lambda s: s.encode("utf-16", "surrogatepass").decode("utf-16", "replace")
            )

        os.makedirs(os.path.dirname(self.output_catalog_path), exist_ok=True)
        df.to_parquet(self.output_catalog_path, index=False)
        print(f"Saved master catalog to {self.output_catalog_path}")

        saved_df = pd.read_parquet(self.output_catalog_path)
        assert len(saved_df) == len(df), "Saved parquet row count mismatch"
        missing_after_save = [p for p in saved_df["file_path"] if not os.path.exists(p)]
        if missing_after_save:
            raise FileNotFoundError(
                f"FATAL: {len(missing_after_save)} paths in saved parquet do not exist on disk! First: {missing_after_save[0]}"
            )

        if self.curated_catalog_path and self.curated_catalog_path != self.output_catalog_path:
            os.makedirs(os.path.dirname(self.curated_catalog_path), exist_ok=True)
            shutil.copy2(self.output_catalog_path, self.curated_catalog_path)
            print(f"Synced master catalog to {self.curated_catalog_path}")

        return df

    def build_canonical_specimen_manifest(
        self,
        output_path: str = str(Path(__file__).resolve().parents[2] / "artifacts") + "/manifests/canonical_specimen_manifest.parquet",
    ) -> pd.DataFrame:
        import concurrent.futures

        print("Building CFF-02 Canonical Specimen Manifest...")
        if os.path.exists(self.output_catalog_path):
            df_cat = pd.read_parquet(self.output_catalog_path)
        else:
            df_cat = self.build_master_catalog()

        norm_cat_studies = df_cat["study_accession"].astype(str).map(normalize_cohort_key)
        for ho_study, ho_role in HELD_OUT_COHORTS.items():
            norm_ho = normalize_cohort_key(ho_study)
            ho_mask = (
                (norm_cat_studies == norm_ho)
                & ~df_cat["is_comp_control"]
                & (df_cat["species"] == "Homo sapiens")
                & (df_cat["modality"] == "flow_cytometry")
            )
            df_cat.loc[ho_mask, "split_role"] = ho_role

        if "raw_file_hash" not in df_cat.columns or df_cat["raw_file_hash"].isna().any():
            if os.path.exists(self.output_canonical_path):
                try:
                    df_ex = pd.read_parquet(self.output_canonical_path, columns=["tube_id", "raw_file_hash"])
                    if len(df_ex) == len(df_cat) and (df_cat["file_name"] == df_ex["tube_id"]).all():
                        df_cat["raw_file_hash"] = df_ex["raw_file_hash"].values
                except Exception:
                    pass

        if "raw_file_hash" not in df_cat.columns or df_cat["raw_file_hash"].isna().any():
            def _hash_file(fp: str) -> str:
                return compute_full_file_sha256(fp, chunk_size=65536)

            with concurrent.futures.ThreadPoolExecutor(max_workers=32) as executor:
                hashes = list(executor.map(_hash_file, df_cat["file_path"]))
            df_cat["raw_file_hash"] = hashes
        else:
            hashes = list(df_cat["raw_file_hash"])

        donor_tuples = [resolve_donor(row) for _, row in df_cat.iterrows()]
        df_cat["donor_id"] = [t[0] for t in donor_tuples]
        df_cat["donor_identity_status"] = [t[1] for t in donor_tuples]

        def resolve_site(study: str) -> str:
            if study.startswith("SDY"):
                return "immport"
            elif study.startswith("zenodo"):
                return "zenodo"
            elif study.startswith("flowrepository"):
                return "flowrepository"
            elif study == "ccit.ub.edu":
                return "ccit.ub.edu"
            elif study == "code.stanford.edu":
                return "stanford"
            elif study.startswith("datadryad"):
                return "datadryad"
            elif study == "pride-archive":
                return "pride"
            return "unknown"

        df_cat["site_id"] = df_cat["study_accession"].apply(resolve_site)

        held_out_mask = df_cat["split_role"].str.startswith("held_out_test")
        held_out_donors = set(df_cat.loc[held_out_mask, "donor_id"]) - {"unknown", "UNKNOWN", ""}

        def _compute_sha256_score(key: str) -> float:
            digest = hashlib.sha256(str(key).encode("utf-8")).hexdigest()
            return int(digest[:16], 16) / float(1 << 64)

        def assign_canonical_split(row):
            if row["is_comp_control"] or row["species"] != "Homo sapiens" or row["modality"] != "flow_cytometry" or row["split_role"].startswith("excluded"):
                return "excluded"

            norm_study = normalize_cohort_key(row["study_accession"])
            if row["split_role"].startswith("held_out_test") or norm_study in HELD_OUT_COHORTS:
                return "held_out_test"

            if row["donor_id"] in held_out_donors:
                return "excluded"

            if row["split_role"] == "ssl_pretrain":
                return "ssl_pretrain"

            donor = str(row["donor_id"]).strip()
            status = str(row.get("donor_identity_status", "unverified")).strip().lower()
            raw_hash = str(row["raw_file_hash"]).strip()

            if status == "verified" and donor not in ("", "unknown", "UNKNOWN"):
                hash_key = donor
            else:
                hash_key = f"acq_{raw_hash}"

            score = _compute_sha256_score(hash_key)
            if score < 0.80:
                return "train"
            elif score < 0.90:
                return "model_selection"
            elif score < 0.95:
                return "prob_calibration"
            else:
                return "conformal_calibration"

        df_cat["split"] = df_cat.apply(assign_canonical_split, axis=1)

        seen_hashes: Set[str] = set()
        splits_list = list(df_cat["split"])
        for i, h in enumerate(hashes):
            s = splits_list[i]
            if s != "excluded":
                if h in seen_hashes:
                    splits_list[i] = "excluded"
                else:
                    seen_hashes.add(h)
        df_cat["split"] = splits_list

        quarantined_studies = set(HELD_OUT_COHORTS.keys())
        for prohibited_split in ["train", "model_selection", "prob_calibration", "conformal_calibration"]:
            split_studies = set(
                df_cat.loc[df_cat["split"] == prohibited_split, "study_accession"]
                .dropna()
                .map(normalize_cohort_key)
                .unique()
            )
            leakage = split_studies & quarantined_studies
            if leakage:
                raise AssertionError(
                    f"FATAL: Cohort quarantine breach! Held-out studies {leakage} found in '{prohibited_split}' split!"
                )

        splits_to_check = ["train", "model_selection", "prob_calibration", "conformal_calibration", "held_out_test", "ssl_pretrain"]
        donor_sets = {s: set(df_cat[df_cat["split"] == s]["donor_id"]) - {"unknown", "UNKNOWN", ""} for s in splits_to_check}
        for i in range(len(splits_to_check)):
            for j in range(i + 1, len(splits_to_check)):
                s1, s2 = splits_to_check[i], splits_to_check[j]
                overlap = donor_sets[s1].intersection(donor_sets[s2])
                if overlap:
                    raise ValueError(f"FATAL: Cross-split donor contamination between {s1} and {s2}: {overlap}")

        hash_sets = {s: set(df_cat[df_cat["split"] == s]["raw_file_hash"]) for s in splits_to_check}
        for i in range(len(splits_to_check)):
            for j in range(i + 1, len(splits_to_check)):
                s1, s2 = splits_to_check[i], splits_to_check[j]
                overlap = hash_sets[s1].intersection(hash_sets[s2])
                if overlap:
                    raise ValueError(f"FATAL: Cross-split file hash overlap between {s1} and {s2}: {len(overlap)} files!")

        canonical_df = pd.DataFrame({
            "study_id": df_cat["study_accession"].fillna("unknown").astype(str),
            "site_id": df_cat["site_id"].fillna("unknown").astype(str),
            "donor_id": df_cat["donor_id"].fillna("unknown").astype(str),
            "visit_id": "unknown",
            "specimen_id": "unknown",
            "tube_id": df_cat["file_name"].fillna("unknown").astype(str),
            "file_id": df_cat["file_name"].fillna("unknown").astype(str),
            "instrument_model": "unknown",
            "instrument_id": "unknown",
            "panel_id": "unknown",
            "preparation_protocol": df_cat["biosample_type"].fillna("unknown").astype(str),
            "acquisition_date": "unknown",
            "raw_file_hash": df_cat["raw_file_hash"].astype(str),
            "donor_identity_status": df_cat["donor_identity_status"].astype(str),
            "split": df_cat["split"].astype(str),
        })

        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        canonical_df.to_parquet(output_path, index=False)
        print(f"Saved canonical specimen manifest ({len(canonical_df)} rows, 14 cols) to {output_path}")

        curated_out = Path(str(Path(__file__).resolve().parents[2] / "artifacts") + "/manifests/canonical_specimen_manifest.parquet")
        if curated_out != Path(output_path):
            curated_out.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(output_path, curated_out)
            print(f"Synced canonical specimen manifest to {curated_out}")

        return canonical_df

    def build_manifest_v5(
        self,
        output_path: str = str(Path(__file__).resolve().parents[2] / "artifacts") + "/manifests/manifest_v5.parquet",
        curated_path: Optional[str] = str(Path(__file__).resolve().parents[2] / "artifacts") + "/manifests/manifest_v5.parquet",
    ) -> pd.DataFrame:
        import pyarrow.parquet as pq
        print("Building Versioned Manifest v5...")

        if not os.path.exists(self.output_canonical_path):
            self.build_canonical_specimen_manifest()
        if not os.path.exists(self.output_catalog_path):
            self.build_master_catalog()

        csm = pd.read_parquet(self.output_canonical_path)
        cat = pd.read_parquet(self.output_catalog_path)

        assert len(csm) == len(cat), f"Row count mismatch between CSM ({len(csm)}) and Catalog ({len(cat)})"
        assert (csm["study_id"] == cat["study_accession"]).all(), "Study accession alignment mismatch"
        assert (csm["tube_id"] == cat["file_name"]).all(), "File name alignment mismatch"
        if "tube_id" not in cat.columns:
            cat["tube_id"] = csm["tube_id"]

        sharded_manifest_path = Path(str(Path(__file__).resolve().parents[2] / "artifacts") + "/sharded_sft_v4/sharded_corpus_manifest.json")
        sharded_hashes: Set[str] = set()
        if sharded_manifest_path.exists():
            try:
                shards = sorted(sharded_manifest_path.parent.glob("shard_*.parquet"))
                for s in shards:
                    pf = pq.ParquetFile(s)
                    col_idx = pf.schema.names.index("raw_file_hash")
                    for rg in range(pf.metadata.num_row_groups):
                        stat = pf.metadata.row_group(rg).column(col_idx).statistics
                        if stat and stat.min == stat.max:
                            sharded_hashes.add(stat.min)
                        else:
                            tbl = pf.read_row_group(rg, columns=["raw_file_hash"])
                            sharded_hashes.update(tbl["raw_file_hash"].unique().to_pylist())
            except Exception as e:
                print(f"Warning: Failed reading sharded SFT hashes: {e}")

        role_map = {
            "train": "train",
            "model_selection": "val",
            "prob_calibration": "temp_cal",
            "conformal_calibration": "conformal_cal",
            "held_out_test": "held_out_test",
            "ssl_pretrain": "ssl_pretrain",
            "excluded": "excluded",
        }

        raw_hashes = csm["raw_file_hash"].astype(str)
        study_ids = csm["study_id"].astype(str)
        file_names = cat["file_name"].astype(str)
        tube_compound_keys = [
            f"{sid}__{fn}__{h[:12]}"
            for sid, fn, h in zip(study_ids, file_names, raw_hashes)
        ]

        is_sft = (
            raw_hashes.isin(sharded_hashes)
            & (csm["split"] == "train")
            & (~cat["is_comp_control"])
            & (cat["file_name"] == cat["tube_id"])
        )

        df_v5 = pd.DataFrame({
            "study_id": study_ids,
            "file_path": cat["file_path"].astype(str),
            "file_sha256": raw_hashes,
            "raw_file_hash": raw_hashes,
            "tube_id": tube_compound_keys,
            "file_name": file_names,
            "file_id": file_names,
            "donor_id": csm["donor_id"].astype(str),
            "donor_identity_status": csm["donor_identity_status"].astype(str),
            "split_role": csm["split"].map(role_map).fillna("excluded").astype(str),
            "split": csm["split"].astype(str),
            "site_id": csm["site_id"].astype(str),
            "visit_id": csm["visit_id"].astype(str),
            "specimen_id": csm["specimen_id"].astype(str),
            "instrument_model": csm["instrument_model"].astype(str),
            "instrument_id": csm["instrument_id"].astype(str),
            "panel_id": csm["panel_id"].astype(str),
            "preparation_protocol": csm["preparation_protocol"].astype(str),
            "acquisition_date": csm["acquisition_date"].astype(str),
            "filesize_bytes": cat["filesize_bytes"].astype("int64"),
            "exists_on_disk": cat["exists_on_disk"].astype(bool),
            "species": cat["species"].astype(str),
            "modality": cat["modality"].astype(str),
            "is_comp_control": cat["is_comp_control"].astype(bool),
            "is_held_out": (csm["split"] == "held_out_test").astype(bool),
            "in_sharded_sft_corpus": is_sft.astype(bool),
        })

        assert len(df_v5) == 64628, f"Expected 64,628 rows, got {len(df_v5)}"
        compound_keys = df_v5["study_id"] + ":" + df_v5["file_path"] + ":" + df_v5["file_sha256"]
        assert compound_keys.nunique() == len(df_v5), "Compound acquisition keys are not 100% unique!"
        assert df_v5["exists_on_disk"].all(), "Found files flagged as missing from disk"

        sft_rows = df_v5[df_v5["in_sharded_sft_corpus"]]
        assert (sft_rows["split_role"] == "train").all(), "Found non-train rows with in_sharded_sft_corpus==True!"
        assert (sft_rows["split"] == "train").all(), "Found non-train split rows with in_sharded_sft_corpus==True!"
        non_train_splits = ["val", "conformal_cal", "temp_cal", "excluded", "ssl_pretrain", "held_out_test"]
        assert len(df_v5[df_v5["split_role"].isin(non_train_splits) & df_v5["in_sharded_sft_corpus"]]) == 0, (
            "Non-train rows detected in sharded SFT corpus!"
        )

        quarantined = {normalize_cohort_key(k) for k in HELD_OUT_COHORTS.keys()}
        for r in ["train", "val", "temp_cal", "conformal_cal"]:
            split_studies = set(
                df_v5.loc[df_v5["split_role"] == r, "study_id"]
                .dropna()
                .map(normalize_cohort_key)
                .unique()
            )
            leak = split_studies & quarantined
            if leak:
                raise AssertionError(f"FATAL: Cohort quarantine breach! {leak} found in split_role '{r}'!")

        dev_splits = ["train", "val", "temp_cal", "conformal_cal", "held_out_test"]
        d_sets = {s: set(df_v5.loc[df_v5["split_role"] == s, "donor_id"]) - {"unknown", "UNKNOWN", ""} for s in dev_splits}
        h_sets = {s: set(df_v5.loc[df_v5["split_role"] == s, "file_sha256"]) for s in dev_splits}
        for i in range(len(dev_splits)):
            for j in range(i + 1, len(dev_splits)):
                s1, s2 = dev_splits[i], dev_splits[j]
                assert len(d_sets[s1] & d_sets[s2]) == 0, f"Donor leakage between {s1} and {s2}"
                assert len(h_sets[s1] & h_sets[s2]) == 0, f"Hash leakage between {s1} and {s2}"

        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        df_v5.to_parquet(output_path, index=False)
        print(f"Saved Versioned Manifest v5 ({len(df_v5)} rows, {len(df_v5.columns)} cols) to {output_path}")

        if curated_path and curated_path != output_path:
            os.makedirs(os.path.dirname(curated_path), exist_ok=True)
            shutil.copy2(output_path, curated_path)
            print(f"Synced Versioned Manifest v5 to {curated_path}")

        return df_v5


def main():
    builder = ManifestBuilder()
    builder.build_master_catalog()
    builder.build_canonical_specimen_manifest()
    builder.build_manifest_v5()


if __name__ == "__main__":
    main()
