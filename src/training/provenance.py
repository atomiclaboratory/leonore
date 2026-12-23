import hashlib
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple, Union
import os
import pandas as pd
from src.preprocessing.manifest_builder import compute_full_file_sha256


class ProvenanceValidationError(RuntimeError, ValueError):
    pass


DEFAULT_LOSS_CONFIGURATION_ID: str = (
    "v4_evidence_aware_hierarchical_multitask_loss_lambda_cons_0.2_marg_0.5"
)
LEGACY_LOSS_ID: str = "v3_legacy_hierarchical_multitask_loss_unmasked_consistency"

DEFAULT_SSL_OBJECTIVE_ID: str = (
    "ssl_v4_vicreg_huber_flowmatching_lambda_cfm_1.0_huber_0.5_vicreg_0.1"
)

UNKNOWN_UNVERIFIED_PROVENANCE: str = "UNKNOWN_UNVERIFIED_PROVENANCE"
STATUS_VERIFIED_PROVENANCE: str = "VERIFIED_PROVENANCE"
STATUS_VERIFIED_SSL_PROVENANCE: str = "VERIFIED_SSL_PROVENANCE"
STATUS_QUARANTINED_PROVENANCE: str = "QUARANTINED_PROVENANCE"


MANDATORY_PROVENANCE_FIELDS = [
    "training_manifest_sha256",
    "label_ontology_version",
    "gate_version",
    "feature_schema_version",
    "init_checkpoint_sha256",
    "seed",
    "training_budget",
    "dataset_diversity_summary",
    "loss_configuration_id",
]

MANDATORY_SSL_PROVENANCE_FIELDS = [
    "checkpoint_type",
    "pretrain_manifest_sha256",
    "cell_coordinate_digest",
    "cell_coordinates_count",
    "cumulative_cell_exposures",
    "feature_schema_version",
    "ssl_objective_configuration_id",
    "init_checkpoint_sha256",
    "seed",
    "training_budget",
    "dataset_diversity_summary",
    "step",
    "rng_state_digest",
    "visited_bag_bitset_sha256",
    "unique_event_coverage_pct",
]


def compute_model_state_sha256(model: Any) -> str:
    hasher = hashlib.sha256()
    state_dict = model.state_dict() if hasattr(model, "state_dict") else dict(model)
    for k in sorted(state_dict.keys()):
        hasher.update(str(k).encode("utf-8"))
        val = state_dict[k]
        if hasattr(val, "detach"):
            arr = val.detach().cpu().contiguous().numpy()
            hasher.update(arr.tobytes())
        else:
            hasher.update(str(val).encode("utf-8"))
    return hasher.hexdigest()


def compute_rng_state_digest(
    torch_cpu_state: Optional[Any] = None,
    torch_cuda_state: Optional[Union[Any, List[Any]]] = None,
    numpy_state: Optional[Tuple[Any, ...]] = None,
    python_state: Optional[Tuple[Any, ...]] = None,
) -> str:
    import random
    import torch
    import numpy as np

    hasher = hashlib.sha256()

    if torch_cpu_state is None:
        torch_cpu_state = torch.get_rng_state()
    if hasattr(torch_cpu_state, "numpy"):
        hasher.update(torch_cpu_state.numpy().tobytes())
    else:
        hasher.update(bytes(torch_cpu_state))

    if torch_cuda_state is None and torch.cuda.is_available():
        try:
            torch_cuda_state = torch.cuda.get_rng_state_all()
        except Exception:
            pass
    if torch_cuda_state is not None:
        if isinstance(torch_cuda_state, list):
            for s in torch_cuda_state:
                if hasattr(s, "numpy"):
                    hasher.update(s.numpy().tobytes())
                else:
                    hasher.update(bytes(s))
        elif hasattr(torch_cuda_state, "numpy"):
            hasher.update(torch_cuda_state.numpy().tobytes())

    if numpy_state is None:
        numpy_state = np.random.get_state()
    if numpy_state is not None:
        hasher.update(str(numpy_state[0]).encode("utf-8"))
        if hasattr(numpy_state[1], "tobytes"):
            hasher.update(numpy_state[1].tobytes())
        else:
            hasher.update(bytes(numpy_state[1]))
        hasher.update(str(numpy_state[2:]).encode("utf-8"))

    if python_state is None:
        python_state = random.getstate()
    if python_state is not None:
        hasher.update(str(python_state).encode("utf-8"))

    return hasher.hexdigest()


compute_file_sha256 = compute_full_file_sha256


def build_checkpoint_provenance(
    train_parquet_path: Optional[Union[str, Path]] = None,
    feature_schema_version: str = "schema_18d_engineered_v1",
    seed: int = 42,
    training_budget: Optional[Dict[str, Any]] = None,
    init_checkpoint_path: Optional[str] = None,
    train_df: Optional[pd.DataFrame] = None,
    label_ontology_version: str = "ontology_v4_3tier",
    gate_version: str = "v4.0_evidence_aware",
    optimizer_steps: Optional[int] = None,
    initial_model_state_sha256: Optional[str] = None,
    train_manifest_path: Optional[Union[str, Path]] = None,
    val_parquet_path: Optional[Union[str, Path]] = None,
    model_name: Optional[str] = None,
    model_family: Optional[str] = None,
    loss_configuration_id: str = DEFAULT_LOSS_CONFIGURATION_ID,
    model_state_dict: Optional[Any] = None,
    model: Optional[Any] = None,
    model_state_sha256: Optional[str] = None,
) -> Dict[str, Any]:
    active_path = train_parquet_path if train_parquet_path is not None else train_manifest_path
    if active_path is None:
        raise ValueError("train_parquet_path or train_manifest_path must be provided")
    t_path = Path(active_path).resolve()
    manifest_sha = compute_full_file_sha256(str(t_path)) if t_path.exists() else "unknown"

    if init_checkpoint_path and Path(init_checkpoint_path).exists():
        init_sha = compute_full_file_sha256(str(Path(init_checkpoint_path).resolve()))
    else:
        init_sha = "scratch"

    if train_df is None and t_path.exists() and t_path.suffix == ".parquet":
        try:
            train_df = pd.read_parquet(t_path)
        except Exception:
            train_df = None

    if train_df is not None:
        tube_col = "tube_id" if "tube_id" in train_df.columns else ("file_id" if "file_id" in train_df.columns else "tube")
        diversity = {
            "n_cells": int(len(train_df)),
            "n_tubes": int(train_df[tube_col].nunique()) if tube_col in train_df.columns else 0,
            "n_unique_donors": int(train_df["donor_id"].nunique()) if "donor_id" in train_df.columns else 0,
            "n_studies": int(train_df["study_id"].nunique()) if "study_id" in train_df.columns else 0,
            "n_instruments": int(train_df["cytometer"].nunique()) if "cytometer" in train_df.columns else 1,
            "eligible_tier1_qc_count": int(train_df["eligible_tier1_qc"].sum()) if "eligible_tier1_qc" in train_df.columns else 0,
            "reference_eligible_count": int(train_df["reference_eligible"].sum()) if "reference_eligible" in train_df.columns else 0,
        }
    else:
        diversity = {
            "n_cells": 0,
            "n_tubes": 0,
            "n_unique_donors": 0,
            "n_studies": 0,
            "n_instruments": 0,
            "eligible_tier1_qc_count": 0,
            "reference_eligible_count": 0,
        }

    budget_dict = dict(
        training_budget
        if (isinstance(training_budget, dict) and len(training_budget) > 0)
        else {
            "epochs": 10,
            "bag_size": 1024,
            "batch_size": 3,
            "lr": 5e-5,
            "weight_decay": 1e-4,
        }
    )
    if optimizer_steps is not None:
        budget_dict["optimizer_steps"] = int(optimizer_steps)
    elif "optimizer_steps" in budget_dict:
        optimizer_steps = int(budget_dict["optimizer_steps"])

    prov: Dict[str, Any] = {
        "training_manifest_sha256": manifest_sha,
        "label_ontology_version": label_ontology_version,
        "gate_version": gate_version,
        "feature_schema_version": feature_schema_version,
        "init_checkpoint_sha256": init_sha,
        "seed": int(seed),
        "training_budget": budget_dict,
        "dataset_diversity_summary": diversity,
        "loss_configuration_id": str(loss_configuration_id),
    }
    if optimizer_steps is not None:
        prov["optimizer_steps"] = int(optimizer_steps)
    if initial_model_state_sha256 is not None:
        prov["initial_model_state_sha256"] = str(initial_model_state_sha256)
    if model_name is not None:
        prov["model_name"] = str(model_name)
    if model_family is not None:
        prov["model_family"] = str(model_family)
    if val_parquet_path is not None and Path(val_parquet_path).exists():
        prov["val_manifest_sha256"] = compute_full_file_sha256(str(Path(val_parquet_path).resolve()))

    computed_state_sha: Optional[str] = None
    if model_state_dict is not None:
        computed_state_sha = compute_model_state_sha256(model_state_dict)
    elif model is not None:
        computed_state_sha = compute_model_state_sha256(model)

    if model_state_sha256 is not None:
        if computed_state_sha is not None and model_state_sha256 != computed_state_sha:
            raise ValueError(
                f"Conflicting model_state_sha256: provided '{model_state_sha256}' "
                f"does not match computed '{computed_state_sha}'"
            )
        prov["model_state_sha256"] = str(model_state_sha256)
    elif computed_state_sha is not None:
        prov["model_state_sha256"] = computed_state_sha

    return prov


def _values_equal(actual: Any, expected: Any) -> bool:
    if isinstance(actual, bool) or isinstance(expected, bool):
        return bool(actual) is bool(expected) and type(actual) is type(expected)
    if isinstance(actual, (int, float)) and isinstance(expected, (int, float)):
        return abs(float(actual) - float(expected)) <= 1e-12
    return actual == expected


def verify_checkpoint_provenance(
    checkpoint: Union[Dict[str, Any], str, Path],
    checkpoint_path: str = "",
    expected_manifest_sha256: Optional[str] = None,
    expected_gate_version: Optional[str] = "v4.0_evidence_aware",
    expected_feature_schema: Optional[str] = None,
    expected_init_checkpoint_sha256: Optional[str] = None,
    expected_seed: Optional[int] = None,
    expected_training_budget: Optional[Dict[str, Any]] = None,
    expected_label_ontology_version: Optional[str] = "ontology_v4_3tier",
    expected_optimizer_steps: Optional[int] = None,
    expected_initial_model_state_sha256: Optional[str] = None,
    expected_loss_configuration_id: Optional[str] = None,
    expected_model_state_sha256: Optional[str] = None,
    train_parquet_path: Optional[Union[str, Path]] = None,
    val_parquet_path: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    loaded_from_path = False
    if isinstance(checkpoint, (str, Path)):
        import torch
        checkpoint_path = str(checkpoint)
        checkpoint = torch.load(checkpoint_path, map_location="cpu")
        loaded_from_path = True

    prefix = f"Checkpoint '{checkpoint_path}'" if checkpoint_path else "Checkpoint"

    if expected_manifest_sha256 is None and train_parquet_path is not None and Path(train_parquet_path).exists():
        expected_manifest_sha256 = compute_full_file_sha256(str(Path(train_parquet_path).resolve()))

    if not isinstance(checkpoint, dict) or "provenance" not in checkpoint:
        raise ProvenanceValidationError(
            f"Checkpoint '{checkpoint_path}' does not contain mandatory 'provenance' dictionary."
        )

    prov = checkpoint["provenance"]
    if not isinstance(prov, dict):
        raise ProvenanceValidationError(
            f"Checkpoint '{checkpoint_path}' provenance must be a dictionary, got {type(prov).__name__}."
        )

    if isinstance(checkpoint, dict):
        if "loss_configuration_id" not in prov and "loss_configuration_id" in checkpoint:
            prov["loss_configuration_id"] = checkpoint["loss_configuration_id"]

    missing = [k for k in MANDATORY_PROVENANCE_FIELDS if k not in prov]
    if missing:
        err_msg = f"{prefix} provenance is missing required fields: {missing}"
        if "loss_configuration_id" in missing:
            err_msg += " (loss_configuration_id mismatch: field required in mandatory provenance)"
        raise ProvenanceValidationError(err_msg)

    if prov.get("status") == UNKNOWN_UNVERIFIED_PROVENANCE:
        raise ProvenanceValidationError(
            f"{prefix} is marked as {UNKNOWN_UNVERIFIED_PROVENANCE} and is quarantined from production execution."
        )

    prov_budget = prov.get("training_budget")
    if not isinstance(prov_budget, dict) or len(prov_budget) == 0:
        raise ProvenanceValidationError(
            f"Checkpoint '{checkpoint_path}' training_budget must be a dictionary (non-empty)."
        )

    if expected_manifest_sha256 is not None:
        if prov.get("training_manifest_sha256") != expected_manifest_sha256:
            raise ProvenanceValidationError(
                f"Checkpoint '{checkpoint_path}' training_manifest_sha256 mismatch! "
                f"Expected '{expected_manifest_sha256}', got '{prov.get('training_manifest_sha256')}'"
            )

    if expected_gate_version is not None:
        if prov.get("gate_version") != expected_gate_version:
            raise ProvenanceValidationError(
                f"Checkpoint '{checkpoint_path}' gate_version mismatch! "
                f"Expected '{expected_gate_version}', got '{prov.get('gate_version')}'"
            )

    if expected_feature_schema is not None:
        if prov.get("feature_schema_version") != expected_feature_schema:
            raise ProvenanceValidationError(
                f"Checkpoint '{checkpoint_path}' feature_schema_version mismatch! "
                f"Expected '{expected_feature_schema}', got '{prov.get('feature_schema_version')}'"
            )

    if expected_init_checkpoint_sha256 is not None:
        if prov.get("init_checkpoint_sha256") != expected_init_checkpoint_sha256:
            raise ProvenanceValidationError(
                f"Checkpoint '{checkpoint_path}' init_checkpoint_sha256 mismatch! "
                f"Expected '{expected_init_checkpoint_sha256}', got '{prov.get('init_checkpoint_sha256')}'"
            )

    if expected_seed is not None:
        try:
            prov_seed = int(prov["seed"])
            if prov_seed != int(expected_seed):
                raise ProvenanceValidationError(
                    f"Checkpoint '{checkpoint_path}' seed mismatch! "
                    f"Expected {expected_seed}, got {prov_seed}"
                )
        except ProvenanceValidationError:
            raise
        except (ValueError, TypeError, KeyError):
            raise ProvenanceValidationError(f"Checkpoint '{checkpoint_path}' has non-integer seed: {prov.get('seed')}")

    if expected_training_budget is not None:
        if not isinstance(expected_training_budget, dict) or len(expected_training_budget) == 0:
            raise ProvenanceValidationError(
                f"expected_training_budget for '{checkpoint_path}' must be a non-empty dictionary."
            )
        for k, exp_v in expected_training_budget.items():
            if k not in prov_budget:
                raise ProvenanceValidationError(
                    f"Checkpoint '{checkpoint_path}' training_budget is missing required key '{k}'!"
                )
            if not _values_equal(prov_budget[k], exp_v):
                raise ProvenanceValidationError(
                    f"Checkpoint '{checkpoint_path}' training_budget[{k}] mismatch! "
                    f"Expected {exp_v}, got {prov_budget[k]}"
                )

    if expected_optimizer_steps is not None:
        actual_steps = prov.get("optimizer_steps", prov_budget.get("optimizer_steps"))
        if actual_steps is None or int(actual_steps) != int(expected_optimizer_steps):
            raise ProvenanceValidationError(
                f"Checkpoint '{checkpoint_path}' optimizer_steps mismatch! "
                f"Expected {expected_optimizer_steps}, got {actual_steps}"
            )

    if expected_initial_model_state_sha256 is not None:
        actual_init_state = prov.get("initial_model_state_sha256")
        if not actual_init_state or actual_init_state != expected_initial_model_state_sha256:
            raise ProvenanceValidationError(
                f"Checkpoint '{checkpoint_path}' initial_model_state_sha256 mismatch! "
                f"Expected '{expected_initial_model_state_sha256}', got '{actual_init_state}'"
            )

    if expected_label_ontology_version is not None:
        if prov.get("label_ontology_version") != expected_label_ontology_version:
            raise ProvenanceValidationError(
                f"Checkpoint '{checkpoint_path}' label_ontology_version mismatch! "
                f"Expected '{expected_label_ontology_version}', got '{prov.get('label_ontology_version')}'"
            )

    prov_loss_id = prov.get("loss_configuration_id")
    if not prov_loss_id or not str(prov_loss_id).strip():
        raise ProvenanceValidationError(
            f"{prefix} loss_configuration_id mismatch: provenance 'loss_configuration_id' is missing or empty."
        )

    top_level_loss_id = checkpoint.get("loss_configuration_id") if isinstance(checkpoint, dict) else None
    if top_level_loss_id is not None and prov_loss_id is not None:
        if top_level_loss_id != prov_loss_id:
            raise ProvenanceValidationError(
                f"{prefix} conflicting loss_configuration_id! "
                f"Top-level: '{top_level_loss_id}', Provenance: '{prov_loss_id}'"
            )

    actual_loss_id = top_level_loss_id if top_level_loss_id is not None else prov_loss_id

    if actual_loss_id == LEGACY_LOSS_ID and expected_loss_configuration_id != LEGACY_LOSS_ID:
        raise ProvenanceValidationError(
            f"{prefix} loss_configuration_id mismatch! "
            f"Legacy unmasked consistency loss '{LEGACY_LOSS_ID}' is strictly rejected."
        )

    if expected_loss_configuration_id is not None:
        if actual_loss_id != expected_loss_configuration_id:
            raise ProvenanceValidationError(
                f"{prefix} loss_configuration_id mismatch! "
                f"Expected '{expected_loss_configuration_id}', got '{actual_loss_id}'"
            )

    top_model_sha = checkpoint.get("model_state_sha256") if isinstance(checkpoint, dict) else None
    prov_model_sha = prov.get("model_state_sha256")
    if top_model_sha is not None and prov_model_sha is not None and top_model_sha != prov_model_sha:
        raise ProvenanceValidationError(
            f"{prefix} conflicting model_state_sha256! "
            f"Top-level '{top_model_sha}' != provenance '{prov_model_sha}'"
        )

    expected_sha = expected_model_state_sha256 or prov_model_sha or top_model_sha
    if expected_sha is not None:
        if expected_model_state_sha256 is not None and prov_model_sha is not None:
            if prov_model_sha != expected_model_state_sha256:
                raise ProvenanceValidationError(
                    f"{prefix} model_state_sha256 mismatch! "
                    f"Expected '{expected_model_state_sha256}', recorded in provenance '{prov_model_sha}'"
                )
        sd = checkpoint.get("model_state_dict", checkpoint) if isinstance(checkpoint, dict) else checkpoint
        if not isinstance(sd, dict) and not hasattr(sd, "state_dict"):
            raise ProvenanceValidationError(
                f"{prefix} requires model_state_sha256 verification but model_state_dict is missing or unhashable."
            )
        try:
            actual_sha = compute_model_state_sha256(sd)
        except Exception as e:
            raise ProvenanceValidationError(
                f"{prefix} model_state_sha256 mismatch! Failed to compute state hash: {e}"
            )
        if actual_sha != expected_sha:
            raise ProvenanceValidationError(
                f"{prefix} model_state_sha256 mismatch! Expected '{expected_sha}', got '{actual_sha}'"
            )

    return checkpoint if loaded_from_path else prov


validate_checkpoint_provenance = verify_checkpoint_provenance


def compute_cell_coordinate_digest(
    coordinates: Union[pd.DataFrame, Iterable[Tuple[str, int]]],
    chunk_size: int = 10000,
) -> str:
    hasher = hashlib.sha256()

    if isinstance(coordinates, pd.DataFrame):
        req_cols = {"raw_file_hash", "original_event_index"}
        if not req_cols.issubset(set(coordinates.columns)):
            raise ValueError(
                f"DataFrame missing required coordinate columns: {req_cols - set(coordinates.columns)}"
            )
        sorted_coords = coordinates[["raw_file_hash", "original_event_index"]].sort_values(
            by=["raw_file_hash", "original_event_index"]
        )
        lines = []
        for h, idx in zip(sorted_coords["raw_file_hash"], sorted_coords["original_event_index"]):
            h_str = str(h).strip()
            if not h_str:
                raise ValueError("Cell coordinate contains empty raw_file_hash")
            idx_int = int(idx)
            if idx_int < 0:
                raise ValueError(f"Cell coordinate contains negative original_event_index: {idx_int}")
            lines.append(f"{h_str}:{idx_int}\n")
            if len(lines) >= chunk_size:
                hasher.update("".join(lines).encode("utf-8"))
                lines = []
        if lines:
            hasher.update("".join(lines).encode("utf-8"))
    else:
        sorted_tuples = sorted(coordinates, key=lambda x: (str(x[0]), int(x[1])))
        lines = []
        for h, idx in sorted_tuples:
            h_str = str(h).strip()
            if not h_str:
                raise ValueError("Cell coordinate contains empty raw_file_hash")
            idx_int = int(idx)
            if idx_int < 0:
                raise ValueError(f"Cell coordinate contains negative original_event_index: {idx_int}")
            lines.append(f"{h_str}:{idx_int}\n")
            if len(lines) >= chunk_size:
                hasher.update("".join(lines).encode("utf-8"))
                lines = []
        if lines:
            hasher.update("".join(lines).encode("utf-8"))

    return hasher.hexdigest()


def build_ssl_checkpoint_provenance(
    pretrain_manifest_path: Optional[Union[str, Path]] = None,
    cell_coordinates: Union[pd.DataFrame, Iterable[Tuple[str, int]], str] = (),
    cumulative_cell_exposures: Optional[int] = None,
    feature_schema_version: str = "schema_18d_engineered_v1",
    ssl_objective_configuration_id: str = DEFAULT_SSL_OBJECTIVE_ID,
    seed: int = 42,
    training_budget: Optional[Dict[str, Any]] = None,
    dataset_diversity_summary: Optional[Dict[str, Any]] = None,
    model_set: Optional[Any] = None,
    model_cfm: Optional[Any] = None,
    exclusion_manifest_path: Optional[Union[str, Path]] = None,
    init_checkpoint_sha256: str = "scratch",
    ssl_manifest_path: Optional[Union[str, Path]] = None,
    model_family: Optional[str] = None,
    step: int = 0,
    rng_state_digest: Optional[str] = None,
    visited_bag_bitset_sha256: Optional[str] = None,
    unique_event_coverage_pct: float = 0.0,
) -> Dict[str, Any]:
    manifest_target = pretrain_manifest_path if pretrain_manifest_path is not None else ssl_manifest_path
    if manifest_target is None:
        raise ValueError("Either pretrain_manifest_path or ssl_manifest_path must be provided")

    p_path = Path(manifest_target).resolve()
    if not p_path.exists():
        raise FileNotFoundError(f"Pretrain manifest missing: {p_path}")

    manifest_sha = compute_full_file_sha256(str(p_path))

    if isinstance(cell_coordinates, str) and len(cell_coordinates) == 64:
        coord_digest = cell_coordinates
        coord_count = dataset_diversity_summary.get("n_cells", 0) if dataset_diversity_summary else 0
    elif isinstance(cell_coordinates, (pd.DataFrame, list, tuple, set)):
        coord_digest = compute_cell_coordinate_digest(cell_coordinates)
        coord_count = len(cell_coordinates)
    else:
        raise ValueError("Invalid cell_coordinates format")

    if cumulative_cell_exposures is None:
        cumulative_cell_exposures = int(coord_count)

    budget_dict = dict(
        training_budget
        or {
            "epochs": 25,
            "bag_size": 256,
            "batch_size": 16384,
            "lr": 1e-4,
            "weight_decay": 1e-4,
            "optimizer_steps": 1000,
        }
    )

    diversity_dict = dict(
        dataset_diversity_summary
        or {
            "n_cells": coord_count,
            "n_tubes": 100,
            "n_unique_donors": 50,
            "n_studies": 5,
            "n_instruments": 3,
        }
    )

    if rng_state_digest is None:
        rng_state_digest = compute_rng_state_digest()
    if visited_bag_bitset_sha256 is None:
        visited_bag_bitset_sha256 = "0" * 64

    prov: Dict[str, Any] = {
        "checkpoint_type": "ssl_pretrained",
        "pretrain_manifest_sha256": manifest_sha,
        "cell_coordinate_digest": coord_digest,
        "cell_coordinates_count": int(coord_count),
        "num_cells_in_corpus": int(coord_count),
        "cumulative_cell_exposures": int(cumulative_cell_exposures),
        "feature_schema_version": str(feature_schema_version),
        "ssl_objective_configuration_id": str(ssl_objective_configuration_id),
        "ssl_objective_id": str(ssl_objective_configuration_id),
        "init_checkpoint_sha256": str(init_checkpoint_sha256),
        "seed": int(seed),
        "training_budget": budget_dict,
        "dataset_diversity_summary": diversity_dict,
        "step": int(step),
        "rng_state_digest": str(rng_state_digest),
        "visited_bag_bitset_sha256": str(visited_bag_bitset_sha256),
        "unique_event_coverage_pct": float(unique_event_coverage_pct),
    }

    if model_family is not None:
        prov["model_family"] = str(model_family)
    if model_set is not None:
        prov["model_state_sha256"] = compute_model_state_sha256(model_set)
    if model_cfm is not None:
        prov["flow_matcher_state_sha256"] = compute_model_state_sha256(model_cfm)

    if exclusion_manifest_path is not None and Path(exclusion_manifest_path).exists():
        prov["exclusion_manifest_sha256"] = compute_full_file_sha256(
            str(Path(exclusion_manifest_path).resolve())
        )

    return prov


def verify_ssl_checkpoint_provenance(
    checkpoint: Optional[Union[Dict[str, Any], str, Path]] = None,
    expected_manifest_sha256: Optional[str] = None,
    expected_coordinate_digest: Optional[str] = None,
    expected_feature_schema: Optional[str] = "schema_18d_engineered_v1",
    expected_objective_config_id: Optional[str] = None,
    expected_seed: Optional[int] = None,
    expected_model_state_sha256: Optional[str] = None,
    expected_init_checkpoint_sha256: Optional[str] = "scratch",
    checkpoint_dict: Optional[Dict[str, Any]] = None,
    expected_ssl_manifest_sha256: Optional[str] = None,
    expected_cell_coordinate_digest: Optional[str] = None,
    expected_min_cells: Optional[int] = None,
) -> Dict[str, Any]:
    if checkpoint is None:
        checkpoint = checkpoint_dict
    if checkpoint is None:
        raise ProvenanceValidationError("Either checkpoint or checkpoint_dict must be provided")

    if expected_manifest_sha256 is None and expected_ssl_manifest_sha256 is not None:
        expected_manifest_sha256 = expected_ssl_manifest_sha256
    if expected_coordinate_digest is None and expected_cell_coordinate_digest is not None:
        expected_coordinate_digest = expected_cell_coordinate_digest

    loaded_from_path = False
    if isinstance(checkpoint, (str, Path)):
        import torch

        checkpoint = torch.load(str(checkpoint), map_location="cpu")
        loaded_from_path = True

    if not isinstance(checkpoint, dict) or "provenance" not in checkpoint:
        raise ProvenanceValidationError("Checkpoint missing mandatory 'provenance' dictionary")

    prov = checkpoint["provenance"]
    if not isinstance(prov, dict):
        raise ProvenanceValidationError(f"Provenance must be a dict, got {type(prov).__name__}")

    if prov.get("checkpoint_type") != "ssl_pretrained":
        raise ProvenanceValidationError(
            f"Expected checkpoint_type 'ssl_pretrained', got '{prov.get('checkpoint_type')}'"
        )

    missing = [k for k in MANDATORY_SSL_PROVENANCE_FIELDS if k not in prov]
    if missing:
        raise ProvenanceValidationError(f"SSL provenance missing mandatory fields: {missing}")

    if not isinstance(prov["step"], int) or prov["step"] < 0:
        raise ProvenanceValidationError(f"Invalid step in SSL provenance: {prov['step']}")

    if len(str(prov["rng_state_digest"])) != 64:
        raise ProvenanceValidationError(
            f"Invalid rng_state_digest in SSL provenance (expected 64-char SHA256): {prov['rng_state_digest']}"
        )

    if len(str(prov["visited_bag_bitset_sha256"])) != 64:
        raise ProvenanceValidationError(
            f"Invalid visited_bag_bitset_sha256 in SSL provenance: {prov['visited_bag_bitset_sha256']}"
        )

    if not (0.0 <= float(prov["unique_event_coverage_pct"]) <= 100.0001):
        raise ProvenanceValidationError(f"Invalid unique_event_coverage_pct: {prov['unique_event_coverage_pct']}")

    if expected_init_checkpoint_sha256 is not None:
        if prov.get("init_checkpoint_sha256") != expected_init_checkpoint_sha256:
            raise ProvenanceValidationError(
                f"Anti-shortcut violation: SSL checkpoint must be initialized from '{expected_init_checkpoint_sha256}', "
                f"got '{prov.get('init_checkpoint_sha256')}'"
            )

    if expected_manifest_sha256 is not None:
        if prov.get("pretrain_manifest_sha256") != expected_manifest_sha256:
            raise ProvenanceValidationError(
                f"pretrain_manifest_sha256 mismatch: expected {expected_manifest_sha256}, got {prov.get('pretrain_manifest_sha256')}"
            )

    if expected_coordinate_digest is not None:
        if prov.get("cell_coordinate_digest") != expected_coordinate_digest:
            raise ProvenanceValidationError(
                f"cell_coordinate_digest mismatch: expected {expected_coordinate_digest}, got {prov.get('cell_coordinate_digest')}"
            )

    if expected_min_cells is not None:
        actual_cells = int(prov.get("cell_coordinates_count", 0))
        if actual_cells < int(expected_min_cells):
            raise ProvenanceValidationError(
                f"cell_coordinates_count {actual_cells} is below expected minimum {expected_min_cells}"
            )

    if expected_feature_schema is not None:
        if prov.get("feature_schema_version") != expected_feature_schema:
            raise ProvenanceValidationError(
                f"feature_schema_version mismatch: expected {expected_feature_schema}, got {prov.get('feature_schema_version')}"
            )

    if expected_objective_config_id is not None:
        if prov.get("ssl_objective_configuration_id") != expected_objective_config_id:
            raise ProvenanceValidationError(
                f"ssl_objective_configuration_id mismatch: expected {expected_objective_config_id}, got {prov.get('ssl_objective_configuration_id')}"
            )

    if expected_seed is not None:
        try:
            prov_seed = int(prov["seed"])
            if prov_seed != int(expected_seed):
                raise ProvenanceValidationError(
                    f"seed mismatch: expected {expected_seed}, got {prov.get('seed')}"
                )
        except (ValueError, TypeError, KeyError):
            raise ProvenanceValidationError(f"Invalid seed in provenance: {prov.get('seed')}")

    top_model_sha = checkpoint.get("model_state_sha256") if isinstance(checkpoint, dict) else None
    prov_model_sha = prov.get("model_state_sha256")
    if top_model_sha is not None and prov_model_sha is not None and top_model_sha != prov_model_sha:
        raise ProvenanceValidationError(
            f"conflicting model_state_sha256: top-level '{top_model_sha}' != provenance '{prov_model_sha}'"
        )

    expected_sha = expected_model_state_sha256 or prov_model_sha or top_model_sha
    if expected_sha is not None:
        if expected_model_state_sha256 is not None and prov_model_sha is not None:
            if prov_model_sha != expected_model_state_sha256:
                raise ProvenanceValidationError(
                    f"model_state_sha256 mismatch: expected {expected_model_state_sha256}, "
                    f"recorded in provenance '{prov_model_sha}'"
                )
        sd = checkpoint.get("model_state_dict") if isinstance(checkpoint, dict) else None
        if sd is not None:
            if not isinstance(sd, dict) and not hasattr(sd, "state_dict"):
                raise ProvenanceValidationError(
                    "requires model_state_sha256 verification but model_state_dict is unhashable."
                )
            try:
                actual_sha = compute_model_state_sha256(sd)
            except Exception as e:
                raise ProvenanceValidationError(
                    f"model_state_sha256 calculation failed: {e}"
                )
            if actual_sha != expected_sha:
                raise ProvenanceValidationError(
                    f"model_state_sha256 mismatch: expected {expected_sha}, got {actual_sha}"
                )
        elif expected_model_state_sha256 is not None:
            actual_sha = prov.get("model_state_sha256")
            if actual_sha != expected_model_state_sha256:
                raise ProvenanceValidationError(
                    f"model_state_sha256 mismatch: expected {expected_model_state_sha256}, got {actual_sha}"
                )

    prov_cfm_sha = prov.get("flow_matcher_state_sha256")
    if prov_cfm_sha is not None and isinstance(checkpoint, dict) and "flow_matcher_state_dict" in checkpoint:
        cfm_sd = checkpoint["flow_matcher_state_dict"]
        if cfm_sd is not None:
            try:
                actual_cfm_sha = compute_model_state_sha256(cfm_sd)
            except Exception as e:
                raise ProvenanceValidationError(
                    f"flow_matcher_state_sha256 calculation failed: {e}"
                )
            if actual_cfm_sha != prov_cfm_sha:
                raise ProvenanceValidationError(
                    f"flow_matcher_state_sha256 mismatch: expected {prov_cfm_sha}, got {actual_cfm_sha}"
                )

    prov["status"] = "VERIFIED_SSL_PROVENANCE"
    return checkpoint if loaded_from_path else prov


validate_ssl_checkpoint_provenance = verify_ssl_checkpoint_provenance


def inspect_checkpoint_provenance(
    checkpoint: Union[Dict[str, Any], str, Path],
    checkpoint_path: str = "",
) -> Dict[str, Any]:
    if isinstance(checkpoint, (str, Path)):
        import torch

        checkpoint_path = str(checkpoint)
        try:
            checkpoint = torch.load(checkpoint_path, map_location="cpu")
        except Exception as e:
            return {
                "status": "CORRUPT_UNREADABLE",
                "checkpoint_path": checkpoint_path,
                "error": str(e),
                "is_quarantined": True,
            }

    is_ssl = False
    if isinstance(checkpoint, dict):
        prov_candidate = checkpoint.get("provenance") if isinstance(checkpoint.get("provenance"), dict) else {}
        is_ssl = (
            prov_candidate.get("checkpoint_type") == "ssl_pretrained"
            or checkpoint.get("checkpoint_type") == "ssl_pretrained"
            or "pretrain_manifest_sha256" in prov_candidate
            or "ssl_objective_configuration_id" in prov_candidate
            or "flow_matcher_state_dict" in checkpoint
        )

    required_schema = MANDATORY_SSL_PROVENANCE_FIELDS if is_ssl else MANDATORY_PROVENANCE_FIELDS

    if not isinstance(checkpoint, dict) or "provenance" not in checkpoint or not isinstance(checkpoint["provenance"], dict):
        return {
            "status": UNKNOWN_UNVERIFIED_PROVENANCE,
            "checkpoint_path": checkpoint_path,
            "is_quarantined": True,
            "missing_fields": list(required_schema),
        }

    prov = checkpoint["provenance"]
    if prov.get("status") in (UNKNOWN_UNVERIFIED_PROVENANCE, STATUS_QUARANTINED_PROVENANCE) or prov.get("is_quarantined", False):
        return {
            "status": prov.get("status", UNKNOWN_UNVERIFIED_PROVENANCE),
            "checkpoint_path": checkpoint_path,
            "is_quarantined": True,
            "provenance": prov,
        }

    if not is_ssl and isinstance(checkpoint, dict):
        if "loss_configuration_id" not in prov and "loss_configuration_id" in checkpoint:
            prov["loss_configuration_id"] = checkpoint["loss_configuration_id"]

    missing = [k for k in required_schema if k not in prov]
    if missing:
        return {
            "status": UNKNOWN_UNVERIFIED_PROVENANCE,
            "checkpoint_path": checkpoint_path,
            "is_quarantined": True,
            "missing_fields": missing,
            "provenance": prov,
        }

    default_status = STATUS_VERIFIED_SSL_PROVENANCE if is_ssl else STATUS_VERIFIED_PROVENANCE
    return {
        "status": prov.get("status", default_status),
        "checkpoint_path": checkpoint_path,
        "is_quarantined": False,
        "provenance": prov,
    }


