"""Pure-Python WP05-WP07 discovery budget, causal control comparator, disk-safe pruner, and summarizer.

Strictly torch-free so it runs identically in the locked CPU environment, CI,
and bare Python hosts without altering any dependency lock.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Literal, Sequence

from .pilot import (
    _canonical_json_bytes,
    _digest_dict,
    _read_json_object,
    _validate_ngc_image,
    _validate_sha256,
    _write_atomic_bytes,
    read_pinned_ngc_image,
)
from .records import (
    BatchLimits,
    EvaluationRunIdentity,
    GenerationRecord,
    load_generation_records_jsonl,
    pair_generation_records,
)
from .moe import TARGET_FAMILIES as DISCOVERY_TARGET_FAMILIES, TargetFamily
from .runner import _validate_vllm_runtime_options
from .selection import _summarize_paired_batch

TRIAL_CHECKPOINT_SCHEMA_ID = "llm-loop-fix/unvalidated-trial-checkpoint/1"
CLEANUP_POLICIES = (
    "prune_controls_immediately",
    "prune_after_select",
    "keep_all",
)
DISCOVERY_MATRIX_SCORES = ("all_pos_sum", "top_k_sum")
DISCOVERY_COLUMN_SCORES = ("contrastive_delta", "loop_excess")
DISCOVERY_CONTRASTIVE_MODES = ("pooled", "paired_onset")
DISCOVERY_CONTROLS_SCOPES = ("all_alphas", "selected_only", "skip")
DISCOVERY_CLEAN_PROFILES = ("v1_thinking", "v2_greedy_nothink")
_APPROX_CHECKPOINT_GIB = 1.6


def _is_plain_finite(value: Any) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value)


def _validate_manifest_sha256_integrity(manifest: dict[str, Any]) -> str:
    declared = manifest.get("manifest_sha256")
    _validate_sha256(declared, "trial_manifest.manifest_sha256")
    body = {k: v for k, v in manifest.items() if k != "manifest_sha256"}
    recomputed = _digest_dict(body)
    if recomputed != declared:
        raise ValueError("trial_manifest.json manifest_sha256 integrity mismatch")
    return declared


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1048576)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


@dataclass(frozen=True)
class DiscoveryBudgetContract:
    """Prospective WP05-WP07 resource, split, grid, and cleanup contract."""

    experiment_id: str
    ngc_image: str | None
    gpu_target: str
    gpu_memory_utilization: float | None
    enforce_eager: bool
    gsm8k_train_jsonl_sha256: str
    diagnostic_run_sha256: str
    diagnostic_item_count: int
    development_run_sha256: str
    development_item_count: int
    confirmation_run_sha256: str
    confirmation_item_count: int
    clean_run_sha256: str
    clean_item_count: int
    samples_per_item: int
    alphas: tuple[float, ...]
    top_k_matrices: int
    top_k_columns: int
    include_norm_matched_controls: bool
    control_seed: int
    planned_trial_arms: int
    cleanup_policy: Literal["prune_controls_immediately", "prune_after_select", "keep_all"]
    estimated_peak_trial_disk_gib: float
    max_wall_minutes_per_arm: int
    max_disk_gib: float
    retention_dir: str
    target_family: TargetFamily = "all"
    matrix_score_mode: Literal["all_pos_sum", "top_k_sum"] = "all_pos_sum"
    column_score_mode: Literal["contrastive_delta", "loop_excess"] = "contrastive_delta"
    contrastive_mode: Literal["pooled", "paired_onset"] = "pooled"
    onset_window: int = 512
    exclude_cap_hit_from_clean: bool = False
    controls_scope: Literal["all_alphas", "selected_only", "skip"] = "all_alphas"
    clean_profile: Literal["v1_thinking", "v2_greedy_nothink"] = "v1_thinking"
    max_dev_correctness_regression_rate: float = 0.05
    max_dev_usability_regressions: int = 0
    max_confirmation_usability_regressions: int = 0
    max_clean_correctness_regressions: int = 0
    max_clean_usability_regressions: int = 0
    max_clean_net_usability_drop: int | None = None
    min_clean_net_accuracy_gain: float | None = None
    runtime_label: str | None = None
    repair_acceptance_validated: bool = False
    schema_version: int = 1
    record_type: str = "wp07_discovery_budget_contract"

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["alphas"] = list(self.alphas)
        return payload

    @property
    def sha256(self) -> str:
        return _digest_dict(self.to_dict())


def write_wp07_budget_contract(
    *,
    train_splits_receipt_path: str | Path,
    clean_corpus_receipt_path: str | Path,
    export_receipt_path: str | Path,
    output_path: str | Path,
    alphas: Sequence[float] = (0.5, 1.0, 2.0),
    top_k_matrices: int = 2,
    top_k_columns: int = 64,
    target_family: TargetFamily = "all",
    matrix_score_mode: Literal["all_pos_sum", "top_k_sum"] = "all_pos_sum",
    column_score_mode: Literal["contrastive_delta", "loop_excess"] = "contrastive_delta",
    contrastive_mode: Literal["pooled", "paired_onset"] = "pooled",
    onset_window: int = 512,
    exclude_cap_hit_from_clean: bool = False,
    controls_scope: Literal["all_alphas", "selected_only", "skip"] = "all_alphas",
    clean_profile: Literal["v1_thinking", "v2_greedy_nothink"] = "v1_thinking",
    max_dev_correctness_regression_rate: float = 0.05,
    max_dev_usability_regressions: int = 0,
    max_confirmation_usability_regressions: int = 0,
    max_clean_correctness_regressions: int = 0,
    max_clean_usability_regressions: int = 0,
    max_clean_net_usability_drop: int | None = None,
    min_clean_net_accuracy_gain: float | None = None,
    include_norm_matched_controls: bool = True,
    control_seed: int = 0,
    ngc_image: str | None = None,
    devcontainer_json: str | Path | None = None,
    runtime_label: str | None = None,
    experiment_id: str = "wp07-gsm8k-discovery",
    gpu_target: str = "RTX A3000 (12 GB VRAM, WSL2)",
    gpu_memory_utilization: float | None = 0.80,
    enforce_eager: bool = True,
    cleanup_policy: Literal["prune_controls_immediately", "prune_after_select", "keep_all"] = "prune_controls_immediately",
    max_wall_minutes_per_arm: int = 90,
    max_disk_gib: float = 10.0,
    retention_dir: str = ".runs/wp07/discovery",
) -> DiscoveryBudgetContract:
    """Write a prospective WP05-WP07 discovery budget contract bound to frozen split receipts."""
    if not isinstance(experiment_id, str) or not experiment_id.strip():
        raise ValueError("experiment_id must be a nonempty string")
    if not isinstance(gpu_target, str) or not gpu_target.strip():
        raise ValueError("gpu_target must be a nonempty string")
    if not isinstance(retention_dir, str) or not retention_dir.strip():
        raise ValueError("retention_dir must be a nonempty string")
    if cleanup_policy not in CLEANUP_POLICIES:
        raise ValueError(f"cleanup_policy must be one of {CLEANUP_POLICIES}")
    if type(target_family) is not str or target_family not in DISCOVERY_TARGET_FAMILIES:
        raise ValueError(f"target_family must be one of {DISCOVERY_TARGET_FAMILIES}")
    if type(matrix_score_mode) is not str or matrix_score_mode not in DISCOVERY_MATRIX_SCORES:
        raise ValueError(f"matrix_score_mode must be one of {DISCOVERY_MATRIX_SCORES}")
    if type(column_score_mode) is not str or column_score_mode not in DISCOVERY_COLUMN_SCORES:
        raise ValueError(f"column_score_mode must be one of {DISCOVERY_COLUMN_SCORES}")
    if type(contrastive_mode) is not str or contrastive_mode not in DISCOVERY_CONTRASTIVE_MODES:
        raise ValueError(f"contrastive_mode must be one of {DISCOVERY_CONTRASTIVE_MODES}")
    if type(onset_window) is not int or onset_window < 1:
        raise ValueError("onset_window must be a positive integer")
    if type(exclude_cap_hit_from_clean) is not bool:
        raise ValueError("exclude_cap_hit_from_clean must be a boolean")
    if type(controls_scope) is not str or controls_scope not in DISCOVERY_CONTROLS_SCOPES:
        raise ValueError(f"controls_scope must be one of {DISCOVERY_CONTROLS_SCOPES}")
    if type(clean_profile) is not str or clean_profile not in DISCOVERY_CLEAN_PROFILES:
        raise ValueError(f"clean_profile must be one of {DISCOVERY_CLEAN_PROFILES}")
    if not _is_plain_finite(max_dev_correctness_regression_rate) or not 0.0 <= float(max_dev_correctness_regression_rate) <= 1.0:
        raise ValueError("max_dev_correctness_regression_rate must be finite and in [0.0, 1.0]")
    max_dev_correctness_regression_rate = float(max_dev_correctness_regression_rate)
    if type(max_dev_usability_regressions) is not int or max_dev_usability_regressions < 0:
        raise ValueError("max_dev_usability_regressions must be a nonnegative integer")
    if type(max_confirmation_usability_regressions) is not int or max_confirmation_usability_regressions < 0:
        raise ValueError("max_confirmation_usability_regressions must be a nonnegative integer")
    if type(max_clean_correctness_regressions) is not int or max_clean_correctness_regressions < 0:
        raise ValueError("max_clean_correctness_regressions must be a nonnegative integer")
    if type(max_clean_usability_regressions) is not int or max_clean_usability_regressions < 0:
        raise ValueError("max_clean_usability_regressions must be a nonnegative integer")
    if max_clean_net_usability_drop is not None:
        if type(max_clean_net_usability_drop) is not int or max_clean_net_usability_drop < 0:
            raise ValueError("max_clean_net_usability_drop must be a nonnegative integer")
    if min_clean_net_accuracy_gain is not None:
        if not _is_plain_finite(min_clean_net_accuracy_gain) or not -1.0 <= float(min_clean_net_accuracy_gain) <= 1.0:
            raise ValueError("min_clean_net_accuracy_gain must be finite and in [-1.0, 1.0]")
        min_clean_net_accuracy_gain = float(min_clean_net_accuracy_gain)
    if type(include_norm_matched_controls) is not bool:
        raise ValueError("include_norm_matched_controls must be a boolean")
    if type(top_k_matrices) is not int or top_k_matrices < 1:
        raise ValueError("top_k_matrices must be a positive integer")
    if type(top_k_columns) is not int or top_k_columns < 1:
        raise ValueError("top_k_columns must be a positive integer")
    if type(control_seed) is not int or control_seed < 0:
        raise ValueError("control_seed must be a nonnegative integer")
    if type(max_wall_minutes_per_arm) is not int or not 1 <= max_wall_minutes_per_arm <= 720:
        raise ValueError("max_wall_minutes_per_arm must be an integer in [1, 720]")
    if not _is_plain_finite(max_disk_gib) or float(max_disk_gib) <= 0.0:
        raise ValueError("max_disk_gib must be a finite positive number")
    _validate_vllm_runtime_options(gpu_memory_utilization, enforce_eager)

    if not alphas or len(alphas) > 16:
        raise ValueError("alphas must contain between 1 and 16 floats in (0, 6]")
    if any(not _is_plain_finite(a) or not (0.0 < float(a) <= 6.0) for a in alphas):
        raise ValueError("All candidate alphas must be finite floats in (0, 6]")
    ordered_alphas = tuple(sorted(set(float(a) for a in alphas)))
    if len(ordered_alphas) != len(alphas):
        raise ValueError("Candidate alphas must be unique")

    pinned_image: str | None = None
    cleaned_runtime_label: str | None = None
    if runtime_label is not None:
        if type(runtime_label) is not str or not runtime_label.strip() or len(runtime_label.encode("utf-8")) > 256:
            raise ValueError("runtime_label must be a nonempty UTF-8 string of at most 256 bytes")
        cleaned_runtime_label = runtime_label.strip()
    if ngc_image is not None:
        pinned_image = _validate_ngc_image(ngc_image)
    elif devcontainer_json is not None:
        pinned_image = read_pinned_ngc_image(devcontainer_json)
    elif cleaned_runtime_label is None:
        raise ValueError("Either ngc_image, devcontainer_json, or runtime_label must be provided")

    splits_rec = _read_json_object(train_splits_receipt_path)
    if splits_rec.get("record_type") not in (
        "prepared_gsm8k_train_splits",
        "prepared_deepmath_train_splits",
        "prepared_polaris_train_splits",
        "prepared_bigcodebench_train_splits",
    ):
        raise ValueError(
            "train_splits_receipt_path must point to a prepared_gsm8k_train_splits, "
            "prepared_deepmath_train_splits, prepared_polaris_train_splits, or prepared_bigcodebench_train_splits receipt"
        )
    if splits_rec.get("disjoint_verified") is not True:
        raise ValueError("Train splits receipt must certify disjoint_verified=true")

    clean_rec = _read_json_object(clean_corpus_receipt_path)
    if clean_rec.get("record_type") != "prepared_clean_corpus":
        raise ValueError("clean_corpus_receipt_path must point to a prepared_clean_corpus receipt")

    export_rec = _read_json_object(export_receipt_path)
    if export_rec.get("record_type") not in (
        "mit_gsm8k_export_receipt",
        "mit_deepmath_export_receipt",
        "apache_polaris_export_receipt",
        "apache_bigcodebench_export_receipt",
    ):
        raise ValueError(
            "export_receipt_path must point to a mit_gsm8k_export_receipt, "
            "mit_deepmath_export_receipt, apache_polaris_export_receipt, or apache_bigcodebench_export_receipt"
        )
    if export_rec.get("split") != "train":
        raise ValueError("WP05-WP07 discovery splits must be built from split='train'")
    if export_rec.get("license_id") not in ("MIT", "Apache-2.0"):
        raise ValueError("Export receipt must declare MIT or Apache-2.0 license")

    train_sha = _validate_sha256(export_rec.get("output_jsonl_sha256"), "export.output_jsonl_sha256")
    export_rows = export_rec.get("row_count")
    if type(export_rows) is not int or export_rows < 1:
        raise ValueError("Export receipt must declare a positive integer row_count")
    if splits_rec.get("source_rows_total") != export_rows:
        raise ValueError("Train splits receipt source_rows_total does not match export receipt row_count")

    artifacts = splits_rec.get("artifacts")
    if not isinstance(artifacts, dict):
        raise ValueError("Train splits receipt must contain an 'artifacts' mapping")
    for role in ("diagnostic", "development", "confirmation"):
        if not isinstance(artifacts.get(role), dict):
            raise ValueError(f"Train splits receipt missing '{role}' artifact entry")
    diag_art = artifacts["diagnostic"]
    dev_art = artifacts["development"]
    conf_art = artifacts["confirmation"]
    clean_art = clean_rec.get("artifact")
    if not isinstance(clean_art, dict):
        raise ValueError("Clean corpus receipt must contain an 'artifact' mapping")

    diag_sha = _validate_sha256(diag_art.get("run_sha256"), "diagnostic.run_sha256")
    dev_sha = _validate_sha256(dev_art.get("run_sha256"), "development.run_sha256")
    conf_sha = _validate_sha256(conf_art.get("run_sha256"), "confirmation.run_sha256")
    clean_sha = _validate_sha256(clean_art.get("run_sha256"), "clean.run_sha256")

    diag_n = int(diag_art["item_count"])
    dev_n = int(dev_art["item_count"])
    conf_n = int(conf_art["item_count"])
    clean_n = int(clean_art["item_count"])
    dev_samples_total = int(dev_art["sample_count"])
    if dev_n < 1 or dev_samples_total < dev_n or dev_samples_total % dev_n != 0:
        raise ValueError("Development split artifact has inconsistent item_count/sample_count")
    samples_per_item = dev_samples_total // dev_n
    if conf_n < 16:
        raise ValueError("Confirmation split requires at least 16 problems for calibrated WP07 confirmation")

    effective_include_controls = include_norm_matched_controls and controls_scope != "skip"
    arms_per_alpha = 3 if effective_include_controls else 1
    planned_trial_arms = len(ordered_alphas) * arms_per_alpha
    est_peak_gib = round(planned_trial_arms * _APPROX_CHECKPOINT_GIB, 2)

    contract = DiscoveryBudgetContract(
        experiment_id=experiment_id.strip(),
        ngc_image=pinned_image,
        runtime_label=cleaned_runtime_label,
        gpu_target=gpu_target.strip(),
        gpu_memory_utilization=float(gpu_memory_utilization) if gpu_memory_utilization is not None else None,
        enforce_eager=enforce_eager,
        gsm8k_train_jsonl_sha256=train_sha,
        diagnostic_run_sha256=diag_sha,
        diagnostic_item_count=diag_n,
        development_run_sha256=dev_sha,
        development_item_count=dev_n,
        confirmation_run_sha256=conf_sha,
        confirmation_item_count=conf_n,
        clean_run_sha256=clean_sha,
        clean_item_count=clean_n,
        samples_per_item=samples_per_item,
        alphas=ordered_alphas,
        top_k_matrices=top_k_matrices,
        top_k_columns=top_k_columns,
        target_family=target_family,
        matrix_score_mode=matrix_score_mode,
        column_score_mode=column_score_mode,
        contrastive_mode=contrastive_mode,
        onset_window=onset_window,
        exclude_cap_hit_from_clean=exclude_cap_hit_from_clean,
        controls_scope=controls_scope,
        clean_profile=clean_profile,
        max_dev_correctness_regression_rate=max_dev_correctness_regression_rate,
        max_dev_usability_regressions=max_dev_usability_regressions,
        max_confirmation_usability_regressions=max_confirmation_usability_regressions,
        max_clean_correctness_regressions=max_clean_correctness_regressions,
        max_clean_usability_regressions=max_clean_usability_regressions,
        max_clean_net_usability_drop=max_clean_net_usability_drop,
        min_clean_net_accuracy_gain=min_clean_net_accuracy_gain,
        include_norm_matched_controls=effective_include_controls,
        control_seed=control_seed,
        planned_trial_arms=planned_trial_arms,
        cleanup_policy=cleanup_policy,
        estimated_peak_trial_disk_gib=est_peak_gib,
        max_wall_minutes_per_arm=max_wall_minutes_per_arm,
        max_disk_gib=float(max_disk_gib),
        retention_dir=retention_dir.strip(),
    )
    payload = contract.to_dict()
    payload["contract_sha256"] = contract.sha256
    _write_atomic_bytes(Path(output_path), _canonical_json_bytes(payload))
    return contract


def _read_clean_perplexity_value(
    perplexity_json_path: Path,
    *,
    expected_clean_run_sha256: str | None = None,
) -> float:
    rec = _read_json_object(perplexity_json_path)
    if rec.get("record_type") != "clean_perplexity_receipt":
        raise ValueError(f"Expected clean_perplexity_receipt in {perplexity_json_path}")
    if expected_clean_run_sha256 is not None:
        _validate_sha256(expected_clean_run_sha256, "expected_clean_run_sha256")
        if rec.get("run_sha256") != expected_clean_run_sha256:
            raise ValueError(
                f"Perplexity receipt run_sha256 mismatch in {perplexity_json_path}: "
                f"expected {expected_clean_run_sha256}, got {rec.get('run_sha256')}"
            )
    ppl = rec.get("clean_perplexity")
    if not _is_plain_finite(ppl) or float(ppl) < 1.0:
        raise ValueError(f"Invalid clean_perplexity in {perplexity_json_path}: {ppl!r}")
    return float(ppl)


def assemble_development_candidates(
    *,
    trial_receipt_path: str | Path,
    dev_generations_dir: str | Path,
    output_json_path: str | Path,
    perplexity_dir: str | Path | None = None,
    require_clean_perplexity: bool = False,
    expected_clean_run_sha256: str | None = None,
) -> list[dict[str, Any]]:
    """Build the verified targeted-arm candidate JSON array consumed by select-development."""
    if type(require_clean_perplexity) is not bool:
        raise ValueError("require_clean_perplexity must be a boolean")
    receipt = _read_json_object(trial_receipt_path)
    if receipt.get("record_type") != "trial_candidate_grid_receipt":
        raise ValueError("trial_receipt_path must point to a trial_candidate_grid_receipt")
    if receipt.get("outcome") != "materialized":
        raise ValueError(
            f"Cannot assemble development candidates from non-materialized trial grid (outcome={receipt.get('outcome')!r})"
        )
    if receipt.get("repair_acceptance_validated") is not False:
        raise ValueError("Trial candidate grid receipt must declare repair_acceptance_validated=false")

    dev_dir = Path(dev_generations_dir)
    if dev_dir.is_symlink() or not dev_dir.is_dir():
        raise ValueError(f"dev_generations_dir must be a real directory: {dev_dir}")
    ppl_dir = Path(perplexity_dir) if perplexity_dir is not None else None
    if ppl_dir is not None and (ppl_dir.is_symlink() or not ppl_dir.is_dir()):
        raise ValueError(f"perplexity_dir must be a real directory: {ppl_dir}")

    raw_candidates = receipt.get("candidates")
    if not isinstance(raw_candidates, list) or not raw_candidates:
        raise ValueError("Trial candidate grid receipt contains no candidates")

    targeted_entries = [c for c in raw_candidates if isinstance(c, dict) and c.get("arm") == "targeted"]
    if not targeted_entries:
        raise ValueError("Trial candidate grid receipt contains no targeted arms")

    targeted_entries.sort(key=lambda c: (float(c["alpha"]), str(c["candidate_id"])))
    specs: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for entry in targeted_entries:
        cand_id = entry.get("candidate_id")
        if type(cand_id) is not str or not cand_id.strip():
            raise ValueError("Targeted candidate entry missing candidate_id")
        if cand_id in seen_ids:
            raise ValueError(f"Duplicate targeted candidate_id in trial receipt: {cand_id}")
        seen_ids.add(cand_id)

        alpha = entry.get("alpha")
        if not _is_plain_finite(alpha) or float(alpha) <= 0.0:
            raise ValueError(f"Invalid alpha for candidate {cand_id}: {alpha!r}")
        prop_sha = _validate_sha256(entry.get("proposal_sha256"), f"{cand_id}.proposal_sha256")
        delta_norm = entry.get("stored_delta_frobenius_norm")
        if not _is_plain_finite(delta_norm) or float(delta_norm) <= 0.0:
            raise ValueError(f"Invalid stored_delta_frobenius_norm for candidate {cand_id}")

        graded_path = dev_dir / f"{cand_id}.graded.jsonl"
        if graded_path.is_symlink() or not graded_path.is_file() or graded_path.stat().st_size == 0:
            raise ValueError(f"Missing or empty graded development JSONL for {cand_id}: {graded_path}")

        row: dict[str, Any] = {
            "candidate_id": cand_id,
            "alpha": float(alpha),
            "proposal_sha256": prop_sha,
            "stored_delta_frobenius_norm": float(delta_norm),
            "generations_path": str(graded_path),
        }
        if ppl_dir is not None:
            ppl_path = ppl_dir / f"{cand_id}.perplexity.json"
            if ppl_path.is_file():
                row["clean_perplexity"] = _read_clean_perplexity_value(
                    ppl_path, expected_clean_run_sha256=expected_clean_run_sha256
                )
            elif require_clean_perplexity:
                raise ValueError(f"Missing required clean perplexity receipt for {cand_id}: {ppl_path}")
        elif require_clean_perplexity:
            raise ValueError("require_clean_perplexity=True requires perplexity_dir")
        specs.append(row)

    encoded = (
        json.dumps(specs, indent=2, sort_keys=True, allow_nan=False) + "\n"
    ).encode("utf-8")
    _write_atomic_bytes(Path(output_json_path), encoded)
    return specs


def _repetition_and_cap_rates(records: Sequence[GenerationRecord]) -> tuple[float, float]:
    total = len(records)
    if total == 0:
        return 0.0, 0.0
    rep_hits = 0
    cap_hits = 0
    for rec in records:
        if rec.health is not None:
            if rec.health.cap_hit:
                cap_hits += 1
            if rec.health.repetition is not None and rec.health.repetition.spans:
                rep_hits += 1
        elif rec.finish_reason == "length":
            cap_hits += 1
    return rep_hits / total, cap_hits / total


def _evaluate_arm_against_baseline(
    dev_run: EvaluationRunIdentity,
    baseline_records: tuple[GenerationRecord, ...],
    arm_records: tuple[GenerationRecord, ...],
    *,
    expected_prompt_contexts: dict[str, tuple[tuple[int, ...], bool]] | None,
    limits: BatchLimits,
    candidate_id: str,
    baseline_clean_perplexity: float | None,
    arm_clean_perplexity: float | None,
) -> dict[str, Any]:
    validated_arm = dev_run.validate_generations(
        arm_records,
        candidate_id=candidate_id,
        expected_prompt_contexts=expected_prompt_contexts,
        limits=limits,
    )
    pairs = pair_generation_records(
        baseline_records,
        validated_arm,
        expected_keys=dev_run.expected_keys,
    )
    paired = _summarize_paired_batch(pairs)
    if not paired["quality_complete"]:
        raise ValueError(
            f"Candidate '{candidate_id}' has incomplete or incomparable quality grading against baseline"
        )
    base_rep_rate, base_cap_rate = _repetition_and_cap_rates(baseline_records)
    cand_rep_rate, cand_cap_rate = _repetition_and_cap_rates(validated_arm)

    ppl_ratio: float | None = None
    if baseline_clean_perplexity is not None and arm_clean_perplexity is not None:
        ppl_ratio = arm_clean_perplexity / baseline_clean_perplexity

    return {
        "candidate_id": candidate_id,
        "paired_records": paired["paired_samples"],
        "base_accuracy": paired["baseline_accuracy"],
        "candidate_accuracy": paired["candidate_accuracy"],
        "net_accuracy_gain": paired["net_accuracy_gain"],
        "rescued": paired["rescued"],
        "regressed": paired["regressed"],
        "net_rescued": paired["rescued"] - paired["regressed"],
        "correctness_regression_rate": paired["correctness_regression_rate"],
        "usability_regressions": paired["usable_regressions"],
        "new_tail_degenerations": paired["new_tail_degenerations"],
        "base_literal_repetition_rate": base_rep_rate,
        "candidate_literal_repetition_rate": cand_rep_rate,
        "repetition_rate_delta": cand_rep_rate - base_rep_rate,
        "base_cap_hit_rate": base_cap_rate,
        "candidate_cap_hit_rate": cand_cap_rate,
        "cap_hit_rate_delta": cand_cap_rate - base_cap_rate,
        "clean_perplexity": arm_clean_perplexity,
        "clean_perplexity_ratio": ppl_ratio,
    }


def _render_causal_controls_markdown(report: dict[str, Any]) -> str:
    lines: list[str] = [
        "# WP06/WP07 Norm-Matched Causal Control Specificity Report",
        "",
        f"- **Overall Verdict**: `{report['overall_verdict']}`",
        f"- **Focus Alpha**: `{report['focus_alpha']}` (`{report['focus_candidate_id']}`)",
        f"- **Development Run SHA-256**: `{report['development_run_sha256']}`",
        f"- **Norm Tolerance**: `{report['norm_rel_tol']}`",
        f"- **Repair Acceptance Validated**: `{report['repair_acceptance_validated']}`",
        "",
        "## Per-Alpha Targeted vs. Norm-Matched Controls",
        "",
        "| Alpha | Arm | Candidate ID | Stored ||dW||_F | Norm Rel Err | Acc Delta | Net Rescued | Rep Delta | Cap Delta | PPL Ratio | Verdict |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for grp in report["alpha_groups"]:
        alpha_str = f"{grp['alpha']:.4g}"
        verdict = grp["verdict"]
        for arm_key in ("targeted", "random_direction_control", "random_column_control"):
            arm = grp["arms"].get(arm_key)
            if arm is None:
                lines.append(f"| {alpha_str} | `{arm_key}` | *(missing)* | - | - | - | - | - | - | - | `{verdict}` |")
                continue
            rel_err = arm.get("norm_relative_error")
            rel_str = f"{rel_err:.4f}" if isinstance(rel_err, (int, float)) else "-"
            ppl_r = arm.get("clean_perplexity_ratio")
            ppl_str = f"{ppl_r:.4f}x" if isinstance(ppl_r, (int, float)) else "-"
            lines.append(
                f"| {alpha_str} | `{arm_key}` | `{arm['candidate_id']}` | "
                f"{arm['stored_delta_frobenius_norm']:.4f} | {rel_str} | "
                f"{arm['net_accuracy_gain']:+.4f} | {arm['net_rescued']:+d} | "
                f"{arm['repetition_rate_delta']:+.4f} | {arm['cap_hit_rate_delta']:+.4f} | "
                f"{ppl_str} | `{verdict}` |"
            )
    lines.append("")
    return "\n".join(lines) + "\n"


def compare_causal_controls(
    *,
    dev_run_manifest_path: str | Path,
    expected_dev_run_sha256: str,
    baseline_generations_path: str | Path,
    baseline_candidate_id: str,
    trial_receipt_path: str | Path,
    dev_generations_dir: str | Path,
    output_json_path: str | Path,
    output_md_path: str | Path | None = None,
    expected_prompt_contexts_path: str | Path | None = None,
    expected_prompt_contexts_sha256: str | None = None,
    perplexity_dir: str | Path | None = None,
    baseline_perplexity_path: str | Path | None = None,
    expected_clean_run_sha256: str | None = None,
    selection_artifact_path: str | Path | None = None,
    norm_rel_tol: float = 0.02,
    envelope: Literal["strict", "profile"] = "profile",
) -> dict[str, Any]:
    """Compare evaluated targeted arms against norm-matched random-direction and random-column controls."""
    if not _is_plain_finite(norm_rel_tol) or not (0.0 < float(norm_rel_tol) <= 0.25):
        raise ValueError("norm_rel_tol must be a finite float in (0, 0.25]")
    if envelope not in ("strict", "profile"):
        raise ValueError("envelope must be 'strict' or 'profile'")
    if (expected_prompt_contexts_path is None) != (expected_prompt_contexts_sha256 is None):
        raise ValueError("expected_prompt_contexts_path and expected_prompt_contexts_sha256 must be provided together")

    _validate_sha256(expected_dev_run_sha256, "expected_dev_run_sha256")
    dev_run_text = Path(dev_run_manifest_path).read_text(encoding="utf-8")
    dev_run = EvaluationRunIdentity.from_json(
        dev_run_text,
        expected_sha256=expected_dev_run_sha256,
        max_bytes=64 * 1048576,
    )
    limits = BatchLimits.for_run(dev_run) if envelope == "profile" else BatchLimits.strict_default()

    prompt_contexts: dict[str, tuple[tuple[int, ...], bool]] | None = None
    if expected_prompt_contexts_path is not None and expected_prompt_contexts_sha256 is not None:
        raw_ctx = Path(expected_prompt_contexts_path).read_bytes()
        if hashlib.sha256(raw_ctx).hexdigest() != expected_prompt_contexts_sha256:
            raise ValueError("expected_prompt_contexts_sha256 mismatch")
        parsed_ctx = json.loads(raw_ctx.decode("utf-8"))
        prompt_contexts = {k: (tuple(v[0]), bool(v[1])) for k, v in parsed_ctx.items()}

    raw_base = load_generation_records_jsonl(baseline_generations_path, limits=limits)
    baseline_records = dev_run.validate_generations(
        raw_base,
        candidate_id=baseline_candidate_id,
        expected_prompt_contexts=prompt_contexts,
        limits=limits,
    )

    trial_receipt = _read_json_object(trial_receipt_path)
    if trial_receipt.get("record_type") != "trial_candidate_grid_receipt":
        raise ValueError("trial_receipt_path must point to a trial_candidate_grid_receipt")
    if trial_receipt.get("outcome") != "materialized":
        raise ValueError("Causal control comparison requires a materialized trial_candidate_grid_receipt")

    dev_dir = Path(dev_generations_dir)
    ppl_dir = Path(perplexity_dir) if perplexity_dir is not None else None
    base_ppl: float | None = None
    if baseline_perplexity_path is not None:
        base_ppl = _read_clean_perplexity_value(
            Path(baseline_perplexity_path), expected_clean_run_sha256=expected_clean_run_sha256
        )

    selected_candidate_id: str | None = None
    if selection_artifact_path is not None:
        sel = _read_json_object(selection_artifact_path)
        if sel.get("outcome") == "selected" and isinstance(sel.get("selected_candidate_id"), str):
            selected_candidate_id = sel["selected_candidate_id"]

    # Group trial receipt entries by alpha slug (from targeted_a<slug> / ctrl_dir_a<slug> / ctrl_col_a<slug>)
    # Note: controls have bisected alpha slightly different from targeted alpha, so group by slug suffix!
    grouped_entries: dict[str, dict[str, dict[str, Any]]] = {}
    slug_to_target_alpha: dict[str, float] = {}
    for entry in trial_receipt.get("candidates", []):
        if not isinstance(entry, dict):
            continue
        cand_id = str(entry.get("candidate_id", ""))
        arm = str(entry.get("arm", ""))
        if arm not in ("targeted", "random_direction_control", "random_column_control"):
            continue
        if "_a" in cand_id:
            slug = cand_id.rsplit("_a", 1)[1]
        else:
            slug = f"{float(entry['alpha']):.6g}"
        grouped_entries.setdefault(slug, {})[arm] = entry
        if arm == "targeted":
            slug_to_target_alpha[slug] = float(entry["alpha"])

    if not slug_to_target_alpha:
        raise ValueError("Trial receipt contains no targeted entries to compare against controls")

    alpha_groups: list[dict[str, Any]] = []
    tol = 1e-12
    for slug in sorted(slug_to_target_alpha, key=lambda s: slug_to_target_alpha[s]):
        target_alpha = slug_to_target_alpha[slug]
        arm_map = grouped_entries[slug]
        evaluated_arms: dict[str, dict[str, Any] | None] = {}
        targeted_norm: float | None = None

        for arm_name in ("targeted", "random_direction_control", "random_column_control"):
            meta = arm_map.get(arm_name)
            if meta is None:
                evaluated_arms[arm_name] = None
                continue
            cand_id = str(meta["candidate_id"])
            graded_file = dev_dir / f"{cand_id}.graded.jsonl"
            if not graded_file.is_file():
                evaluated_arms[arm_name] = None
                continue
            arm_recs = load_generation_records_jsonl(graded_file, limits=limits)
            arm_ppl: float | None = None
            if ppl_dir is not None and (ppl_dir / f"{cand_id}.perplexity.json").is_file():
                arm_ppl = _read_clean_perplexity_value(
                    ppl_dir / f"{cand_id}.perplexity.json",
                    expected_clean_run_sha256=expected_clean_run_sha256,
                )
            metrics = _evaluate_arm_against_baseline(
                dev_run,
                baseline_records,
                arm_recs,
                expected_prompt_contexts=prompt_contexts,
                limits=limits,
                candidate_id=cand_id,
                baseline_clean_perplexity=base_ppl,
                arm_clean_perplexity=arm_ppl,
            )
            stored_norm = float(meta["stored_delta_frobenius_norm"])
            metrics["arm"] = arm_name
            metrics["alpha"] = float(meta["alpha"])
            metrics["proposal_sha256"] = meta["proposal_sha256"]
            metrics["stored_delta_frobenius_norm"] = stored_norm
            if arm_name == "targeted":
                targeted_norm = stored_norm
                metrics["norm_relative_error"] = 0.0
                metrics["within_norm_tolerance"] = True
            else:
                ctrl_meta = meta.get("control_metrics") if isinstance(meta.get("control_metrics"), dict) else {}
                rel_err = ctrl_meta.get("total_relative_error")
                if not _is_plain_finite(rel_err):
                    rel_err = (
                        abs(stored_norm - targeted_norm) / targeted_norm
                        if (targeted_norm is not None and targeted_norm > 0.0)
                        else math.inf
                    )
                rel_err_f = float(rel_err)
                metrics["norm_relative_error"] = rel_err_f
                metrics["within_norm_tolerance"] = rel_err_f <= float(norm_rel_tol)
            evaluated_arms[arm_name] = metrics

        t_arm = evaluated_arms.get("targeted")
        d_arm = evaluated_arms.get("random_direction_control")
        c_arm = evaluated_arms.get("random_column_control")

        margins: dict[str, dict[str, float]] = {}
        if t_arm is not None:
            for ctrl_key, ctrl_arm in (("random_direction_control", d_arm), ("random_column_control", c_arm)):
                if ctrl_arm is not None:
                    margins[ctrl_key] = {
                        "accuracy_margin": t_arm["net_accuracy_gain"] - ctrl_arm["net_accuracy_gain"],
                        "net_rescued_margin": float(t_arm["net_rescued"] - ctrl_arm["net_rescued"]),
                        "repetition_reduction_margin": (
                            ctrl_arm["repetition_rate_delta"] - t_arm["repetition_rate_delta"]
                        ),
                    }

        if (
            t_arm is None
            or d_arm is None
            or c_arm is None
            or not d_arm["within_norm_tolerance"]
            or not c_arm["within_norm_tolerance"]
        ):
            verdict = "incomplete_controls"
        else:
            t_gain = t_arm["net_accuracy_gain"]
            d_gain = d_arm["net_accuracy_gain"]
            c_gain = c_arm["net_accuracy_gain"]
            t_reg = t_arm["correctness_regression_rate"]
            if (
                t_gain > tol
                and t_gain > d_gain + tol
                and t_gain > c_gain + tol
                and t_reg <= d_arm["correctness_regression_rate"] + tol
                and t_reg <= c_arm["correctness_regression_rate"] + tol
            ):
                verdict = "targeted_outperforms_controls"
            elif d_gain >= t_gain - tol or c_gain >= t_gain - tol:
                if t_gain <= tol and d_gain <= tol and c_gain <= tol:
                    verdict = "inconclusive_or_no_targeted_gain"
                else:
                    verdict = "control_matched_or_outperformed_targeted"
            else:
                verdict = "inconclusive_or_no_targeted_gain"

        alpha_groups.append({
            "alpha": target_alpha,
            "alpha_slug": slug,
            "verdict": verdict,
            "targeted_minus_control_margins": margins,
            "arms": evaluated_arms,
        })

    # Determine focus alpha (selected candidate if present, else highest targeted net_accuracy_gain)
    focus_group = None
    if selected_candidate_id is not None:
        for grp in alpha_groups:
            t = grp["arms"].get("targeted")
            if t is not None and t["candidate_id"] == selected_candidate_id:
                focus_group = grp
                break
    if focus_group is None:
        evaluated_targets = [g for g in alpha_groups if g["arms"].get("targeted") is not None]
        if evaluated_targets:
            focus_group = max(
                evaluated_targets,
                key=lambda g: (
                    g["arms"]["targeted"]["net_accuracy_gain"],
                    -g["arms"]["targeted"]["correctness_regression_rate"],
                    -g["alpha"],
                ),
            )
        else:
            focus_group = alpha_groups[0]

    focus_target = focus_group["arms"].get("targeted")
    report: dict[str, Any] = {
        "schema_version": 1,
        "record_type": "wp06_causal_control_comparison_report",
        "claim_scope": "wp06_causal_control_specificity_only",
        "repair_acceptance_validated": False,
        "development_run_sha256": dev_run.sha256,
        "baseline_candidate_id": baseline_candidate_id,
        "baseline_clean_perplexity": base_ppl,
        "norm_rel_tol": float(norm_rel_tol),
        "selected_candidate_id": selected_candidate_id,
        "focus_alpha": focus_group["alpha"],
        "focus_candidate_id": focus_target["candidate_id"] if focus_target is not None else None,
        "overall_verdict": focus_group["verdict"],
        "alpha_groups": alpha_groups,
    }
    report["report_sha256"] = _digest_dict(report)
    _write_atomic_bytes(Path(output_json_path), _canonical_json_bytes(report))
    if output_md_path is not None:
        _write_atomic_bytes(
            Path(output_md_path),
            _render_causal_controls_markdown(report).encode("utf-8"),
        )
    return report


def prune_trial_checkpoint(
    trial_dir: str | Path,
    *,
    required_evidence_paths: Sequence[str | Path],
    protected_candidate_ids: Sequence[str] = (),
) -> dict[str, Any]:
    """Safely prune unvalidated trial .safetensors shards after verifying manifest and evidence receipts.

    Fail-closed guarantees:
    - Refuses any directory without a valid unvalidated trial_manifest.json (base checkpoints can never be pruned).
    - Refuses pruning if any required evidence file is missing, symlinked, or empty.
    - Preserves trial_manifest.json and all metadata files; deletes only top-level *.safetensors files.
    """
    tdir = Path(trial_dir)
    if tdir.is_symlink() or not tdir.is_dir():
        raise ValueError(f"trial_dir must be a real non-symlink directory: {tdir}")

    manifest_path = tdir / "trial_manifest.json"
    if manifest_path.is_symlink() or not manifest_path.is_file():
        raise ValueError(
            f"Refusing to prune directory lacking trial_manifest.json (base/non-trial protection): {tdir}"
        )
    manifest = _read_json_object(manifest_path)
    if manifest.get("schema") != TRIAL_CHECKPOINT_SCHEMA_ID:
        raise ValueError(f"Unexpected trial manifest schema in {manifest_path}: {manifest.get('schema')!r}")
    if manifest.get("trial_only_unvalidated") is not True or manifest.get("repair_acceptance_validated") is not False:
        raise ValueError(f"Refusing to prune non-trial or validated checkpoint manifest: {manifest_path}")
    manifest_sha = _validate_manifest_sha256_integrity(manifest)

    candidate_id = str(manifest.get("candidate_id", ""))
    arm = str(manifest.get("arm", ""))
    if candidate_id in set(protected_candidate_ids):
        return {
            "schema_version": 1,
            "record_type": "trial_checkpoint_prune_receipt",
            "status": "skipped_protected",
            "candidate_id": candidate_id,
            "arm": arm,
            "trial_dir": str(tdir),
            "trial_manifest_sha256": manifest_sha,
            "pruned_files": [],
            "reclaimed_bytes": 0,
            "base_checkpoint_untouched": True,
        }

    if not required_evidence_paths:
        raise ValueError("Pruning requires at least one verified evidence receipt path")
    verified_evidence: list[dict[str, Any]] = []
    for ev in required_evidence_paths:
        ev_path = Path(ev)
        if ev_path.is_symlink() or not ev_path.is_file():
            raise ValueError(f"Refusing to prune {candidate_id}: missing required evidence file {ev_path}")
        size_bytes = ev_path.stat().st_size
        if size_bytes <= 0:
            raise ValueError(f"Refusing to prune {candidate_id}: empty required evidence file {ev_path}")
        verified_evidence.append({
            "path": str(ev_path),
            "size_bytes": size_bytes,
            "sha256": _file_sha256(ev_path),
        })

    pruned_receipt_path = tdir / "pruned_receipt.json"
    shards = sorted(p for p in tdir.iterdir() if p.suffix == ".safetensors")
    if not shards and pruned_receipt_path.is_file():
        existing = _read_json_object(pruned_receipt_path)
        existing["status"] = "already_pruned"
        return existing

    pruned_files: list[dict[str, Any]] = []
    reclaimed_bytes = 0
    for shard in shards:
        if shard.is_symlink() or not shard.is_file():
            raise ValueError(f"Refusing to unlink non-regular safetensors entry: {shard}")
        sz = shard.stat().st_size
        shard.unlink()
        reclaimed_bytes += sz
        pruned_files.append({"name": shard.name, "size_bytes": sz})

    receipt: dict[str, Any] = {
        "schema_version": 1,
        "record_type": "trial_checkpoint_prune_receipt",
        "status": "pruned",
        "candidate_id": candidate_id,
        "arm": arm,
        "trial_dir": str(tdir),
        "trial_manifest_sha256": manifest_sha,
        "pruned_files": pruned_files,
        "reclaimed_bytes": reclaimed_bytes,
        "verified_evidence_files": verified_evidence,
        "base_checkpoint_untouched": True,
    }
    receipt["receipt_sha256"] = _digest_dict(receipt)
    _write_atomic_bytes(pruned_receipt_path, _canonical_json_bytes(receipt))
    return receipt


def _render_wp07_summary_markdown(summary: dict[str, Any]) -> str:
    lines: list[str] = [
        "# WP05–WP07 Automatic Discovery, Causal Control & Confirmation Summary",
        "",
        f"- **Overall Outcome**: `{summary['overall_outcome']}`",
        f"- **Experiment ID**: `{summary['experiment_id']}`",
        f"- **Validated Export Enabled**: `{summary['validated_export_enabled']}` (remains disabled until an empirical confirmation gate passes)",
        f"- **Target GPU**: {summary['gpu_target']}",
    ]
    if summary.get("runtime_label"):
        lines.append(f"- **Runtime**: `{summary['runtime_label']}`")
    if summary.get("ngc_image"):
        lines.append(f"- **NGC Image**: `{summary['ngc_image']}`")
    lines.extend([
        "",
        "## Stage Receipts",
        "",
        f"- **Localization**: `{summary['localization_outcome']}`"
        + (
            f" (`{summary['localization_abstention_reason']}`)"
            if summary.get("localization_abstention_reason")
            else f" ({summary['materialized_candidate_count']} trial arms)"
        ),
        f"- **Causal Control Specificity**: `{summary['causal_control_verdict']}`",
        f"- **Development Selection**: `{summary['development_outcome']}`"
        + (
            f" (`{summary['selected_candidate_id']}`, alpha={summary['selected_alpha']})"
            if summary.get("selected_candidate_id")
            else ""
        ),
        f"- **Independent Confirmation**: `{summary['confirmation_outcome']}`",
    ])
    conf_stats = summary.get("confirmation_stats")
    if isinstance(conf_stats, dict):
        lines.extend([
            "",
            "## Confirmation Statistics",
            "",
            f"- **Problems**: {conf_stats.get('problem_count')}",
            f"- **Mean Accuracy Delta**: {conf_stats.get('mean_delta', 0.0):+.4f}",
            f"- **95% Studentized-t CI**: [{conf_stats.get('ci_lower', 0.0):+.4f}, {conf_stats.get('ci_upper', 0.0):+.4f}]",
            f"- **Sign-Flip Permutation p-value**: {conf_stats.get('permutation_p_value', 1.0):.5f}",
            f"- **Clean Preservation Passed**: `{summary.get('clean_preservation_passed')}`",
        ])
    hw = summary["hardware_and_disk"]
    lines.extend([
        "",
        "## Hardware Telemetry & Disk Hygiene",
        "",
        f"- **Telemetry Files Aggregated**: {hw['telemetry_files_count']}",
        f"- **Total GPU Wall Time**: {hw['total_wall_seconds']:.1f} s ({hw['total_wall_seconds'] / 60.0:.2f} min)",
        f"- **Peak Observed GPU VRAM**: {hw['peak_vram_mib'] if hw['peak_vram_mib'] is not None else 'n/a'} MiB",
        f"- **Pruned Trial Arms**: {hw['pruned_arms_count']}",
        f"- **Reclaimed Trial Disk Space**: {hw['reclaimed_bytes'] / (1024 ** 3):.2f} GiB",
        "",
    ])
    return "\n".join(lines) + "\n"


def summarize_wp07_discovery(
    *,
    budget_contract_path: str | Path,
    trial_receipt_path: str | Path,
    output_json_path: str | Path,
    output_md_path: str | Path | None = None,
    admission_receipt_path: str | Path | None = None,
    causal_report_path: str | Path | None = None,
    selection_artifact_path: str | Path | None = None,
    confirmation_report_path: str | Path | None = None,
    telemetry_paths: Sequence[str | Path] = (),
    pruned_receipt_paths: Sequence[str | Path] = (),
) -> dict[str, Any]:
    """Produce a consolidated JSON + Markdown WP05-WP07 research summary without inflating claims."""
    budget = _read_json_object(budget_contract_path)
    if budget.get("record_type") != "wp07_discovery_budget_contract":
        raise ValueError("budget_contract_path must point to a wp07_discovery_budget_contract")
    trial = _read_json_object(trial_receipt_path)
    if trial.get("record_type") != "trial_candidate_grid_receipt":
        raise ValueError("trial_receipt_path must point to a trial_candidate_grid_receipt")

    admitted: bool | None = None
    if admission_receipt_path is not None:
        adm = _read_json_object(admission_receipt_path)
        admitted = bool(adm.get("admitted"))

    loc_outcome = str(trial.get("outcome", "unknown"))
    loc_abstain = trial.get("abstention_reason")
    mat_count = len(trial.get("candidates", [])) if isinstance(trial.get("candidates"), list) else 0

    causal_verdict = "not_run"
    if causal_report_path is not None and Path(causal_report_path).is_file():
        causal = _read_json_object(causal_report_path)
        causal_verdict = str(causal.get("overall_verdict", "unknown"))

    dev_outcome = "not_run"
    selected_candidate_id: str | None = None
    selected_alpha: float | None = None
    sel: dict[str, Any] | None = None
    if selection_artifact_path is not None and Path(selection_artifact_path).is_file():
        sel = _read_json_object(selection_artifact_path)
        dev_outcome = str(sel.get("outcome", "unknown"))
        if (
            budget.get("development_run_sha256") is not None
            and sel.get("development_run_sha256") is not None
            and sel["development_run_sha256"] != budget["development_run_sha256"]
        ):
            raise ValueError("selection_artifact development_run_sha256 does not match budget_contract")
        if dev_outcome == "selected":
            selected_candidate_id = sel.get("selected_candidate_id")
            selected_alpha = sel.get("selected_alpha")

    conf_outcome = "not_run"
    conf_stats: dict[str, Any] | None = None
    clean_pres_passed: bool | None = None
    if confirmation_report_path is not None and Path(confirmation_report_path).is_file():
        conf = _read_json_object(confirmation_report_path)
        if sel is not None:
            if dev_outcome != "selected":
                raise ValueError(
                    f"Refusing to include confirmation_report when development selection outcome is {dev_outcome!r}"
                )
            if (
                sel.get("artifact_sha256") is not None
                and conf.get("selection_artifact_sha256") is not None
                and conf["selection_artifact_sha256"] != sel["artifact_sha256"]
            ):
                raise ValueError("confirmation_report selection_artifact_sha256 does not match selection_artifact")
            if (
                sel.get("selected_candidate_id") is not None
                and conf.get("selected_candidate_id") is not None
                and conf["selected_candidate_id"] != sel["selected_candidate_id"]
            ):
                raise ValueError("confirmation_report selected_candidate_id does not match selection_artifact")
            if (
                sel.get("development_run_sha256") is not None
                and conf.get("development_run_sha256") is not None
                and conf["development_run_sha256"] != sel["development_run_sha256"]
            ):
                raise ValueError("confirmation_report development_run_sha256 does not match selection_artifact")
        for run_key in ("development_run_sha256", "confirmation_run_sha256", "clean_run_sha256"):
            if (
                budget.get(run_key) is not None
                and conf.get(run_key) is not None
                and conf[run_key] != budget[run_key]
            ):
                raise ValueError(f"confirmation_report {run_key} does not match budget_contract")
        conf_outcome = str(conf.get("outcome", "unknown"))
        if isinstance(conf.get("stats"), dict):
            conf_stats = conf["stats"]
        if conf.get("clean_preservation_summary") is not None:
            reasons = conf.get("failure_reasons", [])
            clean_pres_passed = not any(
                isinstance(r, str) and "clean" in r.lower() for r in reasons
            )

    if loc_outcome != "materialized":
        overall = "abstained_at_localization"
    elif dev_outcome == "abstained":
        overall = "abstained_at_development"
    elif dev_outcome in ("no_patch", "insufficient_evidence"):
        overall = f"development_{dev_outcome}"
    elif conf_outcome == "confirmed":
        overall = "confirmation_confirmed_export_still_disabled"
    elif conf_outcome in ("no_patch", "insufficient_evidence", "validation_failed"):
        overall = f"confirmation_{conf_outcome}"
    else:
        overall = "in_progress_awaiting_confirmation"

    total_wall_s = 0.0
    peak_vram_mib: float | None = None
    telem_count = 0
    for tp in telemetry_paths:
        p = Path(tp)
        if not p.is_file():
            continue
        t = _read_json_object(p)
        telem_count += 1
        wall = t.get("elapsed_seconds")
        if not _is_plain_finite(wall):
            wall = t.get("wall_time_seconds")
        if _is_plain_finite(wall) and float(wall) >= 0.0:
            total_wall_s += float(wall)
        vram = t.get("peak_vram_mib")
        if not _is_plain_finite(vram):
            vram_bytes = t.get("peak_vram_bytes")
            if type(vram_bytes) is int and vram_bytes >= 0:
                vram = round(vram_bytes / (1024.0 * 1024.0), 2)
        if _is_plain_finite(vram) and float(vram) >= 0.0:
            vram_f = float(vram)
            peak_vram_mib = vram_f if peak_vram_mib is None else max(peak_vram_mib, vram_f)

    reclaimed_bytes = 0
    pruned_count = 0
    for pp in pruned_receipt_paths:
        p = Path(pp)
        if not p.is_file():
            continue
        pr = _read_json_object(p)
        if pr.get("record_type") == "trial_checkpoint_prune_receipt":
            pruned_count += 1
            rb = pr.get("reclaimed_bytes", 0)
            if type(rb) is int and rb > 0:
                reclaimed_bytes += rb

    summary: dict[str, Any] = {
        "schema_version": 1,
        "record_type": "wp07_discovery_summary",
        "overall_outcome": overall,
        "experiment_id": budget["experiment_id"],
        "gpu_target": budget["gpu_target"],
        "ngc_image": budget.get("ngc_image"),
        "runtime_label": budget.get("runtime_label"),
        "runtime_admitted": admitted,
        "target_family": trial.get("target_family") or budget.get("target_family", "all"),
        "matrix_score_mode": trial.get("matrix_score_mode") or budget.get("matrix_score_mode", "all_pos_sum"),
        "column_score_mode": trial.get("column_score_mode") or budget.get("column_score_mode", "contrastive_delta"),
        "contrastive_mode": trial.get("contrastive_mode") or budget.get("contrastive_mode", "pooled"),
        "onset_window": (
            int(trial["onset_window"])
            if "onset_window" in trial and trial["onset_window"] is not None
            else int(budget.get("onset_window", 512))
        ),
        "exclude_cap_hit_from_clean": (
            bool(trial["exclude_cap_hit_from_clean"])
            if "exclude_cap_hit_from_clean" in trial
            else bool(budget.get("exclude_cap_hit_from_clean", False))
        ),
        "controls_scope": budget.get("controls_scope", "all_alphas"),
        "clean_profile": budget.get("clean_profile", "v1_thinking"),
        "max_dev_correctness_regression_rate": float(budget.get("max_dev_correctness_regression_rate", 0.05)),
        "max_dev_usability_regressions": int(budget.get("max_dev_usability_regressions", 0)),
        "max_confirmation_usability_regressions": int(budget.get("max_confirmation_usability_regressions", 0)),
        "max_clean_correctness_regressions": int(budget.get("max_clean_correctness_regressions", 0)),
        "max_clean_usability_regressions": int(budget.get("max_clean_usability_regressions", 0)),
        "max_clean_net_usability_drop": budget.get("max_clean_net_usability_drop"),
        "min_clean_net_accuracy_gain": budget.get("min_clean_net_accuracy_gain"),
        "localization_outcome": loc_outcome,
        "localization_abstention_reason": loc_abstain,
        "materialized_candidate_count": mat_count,
        "causal_control_verdict": causal_verdict,
        "development_outcome": dev_outcome,
        "selected_candidate_id": selected_candidate_id,
        "selected_alpha": selected_alpha,
        "confirmation_outcome": conf_outcome,
        "confirmation_stats": conf_stats,
        "clean_preservation_passed": clean_pres_passed,
        "validated_export_enabled": False,
        "repair_acceptance_validated": conf_outcome == "confirmed",
        "hardware_and_disk": {
            "telemetry_files_count": telem_count,
            "total_wall_seconds": round(total_wall_s, 3),
            "peak_vram_mib": peak_vram_mib,
            "pruned_arms_count": pruned_count,
            "reclaimed_bytes": reclaimed_bytes,
        },
    }
    summary["summary_sha256"] = _digest_dict(summary)
    _write_atomic_bytes(Path(output_json_path), _canonical_json_bytes(summary))
    if output_md_path is not None:
        _write_atomic_bytes(
            Path(output_md_path),
            _render_wp07_summary_markdown(summary).encode("utf-8"),
        )
    return summary
