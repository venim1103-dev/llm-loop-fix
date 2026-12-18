"""Command-line interface for diagnosing and patching looping language models."""

import argparse
import hashlib
import json
import os
import stat
import sys
import tempfile
import warnings
from dataclasses import asdict
from pathlib import Path
from typing import List

from .cloud import (
    DOCTOR_MODES,
    diagnose_environment,
    format_doctor_report,
    sync_run_checkpoints,
)
from .cvec_export import (
    SUPPORTED_CVEC_COMBINE_MODES,
    export_control_vectors,
    validate_control_vector_export,
)
from .detector import TokenTailSpec, diagnose_generation_batch
from .evaluation import grade_and_observe_batch
from .export import apply_validated_patch, export_validated_repair, validate_wp07_confirmation_report
from .moe import detect_local_checkpoint_eos_token_ids
from .records import (
    BatchLimits,
    EvaluationRunIdentity,
    GenerationRecord,
    SOURCE_CHAT_TEMPLATE_SHA256,
    SOURCE_MODEL_REPO,
    SOURCE_MODEL_REVISION,
    _reject_constant,
    _unique_object,
    load_generation_records_jsonl,
    record_to_json,
)
from .discovery import (
    CLEANUP_POLICIES,
    DISCOVERY_CLEAN_PROFILES,
    DISCOVERY_COLUMN_SCORES,
    DISCOVERY_CONTRASTIVE_MODES,
    DISCOVERY_CONTROLS_SCOPES,
    DISCOVERY_MATRIX_SCORES,
    DISCOVERY_TARGET_FAMILIES,
    assemble_development_candidates,
    compare_causal_controls,
    prune_trial_checkpoint,
    summarize_wp07_discovery,
    write_wp07_budget_contract,
)
from .pilot import (
    BIGCODEBENCH_LIBS_MODES,
    export_apache_bigcodebench_jsonl,
    export_apache_polaris_jsonl,
    export_mit_deepmath_jsonl,
    export_mit_gsm8k_jsonl,
    read_pinned_ngc_image,
    summarize_wp02a_pilot,
    write_wp02a_budget_contract,
)
from .prepare import (
    CLEAN_CORPUS_PROFILES,
    prepare_bigcodebench_train_splits,
    prepare_clean_corpus,
    prepare_deepmath_train_splits,
    prepare_gsm8k_pilot,
    prepare_gsm8k_train_splits,
    prepare_polaris_train_splits,
)
from .quant_audit import DEFAULT_QUANT_FORMATS, audit_checkpoint_quantization_survival
from .quant_eval import (
    QuantSurvivalGateG2Policy,
    admit_llama_server_runtime,
    evaluate_quant_survival_gate_g2,
    measure_llama_server_clean_perplexity,
    run_resumable_llama_server_generation,
)
from .quant_patch import (
    SUPPORTED_GGUF_PROMOTE_MODES,
    apply_functional_patch_to_gguf,
    apply_functional_patch_to_safetensors,
    extract_functional_patch_spec,
)
from .report import build_paired_comparison_report
from .runner import (
    EarlyStopLoopConfig,
    QWEN35_EXPECTED_EOS_TOKEN_IDS,
    QWEN35_EXPECTED_MTP_TENSOR_COUNT,
    QWEN35_EXPECTED_TARGET_DTYPE,
    SUPPORTED_VLLM_KV_CACHE_DTYPES,
    SUPPORTED_VLLM_QUANTIZATIONS,
    admit_ngc_runtime,
    load_local_transformers_model,
    run_resumable_generation,
)
from .selection import (
    CandidateSelectionSpec,
    ConfirmationPolicy,
    DevelopmentSelectionPolicy,
    FrozenSelectionArtifact,
    evaluate_confirmation_gate,
    select_development_candidate,
)
from .staging import stage_hf_model, stage_wp01_checkpoints

_MAX_PROFILE_MANIFEST_BYTES = 64 * 1048576


def _read_record_input(path: str, max_bytes: int) -> str:
    flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(path, flags)
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise ValueError("Recorded input must be a regular non-symlink file")
        stream = os.fdopen(fd, "rb")
    except BaseException:
        os.close(fd)
        raise
    with stream:
        data = stream.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise ValueError("Recorded input exceeds its byte budget")
    return data.decode("utf-8")


def _read_generation_records(path: str, *, limits: BatchLimits | None = None) -> tuple[GenerationRecord, ...]:
    return load_generation_records_jsonl(path, limits=limits)


def _load_prompt_contexts(
    path: str,
    pin: str,
    identity: EvaluationRunIdentity,
    *,
    limits: BatchLimits | None = None,
) -> dict[str, tuple[tuple[int, ...], bool]]:
    if len(pin) != 64 or any(character not in "0123456789abcdef" for character in pin):
        raise ValueError("Expected prompt contexts require a lowercase SHA-256 pin")
    max_bytes = 1048576 if limits is None else limits.max_prompt_context_bytes
    prompt_text = _read_record_input(path, max_bytes)
    if hashlib.sha256(prompt_text.encode("utf-8")).hexdigest() != pin:
        raise ValueError("Expected prompt-context file SHA-256 mismatch")
    mapping = json.loads(prompt_text, object_pairs_hook=_unique_object, parse_constant=_reject_constant)
    if type(mapping) is not dict or len(mapping) != len(identity.dataset.items):
        raise ValueError("Expected prompt contexts require a complete item mapping")
    if any(type(entry) is not list or len(entry) != 2 or type(entry[0]) is not list for entry in mapping.values()):
        raise ValueError("Expected prompt contexts require [token IDs, thinking context] entries")
    contexts = identity.snapshot_prompt_contexts(
        {item_id: (tuple(entry[0]), entry[1]) for item_id, entry in mapping.items()},
        limits=limits,
    )
    if contexts is None:
        raise ValueError("Expected prompt contexts could not be resolved")
    return contexts


def _parse_eos_ids(raw: str) -> tuple[int, ...]:
    parts = [part.strip() for part in raw.split(",") if part.strip()]
    if not parts:
        raise ValueError("Expected at least one integer EOS token ID")
    values = tuple(int(part) for part in parts)
    if any(value < 0 for value in values) or len(set(values)) != len(values):
        raise ValueError("Expected unique nonnegative integer EOS token IDs")
    return values


def _resolve_eos_ids(raw: str, checkpoint_dir: str | None) -> tuple[int, ...]:
    if raw.strip().lower() == "auto":
        if not checkpoint_dir:
            raise ValueError("--expected-eos-token-ids=auto requires a local checkpoint/tokenizer directory")
        return detect_local_checkpoint_eos_token_ids(checkpoint_dir)
    return _parse_eos_ids(raw)


def _write_json_atomic(path: str, text: str) -> None:
    target = Path(path)
    if target.is_symlink():
        raise ValueError(f"Refusing to overwrite symlink output path: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=os.fspath(target.parent),
        prefix=f".{target.name}.",
        suffix=".tmp",
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(text.encode("utf-8"))
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, target)
    except BaseException:
        if tmp_path.exists():
            tmp_path.unlink()
        raise


def _load_run_manifest(
    path: str,
    expected_sha256: str,
    *,
    envelope: str,
) -> tuple[EvaluationRunIdentity, BatchLimits | None]:
    manifest_budget = _MAX_PROFILE_MANIFEST_BYTES if envelope == "profile" else 1048576
    run_text = _read_record_input(path, manifest_budget)
    identity = EvaluationRunIdentity.from_json(
        run_text, expected_sha256=expected_sha256, max_bytes=manifest_budget,
    )
    limits = BatchLimits.for_run(identity) if envelope == "profile" else None
    if limits is not None and len(run_text.encode("utf-8")) > limits.max_run_manifest_bytes:
        raise ValueError("Recorded input exceeds its byte budget")
    return identity, limits


def load_prompts(path: str) -> List[str]:
    """Load prompts from a JSONL or plain-text file."""
    prompts: List[str] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith("{"):
            obj = json.loads(line)
            prompts.append(obj.get("prompt") or obj.get("text") or "")
        else:
            prompts.append(line)
    return [p for p in prompts if p]


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="llm-loop-fix",
        description="Surgical weight-space de-looping for small language models.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    for command, help_text in (
        ("diagnose-records", "Readonly diagnosis of complete pinned recorded evidence"),
        ("compare-records", "Regrade and compare complete pinned source-reproduction math records"),
    ):
        recorded = subparsers.add_parser(command, help=help_text)
        recorded.add_argument("--run-manifest", required=True)
        recorded.add_argument("--expected-run-sha256", required=True)
        recorded.add_argument("--candidate-id", required=True)
        recorded.add_argument("--expected-prompt-contexts", help="Optional independently expected item-to-[token IDs, thinking context] JSON mapping")
        recorded.add_argument("--expected-prompt-contexts-sha256", help="Required exact UTF-8 byte SHA-256 when supplying expected prompt contexts")
        recorded.add_argument(
            "--envelope",
            choices=("strict", "profile"),
            default="strict",
            help="Batch/token/file envelope: strict (fixture defaults) or profile (derived from frozen run for 32K-token cohorts)",
        )
        if command == "diagnose-records":
            recorded.add_argument("--generations", required=True, help="Bounded generation-record JSONL file")
        else:
            recorded.add_argument("--baseline-generations", required=True)
            recorded.add_argument("--candidate-generations", required=True)
            recorded.add_argument("--baseline-candidate-id", required=True)
            recorded.add_argument(
                "--allow-gsm8k-projection-bridge",
                action="store_true",
                help="Allow grading SourceGsm8kProjection (source-mathqa-is-correct) items with pinned math-verify@0.9.0",
            )

    admit = subparsers.add_parser(
        "admit-runtime",
        help="Verify NGC vLLM Qwen3.5 checkpoint MTP tensors, BF16 dtypes, tokenizer framing, and live EOS behavior",
    )
    admit.add_argument("--checkpoint", required=True, help="Local base checkpoint directory or .safetensors file")
    admit.add_argument("--edited-checkpoint", help="Optional WP01 replayed checkpoint path to verify parity")
    admit.add_argument(
        "--expected-eos-token-ids",
        default=",".join(str(token) for token in QWEN35_EXPECTED_EOS_TOKEN_IDS),
        help="Comma-separated expected EOS/stop token IDs (default: 248046,248044)",
    )
    admit.add_argument("--expected-mtp-count", type=int, default=QWEN35_EXPECTED_MTP_TENSOR_COUNT)
    admit.add_argument("--expected-target-dtype", default=QWEN35_EXPECTED_TARGET_DTYPE)
    admit.add_argument("--expected-chat-template-sha256", default=SOURCE_CHAT_TEMPLATE_SHA256)
    admit.add_argument("--allow-unpinned-chat-template", action="store_true")
    admit.add_argument("--probe-max-tokens", type=int, default=16)
    admit.add_argument("--gpu-memory-utilization", type=float, help="Optional vLLM gpu_memory_utilization (0.1..0.98)")
    admit.add_argument("--enforce-eager", action="store_true", help="Disable CUDA graph capture in vLLM for low-VRAM hosts")
    admit.add_argument("--quantization", choices=SUPPORTED_VLLM_QUANTIZATIONS, help="Optional vLLM weight quantization (e.g. fp8 for W8A8 on sm>=8.9 or W8A16 Marlin on sm>=8.0)")
    admit.add_argument("--kv-cache-dtype", choices=SUPPORTED_VLLM_KV_CACHE_DTYPES, default="auto", help="Optional vLLM KV-cache dtype (default: auto; fp8 requires sm>=8.9)")
    admit.add_argument("--tensor-parallel-size", type=int, default=1, help="vLLM tensor parallel degree across GPUs (default: 1; e.g. 2 for dual RTX 3090 NVLink)")
    admit.add_argument("--mtp-speculative-tokens", type=int, default=0, help="Optional native Qwen3.5 MTP speculative tokens (0=disabled, 1..8)")
    admit.add_argument("--output-json", help="Optional atomic JSON output path for the RuntimeAdmissionReceipt")

    gen = subparsers.add_parser(
        "generate-records",
        help="Resumable NGC vLLM generation runner writing fsync-checkpointed GenerationRecord JSONL",
    )
    gen.add_argument("--run-manifest", required=True)
    gen.add_argument("--expected-run-sha256", required=True)
    gen.add_argument("--expected-prompt-contexts", required=True)
    gen.add_argument("--expected-prompt-contexts-sha256", required=True)
    gen.add_argument("--candidate-id", required=True)
    gen.add_argument("--model", required=True, help="Local checkpoint path to load in vLLM")
    gen.add_argument("--backend-version", required=True, help="Pinned vLLM backend version matching the run profile")
    gen.add_argument("--output-jsonl", required=True, help="Append-only resumable GenerationRecord JSONL path")
    gen.add_argument("--telemetry-out", help="Optional atomic JSON telemetry sidecar path")
    gen.add_argument("--chunk-size", type=int, default=8)
    gen.add_argument("--gpu-memory-utilization", type=float, help="Optional vLLM gpu_memory_utilization (0.1..0.98)")
    gen.add_argument("--enforce-eager", action="store_true", help="Disable CUDA graph capture in vLLM for low-VRAM hosts")
    gen.add_argument("--quantization", choices=SUPPORTED_VLLM_QUANTIZATIONS, help="Optional vLLM weight quantization for validated_repair runs (e.g. fp8 for W8A8 on sm>=8.9 or W8A16 Marlin on sm>=8.0; forbidden on source_reproduction)")
    gen.add_argument("--kv-cache-dtype", choices=SUPPORTED_VLLM_KV_CACHE_DTYPES, default="auto", help="Optional vLLM KV-cache dtype (default: auto; fp8 requires sm>=8.9; forbidden on source_reproduction)")
    gen.add_argument("--tensor-parallel-size", type=int, default=1, help="vLLM tensor parallel degree across GPUs (default: 1; e.g. 2 for dual RTX 3090 NVLink)")
    gen.add_argument("--mtp-speculative-tokens", type=int, default=0, help="Optional native Qwen3.5 MTP speculative tokens (0=disabled, 1..8; forbidden on source_reproduction)")
    gen.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
        help="Execution device when the frozen profile uses backend='transformers' (default: auto)",
    )
    gen.add_argument(
        "--early-stop-loop",
        action="store_true",
        help="Abort individual rollouts locked in exact periodic loops (diagnostic/development splits only; refused on confirmation/clean)",
    )
    gen.add_argument("--early-stop-max-period", type=int, default=256)
    gen.add_argument("--early-stop-min-repeats", type=int, default=6)
    gen.add_argument("--early-stop-min-loop-tokens", type=int, default=1024)
    gen.add_argument("--early-stop-tail-window", type=int, default=2048)
    gen.add_argument("--early-stop-check-interval", type=int, default=256)

    prep = subparsers.add_parser(
        "prepare-gsm8k",
        help="Freeze deterministic MIT GSM8K pilot or disjoint train-split manifests and prompt contexts",
    )
    prep.add_argument("--mode", choices=("pilot", "train-splits"), required=True)
    prep.add_argument("--input-jsonl", required=True, help="Local MIT openai/gsm8k JSONL file (main/test or main/train)")
    prep.add_argument("--output-dir", required=True, help="Directory to write pinned run.json, prompts.json, and receipt")
    prep.add_argument("--tokenizer", required=True, help="Local pinned tokenizer directory")
    prep.add_argument("--seed", type=int, default=0)
    prep.add_argument("--samples-per-item", type=int, default=2)
    prep.add_argument("--item-count", type=int, help="Pilot item count (omit for all rows in main/test)")
    prep.add_argument("--diagnostic-count", type=int, default=64)
    prep.add_argument("--development-count", type=int, default=128)
    prep.add_argument("--confirmation-count", type=int, default=128)
    prep.add_argument("--backend", choices=("vllm", "transformers", "llama_server"), default="vllm")
    prep.add_argument("--backend-version", default="0.20.1+7124b12a.nv26.5.50625635")
    prep.add_argument("--dtype", default="bfloat16")
    prep.add_argument("--max-new-tokens", type=int, default=32768)
    prep.add_argument("--max-model-len", type=int, default=34816)
    prep.add_argument(
        "--track",
        choices=("source_reproduction", "validated_repair"),
        default="source_reproduction",
        help="Evaluation track for pilot mode (default: source_reproduction; use validated_repair for exploratory/CPU profiles)",
    )
    prep.add_argument("--model-repo", default=SOURCE_MODEL_REPO, help="HuggingFace model repo ID recorded in frozen run profile")
    prep.add_argument("--model-revision", default=SOURCE_MODEL_REVISION, help="40-char HuggingFace commit SHA recorded in frozen run profile")
    prep.add_argument("--dependency-lock-sha256", default="0" * 64)
    prep.add_argument("--git-commit", default="0" * 40)
    prep.add_argument("--expected-chat-template-sha256", default=SOURCE_CHAT_TEMPLATE_SHA256)
    prep.add_argument("--allow-unpinned-chat-template", action="store_true")
    prep.add_argument(
        "--expected-eos-token-ids",
        default=",".join(str(token) for token in QWEN35_EXPECTED_EOS_TOKEN_IDS),
        help="Comma-separated expected EOS token IDs or 'auto' to detect from --tokenizer",
    )
    prep.add_argument("--quarantined-prompt-sha256", action="append", default=[])
    prep.add_argument("--quarantined-normalized-prompt-sha256", action="append", default=[])
    prep.add_argument(
        "--exclude-run-manifest",
        action="append",
        default=[],
        help="Prior run.json manifest whose items must be excluded when building fresh train splits (repeatable)",
    )
    prep.add_argument(
        "--exclude-item-id",
        action="append",
        default=[],
        help="Explicit item_id to exclude when building fresh train splits (repeatable)",
    )

    exp_gsm = subparsers.add_parser(
        "export-gsm8k",
        help="Export and SHA-256-verify canonical MIT GSM8K JSONL without mutating dependency locks",
    )
    exp_gsm.add_argument("--output-jsonl", required=True, help="Output canonical MIT GSM8K JSONL path")
    exp_gsm.add_argument("--split", choices=("test", "train"), default="test")
    exp_gsm.add_argument("--local-source", help="Optional pre-downloaded local .jsonl or .parquet path")
    exp_gsm.add_argument(
        "--source-mode",
        choices=("auto", "hf_parquet", "github_jsonl"),
        default="auto",
        help="Remote source mode when --local-source is omitted",
    )
    exp_gsm.add_argument("--expected-row-count", type=int, help="Override expected row count (default 1319 test / 7473 train)")
    exp_gsm.add_argument("--expected-source-sha256", help="Optional exact lowercase SHA-256 of the raw source payload")
    exp_gsm.add_argument("--expected-output-sha256", help="Optional exact lowercase SHA-256 of the canonical output JSONL")
    exp_gsm.add_argument("--receipt-out", help="Optional output path for the export provenance receipt JSON")

    exp_dm = subparsers.add_parser(
        "export-deepmath",
        help="Export and SHA-256-verify canonical MIT DeepMath-103K JSONL filtered by difficulty band",
    )
    exp_dm.add_argument("--output-jsonl", required=True, help="Output canonical MIT DeepMath-103K JSONL path")
    exp_dm.add_argument("--local-source", help="Optional pre-downloaded local .jsonl or .parquet path")
    exp_dm.add_argument("--shard-count", type=int, default=1, help="Number of HF parquet shards (1..10, ~10.3k rows/shard)")
    exp_dm.add_argument("--min-difficulty", type=float, default=5.0, help="Minimum DeepMath difficulty score (1.0..10.0; default 5.0)")
    exp_dm.add_argument("--max-difficulty", type=float, default=9.5, help="Maximum DeepMath difficulty score (1.0..10.0; default 9.5)")
    exp_dm.add_argument("--receipt-out", help="Optional output path for the export provenance receipt JSON")

    prep_dm = subparsers.add_parser(
        "prepare-deepmath",
        help="Freeze deterministic disjoint MIT DeepMath-103K train-split manifests and prompt contexts",
    )
    prep_dm.add_argument("--input-jsonl", required=True, help="Path to local MIT DeepMath-103K JSONL file")
    prep_dm.add_argument("--output-dir", required=True, help="Directory to write pinned run.json, prompts.json, and splits_receipt.json")
    prep_dm.add_argument("--tokenizer", required=True, help="Path to local HuggingFace tokenizer/checkpoint directory")
    prep_dm.add_argument("--diagnostic-count", type=int, default=32)
    prep_dm.add_argument("--development-count", type=int, default=16)
    prep_dm.add_argument("--confirmation-count", type=int, default=32)
    prep_dm.add_argument("--samples-per-item", type=int, default=2)
    prep_dm.add_argument("--seed", type=int, default=0)
    prep_dm.add_argument("--min-difficulty", type=float, help="Optional minimum difficulty filter")
    prep_dm.add_argument("--max-difficulty", type=float, help="Optional maximum difficulty filter")
    prep_dm.add_argument("--backend", choices=("vllm", "transformers", "llama_server"), default="vllm")
    prep_dm.add_argument("--backend-version", default="0.20.1+7124b12a.nv26.5.50625635")
    prep_dm.add_argument("--dtype", default="bfloat16")
    prep_dm.add_argument("--max-new-tokens", type=int, default=32768)
    prep_dm.add_argument("--max-model-len", type=int, default=34816)
    prep_dm.add_argument("--model-repo", default=SOURCE_MODEL_REPO)
    prep_dm.add_argument("--model-revision", default=SOURCE_MODEL_REVISION)
    prep_dm.add_argument("--dependency-lock-sha256", default="0" * 64)
    prep_dm.add_argument("--git-commit", default="0" * 40)
    prep_dm.add_argument("--expected-chat-template-sha256", default=SOURCE_CHAT_TEMPLATE_SHA256)
    prep_dm.add_argument("--allow-unpinned-chat-template", action="store_true")
    prep_dm.add_argument(
        "--expected-eos-token-ids",
        default="auto",
        help="Comma-separated expected EOS token IDs or 'auto' to detect from --tokenizer",
    )
    prep_dm.add_argument("--quarantined-prompt-sha256", action="append", default=[])
    prep_dm.add_argument("--quarantined-normalized-prompt-sha256", action="append", default=[])
    prep_dm.add_argument("--exclude-run-manifest", action="append", default=[])
    prep_dm.add_argument("--exclude-item-id", action="append", default=[])

    exp_pol = subparsers.add_parser(
        "export-polaris",
        help="Export and SHA-256-verify canonical Apache-2.0 Polaris-Dataset-53K JSONL filtered by pass-rate tier",
    )
    exp_pol.add_argument("--output-jsonl", required=True, help="Output canonical Apache-2.0 Polaris JSONL path")
    exp_pol.add_argument("--local-source", help="Optional pre-downloaded local .jsonl path")
    exp_pol.add_argument("--min-pass-rate", type=int, default=0, help="Minimum pass-rate numerator (0..7 for 0/8..7/8; default 0)")
    exp_pol.add_argument("--max-pass-rate", type=int, default=0, help="Maximum pass-rate numerator (0..7 for 0/8..7/8; default 0 = hardest 0/8 tier)")
    exp_pol.add_argument("--receipt-out", help="Optional output path for the export provenance receipt JSON")

    prep_pol = subparsers.add_parser(
        "prepare-polaris",
        help="Freeze deterministic disjoint Apache-2.0 Polaris-Dataset-53K train-split manifests and prompt contexts",
    )
    prep_pol.add_argument("--input-jsonl", required=True, help="Path to local Apache-2.0 Polaris-Dataset-53K JSONL file")
    prep_pol.add_argument("--output-dir", required=True, help="Directory to write pinned run.json, prompts.json, and splits_receipt.json")
    prep_pol.add_argument("--tokenizer", required=True, help="Path to local HuggingFace tokenizer/checkpoint directory")
    prep_pol.add_argument("--diagnostic-count", type=int, default=32)
    prep_pol.add_argument("--development-count", type=int, default=16)
    prep_pol.add_argument("--confirmation-count", type=int, default=32)
    prep_pol.add_argument("--samples-per-item", type=int, default=2)
    prep_pol.add_argument("--seed", type=int, default=0)
    prep_pol.add_argument("--min-pass-rate", type=int, help="Optional minimum pass-rate numerator filter (0..7)")
    prep_pol.add_argument("--max-pass-rate", type=int, help="Optional maximum pass-rate numerator filter (0..7)")
    prep_pol.add_argument("--backend", choices=("vllm", "transformers", "llama_server"), default="vllm")
    prep_pol.add_argument("--backend-version", default="0.20.1+7124b12a.nv26.5.50625635")
    prep_pol.add_argument("--dtype", default="bfloat16")
    prep_pol.add_argument("--max-new-tokens", type=int, default=32768)
    prep_pol.add_argument("--max-model-len", type=int, default=34816)
    prep_pol.add_argument("--model-repo", default=SOURCE_MODEL_REPO)
    prep_pol.add_argument("--model-revision", default=SOURCE_MODEL_REVISION)
    prep_pol.add_argument("--dependency-lock-sha256", default="0" * 64)
    prep_pol.add_argument("--git-commit", default="0" * 40)
    prep_pol.add_argument("--expected-chat-template-sha256", default=SOURCE_CHAT_TEMPLATE_SHA256)
    prep_pol.add_argument("--allow-unpinned-chat-template", action="store_true")
    prep_pol.add_argument(
        "--expected-eos-token-ids",
        default="auto",
        help="Comma-separated expected EOS token IDs or 'auto' to detect from --tokenizer",
    )
    prep_pol.add_argument("--quarantined-prompt-sha256", action="append", default=[])
    prep_pol.add_argument("--quarantined-normalized-prompt-sha256", action="append", default=[])
    prep_pol.add_argument("--exclude-run-manifest", action="append", default=[])
    prep_pol.add_argument("--exclude-item-id", action="append", default=[])

    exp_bcb = subparsers.add_parser(
        "export-bigcodebench",
        help="Export and SHA-256-verify canonical Apache-2.0 BigCodeBench v0.1.4 Python coding JSONL",
    )
    exp_bcb.add_argument("--output-jsonl", required=True, help="Output canonical Apache-2.0 BigCodeBench JSONL path")
    exp_bcb.add_argument("--local-source", help="Optional pre-downloaded local .parquet or .jsonl path")
    exp_bcb.add_argument(
        "--libs-mode",
        choices=BIGCODEBENCH_LIBS_MODES,
        default="available",
        help="Library filter: available (installed in active Python; default), stdlib, or all",
    )
    exp_bcb.add_argument("--receipt-out", help="Optional output path for the export provenance receipt JSON")

    prep_bcb = subparsers.add_parser(
        "prepare-bigcodebench",
        help="Freeze deterministic disjoint Apache-2.0 BigCodeBench Python coding train-split manifests and prompt contexts",
    )
    prep_bcb.add_argument("--input-jsonl", required=True, help="Path to local canonical BigCodeBench JSONL file")
    prep_bcb.add_argument("--output-dir", required=True, help="Directory to write pinned run.json, prompts.json, and splits_receipt.json")
    prep_bcb.add_argument("--tokenizer", required=True, help="Path to local HuggingFace tokenizer/checkpoint directory")
    prep_bcb.add_argument("--diagnostic-count", type=int, default=32)
    prep_bcb.add_argument("--development-count", type=int, default=16)
    prep_bcb.add_argument("--confirmation-count", type=int, default=32)
    prep_bcb.add_argument("--samples-per-item", type=int, default=2)
    prep_bcb.add_argument("--seed", type=int, default=0)
    prep_bcb.add_argument("--libs-mode", choices=BIGCODEBENCH_LIBS_MODES, default="available")
    prep_bcb.add_argument(
        "--context-target-tokens",
        type=int,
        default=0,
        help="Optional agentic long-context prompt target tokens (0=short coding_python_v1; 1024..220000=agentic multi-file coding transcript)",
    )
    prep_bcb.add_argument(
        "--temperature",
        type=float,
        default=0.6,
        help="Sampling temperature for BigCodeBench profile (0.0=greedy, default 0.6)",
    )
    prep_bcb.add_argument("--no-thinking", action="store_true", help="Disable thinking tags for non-thinking custom models")
    prep_bcb.add_argument("--backend", choices=("vllm", "transformers", "llama_server"), default="vllm")
    prep_bcb.add_argument("--backend-version", default="0.20.1+7124b12a.nv26.5.50625635")
    prep_bcb.add_argument("--dtype", default="bfloat16")
    prep_bcb.add_argument("--max-new-tokens", type=int, default=32768)
    prep_bcb.add_argument("--max-model-len", type=int, default=34816)
    prep_bcb.add_argument("--model-repo", default=SOURCE_MODEL_REPO)
    prep_bcb.add_argument("--model-revision", default=SOURCE_MODEL_REVISION)
    prep_bcb.add_argument("--dependency-lock-sha256", default="0" * 64)
    prep_bcb.add_argument("--git-commit", default="0" * 40)
    prep_bcb.add_argument("--expected-chat-template-sha256", default=SOURCE_CHAT_TEMPLATE_SHA256)
    prep_bcb.add_argument("--allow-unpinned-chat-template", action="store_true")
    prep_bcb.add_argument(
        "--expected-eos-token-ids",
        default="auto",
        help="Comma-separated expected EOS token IDs or 'auto' to detect from --tokenizer",
    )
    prep_bcb.add_argument("--quarantined-prompt-sha256", action="append", default=[])
    prep_bcb.add_argument("--quarantined-normalized-prompt-sha256", action="append", default=[])
    prep_bcb.add_argument("--exclude-run-manifest", action="append", default=[])
    prep_bcb.add_argument("--exclude-item-id", action="append", default=[])

    bud = subparsers.add_parser(
        "write-pilot-budget",
        help="Write a prospective WP02a pilot budget contract wired directly from pilot and export receipts",
    )
    bud.add_argument("--pilot-receipt", required=True, help="Prepared pilot_receipt.json from prepare-gsm8k --mode pilot")
    bud.add_argument("--export-receipt", required=True, help="MIT GSM8K export receipt JSON from export-gsm8k")
    bud.add_argument("--output-json", required=True, help="Output path for wp02a_budget_contract.json")
    bud.add_argument("--ngc-image", help="Explicit digest-pinned nvcr.io/nvidia/vllm@sha256:... image reference")
    bud.add_argument(
        "--devcontainer-json",
        default=".devcontainer/gpu-ngc-podman/devcontainer.json",
        help="Devcontainer JSON to read the pinned NGC image from when --ngc-image and --runtime-label are omitted",
    )
    bud.add_argument(
        "--runtime-label",
        help="Explicit container-free runtime label (e.g. native:strict-bf16:vllm:0.20.1) when not using an NGC container",
    )
    bud.add_argument("--max-wall-minutes-per-arm", type=int, default=90)
    bud.add_argument("--max-disk-gib", type=float, default=2.0)
    bud.add_argument("--gpu-memory-utilization", type=float, default=0.80)
    bud.add_argument("--no-enforce-eager", action="store_true")
    bud.add_argument("--retention-dir", default=".runs/wp02a")
    bud.add_argument("--experiment-id")

    summ = subparsers.add_parser(
        "summarize-pilot",
        help="Verify all WP02a pilot receipts and emit consolidated behavioral + RTX A3000 feasibility summary",
    )
    summ.add_argument("--pilot-receipt", required=True)
    summ.add_argument("--budget-contract", required=True)
    summ.add_argument("--admission-receipt", required=True)
    summ.add_argument("--base-telemetry", required=True)
    summ.add_argument("--candidate-telemetry", required=True)
    summ.add_argument("--comparison-report", required=True)
    summ.add_argument("--output-json", required=True)
    summ.add_argument("--output-md", help="Optional human-readable Markdown summary output path")
    summ.add_argument("--base-graded-summary", help="Optional graded summary JSON for baseline arm")
    summ.add_argument("--candidate-graded-summary", help="Optional graded summary JSON for candidate arm")
    summ.add_argument("--full-benchmark-items", type=int, default=1319)

    clean_prep = subparsers.add_parser(
        "prepare-clean-corpus",
        help="Freeze a deterministic MIT/custom clean_reference corpus for WP07 preservation checks",
    )
    clean_prep.add_argument("--output-dir", required=True, help="Directory to write pinned run.json, prompts.json, and receipt")
    clean_prep.add_argument("--builtin-mit-corpus", action="store_true", help="Use the built-in 32-item MIT clean preservation corpus")
    clean_prep.add_argument("--input-jsonl", help="Custom local MIT/CC0 clean corpus JSONL file")
    clean_prep.add_argument("--source-name", help="Source identifier required when using --input-jsonl")
    clean_prep.add_argument("--source-revision", help="Optional 40-char lowercase hex revision for --input-jsonl")
    clean_prep.add_argument("--license-id", default="MIT")
    clean_prep.add_argument("--tokenizer", required=True, help="Local pinned tokenizer directory")
    clean_prep.add_argument("--model-repo", default=SOURCE_MODEL_REPO, help="HuggingFace model repo ID recorded in frozen run profile")
    clean_prep.add_argument("--model-revision", default=SOURCE_MODEL_REVISION, help="40-char HuggingFace commit SHA recorded in frozen run profile")
    clean_prep.add_argument("--item-count", type=int, help="Optional subset count (omit for all items)")
    clean_prep.add_argument("--seed", type=int, default=0)
    clean_prep.add_argument("--samples-per-item", type=int, default=1)
    clean_prep.add_argument("--backend", choices=("vllm", "transformers", "llama_server"), default="vllm")
    clean_prep.add_argument("--backend-version", default="0.20.1+7124b12a.nv26.5.50625635")
    clean_prep.add_argument("--dtype", default="bfloat16")
    clean_prep.add_argument("--max-new-tokens", type=int, default=32768)
    clean_prep.add_argument("--max-model-len", type=int, default=34816)
    clean_prep.add_argument(
        "--clean-profile",
        choices=CLEAN_CORPUS_PROFILES,
        default="v1_thinking",
        help="Clean-preservation decoding profile: v1_thinking (default) or v2_greedy_nothink (deterministic non-thinking greedy)",
    )
    clean_prep.add_argument("--dependency-lock-sha256", default="0" * 64)
    clean_prep.add_argument("--git-commit", default="0" * 40)
    clean_prep.add_argument("--expected-chat-template-sha256", default=SOURCE_CHAT_TEMPLATE_SHA256)
    clean_prep.add_argument("--allow-unpinned-chat-template", action="store_true")
    clean_prep.add_argument(
        "--expected-eos-token-ids",
        default=",".join(str(token) for token in QWEN35_EXPECTED_EOS_TOKEN_IDS),
        help="Comma-separated expected EOS token IDs or 'auto' to detect from --tokenizer",
    )
    clean_prep.add_argument("--quarantined-run-manifest", action="append", default=[])
    clean_prep.add_argument("--quarantined-prompt-sha256", action="append", default=[])
    clean_prep.add_argument("--quarantined-normalized-prompt-sha256", action="append", default=[])

    grade = subparsers.add_parser(
        "grade-records",
        help="Attach health observations and pinned math-verify@0.9.0 grading to raw NGC GenerationRecord JSONL",
    )
    grade.add_argument("--run-manifest", required=True)
    grade.add_argument("--expected-run-sha256", required=True)
    grade.add_argument("--candidate-id", required=True)
    grade.add_argument("--generations", required=True, help="Raw GenerationRecord JSONL from generate-records")
    grade.add_argument("--output-jsonl", required=True, help="Atomic output path for graded + health-observed JSONL")
    grade.add_argument("--expected-prompt-contexts")
    grade.add_argument("--expected-prompt-contexts-sha256")
    grade.add_argument("--envelope", choices=("strict", "profile"), default="profile")
    grade.add_argument("--allow-gsm8k-projection-bridge", action="store_true")
    grade.add_argument(
        "--whitespace-token-ids",
        help="Optional comma-separated whitespace token IDs to attach complete TokenTailSpec health observations",
    )
    grade.add_argument("--tail-min-run-tokens", type=int, default=16)
    grade.add_argument("--no-repetition-scan", action="store_true")
    grade.add_argument("--reobserve-health", action="store_true")
    grade.add_argument("--summary-out", help="Optional atomic JSON output path for the grading summary receipt")

    ppl = subparsers.add_parser(
        "measure-perplexity",
        help="Measure deterministic clean-reference perplexity on a frozen clean_reference bundle (stored dtype)",
    )
    ppl.add_argument("--run-manifest", required=True)
    ppl.add_argument("--expected-run-sha256", required=True)
    ppl.add_argument("--expected-prompt-contexts", required=True)
    ppl.add_argument("--expected-prompt-contexts-sha256", required=True)
    ppl.add_argument("--model", required=True, help="Local checkpoint directory (loaded with trust_remote_code=False, torch_dtype=auto)")
    ppl.add_argument("--envelope", choices=("strict", "profile"), default="profile")
    ppl.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    ppl.add_argument(
        "--device-map",
        help="Optional HuggingFace device_map (e.g. 'auto' for multi-GPU / CPU-offloaded 35B+ MoE checkpoints)",
    )
    ppl.add_argument("--output-json", help="Optional atomic JSON output path for the CleanPerplexityReceipt")

    loc_cand = subparsers.add_parser(
        "localize-candidates",
        help="Localize on diagnostic records and materialize unvalidated trial checkpoints + norm-matched controls for NGC",
    )
    loc_cand.add_argument("--diagnostic-run-manifest", required=True)
    loc_cand.add_argument("--expected-diagnostic-run-sha256", required=True)
    loc_cand.add_argument("--diagnostic-generations", required=True)
    loc_cand.add_argument("--diagnostic-candidate-id", default="base")
    loc_cand.add_argument("--expected-prompt-contexts", required=True)
    loc_cand.add_argument("--expected-prompt-contexts-sha256", required=True)
    loc_cand.add_argument("--model", required=True, help="Local base checkpoint directory (immutable)")
    loc_cand.add_argument("--output-dir", required=True, help="Output directory for unvalidated trial checkpoints and receipt")
    loc_cand.add_argument("--alphas", required=True, help="Comma-separated positive alpha grid, e.g. 1.0,2.0,3.0")
    loc_cand.add_argument("--top-k-matrices", type=int, default=2)
    loc_cand.add_argument("--top-k-columns", type=int, default=64)
    loc_cand.add_argument("--min-positive-columns", type=int)
    loc_cand.add_argument(
        "--column-block-size",
        type=int,
        default=None,
        help="Optional quantization block width (e.g. 32 for Q4_0/Q8_0, 128 for INT4_G128, 256 for Q4_K superblocks) for aligned column selection",
    )
    loc_cand.add_argument(
        "--target-family",
        choices=DISCOVERY_TARGET_FAMILIES,
        default="all",
        help="Residual-writer matrix family filter (all, mlp_only, attn_only, shared_mlp_only, routed_experts_only, or all_with_experts; default: all)",
    )
    loc_cand.add_argument(
        "--matrix-score",
        choices=DISCOVERY_MATRIX_SCORES,
        default="all_pos_sum",
        help="Matrix ranking score: all_pos_sum (default) or top_k_sum (sum over edited top-K columns)",
    )
    loc_cand.add_argument(
        "--column-score",
        choices=DISCOVERY_COLUMN_SCORES,
        default="contrastive_delta",
        help="Column attribution rule: contrastive_delta (default) or loop_excess (s_j*m_loop - |s_j*m_clean|)",
    )
    loc_cand.add_argument(
        "--contrastive-mode",
        choices=DISCOVERY_CONTRASTIVE_MODES,
        default="pooled",
        help="Contrastive probing mode: pooled (default) or paired_onset (within-trajectory pre/post onset window)",
    )
    loc_cand.add_argument(
        "--onset-window",
        type=int,
        default=512,
        help="Maximum matched pre/post-onset token window when --contrastive-mode paired_onset (default: 512)",
    )
    loc_cand.add_argument(
        "--exclude-cap-hit-clean",
        action="store_true",
        help="Exclude finish_reason=length non-exact cap-hits and post-span cap tails from clean activations",
    )
    loc_cand.add_argument("--no-norm-matched-controls", action="store_true")
    loc_cand.add_argument("--control-seed", type=int, default=0)
    loc_cand.add_argument("--position-convention", choices=("observed_token", "predictive_next_token"), default="observed_token")
    loc_cand.add_argument("--no-post-recovery-clean", action="store_true")
    loc_cand.add_argument("--balance-by", choices=("item", "sample"), default="item")
    loc_cand.add_argument("--envelope", choices=("strict", "profile"), default="profile")
    loc_cand.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    loc_cand.add_argument(
        "--device-map",
        help="Optional HuggingFace device_map (e.g. 'auto' for multi-GPU / CPU-offloaded 35B+ MoE checkpoints)",
    )
    loc_cand.add_argument(
        "--probe-chunk-size",
        type=int,
        default=0,
        help="Optional KV-cached prefill chunk size in tokens for 64K-200K long-context activation probing (0=auto: 4096 when seq_len > 36864)",
    )
    loc_cand.add_argument("--dev-generations-dir", default=".runs/wp07/dev")
    loc_cand.add_argument(
        "--rematerialize-missing-shards",
        action="store_true",
        help="Allow rebuilding missing .safetensors shards in existing trial dirs after verifying trial_manifest.json",
    )

    sel = subparsers.add_parser(
        "select-development",
        help="Deterministic WP07 development selection over pinned baseline and candidate JSONLs",
    )
    sel.add_argument("--run-manifest", required=True)
    sel.add_argument("--expected-run-sha256", required=True)
    sel.add_argument("--baseline-candidate-id", required=True)
    sel.add_argument("--baseline-generations", required=True)
    sel.add_argument(
        "--candidates-json",
        required=True,
        help="JSON list of {candidate_id, alpha, generations_path, proposal_sha256?, stored_delta_frobenius_norm?, clean_perplexity?}",
    )
    sel.add_argument("--expected-prompt-contexts")
    sel.add_argument("--expected-prompt-contexts-sha256")
    sel.add_argument("--envelope", choices=("strict", "profile"), default="strict")
    sel.add_argument("--baseline-clean-perplexity", type=float)
    sel.add_argument("--min-net-accuracy-gain", type=float, default=0.0)
    sel.add_argument("--max-correctness-regression-rate", type=float, default=0.05)
    sel.add_argument("--max-usability-regressions", type=int, default=0)
    sel.add_argument("--max-new-tail-degenerations", type=int, default=0)
    sel.add_argument("--allow-unavailable-tail-health", action="store_true")
    sel.add_argument("--require-clean-perplexity", action="store_true")
    sel.add_argument("--max-clean-perplexity-ratio", type=float, default=1.25)
    sel.add_argument("--output-json", help="Optional atomic output path for the FrozenSelectionArtifact JSON")

    conf = subparsers.add_parser(
        "confirm-repair",
        help="Calibrated WP07 problem-clustered confirmation and clean-preservation gate (export remains disabled)",
    )
    conf.add_argument("--selection-artifact", required=True)
    conf.add_argument("--expected-selection-sha256", required=True)
    conf.add_argument("--development-run-manifest", required=True)
    conf.add_argument("--expected-development-run-sha256", required=True)
    conf.add_argument("--confirmation-run-manifest", required=True)
    conf.add_argument("--expected-confirmation-run-sha256", required=True)
    conf.add_argument("--confirmation-baseline-generations", required=True)
    conf.add_argument("--confirmation-candidate-generations", required=True)
    conf.add_argument("--confirmation-prompt-contexts")
    conf.add_argument("--confirmation-prompt-contexts-sha256")
    conf.add_argument("--clean-run-manifest")
    conf.add_argument("--expected-clean-run-sha256")
    conf.add_argument("--clean-baseline-generations")
    conf.add_argument("--clean-candidate-generations")
    conf.add_argument("--clean-prompt-contexts")
    conf.add_argument("--clean-prompt-contexts-sha256")
    conf.add_argument("--baseline-clean-perplexity", type=float)
    conf.add_argument("--candidate-clean-perplexity", type=float)
    conf.add_argument("--envelope", choices=("strict", "profile"), default="strict")
    conf.add_argument("--min-problems", type=int, default=32)
    conf.add_argument("--min-ci-lower-bound", type=float, default=0.0)
    conf.add_argument("--permutation-replicates", type=int, default=4096)
    conf.add_argument("--permutation-seed", type=int, default=0)
    conf.add_argument("--max-permutation-p-value", type=float, default=0.025)
    conf.add_argument("--max-confirmation-usability-regressions", type=int, default=0)
    conf.add_argument("--max-confirmation-new-tail-degenerations", type=int, default=0)
    conf.add_argument("--max-clean-correctness-regressions", type=int, default=0)
    conf.add_argument("--max-clean-usability-regressions", type=int, default=0)
    conf.add_argument("--max-clean-net-usability-drop", type=int, default=None)
    conf.add_argument("--min-clean-net-accuracy-gain", type=float, default=None)
    conf.add_argument("--allow-unavailable-tail-health", action="store_true")
    conf.add_argument("--no-require-clean-preservation", action="store_true")
    conf.add_argument("--require-clean-perplexity", action="store_true")
    conf.add_argument("--max-clean-perplexity-ratio", type=float, default=1.25)
    conf.add_argument("--output-json", help="Optional atomic output path for the ConfirmationReport JSON")

    disc_budget = subparsers.add_parser(
        "write-discovery-budget",
        help="Write a prospective WP05-WP07 discovery budget contract bound to frozen train splits and clean corpus",
    )
    disc_budget.add_argument("--train-splits-receipt", required=True)
    disc_budget.add_argument("--clean-corpus-receipt", required=True)
    disc_budget.add_argument("--export-receipt", required=True)
    disc_budget.add_argument("--output-json", required=True)
    disc_budget.add_argument("--alphas", default="0.5,1.0,2.0")
    disc_budget.add_argument("--top-k-matrices", type=int, default=2)
    disc_budget.add_argument("--top-k-columns", type=int, default=64)
    disc_budget.add_argument(
        "--target-family",
        choices=DISCOVERY_TARGET_FAMILIES,
        default="all",
        help="Residual-writer matrix family filter (all, mlp_only, or attn_only; default: all)",
    )
    disc_budget.add_argument(
        "--matrix-score",
        choices=DISCOVERY_MATRIX_SCORES,
        default="all_pos_sum",
        help="Matrix ranking score: all_pos_sum (default) or top_k_sum (sum over edited top-K columns)",
    )
    disc_budget.add_argument(
        "--column-score",
        choices=DISCOVERY_COLUMN_SCORES,
        default="contrastive_delta",
        help="Column attribution rule: contrastive_delta (default) or loop_excess (s_j*m_loop - |s_j*m_clean|)",
    )
    disc_budget.add_argument(
        "--contrastive-mode",
        choices=DISCOVERY_CONTRASTIVE_MODES,
        default="pooled",
        help="Contrastive probing mode: pooled (default) or paired_onset (within-trajectory pre/post onset window)",
    )
    disc_budget.add_argument(
        "--onset-window",
        type=int,
        default=512,
        help="Maximum matched pre/post-onset token window when --contrastive-mode paired_onset (default: 512)",
    )
    disc_budget.add_argument(
        "--exclude-cap-hit-clean",
        action="store_true",
        help="Exclude finish_reason=length non-exact cap-hits and post-span cap tails from clean activations",
    )
    disc_budget.add_argument(
        "--controls-scope",
        choices=DISCOVERY_CONTROLS_SCOPES,
        default="all_alphas",
        help="Evaluate norm-matched controls across all_alphas (default), selected_only (winning alpha), or skip",
    )
    disc_budget.add_argument(
        "--clean-profile",
        choices=DISCOVERY_CLEAN_PROFILES,
        default="v1_thinking",
        help="Prospective clean-preservation decoding profile (v1_thinking or v2_greedy_nothink)",
    )
    disc_budget.add_argument(
        "--max-dev-correctness-regression-rate",
        type=float,
        default=0.05,
        help="Prospective development sample-level correctness regression rate cap in [0, 1] (default: 0.05)",
    )
    disc_budget.add_argument(
        "--max-dev-usability-regressions",
        type=int,
        default=0,
        help="Prospective development sample-level usability regression cap (default: 0)",
    )
    disc_budget.add_argument(
        "--max-confirmation-usability-regressions",
        type=int,
        default=0,
        help="Prospective confirmation sample-level usability regression cap (default: 0)",
    )
    disc_budget.add_argument(
        "--max-clean-correctness-regressions",
        type=int,
        default=0,
        help="Prospective clean-preservation correctness regression cap (default: 0)",
    )
    disc_budget.add_argument(
        "--max-clean-usability-regressions",
        type=int,
        default=0,
        help="Prospective clean-preservation usability regression cap (default: 0)",
    )
    disc_budget.add_argument(
        "--max-clean-net-usability-drop",
        type=int,
        default=None,
        help="Optional prospective clean-preservation net usability drop cap (usable_regressions - usable_rescues <= cap)",
    )
    disc_budget.add_argument(
        "--min-clean-net-accuracy-gain",
        type=float,
        default=None,
        help="Optional prospective minimum clean net accuracy gain (e.g. 0.0 for non-negative net clean accuracy)",
    )
    disc_budget.add_argument("--no-norm-matched-controls", action="store_true")
    disc_budget.add_argument("--control-seed", type=int, default=0)
    disc_budget.add_argument("--ngc-image")
    disc_budget.add_argument("--devcontainer-json")
    disc_budget.add_argument(
        "--runtime-label",
        help="Explicit container-free runtime label (e.g. native:strict-bf16:vllm:0.20.1) when not using an NGC container",
    )
    disc_budget.add_argument("--experiment-id", default="wp07-gsm8k-discovery")
    disc_budget.add_argument("--gpu-target", default="RTX A3000 (12 GB VRAM, WSL2)")
    disc_budget.add_argument("--gpu-memory-utilization", type=float, default=0.80)
    disc_budget.add_argument("--no-enforce-eager", action="store_true")
    disc_budget.add_argument("--cleanup-policy", choices=CLEANUP_POLICIES, default="prune_controls_immediately")
    disc_budget.add_argument("--max-wall-minutes-per-arm", type=int, default=90)
    disc_budget.add_argument("--max-disk-gib", type=float, default=10.0)
    disc_budget.add_argument("--retention-dir", default=".runs/wp07/discovery")

    asm_dev = subparsers.add_parser(
        "assemble-dev-candidates",
        help="Assemble verified targeted-arm candidate specs for select-development from trial receipt and graded JSONLs",
    )
    asm_dev.add_argument("--trial-receipt", required=True)
    asm_dev.add_argument("--dev-generations-dir", required=True)
    asm_dev.add_argument("--output-json", required=True)
    asm_dev.add_argument("--perplexity-dir")
    asm_dev.add_argument("--require-clean-perplexity", action="store_true")
    asm_dev.add_argument("--expected-clean-run-sha256")

    cmp_ctrl = subparsers.add_parser(
        "compare-causal-controls",
        help="Compare targeted trial arms against norm-matched random-direction and random-column controls",
    )
    cmp_ctrl.add_argument("--dev-run-manifest", required=True)
    cmp_ctrl.add_argument("--expected-dev-run-sha256", required=True)
    cmp_ctrl.add_argument("--baseline-generations", required=True)
    cmp_ctrl.add_argument("--baseline-candidate-id", default="base")
    cmp_ctrl.add_argument("--trial-receipt", required=True)
    cmp_ctrl.add_argument("--dev-generations-dir", required=True)
    cmp_ctrl.add_argument("--output-json", required=True)
    cmp_ctrl.add_argument("--output-md")
    cmp_ctrl.add_argument("--expected-prompt-contexts")
    cmp_ctrl.add_argument("--expected-prompt-contexts-sha256")
    cmp_ctrl.add_argument("--perplexity-dir")
    cmp_ctrl.add_argument("--baseline-perplexity")
    cmp_ctrl.add_argument("--expected-clean-run-sha256")
    cmp_ctrl.add_argument("--selection-artifact")
    cmp_ctrl.add_argument("--norm-rel-tol", type=float, default=0.02)
    cmp_ctrl.add_argument("--envelope", choices=("strict", "profile"), default="profile")

    prune = subparsers.add_parser(
        "prune-trial-checkpoint",
        help="Fail-closed post-grading cleanup of unvalidated trial .safetensors shards (preserves manifests & base)",
    )
    prune.add_argument("--trial-dir", required=True)
    prune.add_argument("--require-evidence", action="append", required=True, help="Verified evidence receipt file required before pruning (repeatable)")
    prune.add_argument("--protect-candidate-id", action="append", default=[], help="Candidate ID to keep unpruned (repeatable)")

    sum_disc = subparsers.add_parser(
        "summarize-discovery",
        help="Generate consolidated JSON + Markdown WP05-WP07 discovery, causal-control, and confirmation summary",
    )
    sum_disc.add_argument("--budget-contract", required=True)
    sum_disc.add_argument("--trial-receipt", required=True)
    sum_disc.add_argument("--output-json", required=True)
    sum_disc.add_argument("--output-md")
    sum_disc.add_argument("--admission-receipt")
    sum_disc.add_argument("--causal-report")
    sum_disc.add_argument("--selection-artifact")
    sum_disc.add_argument("--confirmation-report")
    sum_disc.add_argument("--telemetry", action="append", default=[])
    sum_disc.add_argument("--pruned-receipt", action="append", default=[])

    doc_env = subparsers.add_parser(
        "doctor-env",
        help="Container-free Colab/cloud CUDA/CPU environment doctor with BF16 vs. T4 capability triage",
    )
    doc_env.add_argument("--required-mode", choices=DOCTOR_MODES, default="any")
    doc_env.add_argument("--output-dir", default=".runs")
    doc_env.add_argument("--base-model", help="Optional local base checkpoint directory to inspect")
    doc_env.add_argument("--drive-dir", help="Optional Google Drive mirror directory to verify accessibility")
    doc_env.add_argument("--min-free-gib", type=float, default=8.0)
    doc_env.add_argument("--min-free-vram-gib", type=float, default=7.5)
    doc_env.add_argument("--output-json", help="Optional atomic JSON path to write the doctor receipt")
    doc_env.add_argument("--json", action="store_true", help="Print JSON output instead of human-readable text")

    sync_cp = subparsers.add_parser(
        "sync-checkpoints",
        help="Safely hydrate or mirror compact JSON/JSONL/Markdown/HTML run checkpoints (never uploads .safetensors shards)",
    )
    sync_cp.add_argument("--local-dir", required=True, help="Fast local SSD run directory")
    sync_cp.add_argument("--mirror-dir", required=True, help="Persistent mirror directory (e.g., Google Drive)")
    sync_cp.add_argument("--direction", choices=("hydrate", "mirror"), required=True)
    sync_cp.add_argument("--receipt-out", help="Optional atomic JSON output path for CheckpointSyncReceipt")
    sync_cp.add_argument(
        "--allow-jsonl-shrink",
        action="store_true",
        help="During hydrate, overwrite larger local .jsonl checkpoints with the mirror copy",
    )

    st_wp01 = subparsers.add_parser(
        "stage-wp01",
        help="Download/verify pinned Qwen3.5-0.8B base checkpoint and reconstruct exact WP01 sparse BF16 replay directory",
    )
    st_wp01.add_argument("--base-dir", required=True, help="Destination directory for immutable pinned Qwen3.5-0.8B base")
    st_wp01.add_argument("--replay-dir", help="Destination directory for bit-exact WP01 replayed checkpoint (required unless --base-only)")
    st_wp01.add_argument("--artifacts-dir", help="Optional directory to cache verified WP01 edit.npz and manifest.json")
    st_wp01.add_argument("--receipt-out", help="Optional atomic JSON output path for Wp01StageReceipt")
    st_wp01.add_argument("--base-only", action="store_true", help="Stage and SHA-256 verify only the pinned base checkpoint")

    st_mod = subparsers.add_parser(
        "stage-model",
        help="Download/reuse any HuggingFace model checkpoint at a resolved 40-char commit SHA and inspect its dense/MoE layout",
    )
    st_mod.add_argument("--repo", required=True, help="HuggingFace model repo ID (e.g. Qwen/Qwen3.8-27B, Qwen/Qwen3.6-35B-A3B, Qwen/Qwen4-35B-A3B)")
    st_mod.add_argument("--revision", help="Optional branch/tag or 40-char commit SHA (default: preset pin or resolved main SHA)")
    st_mod.add_argument("--output-dir", required=True, help="Destination local directory for immutable base checkpoint")
    st_mod.add_argument("--receipt-out", help="Optional atomic JSON output path for ModelStageReceipt")

    ren_rep = subparsers.add_parser(
        "render-report",
        help="Render a self-contained offline HTML + Markdown paired comparison dashboard from graded records",
    )
    ren_rep.add_argument("--run-manifest", required=True)
    ren_rep.add_argument("--expected-run-sha256", required=True)
    ren_rep.add_argument("--baseline-generations", required=True)
    ren_rep.add_argument("--baseline-candidate-id", required=True)
    ren_rep.add_argument("--candidate-generations", required=True)
    ren_rep.add_argument("--candidate-id", required=True)
    ren_rep.add_argument("--output-html", required=True)
    ren_rep.add_argument("--output-md", help="Optional companion Markdown report path")
    ren_rep.add_argument("--output-json", help="Optional atomic PairedReportReceipt JSON path")
    ren_rep.add_argument("--expected-prompt-contexts")
    ren_rep.add_argument("--expected-prompt-contexts-sha256")
    ren_rep.add_argument("--causal-report", help="Optional WP07 causal_controls_report.json to embed")
    ren_rep.add_argument("--pilot-summary", help="Optional WP02a pilot_summary.json to embed")
    ren_rep.add_argument("--baseline-perplexity", help="Optional baseline clean perplexity receipt JSON")
    ren_rep.add_argument("--candidate-perplexity", help="Optional candidate clean perplexity receipt JSON")
    ren_rep.add_argument("--title", help="Optional custom dashboard title")
    ren_rep.add_argument("--envelope", choices=("strict", "profile"), default="profile")
    ren_rep.add_argument("--max-trace-chars", type=int, default=8000)

    exp_val = subparsers.add_parser(
        "export-validated",
        help="WP08/WP09 strict confirmation-bound atomic export of validated checkpoint and/or compact exact patch",
    )
    exp_val.add_argument("--base-model-dir", required=True, help="Immutable base checkpoint directory")
    exp_val.add_argument("--trial-dir", required=True, help="Winning candidate trial directory containing trial_manifest.json and shards")
    exp_val.add_argument("--selection-artifact", required=True, help="Frozen WP07 selection_artifact.json")
    exp_val.add_argument("--confirmation-report", required=True, help="Confirmed WP07 confirmation_report.json (outcome=confirmed)")
    exp_val.add_argument("--expected-confirmation-report-sha256", help="Optional pinned report_sha256 of confirmation_report.json")
    exp_val.add_argument("--output-dir", help="Destination directory for full WP08 validated checkpoint (must not exist)")
    exp_val.add_argument("--patch-output-dir", help="Destination directory for compact WP09 exact patch (must not exist)")
    exp_val.add_argument("--base-model-repo", default="Qwen/Qwen3.5-0.8B")
    exp_val.add_argument("--base-model-revision", default="2fc06364715b967f1860aea9cf38778875588b17")
    exp_val.add_argument("--base-model-license", default="Apache-2.0")
    exp_val.add_argument("--patch-license", default="MIT")
    exp_val.add_argument("--attribution", default="llm-loop-fix validated weight-space repair")
    exp_val.add_argument(
        "--no-quantization-recipe",
        action="store_true",
        help="Skip emitting companion WP13 quantization_recipe.json inside exported directories",
    )
    exp_val.add_argument(
        "--no-functional-patch-spec",
        action="store_true",
        help="Skip emitting companion WP13 functional_patch_spec.json inside exported directories",
    )

    app_pat = subparsers.add_parser(
        "apply-validated-patch",
        help="WP09 reconstruct bit-exact validated checkpoint from an immutable base checkpoint + compact exact patch",
    )
    app_pat.add_argument("--base-model-dir", required=True, help="Immutable base checkpoint directory")
    app_pat.add_argument("--patch-dir", required=True, help="WP09 validated patch directory containing validated_patch_manifest.json")
    app_pat.add_argument("--output-dir", required=True, help="Destination directory for reconstructed checkpoint (must not exist)")
    app_pat.add_argument("--expected-patch-manifest-file-sha256", help="Optional SHA-256 of validated_patch_manifest.json file")

    q_aud = subparsers.add_parser(
        "audit-quant-survival",
        help="WP13 offline quantization-survival audit and Q8_0/BF16 pinning recipe generator for edited checkpoints or WP09 patches",
    )
    q_aud.add_argument("--base-model-dir", required=True, help="Immutable base safetensors checkpoint directory")
    q_aud.add_argument("--edited-model-dir", help="Edited trial or validated checkpoint directory (mutually exclusive with --patch-dir)")
    q_aud.add_argument("--patch-dir", help="WP09 validated patch directory (mutually exclusive with --edited-model-dir)")
    q_aud.add_argument("--manifest-path", help="Optional explicit manifest JSON path override")
    q_aud.add_argument(
        "--formats",
        default=",".join(DEFAULT_QUANT_FORMATS),
        help="Comma-separated quantization formats to audit (default: Q8_0,FP8_E4M3,Q6_K,Q4_K_M,INT4_G128,IQ3_XXS,PTQ1_0)",
    )
    q_aud.add_argument("--output-json", help="Optional atomic output path for quantization_recipe.json")

    ext_fp = subparsers.add_parser(
        "extract-functional-patch",
        help="WP13 extract portable functional_patch_spec.json (unit direction u, selected_columns, alpha) from an edited checkpoint or WP09 patch",
    )
    ext_fp.add_argument("--base-model-dir", required=True, help="Immutable base safetensors checkpoint directory")
    ext_fp.add_argument("--edited-model-dir", help="Edited trial or validated checkpoint directory (mutually exclusive with --patch-dir)")
    ext_fp.add_argument("--patch-dir", help="WP09 validated patch directory (mutually exclusive with --edited-model-dir)")
    ext_fp.add_argument("--manifest-path", help="Optional explicit manifest JSON path override")
    ext_fp.add_argument("--output-json", help="Optional atomic output path for functional_patch_spec.json")

    app_gguf = subparsers.add_parser(
        "apply-gguf-patch",
        help="WP13 surgically patch an already-quantized GGUF file (copies 99.5%%+ untouched tensors verbatim; promotes edited tensors to Q8_0)",
    )
    app_gguf.add_argument("--input-gguf", required=True, help="Source immutable GGUF file")
    app_gguf.add_argument("--functional-patch-spec", required=True, help="Path to functional_patch_spec.json")
    app_gguf.add_argument("--output-gguf", required=True, help="Destination patched GGUF path (must not exist)")
    app_gguf.add_argument(
        "--promote-dtype",
        choices=sorted(SUPPORTED_GGUF_PROMOTE_MODES),
        default="auto_q8_0",
        help="Precision for edited GGUF tensors (default: auto_q8_0 promotes sub-8-bit to Q8_0 while preserving Q8_0/F16/BF16/F32)",
    )
    app_gguf.add_argument("--expected-spec-sha256", help="Optional pinned spec_sha256 of functional_patch_spec.json")
    app_gguf.add_argument("--receipt-out", help="Optional atomic JSON output path for gguf_patch_apply_receipt.json")

    app_hfq = subparsers.add_parser(
        "apply-hf-quant-patch",
        help="WP13 surgically patch an HF BF16/F16/F32 or FP8 (F8_E4M3) safetensors checkpoint using functional_patch_spec.json",
    )
    app_hfq.add_argument("--input-model-dir", required=True, help="Source immutable HF safetensors checkpoint directory")
    app_hfq.add_argument("--functional-patch-spec", required=True, help="Path to functional_patch_spec.json")
    app_hfq.add_argument("--output-dir", required=True, help="Destination patched checkpoint directory (must not exist)")
    app_hfq.add_argument(
        "--keep-fp8",
        action="store_true",
        help="Keep edited F8_E4M3 tensors in FP8 instead of promoting them to BF16 and updating config.json ignore list",
    )
    app_hfq.add_argument("--expected-spec-sha256", help="Optional pinned spec_sha256 of functional_patch_spec.json")

    adm_llama = subparsers.add_parser(
        "admit-llama-server",
        help="WP13 zero-trust runtime admission for a live llama-server GGUF endpoint (/health, /props, template audit)",
    )
    adm_llama.add_argument("--server-url", required=True, help="Base HTTP/HTTPS URL of llama-server (e.g. http://127.0.0.1:8080)")
    adm_llama.add_argument("--expected-min-ctx", type=int, help="Minimum required n_ctx reported by /props")
    adm_llama.add_argument("--expected-model-substring", help="Required substring in model_path or model_alias")
    adm_llama.add_argument("--expected-chat-template-sha256", help="Optional pinned SHA-256 of embedded chat_template")
    adm_llama.add_argument(
        "--reject-suspicious-embedded-template",
        action="store_true",
        help="Fail closed if the GGUF embeds an oversized (>64 KiB) or in-band control marker template",
    )
    adm_llama.add_argument("--probe-tokenize-text", help="Optional sentinel string to probe POST /tokenize")
    adm_llama.add_argument("--timeout-seconds", type=float, default=15.0, help="HTTP request timeout in seconds (default: 15)")
    adm_llama.add_argument("--output-json", help="Optional atomic output path for llama_server_admission_receipt.json")

    gen_gguf = subparsers.add_parser(
        "generate-gguf-records",
        help="WP13 resumable GGUF generation via llama-server POST /completion using raw pinned prompt_token_ids",
    )
    gen_gguf.add_argument("--run-manifest", required=True, help="Frozen EvaluationRunIdentity JSON (backend='llama_server')")
    gen_gguf.add_argument("--expected-run-sha256", required=True, help="Pinned SHA-256 of the run manifest")
    gen_gguf.add_argument("--expected-prompt-contexts", required=True, help="Pinned prompt_contexts.json")
    gen_gguf.add_argument("--expected-prompt-contexts-sha256", required=True, help="Pinned SHA-256 of prompt_contexts.json")
    gen_gguf.add_argument("--candidate-id", required=True, help="Candidate label (e.g. q4_base, q4_pinned_q8)")
    gen_gguf.add_argument("--server-url", required=True, help="Base HTTP/HTTPS URL of llama-server")
    gen_gguf.add_argument("--backend-version", required=True, help="Expected llama-server backend_version matching the run profile")
    gen_gguf.add_argument("--output-jsonl", required=True, help="Resumable fsync-checkpointed GenerationRecord JSONL path")
    gen_gguf.add_argument("--telemetry-out", help="Optional atomic JSON telemetry path")
    gen_gguf.add_argument("--timeout-seconds", type=float, default=120.0, help="Per-request HTTP timeout in seconds (default: 120)")

    ppl_gguf = subparsers.add_parser(
        "measure-gguf-perplexity",
        help="WP13 clean-corpus perplexity measurement via llama-server prompt log-probabilities (n_predict=0)",
    )
    ppl_gguf.add_argument("--run-manifest", required=True, help="Frozen clean_reference EvaluationRunIdentity JSON")
    ppl_gguf.add_argument("--expected-run-sha256", required=True, help="Pinned SHA-256 of the clean run manifest")
    ppl_gguf.add_argument("--expected-prompt-contexts", required=True, help="Pinned prompt_contexts.json for clean corpus")
    ppl_gguf.add_argument("--expected-prompt-contexts-sha256", required=True, help="Pinned SHA-256 of prompt_contexts.json")
    ppl_gguf.add_argument("--server-url", required=True, help="Base HTTP/HTTPS URL of llama-server")
    ppl_gguf.add_argument("--model-label", default="gguf_llama_server", help="Human-readable label recorded in the receipt")
    ppl_gguf.add_argument("--dtype", default="gguf", help="Quantization/dtype label recorded in the receipt (default: gguf)")
    ppl_gguf.add_argument("--envelope", choices=("profile", "strict"), default="profile")
    ppl_gguf.add_argument("--timeout-seconds", type=float, default=120.0, help="Per-request HTTP timeout in seconds (default: 120)")
    ppl_gguf.add_argument("--output-json", help="Optional atomic output path for clean_perplexity_receipt.json")

    conf_q = subparsers.add_parser(
        "confirm-quant-survival",
        help="WP13 Empirical Gate G2: confirm quantized pinned repair retains >=95%% of confirmed BF16 rescue with clean PPL & tail guards",
    )
    conf_q.add_argument("--bf16-confirmation-report", required=True, help="Confirmed BF16 WP07 confirmation report JSON")
    conf_q.add_argument("--expected-bf16-report-sha256", help="Optional pinned report_sha256 of the BF16 confirmation report")
    conf_q.add_argument("--bf16-confirmation-run-manifest", required=True, help="Prior BF16 WP07 confirmation run manifest (verified against report and checked for disjointness)")
    conf_q.add_argument("--expected-bf16-confirmation-run-sha256", help="Optional pinned SHA-256 of prior BF16 confirmation run manifest (defaults to report's confirmation_run_sha256)")
    conf_q.add_argument("--quant-confirmation-run-manifest", required=True, help="Frozen confirmation-role run manifest for quantized eval")
    conf_q.add_argument("--expected-quant-confirmation-run-sha256", required=True, help="Pinned SHA-256 of quantized confirmation run manifest")
    conf_q.add_argument("--quant-baseline-generations", required=True, help="Graded quantized baseline GenerationRecord JSONL")
    conf_q.add_argument("--baseline-candidate-id", required=True, help="Baseline quantized candidate_id")
    conf_q.add_argument("--quant-pinned-generations", required=True, help="Graded quantized pinned/patched GenerationRecord JSONL")
    conf_q.add_argument("--pinned-candidate-id", required=True, help="Pinned/patched quantized candidate_id")
    conf_q.add_argument("--quant-format-label", default="quantized_q8_0_pinned", help="Label for the quantized build under test")
    conf_q.add_argument("--quant-prompt-contexts", help="Optional pinned prompt_contexts.json for quantized confirmation")
    conf_q.add_argument("--quant-prompt-contexts-sha256", help="Optional pinned SHA-256 of quantized prompt_contexts.json")
    conf_q.add_argument("--quant-unpinned-generations", help="Optional graded unpinned quantized JSONL for ablation comparison")
    conf_q.add_argument("--unpinned-candidate-id", help="Candidate ID for optional unpinned ablation arm")
    conf_q.add_argument("--baseline-clean-perplexity", type=float, help="Numeric baseline clean-corpus perplexity")
    conf_q.add_argument("--baseline-clean-perplexity-json", help="Path to baseline clean_perplexity_receipt.json")
    conf_q.add_argument("--candidate-clean-perplexity", type=float, help="Numeric candidate clean-corpus perplexity")
    conf_q.add_argument("--candidate-clean-perplexity-json", help="Path to candidate clean_perplexity_receipt.json")
    conf_q.add_argument("--envelope", choices=("profile", "strict"), default="profile")
    conf_q.add_argument("--min-problems", type=int, default=32)
    conf_q.add_argument("--min-bf16-rescue-retention-ratio", type=float, default=0.95)
    conf_q.add_argument("--max-permutation-p-value", type=float, default=0.05)
    conf_q.add_argument("--min-ci-lower-bound", type=float, default=0.0)
    conf_q.add_argument("--max-usability-regressions", type=int, default=0)
    conf_q.add_argument("--max-new-tail-degenerations", type=int, default=0)
    conf_q.add_argument("--allow-unavailable-tail-health", action="store_true")
    conf_q.add_argument("--require-clean-perplexity", action="store_true")
    conf_q.add_argument("--max-clean-perplexity-ratio", type=float, default=1.03)
    conf_q.add_argument("--min-backtrack-reduction-fraction", type=float, default=None)
    conf_q.add_argument("--unpinned-collapse-retention-threshold", type=float, default=0.75)
    conf_q.add_argument("--permutation-replicates", type=int, default=4096)
    conf_q.add_argument("--permutation-seed", type=int, default=0)
    conf_q.add_argument("--output-json", help="Optional atomic output path for quant_survival_gate_g2_report.json")

    exp_cv = subparsers.add_parser(
        "export-cvec",
        help="WP13 export zero-weight-edit GGUF + EasySteer/CAST runtime control vectors with anti-IDH audit from functional_patch_spec.json",
    )
    exp_cv.add_argument("--functional-patch-spec", required=True, help="Path to validated functional_patch_spec.json")
    exp_cv.add_argument("--output-dir", required=True, help="Destination directory for control_vector.gguf + EasySteer/CAST bundle (must not exist)")
    exp_cv.add_argument("--architecture", default="qwen35", help="GGUF general.architecture string (default: qwen35)")
    exp_cv.add_argument("--model-hint", help="Optional GGUF controlvector.model_hint string")
    exp_cv.add_argument("--layer-index-offset", type=int, choices=(0, 1), default=1, help="GGUF direction.<il> layer index offset (default: 1 for 1-based llama.cpp)")
    exp_cv.add_argument("--combine-mode", choices=sorted(SUPPORTED_CVEC_COMBINE_MODES), default="alpha_weighted")
    exp_cv.add_argument("--sign", type=float, choices=(-1.0, 1.0), default=-1.0, help="Steering direction sign (-1.0 suppresses loop direction)")
    exp_cv.add_argument("--strength-scale", type=float, default=1.0, help="Scalar multiplier for exported steering vectors (default: 1.0)")
    exp_cv.add_argument("--no-cast-condition", action="store_true", help="Omit CAST +u condition trigger tensors from easysteer_cvec.safetensors")
    exp_cv.add_argument("--cast-condition-threshold", type=float, default=0.35, help="CAST cosine trigger threshold in [-1, 1] (default: 0.35)")
    exp_cv.add_argument("--max-peak-to-l2-ratio", type=float, default=0.50, help="Anti-IDH maximum max(|v_i|)/||v||_2 spike bound (default: 0.50)")
    exp_cv.add_argument("--min-l2-norm", type=float, default=0.05)
    exp_cv.add_argument("--max-l2-norm", type=float, default=10.0)
    exp_cv.add_argument("--expected-spec-sha256", help="Optional pinned spec_sha256 of functional_patch_spec.json")
    exp_cv.add_argument("--expected-hidden-size", type=int, default=None, help="Optional expected model residual hidden_size to verify target output width")
    exp_cv.add_argument("--confirmation-report", help="Optional WP07 BF16 confirmation report JSON to bind into cvec_manifest.json")
    exp_cv.add_argument("--expected-confirmation-report-sha256", help="Optional pinned report_sha256 of confirmation report")

    ver_cv = subparsers.add_parser(
        "verify-cvec",
        help="WP13 fail-closed supply-chain & anti-IDH verifier for an exported control vector directory",
    )
    ver_cv.add_argument("--cvec-dir", required=True, help="Directory containing cvec_manifest.json, control_vector.gguf, and EasySteer bundle")
    ver_cv.add_argument("--expected-manifest-sha256", help="Trusted pinned manifest_sha256 from local export receipt (required unless --trusted-functional-patch-spec or --allow-unauthenticated-self-check is given)")
    ver_cv.add_argument("--trusted-functional-patch-spec", help="Optional local trusted functional_patch_spec.json to cryptographically re-derive and authenticate exported vectors")
    ver_cv.add_argument("--expected-spec-sha256", help="Optional pinned spec_sha256 for --trusted-functional-patch-spec")
    ver_cv.add_argument("--expected-hidden-size", type=int, default=None, help="Optional expected model residual hidden_size to validate against manifest")
    ver_cv.add_argument("--allow-unauthenticated-self-check", action="store_true", help="Disable authenticated local-origin requirement for offline integrity/anti-IDH self-checks only")
    ver_cv.add_argument("--max-peak-to-l2-ratio", type=float, default=None, help="Optional stricter anti-IDH peak-to-L2 ratio override")
    ver_cv.add_argument("--min-l2-norm", type=float, default=None)
    ver_cv.add_argument("--max-l2-norm", type=float, default=None)

    for cmd in ("diagnose", "run"):
        sub = subparsers.add_parser(cmd)
        sub.add_argument("--model", required=True, help="Hugging Face model ID or path")
        sub.add_argument("--prompts", required=True, help="Path to JSONL or text prompts")
        sub.add_argument("--max-new-tokens", type=int, default=192)
        sub.add_argument("--top-k-layers", type=int, default=2)
        sub.add_argument(
            "--mode",
            choices=["top_k_columns", "sparse_columns", "rank1"],
            default="top_k_columns",
        )
        sub.add_argument("--top-k-columns", type=int, default=64)
        sub.add_argument("--sparse-fraction", type=float, default=0.02)
        sub.add_argument("--report-out", default="diagnostic_report.json")
        if cmd == "run":
            sub.add_argument("--output-dir", required=True, help="Reserved for validated export (currently disabled)")

    args = parser.parse_args()
    if args.command == "admit-runtime":
        try:
            eos_ids = _resolve_eos_ids(args.expected_eos_token_ids, args.checkpoint)
            chat_sha = None if args.allow_unpinned_chat_template else args.expected_chat_template_sha256
            receipt = admit_ngc_runtime(
                args.checkpoint,
                edited_checkpoint_path=args.edited_checkpoint,
                expected_eos_token_ids=eos_ids,
                expected_mtp_count=args.expected_mtp_count,
                expected_target_dtype=args.expected_target_dtype,
                expected_chat_template_sha256=chat_sha,
                probe_max_tokens=args.probe_max_tokens,
                gpu_memory_utilization=args.gpu_memory_utilization,
                enforce_eager=args.enforce_eager,
                quantization=args.quantization,
                kv_cache_dtype=args.kv_cache_dtype,
                tensor_parallel_size=args.tensor_parallel_size,
                mtp_speculative_tokens=args.mtp_speculative_tokens,
            )
            receipt_text = json.dumps(receipt.to_dict(), sort_keys=True, separators=(",", ":"), allow_nan=False)
            if args.output_json:
                _write_json_atomic(args.output_json, receipt_text + "\n")
            print(receipt_text)
            if not receipt.admitted:
                sys.exit(1)
        except (OSError, UnicodeError, ValueError, RecursionError, ImportError) as error:
            parser.error(str(error))
        return

    if args.command == "generate-records":
        try:
            run_text = _read_record_input(args.run_manifest, _MAX_PROFILE_MANIFEST_BYTES)
            identity = EvaluationRunIdentity.from_json(
                run_text,
                expected_sha256=args.expected_run_sha256,
                max_bytes=_MAX_PROFILE_MANIFEST_BYTES,
            )
            limits = BatchLimits.for_run(identity)
            if len(run_text.encode("utf-8")) > limits.max_run_manifest_bytes:
                raise ValueError("Recorded input exceeds its byte budget")
            prompt_contexts = _load_prompt_contexts(
                args.expected_prompt_contexts,
                args.expected_prompt_contexts_sha256,
                identity,
                limits=limits,
            )
            early_stop_cfg = (
                EarlyStopLoopConfig(
                    max_period=args.early_stop_max_period,
                    min_repeats=args.early_stop_min_repeats,
                    min_loop_tokens=args.early_stop_min_loop_tokens,
                    tail_window=args.early_stop_tail_window,
                    check_interval=args.early_stop_check_interval,
                )
                if args.early_stop_loop
                else None
            )
            summary = run_resumable_generation(
                identity,
                candidate_id=args.candidate_id,
                expected_prompt_contexts=prompt_contexts,
                output_jsonl_path=args.output_jsonl,
                backend_version=args.backend_version,
                telemetry_path=args.telemetry_out,
                chunk_size=args.chunk_size,
                limits=limits,
                model_path=args.model,
                gpu_memory_utilization=args.gpu_memory_utilization,
                enforce_eager=args.enforce_eager,
                quantization=args.quantization,
                kv_cache_dtype=args.kv_cache_dtype,
                tensor_parallel_size=args.tensor_parallel_size,
                mtp_speculative_tokens=args.mtp_speculative_tokens,
                device=args.device,
                early_stop_loop=early_stop_cfg,
            )
            print(json.dumps(summary.to_dict(), sort_keys=True, separators=(",", ":"), allow_nan=False))
        except (OSError, UnicodeError, ValueError, RecursionError, ImportError) as error:
            parser.error(str(error))
        return

    if args.command == "prepare-gsm8k":
        try:
            eos_ids = _resolve_eos_ids(args.expected_eos_token_ids, args.tokenizer)
            common_kwargs = dict(
                tokenizer_path=args.tokenizer,
                model_repo=args.model_repo,
                model_revision=args.model_revision,
                seed=args.seed,
                samples_per_item=args.samples_per_item,
                backend=args.backend,
                backend_version=args.backend_version,
                dtype=args.dtype,
                max_new_tokens=args.max_new_tokens,
                max_model_len=args.max_model_len,
                dependency_lock_sha256=args.dependency_lock_sha256,
                git_commit=args.git_commit,
                chat_template_sha256=args.expected_chat_template_sha256,
                allow_unpinned_chat_template=args.allow_unpinned_chat_template,
                eos_token_ids=eos_ids,
                quarantined_prompt_sha256=tuple(args.quarantined_prompt_sha256),
                quarantined_normalized_prompt_sha256=tuple(args.quarantined_normalized_prompt_sha256),
            )
            if args.mode == "pilot":
                if args.exclude_run_manifest or args.exclude_item_id:
                    raise ValueError("--exclude-run-manifest and --exclude-item-id are only supported with --mode train-splits")
                receipt = prepare_gsm8k_pilot(
                    args.input_jsonl,
                    args.output_dir,
                    item_count=args.item_count,
                    track=args.track,
                    **common_kwargs,
                )
            else:
                receipt = prepare_gsm8k_train_splits(
                    args.input_jsonl,
                    args.output_dir,
                    diagnostic_count=args.diagnostic_count,
                    development_count=args.development_count,
                    confirmation_count=args.confirmation_count,
                    excluded_run_manifests=tuple(args.exclude_run_manifest),
                    excluded_item_ids=tuple(args.exclude_item_id),
                    **common_kwargs,
                )
            print(json.dumps(receipt.to_dict(), sort_keys=True, separators=(",", ":"), allow_nan=False))
        except (OSError, UnicodeError, ValueError, RecursionError, ImportError) as error:
            parser.error(str(error))
        return

    if args.command == "prepare-clean-corpus":
        try:
            eos_ids = _resolve_eos_ids(args.expected_eos_token_ids, args.tokenizer)
            receipt = prepare_clean_corpus(
                args.output_dir,
                use_builtin_mit_corpus=args.builtin_mit_corpus,
                input_jsonl=args.input_jsonl,
                source_name=args.source_name,
                source_revision=args.source_revision,
                license_id=args.license_id,
                tokenizer_path=args.tokenizer,
                model_repo=args.model_repo,
                model_revision=args.model_revision,
                item_count=args.item_count,
                seed=args.seed,
                samples_per_item=args.samples_per_item,
                backend=args.backend,
                backend_version=args.backend_version,
                dtype=args.dtype,
                max_new_tokens=args.max_new_tokens,
                max_model_len=args.max_model_len,
                clean_profile=args.clean_profile,
                dependency_lock_sha256=args.dependency_lock_sha256,
                git_commit=args.git_commit,
                chat_template_sha256=args.expected_chat_template_sha256,
                allow_unpinned_chat_template=args.allow_unpinned_chat_template,
                eos_token_ids=eos_ids,
                quarantined_run_manifests=tuple(args.quarantined_run_manifest),
                quarantined_prompt_sha256=tuple(args.quarantined_prompt_sha256),
                quarantined_normalized_prompt_sha256=tuple(args.quarantined_normalized_prompt_sha256),
            )
            print(json.dumps(receipt.to_dict(), sort_keys=True, separators=(",", ":"), allow_nan=False))
        except (OSError, UnicodeError, ValueError, RecursionError, ImportError) as error:
            parser.error(str(error))
        return

    if args.command == "grade-records":
        try:
            if not args.candidate_id.strip() or len(args.candidate_id.encode("utf-8")) > 256:
                raise ValueError("Expected candidate must be nonempty and at most 256 UTF-8 bytes")
            if (args.expected_prompt_contexts is None) != (args.expected_prompt_contexts_sha256 is None):
                raise ValueError("Expected prompt contexts require both file and SHA-256 arguments")
            identity, limits = _load_run_manifest(
                args.run_manifest, args.expected_run_sha256, envelope=args.envelope
            )
            if identity.profile.task == "ifeval":
                raise ValueError("grade-records supports pinned math grading only; no official IFEval registry is loaded")
            prompt_contexts = None
            if args.expected_prompt_contexts is not None:
                prompt_contexts = _load_prompt_contexts(
                    args.expected_prompt_contexts,
                    args.expected_prompt_contexts_sha256,
                    identity,
                    limits=limits,
                )
            raw_records = _read_generation_records(args.generations, limits=limits)
            tail_spec = None
            if args.whitespace_token_ids is not None:
                ws_ids = _parse_eos_ids(args.whitespace_token_ids)
                tail_spec = TokenTailSpec(
                    tokenizer_repo=identity.profile.tokenizer_repo,
                    tokenizer_revision=identity.profile.tokenizer_revision,
                    whitespace_token_ids=ws_ids,
                    eos_token_ids=identity.profile.eos_token_ids,
                    min_run_tokens=args.tail_min_run_tokens,
                    max_tokens=max(args.tail_min_run_tokens, min(identity.profile.max_new_tokens, 32768)),
                )
            graded, summary = grade_and_observe_batch(
                identity,
                raw_records,
                candidate_id=args.candidate_id,
                expected_prompt_contexts=prompt_contexts,
                tail_spec=tail_spec,
                attach_default_repetition=not args.no_repetition_scan,
                reobserve_health=args.reobserve_health,
                limits=limits,
                allow_gsm8k_projection_bridge=args.allow_gsm8k_projection_bridge,
            )
            jsonl_text = "\n".join(record_to_json(rec) for rec in graded) + "\n"
            _write_json_atomic(args.output_jsonl, jsonl_text)
            summary = dict(summary)
            summary["output_jsonl"] = str(args.output_jsonl)
            summary["output_jsonl_sha256"] = hashlib.sha256(jsonl_text.encode("utf-8")).hexdigest()
            summary_text = json.dumps(summary, sort_keys=True, separators=(",", ":"), allow_nan=False)
            if args.summary_out:
                _write_json_atomic(args.summary_out, summary_text + "\n")
            print(summary_text)
        except (OSError, UnicodeError, ValueError, RecursionError, ImportError) as error:
            parser.error(str(error))
        return

    if args.command == "export-gsm8k":
        try:
            receipt = export_mit_gsm8k_jsonl(
                args.output_jsonl,
                split=args.split,
                local_source=args.local_source,
                source_mode=args.source_mode,
                expected_row_count=args.expected_row_count,
                expected_source_sha256=args.expected_source_sha256,
                expected_output_sha256=args.expected_output_sha256,
                receipt_path=args.receipt_out,
            )
            print(json.dumps(receipt.to_dict(), sort_keys=True, separators=(",", ":"), allow_nan=False))
        except (OSError, UnicodeError, ValueError, RecursionError, ImportError) as error:
            parser.error(str(error))
        return

    if args.command == "export-deepmath":
        try:
            receipt = export_mit_deepmath_jsonl(
                args.output_jsonl,
                local_source=args.local_source,
                shard_count=args.shard_count,
                min_difficulty=args.min_difficulty,
                max_difficulty=args.max_difficulty,
                receipt_path=args.receipt_out,
            )
            print(json.dumps(receipt.to_dict(), sort_keys=True, separators=(",", ":"), allow_nan=False))
        except (OSError, UnicodeError, ValueError, RecursionError, ImportError) as error:
            parser.error(str(error))
        return

    if args.command == "prepare-deepmath":
        try:
            eos_ids = _resolve_eos_ids(args.expected_eos_token_ids, args.tokenizer)
            receipt = prepare_deepmath_train_splits(
                args.input_jsonl,
                args.output_dir,
                diagnostic_count=args.diagnostic_count,
                development_count=args.development_count,
                confirmation_count=args.confirmation_count,
                tokenizer_path=args.tokenizer,
                model_repo=args.model_repo,
                model_revision=args.model_revision,
                seed=args.seed,
                samples_per_item=args.samples_per_item,
                min_difficulty=args.min_difficulty,
                max_difficulty=args.max_difficulty,
                backend=args.backend,
                backend_version=args.backend_version,
                dtype=args.dtype,
                max_new_tokens=args.max_new_tokens,
                max_model_len=args.max_model_len,
                dependency_lock_sha256=args.dependency_lock_sha256,
                git_commit=args.git_commit,
                chat_template_sha256=args.expected_chat_template_sha256,
                allow_unpinned_chat_template=args.allow_unpinned_chat_template,
                eos_token_ids=eos_ids,
                quarantined_prompt_sha256=tuple(args.quarantined_prompt_sha256),
                quarantined_normalized_prompt_sha256=tuple(args.quarantined_normalized_prompt_sha256),
                excluded_run_manifests=tuple(args.exclude_run_manifest),
                excluded_item_ids=tuple(args.exclude_item_id),
            )
            print(json.dumps(receipt.to_dict(), sort_keys=True, separators=(",", ":"), allow_nan=False))
        except (OSError, UnicodeError, ValueError, RecursionError, ImportError) as error:
            parser.error(str(error))
        return

    if args.command == "export-polaris":
        try:
            receipt = export_apache_polaris_jsonl(
                args.output_jsonl,
                local_source=args.local_source,
                min_pass_rate=args.min_pass_rate,
                max_pass_rate=args.max_pass_rate,
                receipt_path=args.receipt_out,
            )
            print(json.dumps(receipt.to_dict(), sort_keys=True, separators=(",", ":"), allow_nan=False))
        except (OSError, UnicodeError, ValueError, RecursionError, ImportError) as error:
            parser.error(str(error))
        return

    if args.command == "prepare-polaris":
        try:
            eos_ids = _resolve_eos_ids(args.expected_eos_token_ids, args.tokenizer)
            receipt = prepare_polaris_train_splits(
                args.input_jsonl,
                args.output_dir,
                diagnostic_count=args.diagnostic_count,
                development_count=args.development_count,
                confirmation_count=args.confirmation_count,
                tokenizer_path=args.tokenizer,
                model_repo=args.model_repo,
                model_revision=args.model_revision,
                seed=args.seed,
                samples_per_item=args.samples_per_item,
                min_pass_rate=args.min_pass_rate,
                max_pass_rate=args.max_pass_rate,
                backend=args.backend,
                backend_version=args.backend_version,
                dtype=args.dtype,
                max_new_tokens=args.max_new_tokens,
                max_model_len=args.max_model_len,
                dependency_lock_sha256=args.dependency_lock_sha256,
                git_commit=args.git_commit,
                chat_template_sha256=args.expected_chat_template_sha256,
                allow_unpinned_chat_template=args.allow_unpinned_chat_template,
                eos_token_ids=eos_ids,
                quarantined_prompt_sha256=tuple(args.quarantined_prompt_sha256),
                quarantined_normalized_prompt_sha256=tuple(args.quarantined_normalized_prompt_sha256),
                excluded_run_manifests=tuple(args.exclude_run_manifest),
                excluded_item_ids=tuple(args.exclude_item_id),
            )
            print(json.dumps(receipt.to_dict(), sort_keys=True, separators=(",", ":"), allow_nan=False))
        except (OSError, UnicodeError, ValueError, RecursionError, ImportError) as error:
            parser.error(str(error))
        return

    if args.command == "export-bigcodebench":
        try:
            receipt = export_apache_bigcodebench_jsonl(
                args.output_jsonl,
                local_source=args.local_source,
                libs_mode=args.libs_mode,
                receipt_path=args.receipt_out,
            )
            print(json.dumps(receipt.to_dict(), sort_keys=True, separators=(",", ":"), allow_nan=False))
        except (OSError, UnicodeError, ValueError, RecursionError, ImportError) as error:
            parser.error(str(error))
        return

    if args.command == "prepare-bigcodebench":
        try:
            eos_ids = _resolve_eos_ids(args.expected_eos_token_ids, args.tokenizer)
            receipt = prepare_bigcodebench_train_splits(
                args.input_jsonl,
                args.output_dir,
                diagnostic_count=args.diagnostic_count,
                development_count=args.development_count,
                confirmation_count=args.confirmation_count,
                tokenizer_path=args.tokenizer,
                model_repo=args.model_repo,
                model_revision=args.model_revision,
                seed=args.seed,
                samples_per_item=args.samples_per_item,
                libs_mode=args.libs_mode,
                context_target_tokens=args.context_target_tokens,
                temperature=args.temperature,
                thinking=not args.no_thinking,
                backend=args.backend,
                backend_version=args.backend_version,
                dtype=args.dtype,
                max_new_tokens=args.max_new_tokens,
                max_model_len=args.max_model_len,
                dependency_lock_sha256=args.dependency_lock_sha256,
                git_commit=args.git_commit,
                chat_template_sha256=args.expected_chat_template_sha256,
                allow_unpinned_chat_template=args.allow_unpinned_chat_template,
                eos_token_ids=eos_ids,
                quarantined_prompt_sha256=tuple(args.quarantined_prompt_sha256),
                quarantined_normalized_prompt_sha256=tuple(args.quarantined_normalized_prompt_sha256),
                excluded_run_manifests=tuple(args.exclude_run_manifest),
                excluded_item_ids=tuple(args.exclude_item_id),
            )
            print(json.dumps(receipt.to_dict(), sort_keys=True, separators=(",", ":"), allow_nan=False))
        except (OSError, UnicodeError, ValueError, RecursionError, ImportError) as error:
            parser.error(str(error))
        return

    if args.command == "write-pilot-budget":
        try:
            pilot_data = json.loads(
                _read_record_input(args.pilot_receipt, _MAX_PROFILE_MANIFEST_BYTES),
                object_pairs_hook=_unique_object,
                parse_constant=_reject_constant,
            )
            export_data = json.loads(
                _read_record_input(args.export_receipt, _MAX_PROFILE_MANIFEST_BYTES),
                object_pairs_hook=_unique_object,
                parse_constant=_reject_constant,
            )
            if not isinstance(pilot_data, dict) or pilot_data.get("record_type") != "prepared_gsm8k_pilot":
                raise ValueError("--pilot-receipt must be a prepared_gsm8k_pilot receipt")
            if not isinstance(export_data, dict) or export_data.get("record_type") != "mit_gsm8k_export_receipt":
                raise ValueError("--export-receipt must be a mit_gsm8k_export_receipt")
            artifact = pilot_data.get("artifact")
            if not isinstance(artifact, dict):
                raise ValueError("pilot receipt is missing artifact metadata")
            item_count = int(artifact["item_count"])
            sample_count = int(artifact["sample_count"])
            if item_count < 1 or sample_count % item_count != 0:
                raise ValueError("pilot receipt sample_count is not a clean multiple of item_count")
            samples_per_item = sample_count // item_count
            if args.ngc_image is not None:
                ngc_image: str | None = args.ngc_image
            elif args.runtime_label is not None:
                ngc_image = None
            else:
                ngc_image = read_pinned_ngc_image(args.devcontainer_json)
            contract = write_wp02a_budget_contract(
                args.output_json,
                ngc_image=ngc_image,
                runtime_label=args.runtime_label,
                dataset_jsonl_sha256=str(export_data["output_jsonl_sha256"]),
                dataset_license=str(export_data.get("license_id", "")),
                run_sha256=str(artifact["run_sha256"]),
                prompts_sha256=str(artifact["prompts_sha256"]),
                item_count=item_count,
                samples_per_item=samples_per_item,
                max_wall_minutes_per_arm=args.max_wall_minutes_per_arm,
                max_disk_gib=args.max_disk_gib,
                gpu_memory_utilization=args.gpu_memory_utilization,
                enforce_eager=not args.no_enforce_eager,
                retention_dir=args.retention_dir,
                experiment_id=args.experiment_id,
            )
            print(json.dumps(contract.to_dict(), sort_keys=True, separators=(",", ":"), allow_nan=False))
        except (OSError, UnicodeError, ValueError, RecursionError, KeyError) as error:
            parser.error(str(error))
        return

    if args.command == "summarize-pilot":
        try:
            summary = summarize_wp02a_pilot(
                pilot_receipt_path=args.pilot_receipt,
                budget_contract_path=args.budget_contract,
                admission_receipt_path=args.admission_receipt,
                base_telemetry_path=args.base_telemetry,
                candidate_telemetry_path=args.candidate_telemetry,
                comparison_report_path=args.comparison_report,
                output_json_path=args.output_json,
                output_md_path=args.output_md,
                base_graded_summary_path=args.base_graded_summary,
                candidate_graded_summary_path=args.candidate_graded_summary,
                full_benchmark_items=args.full_benchmark_items,
            )
            print(json.dumps(summary, sort_keys=True, separators=(",", ":"), allow_nan=False))
        except (OSError, UnicodeError, ValueError, RecursionError, KeyError) as error:
            parser.error(str(error))
        return

    if args.command == "measure-perplexity":
        try:
            model_target = Path(args.model)
            if model_target.is_symlink():
                raise ValueError(f"Model checkpoint path must not be a symlink: {model_target}")
            identity, limits = _load_run_manifest(
                args.run_manifest, args.expected_run_sha256, envelope=args.envelope
            )
            prompt_contexts = _load_prompt_contexts(
                args.expected_prompt_contexts,
                args.expected_prompt_contexts_sha256,
                identity,
                limits=limits,
            )
            from .verify import measure_recorded_clean_perplexity

            model = load_local_transformers_model(
                model_target,
                torch_dtype="auto",
                device=args.device,
                device_map=args.device_map,
            )
            receipt = measure_recorded_clean_perplexity(
                model,
                identity,
                prompt_contexts,
                limits=limits,
                model_label=str(model_target),
                prompts_sha256=args.expected_prompt_contexts_sha256,
            )
            receipt_text = receipt.to_json()
            if args.output_json:
                _write_json_atomic(args.output_json, receipt_text + "\n")
            print(receipt_text)
        except (OSError, UnicodeError, ValueError, RecursionError, ImportError) as error:
            parser.error(str(error))
        return

    if args.command == "localize-candidates":
        try:
            model_target = Path(args.model)
            if model_target.is_symlink() or not model_target.is_dir():
                raise ValueError(f"Base model checkpoint must be a real non-symlink directory: {model_target}")
            raw_alphas = [part.strip() for part in args.alphas.split(",") if part.strip()]
            if not raw_alphas:
                raise ValueError("Expected at least one positive float in --alphas")
            alphas = tuple(float(part) for part in raw_alphas)
            identity, limits = _load_run_manifest(
                args.diagnostic_run_manifest, args.expected_diagnostic_run_sha256, envelope=args.envelope
            )
            prompt_contexts = _load_prompt_contexts(
                args.expected_prompt_contexts,
                args.expected_prompt_contexts_sha256,
                identity,
                limits=limits,
            )
            diag_records = _read_generation_records(args.diagnostic_generations, limits=limits)
            from .verify import build_trial_candidate_grid

            model = load_local_transformers_model(
                model_target,
                torch_dtype="auto",
                device=args.device,
                device_map=args.device_map,
            )
            receipt = build_trial_candidate_grid(
                model,
                base_checkpoint_dir=model_target,
                diagnostic_run=identity,
                diagnostic_records=diag_records,
                output_dir=args.output_dir,
                candidate_id=args.diagnostic_candidate_id,
                expected_prompt_contexts=prompt_contexts,
                alphas=alphas,
                top_k_matrices=args.top_k_matrices,
                top_k_columns=args.top_k_columns,
                min_positive_columns=args.min_positive_columns,
                target_family=args.target_family,
                matrix_score_mode=args.matrix_score,
                column_score_mode=args.column_score,
                contrastive_mode=args.contrastive_mode,
                onset_window=args.onset_window,
                exclude_cap_hit_from_clean=args.exclude_cap_hit_clean,
                include_norm_matched_controls=not args.no_norm_matched_controls,
                control_seed=args.control_seed,
                position_convention=args.position_convention,
                include_post_recovery_clean=not args.no_post_recovery_clean,
                balance_by=args.balance_by,
                prefill_chunk_size=(args.probe_chunk_size if args.probe_chunk_size > 0 else None),
                column_block_size=args.column_block_size,
                limits=limits,
                dev_generations_dir=args.dev_generations_dir,
                rematerialize_missing_shards=args.rematerialize_missing_shards,
            )
            print(json.dumps(receipt, sort_keys=True, separators=(",", ":"), allow_nan=False))
        except (OSError, UnicodeError, ValueError, RecursionError, ImportError) as error:
            parser.error(str(error))
        return

    if args.command == "select-development":
        try:
            if (args.expected_prompt_contexts is None) != (args.expected_prompt_contexts_sha256 is None):
                raise ValueError("Expected prompt contexts require both file and SHA-256 arguments")
            identity, limits = _load_run_manifest(
                args.run_manifest, args.expected_run_sha256, envelope=args.envelope
            )
            prompt_contexts = None
            if args.expected_prompt_contexts is not None:
                prompt_contexts = _load_prompt_contexts(
                    args.expected_prompt_contexts,
                    args.expected_prompt_contexts_sha256,
                    identity,
                    limits=limits,
                )
            baseline = _read_generation_records(args.baseline_generations, limits=limits)
            raw_specs = json.loads(
                _read_record_input(args.candidates_json, 1048576),
                object_pairs_hook=_unique_object,
                parse_constant=_reject_constant,
            )
            if type(raw_specs) is not list or not raw_specs:
                raise ValueError("candidates-json must be a nonempty JSON array")
            candidates = []
            for entry in raw_specs:
                if type(entry) is not dict or "generations_path" not in entry:
                    raise ValueError("Each candidate entry requires candidate_id, alpha, and generations_path")
                gen_path = entry["generations_path"]
                if type(gen_path) is not str or not gen_path.strip():
                    raise ValueError("Each candidate entry requires a nonempty generations_path")
                spec = CandidateSelectionSpec(
                    candidate_id=entry.get("candidate_id"),
                    alpha=entry.get("alpha"),
                    proposal_sha256=entry.get("proposal_sha256"),
                    stored_delta_frobenius_norm=entry.get("stored_delta_frobenius_norm"),
                    clean_perplexity=entry.get("clean_perplexity"),
                )
                candidates.append((spec, _read_generation_records(gen_path, limits=limits)))
            policy = DevelopmentSelectionPolicy(
                min_net_accuracy_gain=args.min_net_accuracy_gain,
                max_correctness_regression_rate=args.max_correctness_regression_rate,
                max_usability_regressions=args.max_usability_regressions,
                max_new_tail_degenerations=args.max_new_tail_degenerations,
                allow_unavailable_tail_health=args.allow_unavailable_tail_health,
                require_clean_perplexity=args.require_clean_perplexity,
                max_clean_perplexity_ratio=args.max_clean_perplexity_ratio,
            )
            artifact = select_development_candidate(
                identity,
                baseline,
                baseline_candidate_id=args.baseline_candidate_id,
                candidates=candidates,
                policy=policy,
                baseline_clean_perplexity=args.baseline_clean_perplexity,
                expected_prompt_contexts=prompt_contexts,
                limits=limits,
            )
            output_text = artifact.to_json()
            if args.output_json:
                _write_json_atomic(args.output_json, output_text + "\n")
            print(output_text)
        except (OSError, UnicodeError, ValueError, RecursionError, ImportError) as error:
            parser.error(str(error))
        return

    if args.command == "confirm-repair":
        try:
            if (args.confirmation_prompt_contexts is None) != (args.confirmation_prompt_contexts_sha256 is None):
                raise ValueError("Confirmation prompt contexts require both file and SHA-256 arguments")
            if (args.clean_prompt_contexts is None) != (args.clean_prompt_contexts_sha256 is None):
                raise ValueError("Clean prompt contexts require both file and SHA-256 arguments")
            selection = FrozenSelectionArtifact.from_json(
                _read_record_input(args.selection_artifact, 4 * 1048576),
                expected_sha256=args.expected_selection_sha256,
            )
            dev_run, _ = _load_run_manifest(
                args.development_run_manifest, args.expected_development_run_sha256, envelope=args.envelope
            )
            conf_run, conf_limits = _load_run_manifest(
                args.confirmation_run_manifest, args.expected_confirmation_run_sha256, envelope=args.envelope
            )
            conf_contexts = None
            if args.confirmation_prompt_contexts is not None:
                conf_contexts = _load_prompt_contexts(
                    args.confirmation_prompt_contexts,
                    args.confirmation_prompt_contexts_sha256,
                    conf_run,
                    limits=conf_limits,
                )
            conf_base = _read_generation_records(args.confirmation_baseline_generations, limits=conf_limits)
            conf_cand = _read_generation_records(args.confirmation_candidate_generations, limits=conf_limits)

            clean_args = (
                args.clean_run_manifest,
                args.expected_clean_run_sha256,
                args.clean_baseline_generations,
                args.clean_candidate_generations,
            )
            clean_run = None
            clean_limits = None
            clean_base = None
            clean_cand = None
            clean_contexts = None
            if any(val is not None for val in clean_args):
                if any(val is None for val in clean_args):
                    raise ValueError(
                        "Clean preservation requires --clean-run-manifest, --expected-clean-run-sha256, "
                        "--clean-baseline-generations, and --clean-candidate-generations together"
                    )
                clean_run, clean_limits = _load_run_manifest(
                    args.clean_run_manifest, args.expected_clean_run_sha256, envelope=args.envelope
                )
                if args.clean_prompt_contexts is not None:
                    clean_contexts = _load_prompt_contexts(
                        args.clean_prompt_contexts,
                        args.clean_prompt_contexts_sha256,
                        clean_run,
                        limits=clean_limits,
                    )
                clean_base = _read_generation_records(args.clean_baseline_generations, limits=clean_limits)
                clean_cand = _read_generation_records(args.clean_candidate_generations, limits=clean_limits)

            policy = ConfirmationPolicy(
                min_problems=args.min_problems,
                min_ci_lower_bound=args.min_ci_lower_bound,
                permutation_replicates=args.permutation_replicates,
                permutation_seed=args.permutation_seed,
                max_permutation_p_value=args.max_permutation_p_value,
                max_confirmation_usability_regressions=args.max_confirmation_usability_regressions,
                max_confirmation_new_tail_degenerations=args.max_confirmation_new_tail_degenerations,
                allow_unavailable_tail_health=args.allow_unavailable_tail_health,
                require_clean_preservation=not args.no_require_clean_preservation,
                max_clean_correctness_regressions=args.max_clean_correctness_regressions,
                max_clean_usability_regressions=args.max_clean_usability_regressions,
                max_clean_net_usability_drop=args.max_clean_net_usability_drop,
                min_clean_net_accuracy_gain=args.min_clean_net_accuracy_gain,
                require_clean_perplexity=args.require_clean_perplexity,
                max_clean_perplexity_ratio=args.max_clean_perplexity_ratio,
            )
            report = evaluate_confirmation_gate(
                selection,
                development_run=dev_run,
                confirmation_run=conf_run,
                confirmation_baseline_records=conf_base,
                confirmation_candidate_records=conf_cand,
                policy=policy,
                clean_run=clean_run,
                clean_baseline_records=clean_base,
                clean_candidate_records=clean_cand,
                baseline_clean_perplexity=args.baseline_clean_perplexity,
                candidate_clean_perplexity=args.candidate_clean_perplexity,
                confirmation_prompt_contexts=conf_contexts,
                clean_prompt_contexts=clean_contexts,
                limits=conf_limits,
                clean_limits=clean_limits,
            )
            output_text = report.to_json()
            if args.output_json:
                _write_json_atomic(args.output_json, output_text + "\n")
            print(output_text)
        except (OSError, UnicodeError, ValueError, RecursionError, ImportError) as error:
            parser.error(str(error))
        return

    if args.command == "write-discovery-budget":
        try:
            raw_alphas = [part.strip() for part in args.alphas.split(",") if part.strip()]
            if not raw_alphas:
                raise ValueError("Expected at least one float in --alphas")
            alphas = tuple(float(part) for part in raw_alphas)
            contract = write_wp07_budget_contract(
                train_splits_receipt_path=args.train_splits_receipt,
                clean_corpus_receipt_path=args.clean_corpus_receipt,
                export_receipt_path=args.export_receipt,
                output_path=args.output_json,
                alphas=alphas,
                top_k_matrices=args.top_k_matrices,
                top_k_columns=args.top_k_columns,
                target_family=args.target_family,
                matrix_score_mode=args.matrix_score,
                column_score_mode=args.column_score,
                contrastive_mode=args.contrastive_mode,
                onset_window=args.onset_window,
                exclude_cap_hit_from_clean=args.exclude_cap_hit_clean,
                controls_scope=args.controls_scope,
                clean_profile=args.clean_profile,
                max_dev_correctness_regression_rate=args.max_dev_correctness_regression_rate,
                max_dev_usability_regressions=args.max_dev_usability_regressions,
                max_confirmation_usability_regressions=args.max_confirmation_usability_regressions,
                max_clean_correctness_regressions=args.max_clean_correctness_regressions,
                max_clean_usability_regressions=args.max_clean_usability_regressions,
                max_clean_net_usability_drop=args.max_clean_net_usability_drop,
                min_clean_net_accuracy_gain=args.min_clean_net_accuracy_gain,
                include_norm_matched_controls=not args.no_norm_matched_controls,
                control_seed=args.control_seed,
                ngc_image=args.ngc_image,
                devcontainer_json=args.devcontainer_json,
                runtime_label=args.runtime_label,
                experiment_id=args.experiment_id,
                gpu_target=args.gpu_target,
                gpu_memory_utilization=args.gpu_memory_utilization,
                enforce_eager=not args.no_enforce_eager,
                cleanup_policy=args.cleanup_policy,
                max_wall_minutes_per_arm=args.max_wall_minutes_per_arm,
                max_disk_gib=args.max_disk_gib,
                retention_dir=args.retention_dir,
            )
            payload = contract.to_dict()
            payload["contract_sha256"] = contract.sha256
            print(json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False))
        except (OSError, UnicodeError, ValueError, RecursionError, KeyError) as error:
            parser.error(str(error))
        return

    if args.command == "assemble-dev-candidates":
        try:
            specs = assemble_development_candidates(
                trial_receipt_path=args.trial_receipt,
                dev_generations_dir=args.dev_generations_dir,
                output_json_path=args.output_json,
                perplexity_dir=args.perplexity_dir,
                require_clean_perplexity=args.require_clean_perplexity,
                expected_clean_run_sha256=args.expected_clean_run_sha256,
            )
            print(json.dumps(specs, sort_keys=True, separators=(",", ":"), allow_nan=False))
        except (OSError, UnicodeError, ValueError, RecursionError, KeyError) as error:
            parser.error(str(error))
        return

    if args.command == "compare-causal-controls":
        try:
            report = compare_causal_controls(
                dev_run_manifest_path=args.dev_run_manifest,
                expected_dev_run_sha256=args.expected_dev_run_sha256,
                baseline_generations_path=args.baseline_generations,
                baseline_candidate_id=args.baseline_candidate_id,
                trial_receipt_path=args.trial_receipt,
                dev_generations_dir=args.dev_generations_dir,
                output_json_path=args.output_json,
                output_md_path=args.output_md,
                expected_prompt_contexts_path=args.expected_prompt_contexts,
                expected_prompt_contexts_sha256=args.expected_prompt_contexts_sha256,
                perplexity_dir=args.perplexity_dir,
                baseline_perplexity_path=args.baseline_perplexity,
                expected_clean_run_sha256=args.expected_clean_run_sha256,
                selection_artifact_path=args.selection_artifact,
                norm_rel_tol=args.norm_rel_tol,
                envelope=args.envelope,
            )
            print(json.dumps(report, sort_keys=True, separators=(",", ":"), allow_nan=False))
        except (OSError, UnicodeError, ValueError, RecursionError, KeyError) as error:
            parser.error(str(error))
        return

    if args.command == "prune-trial-checkpoint":
        try:
            receipt = prune_trial_checkpoint(
                args.trial_dir,
                required_evidence_paths=args.require_evidence,
                protected_candidate_ids=args.protect_candidate_id,
            )
            print(json.dumps(receipt, sort_keys=True, separators=(",", ":"), allow_nan=False))
        except (OSError, UnicodeError, ValueError, RecursionError, KeyError) as error:
            parser.error(str(error))
        return

    if args.command == "summarize-discovery":
        try:
            summary = summarize_wp07_discovery(
                budget_contract_path=args.budget_contract,
                trial_receipt_path=args.trial_receipt,
                output_json_path=args.output_json,
                output_md_path=args.output_md,
                admission_receipt_path=args.admission_receipt,
                causal_report_path=args.causal_report,
                selection_artifact_path=args.selection_artifact,
                confirmation_report_path=args.confirmation_report,
                telemetry_paths=args.telemetry,
                pruned_receipt_paths=args.pruned_receipt,
            )
            print(json.dumps(summary, sort_keys=True, separators=(",", ":"), allow_nan=False))
        except (OSError, UnicodeError, ValueError, RecursionError, KeyError) as error:
            parser.error(str(error))
        return

    if args.command == "doctor-env":
        try:
            report = diagnose_environment(
                required_mode=args.required_mode,
                output_dir=args.output_dir,
                base_model_dir=args.base_model,
                drive_dir=args.drive_dir,
                min_free_gib=args.min_free_gib,
                min_free_vram_gib=args.min_free_vram_gib,
                output_json_path=args.output_json,
            )
            if args.json:
                print(json.dumps(report.to_dict(), sort_keys=True, separators=(",", ":"), allow_nan=False))
            else:
                print(format_doctor_report(report))
            if not report.mode_satisfied:
                sys.exit(1)
        except (OSError, UnicodeError, ValueError, RecursionError) as error:
            parser.error(str(error))
        return

    if args.command == "sync-checkpoints":
        try:
            receipt = sync_run_checkpoints(
                args.local_dir,
                args.mirror_dir,
                direction=args.direction,
                receipt_path=args.receipt_out,
                allow_jsonl_shrink=args.allow_jsonl_shrink,
            )
            print(json.dumps(receipt.to_dict(), sort_keys=True, separators=(",", ":"), allow_nan=False))
        except (OSError, UnicodeError, ValueError, RecursionError) as error:
            parser.error(str(error))
        return

    if args.command == "stage-wp01":
        try:
            receipt = stage_wp01_checkpoints(
                base_dir=args.base_dir,
                replay_dir=args.replay_dir,
                artifacts_dir=args.artifacts_dir,
                receipt_path=args.receipt_out,
                stage_replay=not args.base_only,
            )
            print(receipt.to_json())
        except (OSError, UnicodeError, ValueError, RuntimeError, RecursionError, ImportError) as error:
            parser.error(str(error))
        return

    if args.command == "stage-model":
        try:
            receipt = stage_hf_model(
                repo_id=args.repo,
                output_dir=args.output_dir,
                revision=args.revision,
                receipt_path=args.receipt_out,
            )
            print(receipt.to_json())
        except (OSError, UnicodeError, ValueError, RuntimeError, RecursionError, ImportError) as error:
            parser.error(str(error))
        return

    if args.command == "render-report":
        try:
            receipt = build_paired_comparison_report(
                run_manifest_path=args.run_manifest,
                expected_run_sha256=args.expected_run_sha256,
                baseline_generations_path=args.baseline_generations,
                baseline_candidate_id=args.baseline_candidate_id,
                candidate_generations_path=args.candidate_generations,
                candidate_id=args.candidate_id,
                output_html_path=args.output_html,
                output_md_path=args.output_md,
                output_json_path=args.output_json,
                expected_prompt_contexts_path=args.expected_prompt_contexts,
                expected_prompt_contexts_sha256=args.expected_prompt_contexts_sha256,
                causal_report_path=args.causal_report,
                pilot_summary_path=args.pilot_summary,
                baseline_perplexity_path=args.baseline_perplexity,
                candidate_perplexity_path=args.candidate_perplexity,
                title=args.title,
                envelope=args.envelope,
                max_trace_chars=args.max_trace_chars,
            )
            print(receipt.to_json())
        except (OSError, UnicodeError, ValueError, RecursionError, KeyError) as error:
            parser.error(str(error))
        return

    if args.command == "export-validated":
        try:
            payload = export_validated_repair(
                base_model_dir=args.base_model_dir,
                trial_dir=args.trial_dir,
                selection_artifact_path=args.selection_artifact,
                confirmation_report_path=args.confirmation_report,
                output_dir=args.output_dir,
                patch_output_dir=args.patch_output_dir,
                expected_confirmation_report_sha256=args.expected_confirmation_report_sha256,
                base_model_repo=args.base_model_repo,
                base_model_revision=args.base_model_revision,
                base_model_license=args.base_model_license,
                patch_license=args.patch_license,
                attribution=args.attribution,
                emit_quantization_recipe=not args.no_quantization_recipe,
                emit_functional_patch_spec=not args.no_functional_patch_spec,
            )
            print(json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False))
        except (OSError, UnicodeError, ValueError, RecursionError, KeyError) as error:
            parser.error(str(error))
        return

    if args.command == "apply-validated-patch":
        try:
            receipt = apply_validated_patch(
                base_model_dir=args.base_model_dir,
                patch_dir=args.patch_dir,
                output_dir=args.output_dir,
                expected_patch_manifest_file_sha256=args.expected_patch_manifest_file_sha256,
            )
            print(json.dumps(receipt, sort_keys=True, separators=(",", ":"), allow_nan=False))
        except (OSError, UnicodeError, ValueError, RecursionError, KeyError) as error:
            parser.error(str(error))
        return

    if args.command == "audit-quant-survival":
        try:
            formats = [item.strip() for item in args.formats.split(",") if item.strip()]
            recipe = audit_checkpoint_quantization_survival(
                base_model_dir=args.base_model_dir,
                edited_model_dir=args.edited_model_dir,
                patch_dir=args.patch_dir,
                manifest_path=args.manifest_path,
                formats=formats,
                output_json=args.output_json,
            )
            print(json.dumps(recipe, sort_keys=True, separators=(",", ":"), allow_nan=False))
        except (OSError, UnicodeError, ValueError, RecursionError, KeyError) as error:
            parser.error(str(error))
        return

    if args.command == "extract-functional-patch":
        try:
            spec = extract_functional_patch_spec(
                base_model_dir=args.base_model_dir,
                edited_model_dir=args.edited_model_dir,
                patch_dir=args.patch_dir,
                manifest_path=args.manifest_path,
                output_json=args.output_json,
            )
            print(json.dumps(spec, sort_keys=True, separators=(",", ":"), allow_nan=False))
        except (OSError, UnicodeError, ValueError, RecursionError, KeyError) as error:
            parser.error(str(error))
        return

    if args.command == "apply-gguf-patch":
        try:
            receipt = apply_functional_patch_to_gguf(
                input_gguf=args.input_gguf,
                functional_patch_spec_path=args.functional_patch_spec,
                output_gguf=args.output_gguf,
                promote_dtype=args.promote_dtype,
                expected_spec_sha256=args.expected_spec_sha256,
            )
            receipt_text = json.dumps(receipt, sort_keys=True, separators=(",", ":"), allow_nan=False)
            if args.receipt_out:
                _write_json_atomic(args.receipt_out, receipt_text + "\n")
            print(receipt_text)
        except (OSError, UnicodeError, ValueError, RecursionError, KeyError) as error:
            parser.error(str(error))
        return

    if args.command == "apply-hf-quant-patch":
        try:
            receipt = apply_functional_patch_to_safetensors(
                input_model_dir=args.input_model_dir,
                functional_patch_spec_path=args.functional_patch_spec,
                output_dir=args.output_dir,
                promote_fp8_to_bf16=not args.keep_fp8,
                expected_spec_sha256=args.expected_spec_sha256,
            )
            print(json.dumps(receipt, sort_keys=True, separators=(",", ":"), allow_nan=False))
        except (OSError, UnicodeError, ValueError, RecursionError, KeyError) as error:
            parser.error(str(error))
        return

    if args.command == "admit-llama-server":
        try:
            receipt = admit_llama_server_runtime(
                args.server_url,
                expected_min_ctx=args.expected_min_ctx,
                expected_model_substring=args.expected_model_substring,
                expected_chat_template_sha256=args.expected_chat_template_sha256,
                reject_suspicious_embedded_template=args.reject_suspicious_embedded_template,
                probe_tokenize_text=args.probe_tokenize_text,
                timeout_seconds=args.timeout_seconds,
                output_json=args.output_json,
            )
            print(receipt.to_json())
        except (OSError, UnicodeError, ValueError, RuntimeError, RecursionError, KeyError) as error:
            parser.error(str(error))
        return

    if args.command == "generate-gguf-records":
        try:
            run_text = _read_record_input(args.run_manifest, _MAX_PROFILE_MANIFEST_BYTES)
            identity = EvaluationRunIdentity.from_json(
                run_text,
                expected_sha256=args.expected_run_sha256,
                max_bytes=_MAX_PROFILE_MANIFEST_BYTES,
            )
            limits = BatchLimits.for_run(identity)
            if len(run_text.encode("utf-8")) > limits.max_run_manifest_bytes:
                raise ValueError("Recorded input exceeds its byte budget")
            prompt_contexts = _load_prompt_contexts(
                args.expected_prompt_contexts,
                args.expected_prompt_contexts_sha256,
                identity,
                limits=limits,
            )
            summary = run_resumable_llama_server_generation(
                identity,
                candidate_id=args.candidate_id,
                expected_prompt_contexts=prompt_contexts,
                output_jsonl_path=args.output_jsonl,
                server_url=args.server_url,
                backend_version=args.backend_version,
                telemetry_path=args.telemetry_out,
                limits=limits,
                timeout_seconds=args.timeout_seconds,
            )
            print(json.dumps(summary.to_dict(), sort_keys=True, separators=(",", ":"), allow_nan=False))
        except (OSError, UnicodeError, ValueError, RuntimeError, RecursionError, KeyError) as error:
            parser.error(str(error))
        return

    if args.command == "measure-gguf-perplexity":
        try:
            identity, limits = _load_run_manifest(
                args.run_manifest, args.expected_run_sha256, envelope=args.envelope
            )
            prompt_contexts = _load_prompt_contexts(
                args.expected_prompt_contexts,
                args.expected_prompt_contexts_sha256,
                identity,
                limits=limits,
            )
            receipt = measure_llama_server_clean_perplexity(
                identity,
                prompt_contexts,
                server_url=args.server_url,
                model_label=args.model_label,
                dtype=args.dtype,
                prompts_sha256=args.expected_prompt_contexts_sha256,
                limits=limits,
                timeout_seconds=args.timeout_seconds,
                output_json=args.output_json,
            )
            print(receipt.to_json())
        except (OSError, UnicodeError, ValueError, RuntimeError, RecursionError, KeyError) as error:
            parser.error(str(error))
        return

    if args.command == "confirm-quant-survival":
        try:
            if (args.quant_prompt_contexts is None) != (args.quant_prompt_contexts_sha256 is None):
                raise ValueError("Quantized prompt contexts require both file and SHA-256 arguments")
            if (args.quant_unpinned_generations is None) != (args.unpinned_candidate_id is None):
                raise ValueError("--quant-unpinned-generations and --unpinned-candidate-id must be provided together")
            if args.baseline_clean_perplexity is not None and args.baseline_clean_perplexity_json is not None:
                raise ValueError("Provide at most one of --baseline-clean-perplexity or --baseline-clean-perplexity-json")
            if args.candidate_clean_perplexity is not None and args.candidate_clean_perplexity_json is not None:
                raise ValueError("Provide at most one of --candidate-clean-perplexity or --candidate-clean-perplexity-json")

            bf16_report = json.loads(
                _read_record_input(args.bf16_confirmation_report, 4 * 1048576),
                object_pairs_hook=_unique_object,
                parse_constant=_reject_constant,
            )
            validated_bf16 = validate_wp07_confirmation_report(
                bf16_report,
                expected_report_sha256=args.expected_bf16_report_sha256,
            )
            expected_bf16_run_sha = (
                args.expected_bf16_confirmation_run_sha256
                if args.expected_bf16_confirmation_run_sha256 is not None
                else str(validated_bf16["confirmation_run_sha256"])
            )
            bf16_run, _bf16_limits = _load_run_manifest(
                args.bf16_confirmation_run_manifest,
                expected_bf16_run_sha,
                envelope=args.envelope,
            )
            quant_run, quant_limits = _load_run_manifest(
                args.quant_confirmation_run_manifest,
                args.expected_quant_confirmation_run_sha256,
                envelope=args.envelope,
            )
            quant_contexts = None
            if args.quant_prompt_contexts is not None:
                quant_contexts = _load_prompt_contexts(
                    args.quant_prompt_contexts,
                    args.quant_prompt_contexts_sha256,
                    quant_run,
                    limits=quant_limits,
                )
            quant_base = _read_generation_records(args.quant_baseline_generations, limits=quant_limits)
            quant_pinned = _read_generation_records(args.quant_pinned_generations, limits=quant_limits)
            quant_unpinned = (
                _read_generation_records(args.quant_unpinned_generations, limits=quant_limits)
                if args.quant_unpinned_generations is not None
                else None
            )

            base_ppl = args.baseline_clean_perplexity
            if args.baseline_clean_perplexity_json is not None:
                ppl_obj = json.loads(
                    _read_record_input(args.baseline_clean_perplexity_json, 1048576),
                    object_pairs_hook=_unique_object,
                    parse_constant=_reject_constant,
                )
                base_ppl = ppl_obj.get("clean_perplexity")
            cand_ppl = args.candidate_clean_perplexity
            if args.candidate_clean_perplexity_json is not None:
                ppl_obj = json.loads(
                    _read_record_input(args.candidate_clean_perplexity_json, 1048576),
                    object_pairs_hook=_unique_object,
                    parse_constant=_reject_constant,
                )
                cand_ppl = ppl_obj.get("clean_perplexity")

            policy = QuantSurvivalGateG2Policy(
                min_problems=args.min_problems,
                min_bf16_rescue_retention_ratio=args.min_bf16_rescue_retention_ratio,
                max_permutation_p_value=args.max_permutation_p_value,
                min_ci_lower_bound=args.min_ci_lower_bound,
                max_usability_regressions=args.max_usability_regressions,
                max_new_tail_degenerations=args.max_new_tail_degenerations,
                allow_unavailable_tail_health=args.allow_unavailable_tail_health,
                require_clean_perplexity=args.require_clean_perplexity,
                max_clean_perplexity_ratio=args.max_clean_perplexity_ratio,
                min_backtrack_reduction_fraction=args.min_backtrack_reduction_fraction,
                unpinned_collapse_retention_threshold=args.unpinned_collapse_retention_threshold,
                permutation_replicates=args.permutation_replicates,
                permutation_seed=args.permutation_seed,
            )
            report = evaluate_quant_survival_gate_g2(
                bf16_report,
                bf16_confirmation_run=bf16_run,
                quant_confirmation_run=quant_run,
                quant_baseline_records=quant_base,
                quant_pinned_records=quant_pinned,
                baseline_candidate_id=args.baseline_candidate_id,
                pinned_candidate_id=args.pinned_candidate_id,
                quant_format_label=args.quant_format_label,
                policy=policy,
                expected_bf16_report_sha256=args.expected_bf16_report_sha256,
                quant_prompt_contexts=quant_contexts,
                limits=quant_limits,
                baseline_clean_perplexity=base_ppl,
                candidate_clean_perplexity=cand_ppl,
                quant_unpinned_records=quant_unpinned,
                unpinned_candidate_id=args.unpinned_candidate_id,
            )
            output_text = report.to_json()
            if args.output_json:
                _write_json_atomic(args.output_json, output_text + "\n")
            print(output_text)
        except (OSError, UnicodeError, ValueError, RuntimeError, RecursionError, KeyError) as error:
            parser.error(str(error))
        return

    if args.command == "export-cvec":
        try:
            manifest = export_control_vectors(
                functional_patch_spec_path=args.functional_patch_spec,
                output_dir=args.output_dir,
                architecture=args.architecture,
                model_hint=args.model_hint,
                layer_index_offset=args.layer_index_offset,
                combine_mode=args.combine_mode,
                sign=args.sign,
                strength_scale=args.strength_scale,
                include_cast_condition=not args.no_cast_condition,
                cast_condition_threshold=args.cast_condition_threshold,
                max_peak_to_l2_ratio=args.max_peak_to_l2_ratio,
                min_l2_norm=args.min_l2_norm,
                max_l2_norm=args.max_l2_norm,
                expected_spec_sha256=args.expected_spec_sha256,
                expected_hidden_size=args.expected_hidden_size,
                confirmation_report_path=args.confirmation_report,
                expected_confirmation_report_sha256=args.expected_confirmation_report_sha256,
            )
            print(json.dumps(manifest, sort_keys=True, separators=(",", ":"), allow_nan=False))
        except (OSError, UnicodeError, ValueError, RuntimeError, RecursionError, KeyError) as error:
            parser.error(str(error))
        return

    if args.command == "verify-cvec":
        try:
            receipt = validate_control_vector_export(
                args.cvec_dir,
                expected_manifest_sha256=args.expected_manifest_sha256,
                trusted_functional_patch_spec_path=args.trusted_functional_patch_spec,
                expected_spec_sha256=args.expected_spec_sha256,
                expected_hidden_size=args.expected_hidden_size,
                max_peak_to_l2_ratio=args.max_peak_to_l2_ratio,
                min_l2_norm=args.min_l2_norm,
                max_l2_norm=args.max_l2_norm,
                require_local_origin=not args.allow_unauthenticated_self_check,
            )
            print(json.dumps(receipt, sort_keys=True, separators=(",", ":"), allow_nan=False))
        except (OSError, UnicodeError, ValueError, RuntimeError, RecursionError, KeyError) as error:
            parser.error(str(error))
        return

    if args.command in ("diagnose-records", "compare-records"):
        try:
            candidate_ids = (args.candidate_id, args.baseline_candidate_id) if args.command == "compare-records" else (args.candidate_id,)
            if any(not identifier.strip() or len(identifier.encode("utf-8")) > 256 for identifier in candidate_ids):
                raise ValueError("Expected candidate must be nonempty and at most 256 UTF-8 bytes")
            if (args.expected_prompt_contexts is None) != (args.expected_prompt_contexts_sha256 is None):
                raise ValueError("Expected prompt contexts require both file and SHA-256 arguments")
            manifest_budget = _MAX_PROFILE_MANIFEST_BYTES if args.envelope == "profile" else 1048576
            run_text = _read_record_input(args.run_manifest, manifest_budget)
            identity = EvaluationRunIdentity.from_json(
                run_text, expected_sha256=args.expected_run_sha256, max_bytes=manifest_budget,
            )
            limits = BatchLimits.for_run(identity) if args.envelope == "profile" else None
            if limits is not None and len(run_text.encode("utf-8")) > limits.max_run_manifest_bytes:
                raise ValueError("Recorded input exceeds its byte budget")
            if args.command == "compare-records":
                if identity.profile.track != "source_reproduction" or any(item.role == "confirmation" for item in identity.dataset.items):
                    raise ValueError("Recorded comparison requires source reproduction without confirmation items")
                if identity.profile.task == "ifeval":
                    raise ValueError("compare-records supports pinned math grading only; no official IFEval registry is loaded")
            prompt_contexts = None
            if args.expected_prompt_contexts is not None:
                prompt_contexts = _load_prompt_contexts(
                    args.expected_prompt_contexts,
                    args.expected_prompt_contexts_sha256,
                    identity,
                    limits=limits,
                )
            if args.command == "compare-records":
                baseline = _read_generation_records(args.baseline_generations, limits=limits)
                candidate = _read_generation_records(args.candidate_generations, limits=limits)
                from .verify import compare_recorded_generations
                cmp_kwargs: dict[str, object] = {
                    "baseline_candidate_id": args.baseline_candidate_id,
                    "candidate_id": args.candidate_id,
                    "expected_prompt_contexts": prompt_contexts,
                }
                if limits is not None:
                    cmp_kwargs["limits"] = limits
                if args.allow_gsm8k_projection_bridge:
                    cmp_kwargs["allow_gsm8k_projection_bridge"] = True
                payload = compare_recorded_generations(identity, baseline, candidate, **cmp_kwargs)
            else:
                records = _read_generation_records(args.generations, limits=limits)
                diag_kwargs: dict[str, object] = {
                    "candidate_id": args.candidate_id,
                    "expected_prompt_contexts": prompt_contexts,
                }
                if limits is not None:
                    diag_kwargs["limits"] = limits
                report = diagnose_generation_batch(identity, records, **diag_kwargs)
                payload = {"schema_version": 1, "record_type": "readonly_diagnosis", "run_sha256": identity.sha256,
                           "candidate_id": args.candidate_id, "scope": report.scope,
                           "localization_authorized": report.localization_authorized, "diagnosis": asdict(report)}
            print(json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False))
        except (OSError, UnicodeError, ValueError, RecursionError) as error:
            parser.error(str(error))
        return
    if args.command == "run":
        parser.error("run is disabled: utility confirmation and validated export are not implemented; use diagnose for experimental diagnostics")

    deprecation_message = (
        "DeprecationWarning: 'llm-loop-fix diagnose' uses legacy FP32 greedy 192-token decoding "
        "without chat templates or recorded-contract guarantees; prefer 'generate-records' + "
        "'diagnose-records' for reproducible evidence."
    )
    warnings.warn(deprecation_message, DeprecationWarning, stacklevel=2)
    sys.stderr.write(deprecation_message + "\n")

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from .localize import localize_loop_culprits
    from .probe import collect_contrastive_activations

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.float32)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    model.eval()

    prompts = load_prompts(args.prompts)

    def generate_sequences(m):
        full_seqs = []
        gen_only = []
        p_lens = []
        for p in prompts:
            enc = tokenizer(p, return_tensors="pt").to(device)
            p_len = enc.input_ids.shape[1]
            out = m.generate(
                **enc,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )
            seq = out[0].detach().cpu()
            full_seqs.append(seq)
            p_lens.append(p_len)
            gen_only.append(seq[p_len:].tolist())
        return full_seqs, p_lens, gen_only

    full_seqs, p_lens, _ = generate_sequences(model)
    acts, analyses = collect_contrastive_activations(
        model, full_seqs, p_lens, min_ngram=3, min_repeats=3
    )
    report = localize_loop_culprits(
        model, acts, top_columns_per_matrix=max(128, args.top_k_columns)
    )

    summary = report.to_summary_dict(top_k=10)
    summary["num_prompts"] = len(prompts)
    summary["num_looping_baseline"] = sum(1 for a in analyses if a.is_looping)
    Path(args.report_out).write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
