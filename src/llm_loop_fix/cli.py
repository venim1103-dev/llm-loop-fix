"""Command-line interface for diagnosing and patching looping language models."""

import argparse
import hashlib
import json
import os
import stat
import sys
import warnings
from dataclasses import asdict
from pathlib import Path
from typing import List

from .detector import diagnose_generation_batch
from .records import (
    BatchLimits,
    EvaluationRunIdentity,
    GenerationRecord,
    SOURCE_CHAT_TEMPLATE_SHA256,
    _reject_constant,
    _unique_object,
    load_generation_records_jsonl,
)
from .prepare import prepare_gsm8k_pilot, prepare_gsm8k_train_splits
from .runner import (
    QWEN35_EXPECTED_EOS_TOKEN_IDS,
    QWEN35_EXPECTED_MTP_TENSOR_COUNT,
    QWEN35_EXPECTED_TARGET_DTYPE,
    admit_ngc_runtime,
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


def _write_json_atomic(path: str, text: str) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_name(f".{target.name}.tmp.{os.getpid()}")
    with open(tmp_path, "wb") as handle:
        handle.write(text.encode("utf-8"))
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp_path, target)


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
    prep.add_argument("--backend-version", default="0.20.1+7124b12a.nv26.5.50625635")
    prep.add_argument("--dependency-lock-sha256", default="0" * 64)
    prep.add_argument("--git-commit", default="0" * 40)
    prep.add_argument("--expected-chat-template-sha256", default=SOURCE_CHAT_TEMPLATE_SHA256)
    prep.add_argument("--allow-unpinned-chat-template", action="store_true")
    prep.add_argument(
        "--expected-eos-token-ids",
        default=",".join(str(token) for token in QWEN35_EXPECTED_EOS_TOKEN_IDS),
    )
    prep.add_argument("--quarantined-prompt-sha256", action="append", default=[])
    prep.add_argument("--quarantined-normalized-prompt-sha256", action="append", default=[])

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
    conf.add_argument("--max-confirmation-new-tail-degenerations", type=int, default=0)
    conf.add_argument("--allow-unavailable-tail-health", action="store_true")
    conf.add_argument("--no-require-clean-preservation", action="store_true")
    conf.add_argument("--require-clean-perplexity", action="store_true")
    conf.add_argument("--max-clean-perplexity-ratio", type=float, default=1.25)
    conf.add_argument("--output-json", help="Optional atomic output path for the ConfirmationReport JSON")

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
            eos_ids = _parse_eos_ids(args.expected_eos_token_ids)
            chat_sha = None if args.allow_unpinned_chat_template else args.expected_chat_template_sha256
            receipt = admit_ngc_runtime(
                args.checkpoint,
                edited_checkpoint_path=args.edited_checkpoint,
                expected_eos_token_ids=eos_ids,
                expected_mtp_count=args.expected_mtp_count,
                expected_target_dtype=args.expected_target_dtype,
                expected_chat_template_sha256=chat_sha,
                probe_max_tokens=args.probe_max_tokens,
            )
            print(json.dumps(receipt.to_dict(), sort_keys=True, separators=(",", ":"), allow_nan=False))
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
            )
            print(json.dumps(summary.to_dict(), sort_keys=True, separators=(",", ":"), allow_nan=False))
        except (OSError, UnicodeError, ValueError, RecursionError, ImportError) as error:
            parser.error(str(error))
        return

    if args.command == "prepare-gsm8k":
        try:
            eos_ids = _parse_eos_ids(args.expected_eos_token_ids)
            common_kwargs = dict(
                tokenizer_path=args.tokenizer,
                seed=args.seed,
                samples_per_item=args.samples_per_item,
                backend_version=args.backend_version,
                dependency_lock_sha256=args.dependency_lock_sha256,
                git_commit=args.git_commit,
                chat_template_sha256=args.expected_chat_template_sha256,
                allow_unpinned_chat_template=args.allow_unpinned_chat_template,
                eos_token_ids=eos_ids,
                quarantined_prompt_sha256=tuple(args.quarantined_prompt_sha256),
                quarantined_normalized_prompt_sha256=tuple(args.quarantined_normalized_prompt_sha256),
            )
            if args.mode == "pilot":
                receipt = prepare_gsm8k_pilot(
                    args.input_jsonl,
                    args.output_dir,
                    item_count=args.item_count,
                    **common_kwargs,
                )
            else:
                receipt = prepare_gsm8k_train_splits(
                    args.input_jsonl,
                    args.output_dir,
                    diagnostic_count=args.diagnostic_count,
                    development_count=args.development_count,
                    confirmation_count=args.confirmation_count,
                    **common_kwargs,
                )
            print(json.dumps(receipt.to_dict(), sort_keys=True, separators=(",", ":"), allow_nan=False))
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
                max_confirmation_new_tail_degenerations=args.max_confirmation_new_tail_degenerations,
                allow_unavailable_tail_health=args.allow_unavailable_tail_health,
                require_clean_preservation=not args.no_require_clean_preservation,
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
