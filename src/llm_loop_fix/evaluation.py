"""Portable source-reproduction extraction, independent of generation health."""

import hashlib
import importlib
import importlib.metadata
import json
import os
import random
import re
import signal
import subprocess
import sys
import tempfile
import threading
from copy import deepcopy
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import Callable, Mapping, Protocol, Sequence

from .detector import RepetitionSpec, TokenTailSpec, observe_generation_health
from .records import BatchLimits, EvaluationItem, EvaluationProfile, EvaluationRunIdentity, GenerationHealth, GenerationRecord, QualityObservation


class InstructionChecker(Protocol):
    def build_description(self, **kwargs: object) -> str: ...
    def get_instruction_args(self) -> Mapping[str, object] | None: ...
    def get_instruction_args_keys(self) -> Sequence[str] | None: ...
    def check_following(self, value: str) -> bool: ...


@dataclass(frozen=True)
class InstructionRegistry:
    revision: str
    factories: Mapping[str, Callable[[str], InstructionChecker]]

    def __post_init__(self) -> None:
        if not isinstance(self.revision, str) or not self.revision.strip():
            raise ValueError("a declared registry revision is required")
        if not self.factories or any(not isinstance(name, str) or not name.strip() or not callable(factory)
                                     for name, factory in self.factories.items()):
            raise ValueError("a nonempty instruction factory mapping is required")
        object.__setattr__(self, "factories", MappingProxyType(dict(self.factories)))


MATH_INSTRUCTION = "Please reason step by step, and put your final answer within \\boxed{}."
CODING_INSTRUCTION = (
    "Provide a complete, self-contained Python implementation (including all necessary imports "
    "and the required function definition) inside a single ```python ... ``` code block."
)


@dataclass(frozen=True)
class MathExtraction:
    answer_text: str
    answer: str | None
    box_markers: int
    close_delimiter_observed: bool


def build_math_prompt(problem: str) -> str:
    if not isinstance(problem, str) or not problem.strip():
        raise ValueError("math problem must be a nonempty string")
    return problem + "\n" + MATH_INSTRUCTION


def build_coding_prompt(problem: str) -> str:
    if not isinstance(problem, str) or not problem.strip():
        raise ValueError("coding problem must be a nonempty string")
    return problem.strip() + "\n\n" + CODING_INSTRUCTION


_AGENTIC_CODING_TEMPLATE_RE = re.compile(r"^coding_agentic_long_(\d+)tok_v1$")
_MIN_AGENTIC_CONTEXT_TOKENS = 1024
_MAX_AGENTIC_CONTEXT_TOKENS = 220000


def format_agentic_coding_prompt_template(target_tokens: int) -> str:
    """Return canonical prompt_template ID for a tunable agentic long-context coding prompt."""
    if type(target_tokens) is not int or not (
        _MIN_AGENTIC_CONTEXT_TOKENS <= target_tokens <= _MAX_AGENTIC_CONTEXT_TOKENS
    ):
        raise ValueError(
            f"target_tokens must be an integer between {_MIN_AGENTIC_CONTEXT_TOKENS} and {_MAX_AGENTIC_CONTEXT_TOKENS}"
        )
    return f"coding_agentic_long_{target_tokens}tok_v1"


def parse_agentic_coding_context_tokens(prompt_template: str) -> int | None:
    """Parse coding_agentic_long_<N>tok_v1 into its integer target token count, or None."""
    if type(prompt_template) is not str:
        return None
    match = _AGENTIC_CODING_TEMPLATE_RE.match(prompt_template)
    if match is None:
        return None
    n = int(match.group(1))
    if not (_MIN_AGENTIC_CONTEXT_TOKENS <= n <= _MAX_AGENTIC_CONTEXT_TOKENS):
        return None
    return n


def build_agentic_coding_prompt(
    problem: str,
    *,
    target_tokens: int,
    seed_key: str = "default",
) -> str:
    """Wrap a coding specification in a deterministic multi-file repo + multi-turn agentic coding transcript.

    Designed to reproduce realistic long-context agentic coding sessions (multi-file workspace reads,
    grep results, pytest failure tracebacks, and iterative debugging turns) at a tunable token budget
    while ending cleanly on the exact target BigCodeBench Python specification.
    """
    if not isinstance(problem, str) or not problem.strip():
        raise ValueError("coding problem must be a nonempty string")
    if type(target_tokens) is not int or not (
        _MIN_AGENTIC_CONTEXT_TOKENS <= target_tokens <= _MAX_AGENTIC_CONTEXT_TOKENS
    ):
        raise ValueError(
            f"target_tokens must be an integer between {_MIN_AGENTIC_CONTEXT_TOKENS} and {_MAX_AGENTIC_CONTEXT_TOKENS}"
        )
    if not isinstance(seed_key, str) or not seed_key.strip():
        raise ValueError("seed_key must be a nonempty string")

    subsystems = (
        ("scheduler", "JobScheduler", "dispatch_batch", "TimeoutError"),
        ("storage", "LedgerStore", "commit_snapshot", "IntegrityError"),
        ("http_pool", "RetryClient", "send_idempotent", "ConnectionResetError"),
        ("ast_pass", "SymbolResolver", "rewrite_imports", "SyntaxError"),
        ("cache_lru", "BoundedCache", "evict_stale", "KeyError"),
        ("metrics", "WindowAggregator", "flush_quantiles", "ValueError"),
        ("diff_engine", "HunkApplier", "verify_context", "PatchConflictError"),
        ("cli_runner", "PipelineDriver", "execute_stage", "RuntimeError"),
    )
    seed_digest = hashlib.sha256(f"agentic-coding:{seed_key}:{target_tokens}".encode("utf-8")).hexdigest()
    seed_int = int(seed_digest[:12], 16)

    tail_block = (
        "\n========================================================================\n"
        "ACTIVE TASK — IGNORE PRIOR UNRELATED MODULE LOGS AND SOLVE THIS EXACT SPEC\n"
        "========================================================================\n"
        f"{problem.strip()}\n\n"
        f"{CODING_INSTRUCTION}"
    )
    header = (
        "You are an autonomous Python software engineering agent working inside a large "
        "multi-package repository. Below is your accumulated session context (repository files "
        "inspected, grep results, failing pytest runs, and earlier debugging turns) followed by "
        "the active standalone coding specification at the very end.\n\n"
        f"Session ID: {seed_digest[:16]} | Context budget target: ~{target_tokens} tokens\n"
        "========================================================================\n"
        "WORKSPACE & AGENTIC TOOL TRANSCRIPT\n"
        "========================================================================\n"
    )
    # ~3.55 UTF-8 chars/token under Qwen3.5 BPE keeps tokenized length safely near target_tokens
    target_chars = int(target_tokens * 3.55)
    body_budget = max(512, target_chars - len(header) - len(tail_block))

    parts: list[str] = [header]
    used_chars = 0
    turn = 0
    while used_chars < body_budget:
        mod_name, cls_name, fn_name, err_name = subsystems[(seed_int + turn) % len(subsystems)]
        rev = (seed_int + turn * 2654435761) & 0xFFFF
        file_idx = turn // 2 + 1
        retry_idx = (turn % 4) + 1
        chunk = (
            f"\n--- Turn {turn + 1:03d} | [Tool Call: read_file('src/workspace/{mod_name}_{file_idx:03d}.py')] ---\n"
            f"```python\n"
            f"from __future__ import annotations\n"
            f"from dataclasses import dataclass, field\n"
            f"from typing import Any, Dict, List, Optional, Tuple\n\n"
            f"@dataclass\n"
            f"class {cls_name}State_{rev:04x}:\n"
            f"    epoch: int = {turn}\n"
            f"    retries: int = {retry_idx}\n"
            f"    pending: List[Tuple[str, int]] = field(default_factory=list)\n"
            f"    checkpoints: Dict[str, float] = field(default_factory=dict)\n\n"
            f"class {cls_name}_{file_idx:03d}:\n"
            f"    \"\"\"Subsystem {mod_name} worker rev={rev:04x} (turn {turn + 1}).\"\"\"\n"
            f"    def __init__(self, limit: int = {64 + (rev % 192)}, strict: bool = True) -> None:\n"
            f"        self.limit = max(1, int(limit))\n"
            f"        self.strict = bool(strict)\n"
            f"        self.state = {cls_name}State_{rev:04x}()\n\n"
            f"    def {fn_name}(self, items: List[Dict[str, Any]], token: Optional[str] = None) -> Dict[str, Any]:\n"
            f"        accepted: List[str] = []\n"
            f"        rejected: List[str] = []\n"
            f"        score = 0.0\n"
            f"        for idx, entry in enumerate(items[: self.limit]):\n"
            f"            key = str(entry.get('id', f'{mod_name}-{{idx}}'))\n"
            f"            weight = float(entry.get('weight', {(rev % 17) + 1} / 10.0))\n"
            f"            if self.strict and weight < 0.0:\n"
            f"                rejected.append(key)\n"
            f"                continue\n"
            f"            self.state.checkpoints[key] = round(weight * (idx + 1), 6)\n"
            f"            accepted.append(key)\n"
            f"            score += weight\n"
            f"        return {{'module': '{mod_name}_{file_idx:03d}', 'token': token, 'accepted': len(accepted), 'rejected': len(rejected), 'score': round(score, 4)}}\n"
            f"```\n"
            f"[Tool Call: run_pytest('tests/test_{mod_name}_{file_idx:03d}.py -q')]\n"
            f"[Tool Result: FAILED tests/test_{mod_name}_{file_idx:03d}.py::test_{fn_name}_edge_{retry_idx} — "
            f"{err_name}: expected checksum {rev:04x} after retry #{retry_idx}, got {(rev ^ 0x5a5a):04x}; "
            f"line {18 + (rev % 25)} in {fn_name}().]\n"
            f"[Assistant Reflection #{turn + 1}]: Wait, let me re-check `{mod_name}_{file_idx:03d}.{fn_name}` "
            f"because retry #{retry_idx} still triggered `{err_name}`. Let me inspect the next related module "
            f"before finalizing the patch.\n"
        )
        remaining = body_budget - used_chars
        if len(chunk) > remaining:
            if remaining > 128:
                parts.append(chunk[:remaining].rstrip() + "\n")
                used_chars = body_budget
            break
        parts.append(chunk)
        used_chars += len(chunk)
        turn += 1

    parts.append(tail_block)
    return "".join(parts)


def build_run_chat_template_input(
    run_identity: EvaluationRunIdentity, item: EvaluationItem, *, chat_template_sha256: str,
) -> dict[str, object]:
    if type(run_identity) is not EvaluationRunIdentity:
        raise ValueError("Prompt preparation requires a frozen run declaration")
    run_identity.validate_item(item)
    profile = run_identity.profile
    kwargs = profile.qwen35_chat_template_kwargs(chat_template_sha256=chat_template_sha256)
    if item.prompt is None or len(item.prompt) > 65536:
        raise ValueError("Prompt preparation requires a bounded literal user prompt")
    agentic_target_tokens = (
        parse_agentic_coding_context_tokens(profile.prompt_template)
        if (profile.task == "bigcodebench" and profile.track == "validated_repair" and not item.instructions)
        else None
    )
    if profile.task == "ifeval" and profile.prompt_template == "ifeval_user_v1":
        content = item.prompt
    elif profile.task == "bigcodebench" and profile.prompt_template == "coding_python_v1" and not item.instructions:
        content = build_coding_prompt(item.prompt)
    elif agentic_target_tokens is not None:
        content = build_agentic_coding_prompt(
            item.prompt,
            target_tokens=agentic_target_tokens,
            seed_key=item.item_id,
        )
    elif profile.task in ("math500", "gsm8k", "deepmath", "polaris") and profile.prompt_template == "math_qwen_boxed_v1" and not item.instructions:
        content = build_math_prompt(item.prompt)
    else:
        raise ValueError("Unsupported task, item instructions or declared prompt template")
    max_content_bytes = (
        min(2 * 1048576, max(65536, agentic_target_tokens * 8))
        if agentic_target_tokens is not None
        else 65536
    )
    if len(content.encode("utf-8")) > max_content_bytes:
        raise ValueError(f"Prepared user prompt exceeds {max_content_bytes} bytes UTF-8")
    return {"conversation": [{"role": "user", "content": content}], **kwargs}


def _max_prompt_token_cap(run_identity: EvaluationRunIdentity) -> int:
    if (
        run_identity.profile.track == "validated_repair"
        and run_identity.profile.task == "bigcodebench"
        and parse_agentic_coding_context_tokens(run_identity.profile.prompt_template) is not None
    ):
        return 262144
    return 65536


def tokenize_run_chat_template_input(
    run_identity: EvaluationRunIdentity, item: EvaluationItem, *, chat_template_sha256: str,
    apply_chat_template: Callable[..., object],
) -> tuple[int, ...]:
    """Freeze declared callback tokens without authenticating tokenizer execution."""
    prepared = build_run_chat_template_input(run_identity, item, chat_template_sha256=chat_template_sha256)
    limit = min(_max_prompt_token_cap(run_identity), run_identity.profile.max_model_len - run_identity.profile.max_new_tokens)
    return _tokenize_prepared_chat_input(prepared, limit, apply_chat_template)


def _tokenize_prepared_chat_input(
    prepared: dict[str, object], limit: int, apply_chat_template: Callable[..., object],
) -> tuple[int, ...]:
    if limit <= 0 or not callable(apply_chat_template):
        raise ValueError("Prompt tokenization requires input capacity and a callable template adapter")
    token_ids = apply_chat_template(**prepared, truncation=False, padding=False)
    if type(token_ids) not in (list, tuple) or not 0 < len(token_ids) <= limit:
        raise ValueError("Prompt tokenizer must return a bounded nonempty plain token list/tuple")
    if any(type(token) is not int or token < 0 for token in token_ids):
        raise ValueError("Prompt tokenizer must return nonnegative integer IDs")
    return tuple(token for token in token_ids)


def capture_run_prompt_contexts(
    run_identity: EvaluationRunIdentity, *, chat_template_sha256: str,
    thinking_open_from_prompt: dict[str, bool], apply_chat_template: Callable[..., object],
    limits: BatchLimits | None = None,
) -> dict[str, tuple[tuple[int, ...], bool]]:
    if limits is not None and type(limits) is not BatchLimits:
        raise ValueError("Run prompt capture limits must be a BatchLimits instance")
    max_samples = 16 if limits is None else limits.max_samples
    max_tokens = 262144 if limits is None else limits.max_total_tokens
    if type(run_identity) is not EvaluationRunIdentity or len(run_identity.expected_keys) > max_samples:
        raise ValueError(f"Run prompt capture requires a frozen run with at most {max_samples} planned samples")
    if (type(thinking_open_from_prompt) is not dict
            or any(type(item_id) is not str for item_id in thinking_open_from_prompt)
            or set(thinking_open_from_prompt) != {item.item_id for item in run_identity.dataset.items}
            or any(type(context) is not bool for context in thinking_open_from_prompt.values())
            or not callable(apply_chat_template)):
        raise ValueError("Run prompt capture requires complete plain boolean contexts and a callback")
    contexts = dict(thinking_open_from_prompt)
    prepared = tuple((item.item_id, build_run_chat_template_input(run_identity, item, chat_template_sha256=chat_template_sha256))
                     for item in sorted(run_identity.dataset.items, key=lambda item: item.item_id))
    limit = min(_max_prompt_token_cap(run_identity), run_identity.profile.max_model_len - run_identity.profile.max_new_tokens)
    result = {}
    total_tokens = 0
    for item_id, template_input in prepared:
        token_ids = _tokenize_prepared_chat_input(template_input, limit, apply_chat_template)
        total_tokens += len(token_ids) * run_identity.profile.samples_per_item
        if total_tokens > max_tokens:
            raise ValueError("Run prompt capture exceeds the aggregate planned prompt token envelope")
        result[item_id] = (token_ids, contexts[item_id])
    run_identity.snapshot_prompt_contexts(result, limits=limits)
    return result


def extract_math_answer(text: str) -> MathExtraction:
    """Match the pinned source's marker precedence and malformed-last-box rule."""
    if not isinstance(text, str):
        raise ValueError("response must be a string")
    closed = "</think>" in text
    answer_text = text.rsplit("</think>", 1)[-1].strip() if closed else text
    marker = "\\boxed"
    position = answer_text.rfind(marker)
    if position < 0:
        marker = "\\fbox"
        position = answer_text.rfind(marker)
    answer = None
    if position >= 0:
        rest = answer_text[position + len(marker):]
        body = rest.lstrip()
        if body.startswith("{"):
            depth = 0
            for offset, character in enumerate(body):
                if character == "{":
                    depth += 1
                elif character == "}":
                    depth -= 1
                    if depth == 0:
                        answer = body[1:offset].strip() or None
                        break
        elif marker == "\\boxed" and rest.startswith(" "):
            answer = rest.strip().split("$", 1)[0].split("\n", 1)[0].strip() or None
    return MathExtraction(
        answer_text, answer, answer_text.count("\\boxed") + answer_text.count("\\fbox"), closed
    )


def extract_ifeval_response(text: str, *, thinking: bool) -> str:
    if not isinstance(text, str) or type(thinking) is not bool:
        raise ValueError("response must be a string and thinking must be a boolean")
    if "</think>" in text:
        return text.rsplit("</think>", 1)[-1].strip()
    return "" if thinking else text.strip()


_CODE_FENCE_RE = re.compile(r"```(?:python|py)?[ \t]*\r?\n(.*?)```", flags=re.DOTALL | re.IGNORECASE)
_CODE_DEF_RE = re.compile(r"^\s*(?:def |class |import |from )", flags=re.MULTILINE)


def extract_python_code(text: str, *, thinking: bool) -> tuple[str | None, str, bool]:
    """Extract the final Python code block after </think> (or directly when thinking=False)."""
    if not isinstance(text, str) or type(thinking) is not bool:
        raise ValueError("response must be a string and thinking must be a boolean")
    closed = "</think>" in text
    body = text.rsplit("</think>", 1)[-1].strip() if closed else ("" if thinking else text.strip())
    if not body:
        return None, body, closed
    fenced = [m.group(1).strip("\r\n") for m in _CODE_FENCE_RE.finditer(body) if m.group(1).strip()]
    if fenced:
        return fenced[-1], body, closed
    if _CODE_DEF_RE.search(body):
        return body, body, closed
    return None, body, closed


def _grading_health(generation: GenerationRecord, profile: EvaluationProfile) -> GenerationHealth:
    observed = observe_generation_health(generation, thinking_required=profile.thinking)
    if generation.health is None:
        return observed
    if generation.health.cap_hit != observed.cap_hit or generation.health.thinking != observed.thinking:
        raise ValueError("Attached generation health does not match actual finish/thinking framing")
    return generation.health


def _evaluator_matches_profile(
    item: EvaluationItem, profile: EvaluationProfile, *, allow_gsm8k_projection_bridge: bool,
) -> bool:
    if item.evaluator_id is None or item.evaluator_id == profile.grader:
        return True
    return (
        allow_gsm8k_projection_bridge
        and profile.task == "gsm8k"
        and profile.grader == "math-verify"
        and item.evaluator_id == "source-mathqa-is-correct"
    )


def _validate_grading_batch(
    run_identity: EvaluationRunIdentity, generations: Sequence[GenerationRecord], *,
    candidate_id: str, registry: InstructionRegistry | None = None,
    limits: BatchLimits | None = None,
    allow_gsm8k_projection_bridge: bool = False,
) -> tuple[GenerationRecord, ...]:
    if limits is not None and type(limits) is not BatchLimits:
        raise ValueError("Batch grading limits must be a BatchLimits instance")
    if type(allow_gsm8k_projection_bridge) is not bool:
        raise ValueError("allow_gsm8k_projection_bridge must be a boolean")
    if not isinstance(run_identity, EvaluationRunIdentity):
        raise ValueError("Batch grading requires a frozen run declaration")
    max_samples = 16 if limits is None else limits.max_samples
    if type(generations) not in (tuple, list) or not 0 < len(generations) <= max_samples:
        raise ValueError(f"Batch grading requires at most {max_samples} plain records")
    profile = run_identity.profile
    if profile.task == "ifeval":
        if not isinstance(registry, InstructionRegistry) or profile.grader != "ifeval-strict":
            raise ValueError("Batch IFEval requires a strict declared instruction registry")
    elif profile.task == "bigcodebench":
        if registry is not None or profile.grader != "python-unittest" or profile.grader_version != "1.0":
            raise ValueError("Batch BigCodeBench grading requires python-unittest@1.0 without an instruction registry")
    elif registry is not None or profile.grader != "math-verify" or profile.grader_version != "0.9.0":
        raise ValueError("Batch math grading requires the pinned math grader without an instruction registry")
    records = run_identity.validate_generations(generations, candidate_id=candidate_id, limits=limits)
    items = {item.item_id: item for item in run_identity.dataset.items}
    for record in records:
        item = items[record.key.item_id]
        if (profile.task != "ifeval" and item.instructions) or not _evaluator_matches_profile(
            item, profile, allow_gsm8k_projection_bridge=allow_gsm8k_projection_bridge,
        ):
            raise ValueError("Batch item does not match the declared evaluator")
        _grading_health(record, profile)
    return records


def evaluate_generation_batch(
    run_identity: EvaluationRunIdentity, generations: Sequence[GenerationRecord], *,
    candidate_id: str, registry: InstructionRegistry | None = None,
    limits: BatchLimits | None = None,
    allow_gsm8k_projection_bridge: bool = False,
) -> tuple[GenerationRecord, ...]:
    records = _validate_grading_batch(
        run_identity, generations, candidate_id=candidate_id, registry=registry,
        limits=limits, allow_gsm8k_projection_bridge=allow_gsm8k_projection_bridge,
    )
    profile = run_identity.profile
    items = {item.item_id: item for item in run_identity.dataset.items}
    if profile.task == "ifeval":
        results = tuple(
            evaluate_ifeval_generation(items[record.key.item_id], record, profile, registry=registry, run_identity=run_identity)
            for record in records
        )
    elif profile.task == "bigcodebench":
        results = tuple(
            evaluate_coding_generation(items[record.key.item_id], record, profile, run_identity=run_identity)
            for record in records
        )
    else:
        results = tuple(
            evaluate_math_generation(
                items[record.key.item_id], record, profile, run_identity=run_identity,
                allow_gsm8k_projection_bridge=allow_gsm8k_projection_bridge,
            )
            for record in records
        )
    for original, result in zip(records, results):
        if not isinstance(result, GenerationRecord) or result.quality is None or result.health is None or replace(result, quality=original.quality, health=original.health) != original or (original.health is not None and result.health != original.health):
            raise ValueError("Invalid grading result transformation or missing observations")
        _grading_health(result, profile)
    return run_identity.validate_generations(results, candidate_id=candidate_id, limits=limits)


def summarize_graded_batch(records: Sequence[GenerationRecord]) -> dict[str, object]:
    """Summarize quality and health observations for a graded generation batch."""
    total = len(records)
    graded = 0
    correct = 0
    incorrect = 0
    usable = 0
    non_usable = 0
    cap_hits = 0
    repetition_detected = 0
    tail_degeneration_detected = 0
    tail_health_complete = 0
    thinking_closed = 0
    for rec in records:
        if rec.quality is not None:
            if rec.quality.usability == "usable":
                usable += 1
            else:
                non_usable += 1
            if rec.quality.grader_status == "graded":
                graded += 1
                if rec.quality.correctness is True:
                    correct += 1
                elif rec.quality.correctness is False:
                    incorrect += 1
        if rec.health is not None:
            if rec.health.cap_hit:
                cap_hits += 1
            if rec.health.repetition_detected is True:
                repetition_detected += 1
            if rec.health.token_tail is not None and rec.health.token_tail.status == "complete":
                tail_health_complete += 1
                if rec.health.token_tail.meets_threshold is True:
                    tail_degeneration_detected += 1
            if rec.health.thinking.closure_complete is True and rec.health.thinking.malformed is False:
                thinking_closed += 1
    return {
        "total": total,
        "graded": graded,
        "ungraded": total - graded,
        "correct": correct,
        "incorrect": incorrect,
        "usable": usable,
        "non_usable": non_usable,
        "cap_hits": cap_hits,
        "repetition_detected": repetition_detected,
        "tail_degeneration_detected": tail_degeneration_detected,
        "tail_health_complete": tail_health_complete,
        "thinking_closed": thinking_closed,
        "accuracy_graded": (correct / graded) if graded > 0 else None,
    }


def grade_and_observe_batch(
    run_identity: EvaluationRunIdentity,
    generations: Sequence[GenerationRecord],
    *,
    candidate_id: str,
    expected_prompt_contexts: dict[str, tuple[tuple[int, ...], bool]] | None = None,
    repetition_spec: RepetitionSpec | None = None,
    tail_spec: TokenTailSpec | None = None,
    attach_default_repetition: bool = True,
    reobserve_health: bool = False,
    registry: InstructionRegistry | None = None,
    limits: BatchLimits | None = None,
    allow_gsm8k_projection_bridge: bool = False,
) -> tuple[tuple[GenerationRecord, ...], dict[str, object]]:
    """Attach deterministic health observations and grade a pinned generation batch."""
    if not isinstance(run_identity, EvaluationRunIdentity):
        raise ValueError("grade_and_observe_batch requires a frozen EvaluationRunIdentity")
    if type(attach_default_repetition) is not bool or type(reobserve_health) is not bool:
        raise ValueError("attach_default_repetition and reobserve_health must be booleans")
    if repetition_spec is not None and not isinstance(repetition_spec, RepetitionSpec):
        raise ValueError("repetition_spec must be a RepetitionSpec or None")
    if tail_spec is not None and not isinstance(tail_spec, TokenTailSpec):
        raise ValueError("tail_spec must be a TokenTailSpec or None")

    validated = run_identity.validate_generations(
        generations,
        candidate_id=candidate_id,
        expected_prompt_contexts=expected_prompt_contexts,
        limits=limits,
    )
    profile = run_identity.profile
    effective_rep_spec = (
        repetition_spec
        if repetition_spec is not None
        else (
            RepetitionSpec(max_tokens=max(9, min(profile.max_new_tokens, 32768)))
            if attach_default_repetition
            else None
        )
    )
    observed_records: list[GenerationRecord] = []
    for record in validated:
        needs_observe = (
            reobserve_health
            or record.health is None
            or (effective_rep_spec is not None and record.health.repetition is None)
            or (tail_spec is not None and record.health.token_tail is None)
        )
        if needs_observe:
            if record.health is not None and not reobserve_health:
                _grading_health(record, profile)
            health = observe_generation_health(
                record,
                thinking_required=profile.thinking,
                repetition_spec=effective_rep_spec,
                tail_spec=tail_spec,
                profile=profile,
            )
            if (
                record.health is not None
                and not reobserve_health
                and tail_spec is None
                and record.health.token_tail is not None
            ):
                health = replace(
                    health,
                    token_tail=record.health.token_tail,
                    observation_version="finish-thinking-patterns-v3",
                )
            observed_records.append(replace(record, health=health))
        else:
            _grading_health(record, profile)
            observed_records.append(record)

    graded = evaluate_generation_batch(
        run_identity,
        tuple(observed_records),
        candidate_id=candidate_id,
        registry=registry,
        limits=limits,
        allow_gsm8k_projection_bridge=allow_gsm8k_projection_bridge,
    )
    summary: dict[str, object] = {
        "schema_version": 1,
        "record_type": "graded_generation_summary",
        "run_sha256": run_identity.sha256,
        "candidate_id": candidate_id,
        "repetition_spec_sha256": effective_rep_spec.sha256 if effective_rep_spec is not None else None,
        "tail_spec_sha256": tail_spec.sha256 if tail_spec is not None else None,
        "counts": summarize_graded_batch(graded),
    }
    return graded, summary


def evaluate_math_generation(
    item: EvaluationItem, generation: GenerationRecord, profile: EvaluationProfile,
    *, run_identity: EvaluationRunIdentity | None = None,
    allow_gsm8k_projection_bridge: bool = False,
) -> GenerationRecord:
    """Grade a matched response without turning infrastructure failure into wrongness."""
    if type(allow_gsm8k_projection_bridge) is not bool:
        raise ValueError("allow_gsm8k_projection_bridge must be a boolean")
    if profile.task not in ("math500", "gsm8k", "deepmath", "polaris"):
        raise ValueError("a math task profile is required")
    if item.instructions:
        raise ValueError("math items must not carry IFEval instruction metadata")
    if item.item_id != generation.key.item_id or generation.profile_id != profile.sha256:
        raise ValueError("item/generation/profile identity mismatch")
    if run_identity is not None:
        if not isinstance(run_identity, EvaluationRunIdentity):
            raise ValueError("a frozen evaluation run identity is required")
        run_identity.validate_generation(item, generation)
    if not _evaluator_matches_profile(item, profile, allow_gsm8k_projection_bridge=allow_gsm8k_projection_bridge):
        raise ValueError("item evaluator does not match the profile")
    if profile.grader != "math-verify" or profile.grader_version != "0.9.0":
        raise ValueError("only the pinned math-verify grader is implemented")
    health = _grading_health(generation, profile)
    extraction = extract_math_answer(generation.generated_text)
    usability = "usable" if extraction.answer is not None else (
        "invalid_format" if extraction.answer_text.strip() else "empty"
    )

    def result(correctness, status, reason=None):
        quality = QualityObservation(
            profile.extraction_version, f"{profile.grader}@{profile.grader_version}",
            extraction.answer, usability, correctness, status, reason
        )
        return replace(generation, quality=quality, health=health)

    if generation.finish_reason in ("cancelled", "error"):
        return result(None, "unavailable", f"backend_{generation.finish_reason}")
    if item.reference_answer is None:
        return result(None, "unavailable", "missing_reference_answer")
    if generation.prompt_tokens > profile.max_model_len - profile.max_new_tokens or len(generation.generated_token_ids) > profile.max_new_tokens:
        return result(None, "error", "generation_exceeds_profile_token_limits")
    if extraction.answer is None:
        return result(False, "graded", "no_extracted_answer")
    if threading.current_thread() is not threading.main_thread():
        return result(None, "unavailable", "grader_requires_main_thread_timeouts")
    if hasattr(signal, "getitimer") and signal.getitimer(signal.ITIMER_REAL) != (0.0, 0.0):
        return result(None, "unavailable", "active_alarm_would_be_overwritten")
    try:
        for package, version in (("math-verify", "0.9.0"), ("latex2sympy2-extended", "1.11.0"),
                                 ("antlr4-python3-runtime", "4.13.2")):
            if importlib.metadata.version(package) != version:
                return result(None, "unavailable", "grader_dependency_version_mismatch")
        grader = importlib.import_module("math_verify")
        timeout_error = importlib.import_module("math_verify.errors").TimeoutException
    except (ImportError, importlib.metadata.PackageNotFoundError):
        return result(None, "unavailable", "grader_dependency_missing")
    try:
        gold = grader.parse("\\boxed{" + item.reference_answer + "}", parsing_timeout=5, raise_on_error=True)
        prediction = grader.parse("\\boxed{" + extraction.answer + "}", parsing_timeout=5, raise_on_error=True)
        if not gold:
            return result(None, "unavailable", "unparseable_reference_answer")
        correctness = bool(prediction) and bool(grader.verify(gold, prediction, timeout_seconds=5, raise_on_error=True))
        return result(correctness, "graded")
    except (Exception, timeout_error) as error:
        return result(None, "error", type(error).__name__)


def _instruction_arguments_match(resolved: dict[str, object], fixed: dict[str, object]) -> bool:
    if resolved != fixed:
        return False
    return json.dumps(resolved, sort_keys=True, separators=(",", ":"), allow_nan=False) == json.dumps(fixed, sort_keys=True, separators=(",", ":"), allow_nan=False)


def evaluate_ifeval_generation(
    item: EvaluationItem,
    generation: GenerationRecord,
    profile: EvaluationProfile,
    *,
    registry: InstructionRegistry,
    run_identity: EvaluationRunIdentity | None = None,
) -> GenerationRecord:
    """Apply every fixed constraint; a declared registry is not proof of code parity."""
    if profile.task != "ifeval" or profile.grader != "ifeval-strict":
        raise ValueError("a strict IFEval profile is required")
    if generation.profile_id != profile.sha256 or item.item_id != generation.key.item_id:
        raise ValueError("item/generation/profile identity mismatch")
    if run_identity is not None:
        if not isinstance(run_identity, EvaluationRunIdentity):
            raise ValueError("a frozen evaluation run identity is required")
        run_identity.validate_generation(item, generation)
    if item.evaluator_id is not None and item.evaluator_id != profile.grader:
        raise ValueError("item evaluator does not match the profile")
    health = _grading_health(generation, profile)
    response = extract_ifeval_response(generation.generated_text, thinking=profile.thinking)

    def result(correctness, status, reason=None, outcomes=()):
        quality = QualityObservation(
            profile.extraction_version, f"{profile.grader}@{profile.grader_version}",
            response or None, "usable" if response else "empty", correctness, status, reason, outcomes
        )
        return replace(generation, quality=quality, health=health)

    if registry.revision != profile.grader_version:
        return result(None, "unavailable", "registry_revision_mismatch")
    if not item.instructions:
        return result(None, "unavailable", "missing_instruction_constraints")
    if generation.finish_reason in ("cancelled", "error"):
        return result(None, "unavailable", f"backend_{generation.finish_reason}")
    if generation.prompt_tokens > profile.max_model_len - profile.max_new_tokens or len(generation.generated_token_ids) > profile.max_new_tokens:
        return result(None, "error", "generation_exceeds_profile_token_limits")
    if any(instruction.instruction_id not in registry.factories for instruction in item.instructions):
        return result(None, "unavailable", "unknown_instruction_id")
    if threading.current_thread() is not threading.main_thread() or any(
        not hasattr(signal, name) for name in ("SIGALRM", "ITIMER_REAL", "getitimer", "alarm")
    ):
        return result(None, "unavailable", "grader_requires_main_thread_unix_timeout")
    if signal.getitimer(signal.ITIMER_REAL) != (0.0, 0.0):
        return result(None, "unavailable", "active_alarm_would_be_overwritten")

    def interrupt(signum, frame):
        raise TimeoutError("instruction checking deadline exceeded")

    previous_handler = signal.getsignal(signal.SIGALRM)
    previous_random_state = random.getstate()
    signal.signal(signal.SIGALRM, interrupt)
    try:
        signal.alarm(5)
        outcomes = []
        for specification in item.instructions:
            checker = registry.factories[specification.instruction_id](specification.instruction_id)
            keys = tuple(checker.get_instruction_args_keys() or ())
            arguments = {key: value for key, value in specification.kwargs.items() if value is not None}
            if "prompt" in keys:
                if item.prompt is None:
                    return result(None, "unavailable", "literal_prompt_required_by_instruction")
                if "prompt" in arguments and arguments["prompt"] != item.prompt:
                    return result(None, "unavailable", "instruction_prompt_conflicts_with_item")
                arguments["prompt"] = item.prompt
            if set(arguments) != set(keys):
                return result(None, "unavailable", "instruction_arguments_not_fully_fixed")
            fixed_arguments = deepcopy(arguments)
            checker.build_description(**arguments)
            resolved = dict(checker.get_instruction_args() or {})
            if not _instruction_arguments_match(resolved, fixed_arguments):
                return result(None, "unavailable", "instruction_arguments_changed_or_randomized")
            outcome = bool(response) and checker.check_following(response)
            if type(outcome) is not bool:
                return result(None, "error", "instruction_checker_returned_nonboolean")
            if (set(checker.get_instruction_args_keys() or ()) != set(keys)
                    or not _instruction_arguments_match(dict(checker.get_instruction_args() or {}), fixed_arguments)):
                return result(None, "unavailable", "instruction_arguments_changed_during_check")
            outcomes.append(outcome)
        return result(all(outcomes), "graded", outcomes=tuple(outcomes))
    except Exception as error:
        return result(None, "error", type(error).__name__)
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous_handler)
        random.setstate(previous_random_state)


def evaluate_coding_generation(
    item: EvaluationItem,
    generation: GenerationRecord,
    profile: EvaluationProfile,
    *,
    run_identity: EvaluationRunIdentity | None = None,
    timeout_seconds: float = 10.0,
) -> GenerationRecord:
    """Grade a BigCodeBench Python response via isolated subprocess unittest execution."""
    if profile.task != "bigcodebench":
        raise ValueError("a bigcodebench coding task profile is required")
    if item.instructions:
        raise ValueError("coding items must not carry IFEval instruction metadata")
    if item.item_id != generation.key.item_id or generation.profile_id != profile.sha256:
        raise ValueError("item/generation/profile identity mismatch")
    if run_identity is not None:
        if not isinstance(run_identity, EvaluationRunIdentity):
            raise ValueError("a frozen evaluation run identity is required")
        run_identity.validate_generation(item, generation)
    if not _evaluator_matches_profile(item, profile, allow_gsm8k_projection_bridge=False):
        raise ValueError("item evaluator does not match the profile")
    if profile.grader != "python-unittest" or profile.grader_version != "1.0":
        raise ValueError("only python-unittest@1.0 is implemented for bigcodebench")

    health = _grading_health(generation, profile)
    code, body, _closed = extract_python_code(generation.generated_text, thinking=profile.thinking)
    if code is not None:
        fingerprint: str | None = (
            f"code_sha256:{hashlib.sha256(code.encode('utf-8')).hexdigest()[:16]}:{len(code)}c"
        )
        usability = "usable"
    else:
        fingerprint = None
        usability = "invalid_format" if body.strip() else "empty"

    def result(correctness, status, reason=None):
        quality = QualityObservation(
            profile.extraction_version,
            f"{profile.grader}@{profile.grader_version}",
            fingerprint,
            usability,
            correctness,
            status,
            reason,
        )
        return replace(generation, quality=quality, health=health)

    if generation.finish_reason in ("cancelled", "error"):
        return result(None, "unavailable", f"backend_{generation.finish_reason}")
    if item.reference_answer is None:
        return result(None, "unavailable", "missing_reference_test")
    if (
        generation.prompt_tokens > profile.max_model_len - profile.max_new_tokens
        or len(generation.generated_token_ids) > profile.max_new_tokens
    ):
        return result(None, "error", "generation_exceeds_profile_token_limits")
    if code is None:
        return result(False, "graded", "no_extracted_code")

    try:
        ref_payload = json.loads(item.reference_answer)
        if not isinstance(ref_payload, dict):
            return result(None, "unavailable", "invalid_reference_test_payload")
        test_code = ref_payload.get("test")
        entry_point = ref_payload.get("entry_point") or "task_func"
        code_prompt = ref_payload.get("code_prompt") or ""
        if not isinstance(test_code, str) or not test_code.strip():
            return result(None, "unavailable", "missing_unittest_source")
    except (json.JSONDecodeError, TypeError):
        return result(None, "unavailable", "unparseable_reference_test")

    candidate_code = code
    if (
        isinstance(entry_point, str)
        and entry_point.strip()
        and f"def {entry_point}" not in candidate_code
        and f"class {entry_point}" not in candidate_code
        and isinstance(code_prompt, str)
        and code_prompt.strip()
    ):
        body_part = candidate_code
        first_nonempty = next((ln for ln in body_part.splitlines() if ln.strip()), "")
        if first_nonempty and not first_nonempty.startswith((" ", "\t")):
            body_part = "\n".join(("    " + ln) if ln.strip() else "" for ln in body_part.splitlines())
        candidate_code = code_prompt.rstrip() + "\n" + body_part

    try:
        compile(candidate_code, "<candidate>", "exec")
    except SyntaxError:
        return result(False, "graded", "syntax_error")

    harness = (
        "import unittest\n"
        f"{candidate_code}\n\n"
        f"{test_code}\n\n"
        "if __name__ == '__main__':\n"
        "    unittest.main(verbosity=0)\n"
    )

    try:
        with tempfile.TemporaryDirectory(prefix="llm_loop_fix_code_") as tmpdir:
            script_path = os.path.join(tmpdir, "run_test.py")
            with open(script_path, "w", encoding="utf-8") as fh:
                fh.write(harness)
            safe_env = {
                "PATH": os.environ.get("PATH", ""),
                "HOME": tmpdir,
                "TMPDIR": tmpdir,
                "MPLBACKEND": "Agg",
                "PYTHONIOENCODING": "utf-8",
            }
            if os.environ.get("LD_LIBRARY_PATH"):
                safe_env["LD_LIBRARY_PATH"] = os.environ["LD_LIBRARY_PATH"]
            proc = subprocess.run(
                [sys.executable, script_path],
                cwd=tmpdir,
                env=safe_env,
                capture_output=True,
                text=True,
                timeout=float(timeout_seconds),
                check=False,
            )
    except subprocess.TimeoutExpired:
        return result(False, "graded", "unittest_timeout")
    except OSError as error:
        return result(None, "error", type(error).__name__)

    if proc.returncode == 0:
        return result(True, "graded")
    return result(False, "graded", "unittest_failed")
