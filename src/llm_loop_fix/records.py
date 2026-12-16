"""Versioned, immutable evaluation inputs for the evidence-gated pipeline."""

import hashlib
import json
import math
import os
import re
import stat
import unicodedata
from dataclasses import asdict, dataclass, field
from difflib import SequenceMatcher
from itertools import combinations, product
from pathlib import Path
from typing import Iterable, Iterator, Literal, Protocol, Sequence


DatasetRole = Literal[
    "diagnostic", "development", "confirmation", "benchmark", "clean_reference"
]
DATASET_ROLES = frozenset(
    {"diagnostic", "development", "confirmation", "benchmark", "clean_reference"}
)
SOURCE_MODEL_REPO = "Qwen/Qwen3.5-0.8B"
SOURCE_MODEL_REVISION = "2fc06364715b967f1860aea9cf38778875588b17"
SOURCE_CHAT_TEMPLATE_SHA256 = "273d8e0e683b885071fb17e08d71e5f2a5ddfb5309756181681de4f5a1822d80"
SOURCE_GSM8K_REVISION = "740312add88f781978c0658806c59bc2815b9866"
SOURCE_MATHQA_REVISION = "4d09ba6d6a7e891dd8063974dfe81b3d78e3494f"
_GSM8K_PROJECTION_TOTAL_BYTES = 8 * 1048576
_GSM8K_PROJECTION_JSON_BYTES = 2 * 1048576
_MAX_BATCH_SAMPLES = 16384
_MAX_BATCH_TOKENS = 512 * 1024 * 1024
_MAX_BATCH_TEXT_BYTES = 2 * 1024 * 1024 * 1024
_MAX_JSONL_BYTES = 4 * 1024 * 1024 * 1024
_MAX_JSONL_LINE_BYTES = 128 * 1048576
_MAX_RUN_MANIFEST_BYTES = 64 * 1048576
_MAX_PROMPT_CONTEXT_BYTES = 256 * 1048576
_VLLM_FINISH_REASONS: dict[str, Literal["stop", "length", "cancelled", "error"]] = {
    "stop": "stop", "length": "length", "abort": "cancelled", "error": "error"
}


class VllmCompletionOutput(Protocol):
    @property
    def index(self) -> int: ...
    @property
    def text(self) -> str: ...
    @property
    def token_ids(self) -> Sequence[int]: ...
    @property
    def finish_reason(self) -> str | None: ...
    @property
    def stop_reason(self) -> int | str | None: ...


class VllmRequestOutput(Protocol):
    @property
    def request_id(self) -> str: ...
    @property
    def prompt_token_ids(self) -> Sequence[int] | None: ...
    @property
    def outputs(self) -> Sequence[VllmCompletionOutput]: ...
    @property
    def finished(self) -> bool: ...


def _required_text(value: str, name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a nonempty string")


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _reject_constant(value: str) -> None:
    raise ValueError(f"nonfinite JSON value: {value}")


def _split_jsonl_lines(text: str) -> list[str]:
    """Split JSONL text strictly on ASCII line endings (LF/CRLF/CR).

    Unlike str.splitlines(), this does not split inside JSON strings containing
    unescaped UTF-8 Unicode line/paragraph separators (U+2028, U+2029, U+0085).
    """
    if not text:
        return []
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    if normalized.endswith("\n"):
        normalized = normalized[:-1]
    return normalized.split("\n")


@dataclass(frozen=True)
class ChatMessage:
    role: Literal["system", "user", "assistant"]
    content: str

    def __post_init__(self) -> None:
        if self.role not in ("system", "user", "assistant"):
            raise ValueError("unsupported chat role")
        _required_text(self.content, "message content")


@dataclass(frozen=True)
class InstructionSpec:
    instruction_id: str
    kwargs_json: str = "{}"

    def __post_init__(self) -> None:
        _required_text(self.instruction_id, "instruction_id")
        _required_text(self.kwargs_json, "kwargs_json")
        if len(self.kwargs_json) > 65536:
            raise ValueError("instruction metadata exceeds the 64-KiB character budget")
        payload = json.loads(self.kwargs_json, object_pairs_hook=_unique_object, parse_constant=_reject_constant)
        if payload is not None and not isinstance(payload, dict):
            raise ValueError("instruction kwargs must be an object or null")
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
        if len(canonical) > 65536:
            raise ValueError("canonical instruction metadata exceeds the character budget")
        object.__setattr__(self, "kwargs_json", canonical)

    @property
    def kwargs(self) -> dict[str, object]:
        return json.loads(self.kwargs_json) or {}


@dataclass(frozen=True)
class EvaluationItem:
    item_id: str
    source: str
    source_revision: str
    role: DatasetRole
    prompt: str | None = None
    reference_answer: str | None = None
    evaluator_id: str | None = None
    subject: str | None = None
    length_group: str | None = None
    messages: tuple[ChatMessage, ...] = ()
    instructions: tuple[InstructionSpec, ...] = ()
    schema_version: int = field(default=1, init=False)

    def __post_init__(self) -> None:
        for name in ("item_id", "source", "source_revision"):
            _required_text(getattr(self, name), name)
        if not isinstance(self.messages, tuple) or any(
            not isinstance(message, ChatMessage) for message in self.messages
        ):
            raise ValueError("messages must be an immutable tuple of ChatMessages")
        if (self.prompt is None) == (not self.messages):
            raise ValueError("exactly one of prompt or messages is required")
        if self.prompt is not None:
            _required_text(self.prompt, "prompt")
        if not isinstance(self.role, str) or self.role not in DATASET_ROLES:
            raise ValueError(f"unknown dataset role: {self.role}")
        if not isinstance(self.instructions, tuple) or any(
            not isinstance(instruction, InstructionSpec) for instruction in self.instructions
        ):
            raise ValueError("instructions must be an immutable tuple of InstructionSpecs")
        for name in ("reference_answer", "evaluator_id", "subject", "length_group"):
            value = getattr(self, name)
            if value is not None:
                _required_text(value, name)


def load_evaluation_items(
    path: Path | str, *, source: str, source_revision: str, role: DatasetRole
) -> tuple[EvaluationItem, ...]:
    """Assign a pinned source and immutable role; never synthesize missing IDs."""
    items = []
    identities = set()
    allowed = {"id", "prompt", "messages", "instructions", "reference_answer", "evaluator_id", "subject", "length_group"}
    for line_number, line in enumerate(_split_jsonl_lines(Path(path).read_text(encoding="utf-8")), 1):
        if not line.strip():
            continue
        try:
            record = json.loads(line, object_pairs_hook=_unique_object, parse_constant=_reject_constant)
            if not isinstance(record, dict) or set(record) - allowed:
                raise ValueError("expected an item object with only supported fields")
            item = EvaluationItem(
                item_id=record["id"],
                prompt=record.get("prompt"),
                messages=_chat_messages(record.get("messages", [])),
                instructions=_instruction_specs(record.get("instructions", [])),
                source=source,
                source_revision=source_revision,
                role=role,
                **{name: value for name, value in record.items() if name not in {"id", "prompt", "messages", "instructions"}},
            )
            if item.item_id in identities:
                raise ValueError(f"duplicate item ID: {item.item_id}")
            identities.add(item.item_id)
            items.append(item)
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"{path}:{line_number}: {error}") from error
    if not items:
        raise ValueError("evaluation input must not be empty")
    return tuple(items)


def _chat_messages(values: object) -> tuple[ChatMessage, ...]:
    if not isinstance(values, list) or any(not isinstance(value, dict) for value in values):
        raise ValueError("messages must be a JSON array of message objects")
    return tuple(ChatMessage(**value) for value in values)


def _instruction_specs(values: object) -> tuple[InstructionSpec, ...]:
    if not isinstance(values, list):
        raise ValueError("instructions must be a JSON array")
    instructions = []
    for value in values:
        if not isinstance(value, dict) or set(value) != {"instruction_id", "kwargs"}:
            raise ValueError("instruction object requires only instruction_id and kwargs")
        instructions.append(InstructionSpec(
            value["instruction_id"], json.dumps(value["kwargs"], sort_keys=True, separators=(",", ":"), allow_nan=False)
        ))
    return tuple(instructions)


def _nonnegative_integer(value: int, name: str) -> None:
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")


@dataclass(frozen=True, order=True)
class SampleKey:
    item_id: str
    sample_index: int
    seed: int

    def __post_init__(self) -> None:
        _required_text(self.item_id, "item_id")
        _nonnegative_integer(self.sample_index, "sample_index")
        _nonnegative_integer(self.seed, "seed")


@dataclass(frozen=True)
class QualityObservation:
    extractor_id: str
    grader_id: str
    extracted_answer: str | None
    usability: Literal["empty", "invalid_format", "usable", "unavailable"]
    correctness: bool | None
    grader_status: Literal["graded", "unavailable", "error"]
    reason: str | None = None
    instruction_following: tuple[bool, ...] = ()

    def __post_init__(self) -> None:
        _required_text(self.extractor_id, "extractor_id")
        _required_text(self.grader_id, "grader_id")
        if self.extracted_answer is not None:
            _required_text(self.extracted_answer, "extracted_answer")
        if self.usability not in ("empty", "invalid_format", "usable", "unavailable"):
            raise ValueError("unknown answer usability")
        if self.grader_status not in ("graded", "unavailable", "error"):
            raise ValueError("unknown grader status")
        if self.grader_status == "graded":
            if type(self.correctness) is not bool:
                raise ValueError("graded correctness must be a boolean")
        elif self.correctness is not None or not isinstance(self.reason, str) or not self.reason.strip():
            raise ValueError("unavailable/error grading requires no correctness and an explicit reason")
        if self.usability == "usable" and self.extracted_answer is None:
            raise ValueError("usable answer requires an extracted answer")
        if self.correctness is True and self.usability != "usable":
            raise ValueError("correctness requires a usable extracted answer")
        if self.reason is not None:
            _required_text(self.reason, "reason")
        if not isinstance(self.instruction_following, tuple) or any(type(outcome) is not bool for outcome in self.instruction_following):
            raise ValueError("instruction outcomes must be an immutable boolean tuple")
        if self.instruction_following and self.grader_status != "graded":
            raise ValueError("instruction outcomes require completed grading")
        if self.instruction_following and self.grader_status == "graded" and self.correctness != all(self.instruction_following):
            raise ValueError("strict instruction correctness must match every instruction outcome")


@dataclass(frozen=True)
class ThinkingObservation:
    required: bool
    opening_from_prompt: bool | None
    open_delimiter_observed: bool
    close_delimiter_observed: bool
    closure_complete: bool | None
    malformed: bool | None

    def __post_init__(self) -> None:
        for name in ("required", "open_delimiter_observed", "close_delimiter_observed"):
            if type(getattr(self, name)) is not bool:
                raise ValueError(f"{name} must be a boolean")
        for name in ("opening_from_prompt", "closure_complete", "malformed"):
            value = getattr(self, name)
            if value is not None and type(value) is not bool:
                raise ValueError(f"{name} must be boolean or unavailable")
        if self.opening_from_prompt is None and (self.closure_complete is not None or self.malformed is not None):
            raise ValueError("unknown prompt context requires unavailable framing conclusions")
        if self.closure_complete is True and (not self.close_delimiter_observed or self.malformed is not False):
            raise ValueError("complete closure requires an observed close and valid framing")


def _observe_thinking(text: str, required: bool, opening_from_prompt: bool | None) -> ThinkingObservation:
    opened = "<think>" in text
    closed = "</think>" in text
    complete = malformed = None
    if opening_from_prompt is not None:
        pending = opening_from_prompt
        malformed = False
        for marker in re.finditer(r"<think>|</think>", text):
            if marker.group() == "<think>":
                malformed = malformed or pending
                pending = True
            else:
                malformed = malformed or not pending
                pending = False
        complete = closed and not pending and not malformed
    return ThinkingObservation(required, opening_from_prompt, opened, closed, complete, malformed)


def _token_ids_sha256(token_ids: tuple[int, ...]) -> str:
    payload = {"encoding": "nonnegative-token-ids-v1", "token_ids": token_ids}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("ascii")).hexdigest()


@dataclass(frozen=True)
class RepetitionSpan:
    start: int
    end: int
    period: int
    repeats: int

    def __post_init__(self) -> None:
        for name in ("start", "end", "period", "repeats"):
            _nonnegative_integer(getattr(self, name), name)
        if self.period < 1 or self.repeats < 2 or self.end - self.start != self.period * self.repeats:
            raise ValueError("Repetition span must cover exact complete periodic blocks")


@dataclass(frozen=True)
class RepetitionObservation:
    spec_sha256: str
    token_count: int
    status: Literal["complete", "unavailable"]
    spans: tuple[RepetitionSpan, ...] = ()
    reason: str | None = None
    token_ids_sha256: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.spec_sha256, str) or len(self.spec_sha256) != 64 or any(character not in "0123456789abcdef" for character in self.spec_sha256):
            raise ValueError("Repetition observation requires a canonical spec digest")
        _nonnegative_integer(self.token_count, "token_count")
        if self.token_ids_sha256 is not None and (not isinstance(self.token_ids_sha256, str) or len(self.token_ids_sha256) != 64 or any(character not in "0123456789abcdef" for character in self.token_ids_sha256)):
            raise ValueError("Repetition token identity requires a canonical SHA256 digest")
        if self.status not in ("complete", "unavailable") or not isinstance(self.spans, tuple) or any(not isinstance(span, RepetitionSpan) for span in self.spans):
            raise ValueError("Repetition observation requires immutable spans and status")
        previous_end = 0
        for span in self.spans:
            if span.start < previous_end or span.end > self.token_count:
                raise ValueError("Repetition spans must be ordered, nonoverlapping and in bounds")
            previous_end = span.end
        if self.status == "unavailable":
            if self.spans:
                raise ValueError("Unavailable repetition cannot claim completed spans")
            _required_text(self.reason, "reason")
        elif self.reason is not None:
            raise ValueError("Completed repetition observation cannot carry an unavailable reason")


@dataclass(frozen=True)
class TokenTailObservation:
    spec_sha256: str
    token_ids_sha256: str
    token_count: int
    status: Literal["complete", "unavailable"]
    start: int | None = None
    end: int | None = None
    meets_threshold: bool | None = None
    terminal_eos_excluded: bool | None = None
    reason: str | None = None
    profile_sha256: str | None = None

    def __post_init__(self) -> None:
        for name in ("spec_sha256", "token_ids_sha256"):
            value = getattr(self, name)
            if not isinstance(value, str) or len(value) != 64 or any(character not in "0123456789abcdef" for character in value):
                raise ValueError("Token-tail observation requires canonical spec/token digests")
        if self.profile_sha256 is not None and (not isinstance(self.profile_sha256, str) or len(self.profile_sha256) != 64 or any(character not in "0123456789abcdef" for character in self.profile_sha256)):
            raise ValueError("Token-tail profile identity requires a canonical digest")
        _nonnegative_integer(self.token_count, "token_count")
        if self.status == "complete":
            if type(self.start) is not int or type(self.end) is not int or not 0 <= self.start <= self.end <= self.token_count or type(self.meets_threshold) is not bool or type(self.terminal_eos_excluded) is not bool:
                raise ValueError("Completed token tail requires exact bounded positions and observations")
            if self.end != self.token_count - int(self.terminal_eos_excluded) or self.reason is not None:
                raise ValueError("Token-tail endpoint must match its recorded terminal EOS")
            if self.meets_threshold and self.start == self.end:
                raise ValueError("Empty token tails cannot meet a positive threshold")
        elif self.status == "unavailable":
            if any(value is not None for value in (self.start, self.end, self.meets_threshold, self.terminal_eos_excluded)):
                raise ValueError("Unavailable token tail cannot claim completed positions or flags")
            _required_text(self.reason, "reason")
        else:
            raise ValueError("Unsupported token-tail observation status")

    @property
    def run_length(self) -> int | None:
        return self.end - self.start if self.status == "complete" else None


@dataclass(frozen=True)
class GenerationHealth:
    cap_hit: bool
    thinking: ThinkingObservation
    repetition_detected: bool | None = None
    tail_degeneration_detected: bool | None = None
    observation_version: str = "finish-thinking-v1"
    repetition: RepetitionObservation | None = None
    token_tail: TokenTailObservation | None = None

    def __post_init__(self) -> None:
        if type(self.cap_hit) is not bool or not isinstance(self.thinking, ThinkingObservation):
            raise ValueError("health requires observed cap status and immutable thinking observations")
        for name in ("repetition_detected", "tail_degeneration_detected"):
            value = getattr(self, name)
            if value is not None and type(value) is not bool:
                raise ValueError(f"{name} must be boolean or unavailable")
        _required_text(self.observation_version, "observation_version")
        if self.observation_version == "finish-thinking-repetition-v2" and self.repetition is None:
            raise ValueError("Versioned repetition health requires its observation")
        if self.observation_version == "finish-thinking-patterns-v3" and self.token_tail is None:
            raise ValueError("Versioned token-tail health requires its observation")
        if self.repetition is not None:
            if not isinstance(self.repetition, RepetitionObservation) or self.repetition.token_ids_sha256 is None:
                raise ValueError("Attached repetition requires immutable token-bound observations")
            detected = bool(self.repetition.spans) if self.repetition.status == "complete" else None
            expected_version = "finish-thinking-patterns-v3" if self.token_tail is not None else "finish-thinking-repetition-v2"
            if self.repetition_detected != detected or self.observation_version != expected_version:
                raise ValueError("Repetition health/version does not match its observation")
        if self.token_tail is not None:
            if not isinstance(self.token_tail, TokenTailObservation) or self.token_tail.profile_sha256 is None or self.observation_version != "finish-thinking-patterns-v3":
                raise ValueError("Attached token tail requires immutable profile-bound observation")
            if self.tail_degeneration_detected is not None:
                raise ValueError("Declared token-tail classes do not establish calibrated degeneration")


@dataclass(frozen=True)
class GenerationRecord:
    experiment_id: str
    candidate_id: str
    profile_id: str
    key: SampleKey
    prompt_tokens: int
    generated_token_ids: tuple[int, ...]
    generated_text: str
    finish_reason: Literal["stop", "length", "cancelled", "error"]
    quality: QualityObservation | None = None
    thinking_open_from_prompt: bool | None = None
    health: GenerationHealth | None = None
    prompt_token_ids: tuple[int, ...] | None = None
    backend_request_id: str | None = None
    backend_finish_reason: str | None = None
    backend_stop_reason: int | str | None = None
    schema_version: int = field(default=1, init=False)

    def __post_init__(self) -> None:
        for name in ("experiment_id", "candidate_id", "profile_id"):
            _required_text(getattr(self, name), name)
        if not isinstance(self.key, SampleKey):
            raise ValueError("key must be a SampleKey")
        _nonnegative_integer(self.prompt_tokens, "prompt_tokens")
        if not isinstance(self.generated_token_ids, tuple):
            raise ValueError("generated_token_ids must be an immutable tuple")
        for token in self.generated_token_ids:
            _nonnegative_integer(token, "token ID")
        if not isinstance(self.generated_text, str):
            raise ValueError("generated_text must be a string")
        if self.finish_reason not in ("stop", "length", "cancelled", "error"):
            raise ValueError("finish_reason must be an observed backend outcome")
        if self.quality is not None and not isinstance(self.quality, QualityObservation):
            raise ValueError("quality must be an immutable QualityObservation")
        if self.thinking_open_from_prompt is not None and type(self.thinking_open_from_prompt) is not bool:
            raise ValueError("thinking_open_from_prompt must be boolean or unavailable")
        if self.prompt_token_ids is not None:
            if not isinstance(self.prompt_token_ids, tuple) or len(self.prompt_token_ids) != self.prompt_tokens:
                raise ValueError("prompt token snapshot must be an immutable tuple matching prompt_tokens")
            for token in self.prompt_token_ids:
                _nonnegative_integer(token, "prompt token ID")
        if self.backend_request_id is not None:
            _required_text(self.backend_request_id, "backend_request_id")
        if self.backend_finish_reason is not None:
            if not isinstance(self.backend_finish_reason, str) or self.backend_finish_reason not in _VLLM_FINISH_REASONS or _VLLM_FINISH_REASONS[self.backend_finish_reason] != self.finish_reason:
                raise ValueError("native finish reason does not match the recorded finish outcome")
        if self.backend_stop_reason is not None:
            if isinstance(self.backend_stop_reason, str):
                _required_text(self.backend_stop_reason, "backend_stop_reason")
            else:
                _nonnegative_integer(self.backend_stop_reason, "backend_stop_reason")
            if self.backend_finish_reason != "stop":
                raise ValueError("native stop detail requires a native stop outcome")
        if self.health is not None:
            if not isinstance(self.health, GenerationHealth):
                raise ValueError("health must be an immutable GenerationHealth")
            if self.health.cap_hit != (self.finish_reason == "length") or self.health.thinking.opening_from_prompt != self.thinking_open_from_prompt:
                raise ValueError("health does not match actual finish/prompt context")
            if self.health.thinking != _observe_thinking(self.generated_text, self.health.thinking.required, self.thinking_open_from_prompt):
                raise ValueError("health thinking observations do not match actual stored text")
            repetition = self.health.repetition
            if repetition is not None:
                if repetition.token_count != len(self.generated_token_ids) or repetition.token_ids_sha256 != _token_ids_sha256(self.generated_token_ids):
                    raise ValueError("Repetition health does not identify exact generated tokens")
                if (repetition.reason == "backend_failure") != (self.finish_reason in ("cancelled", "error")):
                    raise ValueError("Repetition availability does not match actual backend finish")
                for span in repetition.spans:
                    if any(self.generated_token_ids[index] != self.generated_token_ids[span.start + (index - span.start) % span.period]
                           for index in range(span.start + span.period, span.end)):
                        raise ValueError("Repetition span does not match actual periodic token blocks")
            token_tail = self.health.token_tail
            if token_tail is not None:
                if token_tail.token_count != len(self.generated_token_ids) or token_tail.token_ids_sha256 != _token_ids_sha256(self.generated_token_ids) or token_tail.profile_sha256 != self.profile_id:
                    raise ValueError("Token-tail health does not identify exact generation/profile")
                if (token_tail.reason == "backend_failure") != (self.finish_reason in ("cancelled", "error")) or (token_tail.terminal_eos_excluded is True and self.finish_reason != "stop"):
                    raise ValueError("Token-tail availability/EOS does not match actual backend finish")


def _record_native_generations(
    item: EvaluationItem,
    output: VllmRequestOutput,
    profile: "EvaluationProfile",
    *,
    expected_backend: str,
    experiment_id: str,
    candidate_id: str,
    expected_request_id: str,
    expected_prompt_token_ids: tuple[int, ...],
    thinking_open_from_prompt: bool,
    backend_version: str,
    run_identity: "EvaluationRunIdentity | None" = None,
) -> tuple[GenerationRecord, ...]:
    if profile.backend != expected_backend or profile.backend_version != backend_version:
        raise ValueError("native backend/version does not match the profile")
    if expected_backend == "transformers" and profile.track == "source_reproduction":
        raise ValueError("transformers backend cannot be used for strict source_reproduction profiles")
    if run_identity is not None:
        if not isinstance(run_identity, EvaluationRunIdentity) or run_identity.profile != profile or experiment_id != run_identity.sha256:
            raise ValueError("Native output does not match the frozen evaluation run/profile")
        run_identity.validate_item(item)
    if profile.seed_policy != "engine_and_sampling_seed":
        raise ValueError("unsupported native sampling seed policy")
    _required_text(expected_request_id, "expected_request_id")
    _required_text(output.request_id, "native request_id")
    if output.request_id != expected_request_id:
        raise ValueError("native request identity mismatch")
    if type(output.finished) is not bool or not output.finished:
        raise ValueError("a complete nonstreaming native request is required")
    if type(thinking_open_from_prompt) is not bool:
        raise ValueError("known prompt thinking-prefix context is required")
    if not isinstance(expected_prompt_token_ids, tuple) or not expected_prompt_token_ids:
        raise ValueError("an independently planned immutable prompt token snapshot is required")
    for token in expected_prompt_token_ids:
        _nonnegative_integer(token, "expected prompt token ID")
    if not isinstance(output.prompt_token_ids, Sequence) or isinstance(output.prompt_token_ids, (str, bytes, bytearray)):
        raise ValueError("native prompt token IDs are required")
    prompt_ids = tuple(output.prompt_token_ids)
    for token in prompt_ids:
        _nonnegative_integer(token, "native prompt token ID")
    if prompt_ids != expected_prompt_token_ids:
        raise ValueError("native prompt token identity mismatch")
    if len(prompt_ids) > profile.max_model_len - profile.max_new_tokens:
        raise ValueError("native prompt exceeds the profile token envelope")
    if not isinstance(output.outputs, Sequence) or len(output.outputs) != profile.samples_per_item:
        raise ValueError("missing or unexpected native samples")
    indexed = {}
    for completion in output.outputs:
        _nonnegative_integer(completion.index, "native sample index")
        if completion.index >= profile.samples_per_item or completion.index in indexed:
            raise ValueError("duplicate or unexpected native sample index")
        if not isinstance(completion.finish_reason, str) or completion.finish_reason not in _VLLM_FINISH_REASONS:
            raise ValueError("unfinished or unsupported native finish reason")
        if not isinstance(completion.token_ids, Sequence) or isinstance(completion.token_ids, (str, bytes, bytearray)):
            raise ValueError("native generated token IDs must be a sequence of integers")
        tokens = tuple(completion.token_ids)
        if len(tokens) > profile.max_new_tokens:
            raise ValueError("native generation exceeds the profile token envelope")
        stop = completion.stop_reason
        if stop is not None:
            if isinstance(stop, str):
                if stop not in profile.stop_sequences:
                    raise ValueError("native stop string is not declared in the profile")
            elif type(stop) is not int or stop not in profile.eos_token_ids:
                raise ValueError("native stop token is not declared in the profile")
        indexed[completion.index] = GenerationRecord(
            experiment_id, candidate_id, profile.sha256,
            SampleKey(item.item_id, completion.index, profile.sampling_seed),
            len(prompt_ids), tokens, completion.text, _VLLM_FINISH_REASONS[completion.finish_reason],
            thinking_open_from_prompt=thinking_open_from_prompt,
            prompt_token_ids=prompt_ids, backend_request_id=output.request_id,
            backend_finish_reason=completion.finish_reason, backend_stop_reason=stop,
        )
    return tuple(indexed[index] for index in range(profile.samples_per_item))


def record_vllm_generations(
    item: EvaluationItem,
    output: VllmRequestOutput,
    profile: "EvaluationProfile",
    *,
    experiment_id: str,
    candidate_id: str,
    expected_request_id: str,
    expected_prompt_token_ids: tuple[int, ...],
    thinking_open_from_prompt: bool,
    backend_version: str,
    run_identity: "EvaluationRunIdentity | None" = None,
) -> tuple[GenerationRecord, ...]:
    """Snapshot complete native vLLM outputs; declarations do not validate an engine."""
    return _record_native_generations(
        item,
        output,
        profile,
        expected_backend="vllm",
        experiment_id=experiment_id,
        candidate_id=candidate_id,
        expected_request_id=expected_request_id,
        expected_prompt_token_ids=expected_prompt_token_ids,
        thinking_open_from_prompt=thinking_open_from_prompt,
        backend_version=backend_version,
        run_identity=run_identity,
    )


def record_transformers_generations(
    item: EvaluationItem,
    output: VllmRequestOutput,
    profile: "EvaluationProfile",
    *,
    experiment_id: str,
    candidate_id: str,
    expected_request_id: str,
    expected_prompt_token_ids: tuple[int, ...],
    thinking_open_from_prompt: bool,
    backend_version: str,
    run_identity: "EvaluationRunIdentity | None" = None,
) -> tuple[GenerationRecord, ...]:
    """Snapshot complete HuggingFace transformers outputs for CPU wiring or exploratory CUDA profiles."""
    return _record_native_generations(
        item,
        output,
        profile,
        expected_backend="transformers",
        experiment_id=experiment_id,
        candidate_id=candidate_id,
        expected_request_id=expected_request_id,
        expected_prompt_token_ids=expected_prompt_token_ids,
        thinking_open_from_prompt=thinking_open_from_prompt,
        backend_version=backend_version,
        run_identity=run_identity,
    )


def _health_contract(health: GenerationHealth | None) -> tuple[str, bool, str | None, str | None] | None:
    if health is None:
        return None
    return health.observation_version, health.thinking.required, health.repetition.spec_sha256 if health.repetition is not None else None, health.token_tail.spec_sha256 if health.token_tail is not None else None


def pair_generation_records(
    baseline: Iterable[GenerationRecord],
    candidate: Iterable[GenerationRecord],
    *,
    expected_keys: Iterable[SampleKey],
) -> tuple[tuple[GenerationRecord, GenerationRecord], ...]:
    """Require the independently planned key set, not just equal output lengths."""
    expected = tuple(expected_keys)
    if not expected or any(not isinstance(key, SampleKey) for key in expected):
        raise ValueError("expected keys must be a nonempty collection of SampleKeys")
    if len(set(expected)) != len(expected):
        raise ValueError("duplicate expected sample key")
    indexed = []
    for label, records in (("baseline", baseline), ("candidate", candidate)):
        mapping = {}
        identities = set()
        for record in records:
            if not isinstance(record, GenerationRecord):
                raise ValueError(f"{label} contains an invalid generation record")
            if record.key in mapping:
                raise ValueError(f"{label} duplicate sample key: {record.key}")
            identities.add((record.experiment_id, record.candidate_id, record.profile_id, _health_contract(record.health)))
            mapping[record.key] = record
        if set(mapping) != set(expected):
            raise ValueError(f"{label} has missing or unexpected sample keys")
        if len(identities) != 1:
            raise ValueError(f"{label} mixes experiment, candidate, profile, or health identities")
        indexed.append(mapping)
    pairs = []
    for key in sorted(expected):
        original, edited = indexed[0][key], indexed[1][key]
        if (original.experiment_id, original.profile_id, original.prompt_tokens, original.prompt_token_ids, original.thinking_open_from_prompt) != (
            edited.experiment_id, edited.profile_id, edited.prompt_tokens, edited.prompt_token_ids, edited.thinking_open_from_prompt
        ):
            raise ValueError(f"paired experiment/profile/prompt mismatch: {key}")
        if _health_contract(original.health) != _health_contract(edited.health):
            raise ValueError(f"paired health observation contract mismatch: {key}")
        pairs.append((original, edited))
    return tuple(pairs)


@dataclass(frozen=True)
class EvaluationProfile:
    track: Literal["source_reproduction", "validated_repair"]
    task: Literal["math500", "gsm8k", "ifeval", "deepmath", "polaris", "bigcodebench"]
    model_repo: str
    model_revision: str
    tokenizer_repo: str
    tokenizer_revision: str
    chat_template_sha256: str
    backend: str
    backend_version: str
    grader: str
    grader_version: str
    dependency_lock_sha256: str
    eos_token_ids: tuple[int, ...]
    stop_sequences: tuple[str, ...] = ()
    dtype: str = "bfloat16"
    thinking: bool = True
    add_generation_prompt: bool = True
    temperature: float = 0.6
    top_p: float = 0.95
    top_k: int = 20
    presence_penalty: float = 1.5
    max_new_tokens: int = 32768
    max_model_len: int = 34816
    engine_seed: int = 0
    sampling_seed: int = 0
    samples_per_item: int = 4
    seed_policy: str = "engine_and_sampling_seed"
    prompt_template: str = "math_qwen_boxed_v1"
    extraction_version: str = "source-v1"
    schema_version: int = field(default=1, init=False)

    def __post_init__(self) -> None:
        if self.track not in ("source_reproduction", "validated_repair"):
            raise ValueError("unknown evaluation track")
        if self.task not in ("math500", "gsm8k", "ifeval", "deepmath", "polaris", "bigcodebench"):
            raise ValueError("unknown evaluation task")
        for name in ("model_repo", "tokenizer_repo", "backend", "backend_version",
                     "grader", "grader_version", "dtype", "seed_policy", "prompt_template", "extraction_version"):
            _required_text(getattr(self, name), name)
        for name in ("model_revision", "tokenizer_revision"):
            value = getattr(self, name)
            if not isinstance(value, str) or len(value) != 40 or any(character not in "0123456789abcdef" for character in value):
                raise ValueError(f"{name} must be an exact lowercase 40-digit revision")
        for name in ("chat_template_sha256", "dependency_lock_sha256"):
            value = getattr(self, name)
            if not isinstance(value, str) or len(value) != 64 or any(character not in "0123456789abcdef" for character in value):
                raise ValueError(f"{name} must be a lowercase SHA-256")
        for name in ("thinking", "add_generation_prompt"):
            if type(getattr(self, name)) is not bool:
                raise ValueError(f"{name} must be a boolean")
        for name in ("temperature", "top_p", "presence_penalty"):
            value = getattr(self, name)
            if type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError(f"{name} must be finite")
        if self.temperature < 0 or not 0 < self.top_p <= 1 or not -2 <= self.presence_penalty <= 2:
            raise ValueError("invalid decoding range")
        for name in ("top_k", "max_new_tokens", "max_model_len", "samples_per_item", "engine_seed", "sampling_seed"):
            _nonnegative_integer(getattr(self, name), name)
        if not self.top_k or not self.max_new_tokens or not self.samples_per_item or self.max_model_len <= self.max_new_tokens:
            raise ValueError("invalid sample count, token limits, or top_k")
        if not isinstance(self.eos_token_ids, tuple) or not self.eos_token_ids:
            raise ValueError("eos_token_ids must be a nonempty immutable tuple")
        for token in self.eos_token_ids:
            _nonnegative_integer(token, "EOS token ID")
        if len(set(self.eos_token_ids)) != len(self.eos_token_ids):
            raise ValueError("duplicate EOS token ID")
        if not isinstance(self.stop_sequences, tuple):
            raise ValueError("stop_sequences must be an immutable tuple")
        for stop in self.stop_sequences:
            _required_text(stop, "stop sequence")
        if self.track == "source_reproduction":
            if self.task in ("deepmath", "polaris", "bigcodebench"):
                raise ValueError(f"{self.task} is not a frozen source_reproduction task")
            if (self.model_repo, self.model_revision, self.tokenizer_repo, self.tokenizer_revision) != (
                SOURCE_MODEL_REPO, SOURCE_MODEL_REVISION, SOURCE_MODEL_REPO, SOURCE_MODEL_REVISION
            ):
                raise ValueError("source-reproduction model/tokenizer identity does not match the pinned source")
            if self.task in ("math500", "gsm8k") and (self.grader, self.grader_version) != ("math-verify", "0.9.0"):
                raise ValueError("source math grader must be math-verify 0.9.0")
            if self.task == "ifeval" and self.grader != "ifeval-strict":
                raise ValueError("source IFEval grader must use strict prompt-level checking")
            expected_samples = 4 if self.task == "math500" else 2
            expected_template = "ifeval_user_v1" if self.task == "ifeval" else "math_qwen_boxed_v1"
            if (self.dtype, self.thinking, self.add_generation_prompt, self.temperature,
                self.top_p, self.top_k, self.presence_penalty, self.max_new_tokens,
                self.max_model_len, self.engine_seed, self.sampling_seed, self.samples_per_item,
                self.prompt_template, self.extraction_version, self.stop_sequences, self.seed_policy) != (
                "bfloat16", True, True, 0.6, 0.95, 20, 1.5, 32768, 34816, 0, 0,
                expected_samples, expected_template, "source-v1", (), "engine_and_sampling_seed"
            ):
                raise ValueError("source-reproduction protocol settings do not match the pinned source")

    def qwen35_chat_template_kwargs(self, *, chat_template_sha256: str) -> dict[str, object]:
        if (self.tokenizer_repo, self.tokenizer_revision) != (SOURCE_MODEL_REPO, SOURCE_MODEL_REVISION):
            raise ValueError("chat template requires the pinned Qwen3.5 tokenizer declaration")
        if type(chat_template_sha256) is not str or chat_template_sha256 != self.chat_template_sha256 or chat_template_sha256 != SOURCE_CHAT_TEMPLATE_SHA256:
            raise ValueError("chat template hash does not match the reviewed pinned template")
        if not self.add_generation_prompt:
            raise ValueError("chat template handoff requires an assistant generation prompt")
        return {"tokenize": True, "return_dict": False, "add_generation_prompt": True,
                "enable_thinking": self.thinking}

    def vllm_sampling_kwargs(self, *, backend_version: str) -> dict[str, object]:
        if type(backend_version) is not str or self.backend != "vllm" or self.backend_version != backend_version:
            raise ValueError("native backend/version does not match the profile")
        if self.seed_policy != "engine_and_sampling_seed":
            raise ValueError("unsupported native sampling seed policy")
        is_greedy = self.temperature == 0.0
        return {
            "n": self.samples_per_item,
            "temperature": 0.0 if is_greedy else self.temperature,
            "top_p": 1.0 if is_greedy else self.top_p,
            "top_k": -1 if is_greedy else self.top_k,
            "presence_penalty": self.presence_penalty,
            "max_tokens": self.max_new_tokens,
            "seed": self.sampling_seed,
            "stop": list(self.stop_sequences),
            "stop_token_ids": list(self.eos_token_ids),
            "ignore_eos": False,
        }

    def transformers_sampling_kwargs(self, *, backend_version: str) -> dict[str, object]:
        if type(backend_version) is not str or self.backend != "transformers" or self.backend_version != backend_version:
            raise ValueError("transformers backend/version does not match the profile")
        if self.track == "source_reproduction":
            raise ValueError("transformers backend cannot be used for strict source_reproduction profiles")
        if self.seed_policy != "engine_and_sampling_seed":
            raise ValueError("unsupported native sampling seed policy")
        return {
            "num_return_sequences": self.samples_per_item,
            "do_sample": self.temperature > 0.0,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "top_k": self.top_k,
            "max_new_tokens": self.max_new_tokens,
            "eos_token_id": list(self.eos_token_ids),
            "seed": self.sampling_seed,
        }

    @property
    def sha256(self) -> str:
        return hashlib.sha256(record_to_json(self).encode("utf-8")).hexdigest()


def record_to_json(record: EvaluationItem | GenerationRecord | EvaluationProfile) -> str:
    names = {EvaluationItem: "evaluation_item", GenerationRecord: "generation", EvaluationProfile: "evaluation_profile"}
    if type(record) not in names:
        raise ValueError("unsupported record type")
    payload = asdict(record)
    if isinstance(record, EvaluationItem):
        payload["instructions"] = [
            {"instruction_id": instruction.instruction_id, "kwargs": json.loads(instruction.kwargs_json)}
            for instruction in record.instructions
        ]
    payload["record_type"] = names[type(record)]
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)


def record_from_json(text: str) -> EvaluationItem | GenerationRecord | EvaluationProfile:
    payload = json.loads(text, object_pairs_hook=_unique_object, parse_constant=_reject_constant)
    if not isinstance(payload, dict) or type(payload.get("schema_version")) is not int:
        raise ValueError("a versioned record object is required")
    if payload.pop("schema_version") != 1:
        raise ValueError("unsupported record schema version")
    record_type = payload.pop("record_type", None)
    try:
        if record_type == "evaluation_item":
            payload["messages"] = _chat_messages(payload.get("messages", []))
            payload["instructions"] = _instruction_specs(payload.get("instructions", []))
            return EvaluationItem(**payload)
        if record_type == "generation":
            payload["key"] = SampleKey(**payload["key"])
            if payload.get("prompt_token_ids") is not None:
                if not isinstance(payload["prompt_token_ids"], list):
                    raise ValueError("prompt_token_ids must be a JSON array")
                payload["prompt_token_ids"] = tuple(payload["prompt_token_ids"])
            if payload.get("quality") is not None:
                if not isinstance(payload["quality"], dict):
                    raise ValueError("quality must be a JSON object")
                outcomes = payload["quality"].get("instruction_following", [])
                if not isinstance(outcomes, list):
                    raise ValueError("instruction_following must be a JSON array")
                payload["quality"]["instruction_following"] = tuple(outcomes)
                payload["quality"] = QualityObservation(**payload["quality"])
            if payload.get("health") is not None:
                if not isinstance(payload["health"], dict):
                    raise ValueError("health must be a JSON object")
                if not isinstance(payload["health"].get("thinking"), dict):
                    raise ValueError("health.thinking must be a JSON object")
                payload["health"]["thinking"] = ThinkingObservation(**payload["health"]["thinking"])
                repetition = payload["health"].get("repetition")
                if repetition is not None:
                    if not isinstance(repetition, dict) or not isinstance(repetition.get("spans"), list):
                        raise ValueError("Repetition observation requires a JSON object with span array")
                    repetition["spans"] = tuple(RepetitionSpan(**span) for span in repetition["spans"])
                    payload["health"]["repetition"] = RepetitionObservation(**repetition)
                token_tail = payload["health"].get("token_tail")
                if token_tail is not None:
                    if not isinstance(token_tail, dict):
                        raise ValueError("Token-tail observation requires a JSON object")
                    payload["health"]["token_tail"] = TokenTailObservation(**token_tail)
                payload["health"] = GenerationHealth(**payload["health"])
            tokens = payload["generated_token_ids"]
            if not isinstance(tokens, list):
                raise ValueError("generated_token_ids must be a JSON array")
            payload["generated_token_ids"] = tuple(tokens)
            return GenerationRecord(**payload)
        if record_type == "evaluation_profile":
            for name in ("eos_token_ids", "stop_sequences"):
                if not isinstance(payload[name], list):
                    raise ValueError(f"{name} must be a JSON array")
                payload[name] = tuple(payload[name])
            return EvaluationProfile(**payload)
    except (KeyError, TypeError, AttributeError) as error:
        raise ValueError(f"invalid record fields: {error}") from error
    raise ValueError("unsupported record type")


@dataclass(frozen=True)
class DatasetManifest:
    items: tuple[EvaluationItem, ...]
    schema_version: int = field(default=1, init=False)

    def __post_init__(self) -> None:
        if not isinstance(self.items, tuple) or not self.items or any(
            not isinstance(item, EvaluationItem) for item in self.items
        ):
            raise ValueError("dataset items must be a nonempty immutable tuple")
        identities = set()
        content_roles = {}
        for item in self.items:
            if item.item_id in identities:
                raise ValueError(f"duplicate item ID: {item.item_id}")
            identities.add(item.item_id)
            content = (item.prompt, item.messages)
            if content in content_roles and content_roles[content] != item.role:
                raise ValueError("exact prompt overlap across dataset roles")
            content_roles[content] = item.role

    @property
    def sha256(self) -> str:
        payload = {
            "schema_version": self.schema_version,
            "items": [json.loads(record_to_json(item)) for item in sorted(self.items, key=lambda item: item.item_id)],
        }
        data = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
        return hashlib.sha256(data).hexdigest()


@dataclass(frozen=True)
class SourceGsm8kProjection:
    raw_manifest: DatasetManifest
    expected_item_count: int
    projected_manifest: DatasetManifest = field(init=False)
    id_mapping: tuple[tuple[str, str], ...] = field(init=False)
    source_evaluator_revision: str = field(default=SOURCE_MATHQA_REVISION, init=False)
    rule_version: str = field(default="gsm8k-test-last-delimiter-v1", init=False)
    schema_version: int = field(default=1, init=False)

    def __post_init__(self) -> None:
        if (type(self.raw_manifest) is not DatasetManifest
                or type(self.raw_manifest.items) is not tuple
                or type(self.raw_manifest.schema_version) is not int or self.raw_manifest.schema_version != 1
                or type(self.expected_item_count) is not int
                or not 0 < self.expected_item_count <= 1319
                or len(self.raw_manifest.items) != self.expected_item_count):
            raise ValueError("Source GSM8K projection requires a bounded complete raw declaration")
        total_bytes = 0
        for item in self.raw_manifest.items:
            if (type(item) is not EvaluationItem
                    or any(type(getattr(item, name)) is not str for name in
                           ("item_id", "source", "source_revision", "role", "prompt", "reference_answer"))
                      or len(item.item_id) != 20
                    or item.source != "openai/gsm8k:main/test"
                    or item.source_revision != SOURCE_GSM8K_REVISION or item.role != "benchmark"
                    or type(item.schema_version) is not int or item.schema_version != 1
                    or type(item.messages) is not tuple or type(item.instructions) is not tuple
                    or item.messages != () or item.instructions != ()
                    or any(getattr(item, name) is not None for name in
                           ("evaluator_id", "subject", "length_group"))):
                raise ValueError("Source GSM8K projection requires pinned literal benchmark-only raw items")
            for text in (item.prompt, item.reference_answer):
                if len(text) > 65536:
                    raise ValueError("Source GSM8K projection text exceeds the 64-KiB UTF-8 budget")
                size = len(text.encode("utf-8"))
                total_bytes += size
                if size > 65536 or total_bytes > _GSM8K_PROJECTION_TOTAL_BYTES:
                    raise ValueError("Source GSM8K projection text exceeds the UTF-8 byte budget")
        by_id = {item.item_id: item for item in self.raw_manifest.items}
        raw_ids = tuple(f"gsm8k-main-test-{index:04d}" for index in range(self.expected_item_count))
        if len(by_id) != self.expected_item_count or set(by_id) != set(raw_ids):
            raise ValueError("Source GSM8K projection requires independently expected contiguous raw IDs")
        projected = []
        mapping = []
        for index, raw_id in enumerate(raw_ids):
            item = by_id[raw_id]
            answer = item.reference_answer.split("####")[-1].strip().replace(",", "")
            if not answer.strip():
                raise ValueError("Source GSM8K projection produced an empty reference")
            source_id = f"gsm8k_test_{index}"
            projected.append(EvaluationItem(
                source_id, item.source, item.source_revision, item.role,
                item.prompt, answer, evaluator_id="source-mathqa-is-correct",
            ))
            mapping.append((raw_id, source_id))
        object.__setattr__(self, "projected_manifest", DatasetManifest(tuple(projected)))
        object.__setattr__(self, "id_mapping", tuple(mapping))

    @property
    def scope(self) -> str:
        return "declared_source_format_only_not_data_admission"

    @property
    def sha256(self) -> str:
        payload = {"schema_version": self.schema_version, "record_type": "source_gsm8k_projection",
                   "raw_manifest_sha256": self.raw_manifest.sha256,
                   "projected_manifest_sha256": self.projected_manifest.sha256,
                   "expected_item_count": self.expected_item_count, "id_mapping": self.id_mapping,
                   "source_evaluator_revision": self.source_evaluator_revision,
                   "rule_version": self.rule_version}
        return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()

    def to_json(self) -> str:
        payload = {"schema_version": self.schema_version, "record_type": "source_gsm8k_projection",
                   "scope": self.scope, "sha256": self.sha256,
                   "raw_manifest_sha256": self.raw_manifest.sha256,
                   "projected_manifest_sha256": self.projected_manifest.sha256,
                   "expected_item_count": self.expected_item_count, "id_mapping": self.id_mapping,
                   "source_evaluator_revision": self.source_evaluator_revision,
                   "rule_version": self.rule_version,
                   "raw_items": [json.loads(record_to_json(item)) for item in
                                 sorted(self.raw_manifest.items, key=lambda item: item.item_id)]}
        text = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
        if len(text.encode("utf-8")) > _GSM8K_PROJECTION_JSON_BYTES:
            raise ValueError("Projection JSON exceeds the two-MiB UTF-8 budget")
        return text

    @classmethod
    def from_json(cls, text: str, *, expected_sha256: str) -> "SourceGsm8kProjection":
        if (type(expected_sha256) is not str or len(expected_sha256) != 64
                or any(character not in "0123456789abcdef" for character in expected_sha256)):
            raise ValueError("Expected projection identity must be a canonical SHA-256")
        if (type(text) is not str or len(text) > _GSM8K_PROJECTION_JSON_BYTES
                or len(text.encode("utf-8")) > _GSM8K_PROJECTION_JSON_BYTES):
            raise ValueError("Projection JSON exceeds the two-MiB UTF-8 budget")
        try:
            payload = json.loads(text, object_pairs_hook=_unique_object, parse_constant=_reject_constant)
        except (json.JSONDecodeError, RecursionError) as error:
            raise ValueError("Invalid projection JSON") from error
        fields = {"schema_version", "record_type", "scope", "sha256", "raw_manifest_sha256",
                  "projected_manifest_sha256", "expected_item_count", "id_mapping",
                  "source_evaluator_revision", "rule_version", "raw_items"}
        if type(payload) is not dict or set(payload) != fields:
            raise ValueError("Projection JSON requires exact declaration fields")
        if (type(payload["schema_version"]) is not int or payload["schema_version"] != 1
                or payload["record_type"] != "source_gsm8k_projection"
                or payload["scope"] != "declared_source_format_only_not_data_admission"):
            raise ValueError("Unsupported projection schema/type/scope")
        if payload["sha256"] != expected_sha256:
            raise ValueError("Projection JSON identity/declaration mismatch")
        raw_fields = {"schema_version", "record_type", "item_id", "source", "source_revision", "role",
                      "prompt", "reference_answer", "evaluator_id", "subject", "length_group",
                      "messages", "instructions"}
        raw_items = payload["raw_items"]
        if (type(payload["expected_item_count"]) is not int or not 0 < payload["expected_item_count"] <= 1319
            or type(raw_items) is not list or len(raw_items) != payload["expected_item_count"]
                or any(type(item) is not dict or set(item) != raw_fields
                       or item["record_type"] != "evaluation_item" or item["messages"] != []
                       or item["instructions"] != [] for item in raw_items)):
            raise ValueError("Projection JSON requires complete bounded literal raw items")
        try:
            items = tuple(record_from_json(json.dumps(item, allow_nan=False)) for item in raw_items)
        except (TypeError, RecursionError) as error:
            raise ValueError("Invalid nested projection declarations") from error
        projection = cls(DatasetManifest(items), payload["expected_item_count"])
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
        if expected_sha256 != projection.sha256 or canonical != projection.to_json():
            raise ValueError("Projection JSON identity/declaration mismatch")
        return projection


@dataclass(frozen=True)
class EvaluationRunIdentity:
    dataset: DatasetManifest
    profile: EvaluationProfile
    code_revision: str
    schema_version: int = field(default=1, init=False)

    def __post_init__(self) -> None:
        if type(self.dataset) is not DatasetManifest or type(self.profile) is not EvaluationProfile:
            raise ValueError("Evaluation run requires frozen dataset/profile declarations")
        if not isinstance(self.code_revision, str) or len(self.code_revision) != 40 or any(character not in "0123456789abcdef" for character in self.code_revision):
            raise ValueError("Evaluation run requires an exact code revision")
        if self.profile.seed_policy != "engine_and_sampling_seed" or len(self.dataset.items) * self.profile.samples_per_item > 4096:
            raise ValueError("Evaluation run requires a bounded declared sampling schedule")

    @property
    def scope(self) -> str:
        return "declared_data_profile_code_only"

    @property
    def sha256(self) -> str:
        payload = {"schema_version": self.schema_version, "record_type": "evaluation_run_identity",
                   "dataset_sha256": self.dataset.sha256, "profile_sha256": self.profile.sha256,
                   "code_revision": self.code_revision}
        return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()

    @property
    def expected_keys(self) -> tuple[SampleKey, ...]:
        return tuple(sorted(SampleKey(item.item_id, index, self.profile.sampling_seed)
                            for item in self.dataset.items for index in range(self.profile.samples_per_item)))

    def validate_generation(self, item: EvaluationItem, generation: GenerationRecord) -> None:
        self.validate_item(item)
        if not isinstance(generation, GenerationRecord):
            raise ValueError("A generation record is required for run validation")
        if generation.experiment_id != self.sha256 or generation.profile_id != self.profile.sha256:
            raise ValueError("Generation does not identify the frozen evaluation run/profile")
        if generation.key.item_id != item.item_id or generation.key.sample_index >= self.profile.samples_per_item or generation.key.seed != self.profile.sampling_seed:
            raise ValueError("Generation sample is outside the frozen run schedule")

    def validate_item(self, item: EvaluationItem) -> None:
        if not isinstance(item, EvaluationItem) or item not in self.dataset.items:
            raise ValueError("Evaluation item does not match the frozen run dataset")

    def snapshot_prompt_contexts(
        self, expected_prompt_contexts: dict[str, tuple[tuple[int, ...], bool]] | None,
        *, limits: "BatchLimits | None" = None,
    ) -> dict[str, tuple[tuple[int, ...], bool]] | None:
        if limits is not None and type(limits) is not BatchLimits:
            raise ValueError("Batch limits must be a BatchLimits instance")
        if expected_prompt_contexts is None:
            return None
        if (type(expected_prompt_contexts) is not dict or len(expected_prompt_contexts) > len(self.dataset.items)
                or any(type(item_id) is not str for item_id in expected_prompt_contexts)
                or set(expected_prompt_contexts) != {item.item_id for item in self.dataset.items}):
            raise ValueError("Independent prompt/context expectations require complete plain item mappings")
        prompt_contexts = {}
        is_long_coding = (
            self.profile.track == "validated_repair"
            and self.profile.task == "bigcodebench"
            and self.profile.prompt_template.startswith("coding_agentic_long_")
        )
        max_prompt_cap = 262144 if is_long_coding else 65536
        limit = min(max_prompt_cap, self.profile.max_model_len - self.profile.max_new_tokens)
        max_tokens = 262144 if limits is None else limits.max_total_tokens
        total_tokens = 0
        for item_id, context in expected_prompt_contexts.items():
            if type(context) is not tuple or len(context) != 2:
                raise ValueError("Independent prompt/context expectations require immutable pairs")
            token_ids, thinking_open = context
            if type(token_ids) is not tuple or not 0 < len(token_ids) <= limit or type(thinking_open) is not bool:
                raise ValueError("Independent prompt/context expectations require bounded token tuples and boolean context")
            total_tokens += len(token_ids) * self.profile.samples_per_item
            if total_tokens > max_tokens:
                raise ValueError("Independent prompt/context expectations exceed the batch token envelope")
            if any(type(token) is not int or token < 0 for token in token_ids):
                raise ValueError("Independent prompt/context expectations require nonnegative integer IDs")
            prompt_contexts[item_id] = (token_ids, thinking_open)
        return prompt_contexts

    def validate_generations(
        self, generations: Sequence[GenerationRecord], *, candidate_id: str,
        expected_prompt_contexts: dict[str, tuple[tuple[int, ...], bool]] | None = None,
        limits: "BatchLimits | None" = None,
    ) -> tuple[GenerationRecord, ...]:
        if limits is not None and type(limits) is not BatchLimits:
            raise ValueError("Batch limits must be a BatchLimits instance")
        _required_text(candidate_id, "candidate_id")
        max_samples = 4096 if limits is None else limits.max_samples
        max_tokens = 262144 if limits is None else limits.max_total_tokens
        max_text_bytes = 1048576 if limits is None else limits.max_total_text_bytes
        if type(generations) not in (tuple, list) or not 0 < len(generations) <= max_samples or any(not isinstance(record, GenerationRecord) for record in generations):
            raise ValueError("Run batch requires a bounded plain record tuple/list")
        prompt_contexts = self.snapshot_prompt_contexts(expected_prompt_contexts, limits=limits)
        records = tuple(generations)
        total_tokens = 0
        total_chars = 0
        total_utf8_bytes = 0
        for record in records:
            total_tokens += record.prompt_tokens + len(record.generated_token_ids)
            total_chars += len(record.generated_text)
            total_utf8_bytes += len(record.generated_text.encode("utf-8"))
            if total_tokens > max_tokens or total_chars > max_text_bytes or total_utf8_bytes > max_text_bytes:
                raise ValueError("Run batch exceeds its aggregate token/text envelope")
        pairs = pair_generation_records(records, records, expected_keys=self.expected_keys)
        items = {item.item_id: item for item in self.dataset.items}
        contexts = {}
        for record, _ in pairs:
            self.validate_generation(items[record.key.item_id], record)
            if record.candidate_id != candidate_id:
                raise ValueError("Run batch candidate identity mismatch")
            if record.prompt_token_ids is None or type(record.thinking_open_from_prompt) is not bool:
                raise ValueError("Run batch requires complete prompt snapshot/context")
            if record.prompt_tokens > self.profile.max_model_len - self.profile.max_new_tokens or len(record.generated_token_ids) > self.profile.max_new_tokens:
                raise ValueError("Run batch exceeds the declared profile token envelope")
            if record.backend_stop_reason is not None and record.backend_stop_reason not in (self.profile.stop_sequences if isinstance(record.backend_stop_reason, str) else self.profile.eos_token_ids):
                raise ValueError("Run batch native stop detail is not declared in the profile")
            context = (record.prompt_token_ids, record.thinking_open_from_prompt)
            if prompt_contexts is not None and context != prompt_contexts[record.key.item_id]:
                raise ValueError("Run batch does not match independent prompt/context expectations")
            if record.key.item_id in contexts and contexts[record.key.item_id] != context:
                raise ValueError("Run batch samples disagree on item prompt/context")
            contexts[record.key.item_id] = context
            if record.health is not None and record.health.thinking.required != self.profile.thinking:
                raise ValueError("Run batch health thinking policy does not match the profile")
            token_tail = record.health.token_tail if record.health is not None else None
            if token_tail is not None and token_tail.status == "complete":
                eos_excluded = bool(record.generated_token_ids and record.finish_reason == "stop" and record.generated_token_ids[-1] in self.profile.eos_token_ids)
                if token_tail.terminal_eos_excluded != eos_excluded:
                    raise ValueError("Run batch token-tail terminal EOS does not match the frozen profile")
        return tuple(record for record, _ in pairs)

    def to_json(self, *, max_bytes: int = 1048576) -> str:
        if type(max_bytes) is not int or not 0 < max_bytes <= _MAX_RUN_MANIFEST_BYTES:
            raise ValueError("Run JSON byte budget must be a positive integer within the manifest limit")
        payload = {"schema_version": self.schema_version, "record_type": "evaluation_run_identity",
                   "scope": self.scope, "dataset_sha256": self.dataset.sha256,
                   "profile_sha256": self.profile.sha256, "sha256": self.sha256,
                   "code_revision": self.code_revision,
                   "items": [json.loads(record_to_json(item)) for item in sorted(self.dataset.items, key=lambda item: item.item_id)],
                   "profile": json.loads(record_to_json(self.profile))}
        text = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
        if len(text.encode("utf-8")) > max_bytes:
            raise ValueError("Run JSON exceeds the UTF-8 budget")
        return text

    @classmethod
    def from_json(cls, text: str, *, expected_sha256: str | None = None, max_bytes: int = 1048576) -> "EvaluationRunIdentity":
        if type(max_bytes) is not int or not 0 < max_bytes <= _MAX_RUN_MANIFEST_BYTES:
            raise ValueError("Run JSON byte budget must be a positive integer within the manifest limit")
        if not isinstance(text, str) or len(text) > max_bytes or len(text.encode("utf-8")) > max_bytes:
            raise ValueError("Run JSON exceeds the UTF-8 budget")
        if expected_sha256 is not None and (not isinstance(expected_sha256, str) or len(expected_sha256) != 64 or any(character not in "0123456789abcdef" for character in expected_sha256)):
            raise ValueError("Expected run identity must be a canonical SHA-256")
        try:
            payload = json.loads(text, object_pairs_hook=_unique_object, parse_constant=_reject_constant)
        except (json.JSONDecodeError, RecursionError) as error:
            raise ValueError("Invalid run JSON") from error
        fields = {"schema_version", "record_type", "scope", "dataset_sha256", "profile_sha256",
                  "sha256", "code_revision", "items", "profile"}
        if not isinstance(payload, dict) or set(payload) != fields:
            raise ValueError("Run JSON requires exact declaration fields")
        if type(payload["schema_version"]) is not int or payload["schema_version"] != 1 or payload["record_type"] != "evaluation_run_identity" or payload["scope"] != "declared_data_profile_code_only":
            raise ValueError("Unsupported run schema/type/scope")
        if not isinstance(payload["items"], list) or not 0 < len(payload["items"]) <= 4096 or not isinstance(payload["profile"], dict):
            raise ValueError("Run JSON requires bounded item/profile declarations")
        try:
            items = tuple(record_from_json(json.dumps(item, allow_nan=False)) for item in payload["items"])
            profile = record_from_json(json.dumps(payload["profile"], allow_nan=False))
        except (TypeError, RecursionError) as error:
            raise ValueError("Invalid nested run declarations") from error
        if any(type(item) is not EvaluationItem for item in items) or type(profile) is not EvaluationProfile:
            raise ValueError("Run JSON requires evaluation items and a profile")
        identity = cls(DatasetManifest(items), profile, payload["code_revision"])
        if payload["dataset_sha256"] != identity.dataset.sha256 or payload["profile_sha256"] != identity.profile.sha256 or payload["sha256"] != identity.sha256 or (expected_sha256 is not None and expected_sha256 != identity.sha256):
            raise ValueError("Run JSON identity mismatch")
        return identity


@dataclass(frozen=True)
class BatchLimits:
    """Explicit bounded envelope for batch validation, grading, diagnosis, and streaming JSONL."""

    max_samples: int = 16
    max_total_tokens: int = 262144
    max_total_text_bytes: int = 1048576
    max_jsonl_bytes: int = 4194304
    max_line_bytes: int = 1048576
    max_run_manifest_bytes: int = 1048576
    max_prompt_context_bytes: int = 1048576

    def __post_init__(self) -> None:
        bounds = (
            ("max_samples", self.max_samples, _MAX_BATCH_SAMPLES),
            ("max_total_tokens", self.max_total_tokens, _MAX_BATCH_TOKENS),
            ("max_total_text_bytes", self.max_total_text_bytes, _MAX_BATCH_TEXT_BYTES),
            ("max_jsonl_bytes", self.max_jsonl_bytes, _MAX_JSONL_BYTES),
            ("max_line_bytes", self.max_line_bytes, _MAX_JSONL_LINE_BYTES),
            ("max_run_manifest_bytes", self.max_run_manifest_bytes, _MAX_RUN_MANIFEST_BYTES),
            ("max_prompt_context_bytes", self.max_prompt_context_bytes, _MAX_PROMPT_CONTEXT_BYTES),
        )
        for name, value, ceiling in bounds:
            if type(value) is not int or not 0 < value <= ceiling:
                raise ValueError(f"BatchLimits.{name} must be a positive integer at most {ceiling}")
        if self.max_line_bytes > self.max_jsonl_bytes:
            raise ValueError("BatchLimits.max_line_bytes cannot exceed max_jsonl_bytes")

    @classmethod
    def strict_default(cls) -> "BatchLimits":
        return cls()

    @classmethod
    def for_run(cls, run_identity: EvaluationRunIdentity) -> "BatchLimits":
        if type(run_identity) is not EvaluationRunIdentity:
            raise ValueError("Profile-derived BatchLimits requires a frozen EvaluationRunIdentity")
        sample_count = len(run_identity.expected_keys)
        if not 0 < sample_count <= _MAX_BATCH_SAMPLES:
            raise ValueError("Run sample count exceeds supported BatchLimits ceiling")
        item_count = len(run_identity.dataset.items)
        max_total_tokens = min(_MAX_BATCH_TOKENS, max(262144, sample_count * run_identity.profile.max_model_len))
        max_total_text_bytes = min(_MAX_BATCH_TEXT_BYTES, max(1048576, sample_count * run_identity.profile.max_new_tokens * 32))
        max_line_bytes = min(_MAX_JSONL_LINE_BYTES, max(1048576, run_identity.profile.max_model_len * 192))
        max_jsonl_bytes = min(_MAX_JSONL_BYTES, max(4194304, sample_count * max_line_bytes))
        max_run_manifest_bytes = min(_MAX_RUN_MANIFEST_BYTES, max(1048576, item_count * 32768))
        prompt_budget_tokens = max(0, run_identity.profile.max_model_len - run_identity.profile.max_new_tokens)
        per_item_prompt_bytes = max(65536, prompt_budget_tokens * 10)
        max_prompt_context_bytes = min(_MAX_PROMPT_CONTEXT_BYTES, max(1048576, item_count * per_item_prompt_bytes))
        return cls(
            max_samples=max(16, sample_count),
            max_total_tokens=max_total_tokens,
            max_total_text_bytes=max_total_text_bytes,
            max_jsonl_bytes=max_jsonl_bytes,
            max_line_bytes=max_line_bytes,
            max_run_manifest_bytes=max_run_manifest_bytes,
            max_prompt_context_bytes=max_prompt_context_bytes,
        )


def iter_generation_records_jsonl(
    path: str | Path, *, limits: BatchLimits | None = None,
) -> Iterator[GenerationRecord]:
    """Stream validated generation records from a regular non-symlink UTF-8 JSONL file."""
    if limits is not None and type(limits) is not BatchLimits:
        raise ValueError("Streaming JSONL reader requires a BatchLimits instance")
    max_samples = 128 if limits is None else limits.max_samples
    max_jsonl_bytes = 4194304 if limits is None else limits.max_jsonl_bytes
    max_line_bytes = 1048576 if limits is None else limits.max_line_bytes
    flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(os.fspath(path), flags)
    try:
        file_stat = os.fstat(fd)
        if not stat.S_ISREG(file_stat.st_mode):
            raise ValueError("Recorded input must be a regular non-symlink file")
        if file_stat.st_size > max_jsonl_bytes:
            raise ValueError("Recorded input exceeds its byte budget")
        stream = os.fdopen(fd, "rb")
    except BaseException:
        os.close(fd)
        raise
    count = 0
    total_bytes = 0
    with stream:
        while True:
            raw_line = stream.readline(max_line_bytes + 1)
            if not raw_line:
                break
            total_bytes += len(raw_line)
            if total_bytes > max_jsonl_bytes:
                raise ValueError("Recorded input exceeds its byte budget")
            stripped = raw_line.rstrip(b"\r\n")
            if len(stripped) > max_line_bytes or (len(raw_line) > max_line_bytes and not raw_line.endswith((b"\n", b"\r"))):
                raise ValueError("Generation JSONL line exceeds its byte budget")
            if not stripped.strip():
                raise ValueError("Generation JSONL requires nonempty bounded records")
            count += 1
            if count > max_samples:
                raise ValueError(f"Generation JSONL exceeds the {max_samples}-record budget")
            record = record_from_json(stripped.decode("utf-8"))
            if type(record) is not GenerationRecord:
                raise ValueError("Generation JSONL must contain only generation records")
            yield record
    if count == 0:
        raise ValueError("Generation JSONL requires at least one nonempty bounded record")


def load_generation_records_jsonl(
    path: str | Path, *, limits: BatchLimits | None = None,
) -> tuple[GenerationRecord, ...]:
    """Load validated generation records via the bounded streaming JSONL reader."""
    return tuple(iter_generation_records_jsonl(path, limits=limits))


@dataclass(frozen=True)
class DatasetOverlap:
    left_item_id: str
    right_item_id: str
    left_role: DatasetRole
    right_role: DatasetRole
    kind: Literal["normalized_exact", "near_duplicate"]
    similarity: float


@dataclass(frozen=True)
class DatasetOverlapAudit:
    dataset_sha256: str
    near_duplicate_threshold: float
    compared_pairs: int
    findings: tuple[DatasetOverlap, ...]
    normalization: str = "nfkc-lower-whitespace-v1"
    similarity_method: str = "difflib-sequence-autojunk-disabled-v1"
    schema_version: int = field(default=1, init=False)

    @property
    def review_required(self) -> bool:
        return bool(self.findings)


def extract_quarantined_prompt_hashes(text: str, *, expected_raw_sha256: str) -> tuple[str, str]:
    if type(expected_raw_sha256) is not str or len(expected_raw_sha256) != 64 or any(
        character not in "0123456789abcdef" for character in expected_raw_sha256
    ):
        raise ValueError("quarantine requires an independent canonical raw SHA-256")
    if type(text) is not str or len(text) > 65536:
        raise ValueError("quarantine JSON input exceeds its text budget")
    try:
        if len(text.encode("utf-8")) > 65536:
            raise ValueError("quarantine JSON byte budget")
        payload = json.loads(text, object_pairs_hook=_unique_object, parse_constant=_reject_constant)
    except (ValueError, UnicodeError, RecursionError):
        raise ValueError("quarantine requires bounded strict JSON") from None
    if type(payload) not in (dict, list):
        raise ValueError("quarantine JSON requires an object or array")
    stack = [(payload, 0)]
    nodes = 0
    candidates = 0
    candidate_bytes = 0
    matches = set()
    try:
        while stack:
            value, depth = stack.pop()
            nodes += 1
            if depth > 32 or nodes > 4096:
                raise ValueError("quarantine JSON work budget exceeded")
            if type(value) is float and not math.isfinite(value):
                raise ValueError("quarantine JSON contains nonfinite numbers")
            if type(value) is str:
                value.encode("utf-8")
            if type(value) is dict:
                for key, entry in value.items():
                    key.encode("utf-8")
                    if key in {"problem", "question", "prompt"} and type(entry) not in (dict, list):
                        if type(entry) is not str or not entry.strip():
                            raise ValueError("quarantine question candidate must be nonempty text")
                        encoded = entry.encode("utf-8")
                        candidates += 1
                        candidate_bytes += len(encoded)
                        if len(encoded) > 16384 or candidates > 128 or candidate_bytes > 65536:
                            raise ValueError("quarantine question candidate budget exceeded")
                        if hashlib.sha256(encoded).hexdigest() == expected_raw_sha256:
                            matches.add(entry)
                    stack.append((entry, depth + 1))
            elif type(value) is list:
                stack.extend((entry, depth + 1) for entry in value)
        if len(matches) != 1:
            raise ValueError("quarantine requires one independently matched question")
        question = next(iter(matches))
        normalized = " ".join(unicodedata.normalize("NFKC", question).lower().split())
        encoded = normalized.encode("utf-8")
        if not encoded or len(encoded) > 16384:
            raise ValueError("quarantine normalized question budget exceeded")
        return expected_raw_sha256, hashlib.sha256(encoded).hexdigest()
    except UnicodeError:
        raise ValueError("quarantine requires valid UTF-8 question text") from None


def audit_dataset_overlaps(
    dataset: DatasetManifest,
    *,
    near_duplicate_threshold: float = 0.9,
    max_comparisons: int = 100000,
    max_prompt_characters: int = 16384,
    quarantined_prompt_sha256: tuple[str, ...] = (),
    quarantined_normalized_prompt_sha256: tuple[str, ...] = (),
) -> DatasetOverlapAudit:
    """Review overlaps; quarantine hashes bind raw or nfkc-lower-whitespace-v1 user text."""
    if not isinstance(dataset, DatasetManifest):
        raise ValueError("a validated dataset manifest is required")
    for markers in (quarantined_prompt_sha256, quarantined_normalized_prompt_sha256):
        if type(markers) is not tuple or len(markers) > 4096 or any(type(digest) is not str or len(digest) != 64 or any(character not in "0123456789abcdef" for character in digest) for digest in markers):
            raise ValueError("quarantine requires at most 4096 immutable canonical SHA-256 markers")
        if len(set(markers)) != len(markers):
            raise ValueError("duplicate quarantine marker")
    quarantined = set(quarantined_prompt_sha256)
    normalized_quarantined = set(quarantined_normalized_prompt_sha256)
    if type(near_duplicate_threshold) not in (int, float) or not math.isfinite(near_duplicate_threshold) or not 0 < near_duplicate_threshold <= 1:
        raise ValueError("near_duplicate_threshold must be finite and in (0, 1]")
    _nonnegative_integer(max_comparisons, "max_comparisons")
    _nonnegative_integer(max_prompt_characters, "max_prompt_characters")
    if not max_prompt_characters:
        raise ValueError("max_prompt_characters must be positive")
    groups = {}
    for item in sorted(dataset.items, key=lambda item: item.item_id):
        groups.setdefault(item.role, []).append(item)
    group_pairs = tuple(combinations(sorted(groups), 2))
    planned_comparisons = sum(len(groups[left]) * len(groups[right]) for left, right in group_pairs)
    if planned_comparisons > max_comparisons:
        raise ValueError("cross-role comparison budget exceeded; no partial audit returned")
    normalized = {}
    for item in dataset.items:
        messages = item.messages or (ChatMessage("user", item.prompt),)
        if sum(len(message.content) for message in messages) > max_prompt_characters:
            raise ValueError("prompt character budget exceeded; no partial audit returned")
        if quarantined and any(message.role == "user" and hashlib.sha256(message.content.encode("utf-8")).hexdigest() in quarantined for message in messages):
            raise ValueError("Known-exposed user prompt requires quarantine; no audit returned")
        payload = [
            (message.role, " ".join(unicodedata.normalize("NFKC", message.content).lower().split()))
            for message in messages
        ]
        if sum(len(content) for _, content in payload) > max_prompt_characters:
            raise ValueError("normalized prompt character budget exceeded; no partial audit returned")
        if normalized_quarantined and any(role == "user" and hashlib.sha256(content.encode("utf-8")).hexdigest() in normalized_quarantined for role, content in payload):
            raise ValueError("Known-exposed normalized user prompt requires quarantine; no audit returned")
        normalized[item.item_id] = json.dumps(payload, ensure_ascii=True, separators=(",", ":"))
    findings = []
    for left_role, right_role in group_pairs:
        for left, right in product(groups[left_role], groups[right_role]):
            left_text, right_text = normalized[left.item_id], normalized[right.item_id]
            score = SequenceMatcher(None, left_text, right_text, autojunk=False).ratio()
            if score >= near_duplicate_threshold:
                findings.append(DatasetOverlap(
                    left.item_id, right.item_id, left.role, right.role,
                    "normalized_exact" if left_text == right_text else "near_duplicate", score
                ))
    return DatasetOverlapAudit(dataset.sha256, near_duplicate_threshold, planned_comparisons, tuple(findings))
