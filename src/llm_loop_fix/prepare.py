"""Deterministic MIT GSM8K pilot and disjoint train-split preparation for NGC + CPU workflows."""

from dataclasses import asdict, dataclass, field
import hashlib
import json
import math
import os
from pathlib import Path
import stat
import tempfile
from typing import Any, Callable, Literal, Sequence
import unicodedata

from .evaluation import (
    build_agentic_coding_prompt,
    build_coding_prompt,
    build_math_prompt,
    format_agentic_coding_prompt_template,
    parse_agentic_coding_context_tokens,
)
from .records import (
    BatchLimits,
    DatasetManifest,
    EvaluationItem,
    EvaluationProfile,
    EvaluationRunIdentity,
    SOURCE_CHAT_TEMPLATE_SHA256,
    SOURCE_GSM8K_REVISION,
    SOURCE_MODEL_REPO,
    SOURCE_MODEL_REVISION,
    SourceGsm8kProjection,
    _reject_constant,
    _split_jsonl_lines,
    _unique_object,
)
from .runner import QWEN35_EXPECTED_EOS_TOKEN_IDS

_MAX_GSM8K_INPUT_BYTES = 32 * 1048576
_MAX_GSM8K_ROWS = 10000
_MAX_DEEPMATH_INPUT_BYTES = 256 * 1048576
_MAX_DEEPMATH_ROWS = 120000
MIT_DEEPMATH_SOURCE = "zwhe99/DeepMath-103K:train"
MIT_DEEPMATH_REVISION = "d5c865cdfbd4244cfeeec669bc7c7173a552a8f8"
APACHE_POLARIS_SOURCE = "POLARIS-Project/Polaris-Dataset-53K:train"
APACHE_POLARIS_REVISION = "296f8e34132e63f4a1d70e0dcc8bddebb43f03e4"
APACHE_BIGCODEBENCH_SOURCE = "bigcode/bigcodebench:v0.1.4"
APACHE_BIGCODEBENCH_REVISION = "b74c0d0bf70d2c0bc459be537895cca163007f1a"


def _validate_sha256(value: str, label: str) -> str:
    if type(value) is not str or len(value) != 64 or any(ch not in "0123456789abcdef" for ch in value):
        raise ValueError(f"{label} must be a canonical 64-character lowercase SHA-256")
    return value


def _validate_git_commit(value: str) -> str:
    if type(value) is not str or len(value) != 40 or any(ch not in "0123456789abcdef" for ch in value):
        raise ValueError("git_commit must be a canonical 40-character lowercase SHA-1")
    return value


def _validate_quarantine_markers(markers: Sequence[str], label: str) -> tuple[str, ...]:
    if type(markers) not in (tuple, list) or len(markers) > 4096:
        raise ValueError(f"{label} must be a bounded tuple/list of at most 4096 SHA-256 digests")
    validated = tuple(_validate_sha256(m, label) for m in markers)
    if len(set(validated)) != len(validated):
        raise ValueError(f"{label} contains duplicate SHA-256 markers")
    return validated


def _normalize_question(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).lower().split())


def _extract_gsm8k_answer(raw_answer: str) -> str:
    if type(raw_answer) is not str or "####" not in raw_answer:
        raise ValueError("GSM8K row answer must be a string containing the '####' delimiter")
    extracted = raw_answer.split("####")[-1].strip().replace(",", "")
    if not extracted:
        raise ValueError("GSM8K row produced an empty extracted reference answer")
    return extracted


def _read_regular_utf8_text(path: Path, *, max_bytes: int) -> str:
    flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(os.fspath(path), flags)
    try:
        file_stat = os.fstat(fd)
        if not stat.S_ISREG(file_stat.st_mode):
            raise ValueError(f"Input dataset must be a regular non-symlink file: {path}")
        stream = os.fdopen(fd, "rb")
    except BaseException:
        os.close(fd)
        raise
    with stream:
        raw = stream.read(max_bytes + 1)
    if len(raw) > max_bytes:
        raise ValueError(f"Input dataset exceeds {max_bytes}-byte budget: {path}")
    return raw.decode("utf-8")


def load_gsm8k_jsonl(path: str | Path) -> tuple[tuple[str, str], ...]:
    """Load (question, raw_answer) pairs from a regular non-symlink GSM8K JSONL file."""
    text = _read_regular_utf8_text(Path(path), max_bytes=_MAX_GSM8K_INPUT_BYTES)
    lines = _split_jsonl_lines(text)
    if not lines:
        raise ValueError("GSM8K JSONL input must be nonempty")
    rows: list[tuple[str, str]] = []
    for line_no, raw_line in enumerate(lines, 1):
        if not raw_line.strip():
            raise ValueError(f"Blank line {line_no} in GSM8K JSONL input")
        if len(rows) >= _MAX_GSM8K_ROWS:
            raise ValueError(f"GSM8K JSONL exceeds {_MAX_GSM8K_ROWS}-row bound")
        try:
            obj = json.loads(raw_line, object_pairs_hook=_unique_object, parse_constant=_reject_constant)
        except (json.JSONDecodeError, RecursionError) as error:
            raise ValueError(f"Invalid JSON on line {line_no} of GSM8K JSONL") from error
        if type(obj) is not dict:
            raise ValueError(f"Line {line_no} of GSM8K JSONL must be a JSON object")
        question = obj.get("question")
        answer = obj.get("answer")
        if type(question) is not str or not question.strip():
            raise ValueError(f"Line {line_no} of GSM8K JSONL requires a nonempty string 'question'")
        _extract_gsm8k_answer(answer)
        rows.append((question, answer))
    return tuple(rows)


def _atomic_write_utf8(path: Path, text: str) -> str:
    if path.is_symlink():
        raise ValueError(f"Refusing to overwrite symlink output path: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = text.encode("utf-8")
    fd, tmp_name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=os.fspath(path.parent))
    try:
        try:
            stream = os.fdopen(fd, "wb")
        except BaseException:
            os.close(fd)
            raise
        with stream:
            stream.write(encoded)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp_name, os.fspath(path))
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
    return hashlib.sha256(encoded).hexdigest()


def _check_quarantine(
    question: str,
    quarantined_raw: set[str],
    quarantined_norm: set[str],
) -> None:
    if quarantined_raw:
        raw_digest = hashlib.sha256(question.encode("utf-8")).hexdigest()
        if raw_digest in quarantined_raw:
            raise ValueError("Known-exposed prompt matches quarantined raw SHA-256 marker")
    if quarantined_norm:
        norm_digest = hashlib.sha256(_normalize_question(question).encode("utf-8")).hexdigest()
        if norm_digest in quarantined_norm:
            raise ValueError("Known-exposed prompt matches quarantined normalized SHA-256 marker")


CLEAN_CORPUS_PROFILES = ("v1_thinking", "v2_greedy_nothink")
V2_CLEAN_MAX_NEW_TOKENS = 2048


def _build_local_tokenizer_renderer(
    tokenizer_path: str | Path,
    *,
    expected_chat_template_sha256: str | None,
    enable_thinking: bool = True,
) -> Callable[[str], tuple[tuple[int, ...], bool]]:
    from transformers import AutoTokenizer

    if type(enable_thinking) is not bool:
        raise ValueError("enable_thinking must be a boolean")
    target = Path(tokenizer_path)
    if target.is_symlink():
        raise ValueError(f"Tokenizer path must not be a symlink: {target}")
    tokenizer = AutoTokenizer.from_pretrained(os.fspath(target), local_files_only=True, trust_remote_code=False)
    template = getattr(tokenizer, "chat_template", None)
    if expected_chat_template_sha256 is not None:
        observed = hashlib.sha256(template.encode("utf-8")).hexdigest() if isinstance(template, str) else None
        if observed != expected_chat_template_sha256:
            raise ValueError(
                f"Tokenizer chat_template SHA-256 mismatch: expected {expected_chat_template_sha256}, observed {observed}"
            )

    def render(prompt: str) -> tuple[tuple[int, ...], bool]:
        messages = [{"role": "user", "content": prompt}]
        rendered_text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=enable_thinking,
        )
        thinking_open = (
            isinstance(rendered_text, str)
            and "<think>" in rendered_text
            and "</think>" not in rendered_text.rsplit("<think>", 1)[-1]
        )
        token_ids = tokenizer.apply_chat_template(
            messages, tokenize=True, return_dict=False, add_generation_prompt=True, enable_thinking=enable_thinking,
        )
        if isinstance(token_ids, dict) or hasattr(token_ids, "get"):
            token_ids = token_ids.get("input_ids")
        if not isinstance(token_ids, (list, tuple)) or not token_ids:
            raise ValueError("Tokenizer failed to render nonempty prompt token IDs")
        return tuple(int(tok) for tok in token_ids), thinking_open

    return render


def _format_item_prompt_for_profile(identity: EvaluationRunIdentity, item: EvaluationItem) -> str:
    if item.prompt is None or not item.prompt.strip():
        raise ValueError(f"Item {item.item_id} requires a nonempty literal user prompt")
    profile = identity.profile
    if profile.task in ("math500", "gsm8k", "deepmath", "polaris") and profile.prompt_template == "math_qwen_boxed_v1" and not item.instructions:
        return build_math_prompt(item.prompt)
    if profile.task == "bigcodebench" and profile.prompt_template == "coding_python_v1" and not item.instructions:
        return build_coding_prompt(item.prompt)
    if profile.task == "bigcodebench" and profile.track == "validated_repair" and not item.instructions:
        agentic_tokens = parse_agentic_coding_context_tokens(profile.prompt_template)
        if agentic_tokens is not None:
            return build_agentic_coding_prompt(item.prompt, target_tokens=agentic_tokens, seed_key=item.item_id)
    if profile.task == "ifeval" and profile.prompt_template == "ifeval_user_v1":
        return item.prompt
    raise ValueError(f"Unsupported task/prompt_template combination: {profile.task}/{profile.prompt_template}")


def _render_and_write_run_bundle(
    identity: EvaluationRunIdentity,
    out_dir: Path,
    renderer: Callable[[str], tuple[tuple[int, ...], bool]],
    *,
    require_thinking_open: bool = True,
) -> "PreparedRunArtifact":
    limits = BatchLimits.for_run(identity)
    raw_contexts: dict[str, tuple[tuple[int, ...], bool]] = {}
    serializable_contexts: dict[str, list[Any]] = {}
    for item in identity.dataset.items:
        formatted_prompt = _format_item_prompt_for_profile(identity, item)
        token_ids, thinking_open = renderer(formatted_prompt)
        if not isinstance(token_ids, (list, tuple)) or not token_ids or any(type(t) is not int or t < 0 for t in token_ids):
            raise ValueError(f"Renderer returned invalid token IDs for item {item.item_id}")
        if type(thinking_open) is not bool:
            raise ValueError(f"Renderer returned non-boolean thinking_open for item {item.item_id}")
        if require_thinking_open and not thinking_open:
            raise ValueError(f"Rendered prompt for item {item.item_id} did not leave <think> open")
        ids_tuple = tuple(token_ids)
        raw_contexts[item.item_id] = (ids_tuple, thinking_open)
        serializable_contexts[item.item_id] = [list(ids_tuple), thinking_open]

    # Validate prompt contexts through the exact EvaluationRunIdentity snapshot gate.
    identity.snapshot_prompt_contexts(raw_contexts, limits=limits)

    run_text = identity.to_json(max_bytes=limits.max_run_manifest_bytes)
    prompts_text = json.dumps(serializable_contexts, sort_keys=True, separators=(",", ":"), allow_nan=False)
    if len(prompts_text.encode("utf-8")) > limits.max_prompt_context_bytes:
        raise ValueError("Serialized prompt contexts exceed BatchLimits.max_prompt_context_bytes")

    run_path = out_dir / "run.json"
    prompts_path = out_dir / "prompts.json"
    _atomic_write_utf8(run_path, run_text)
    prompts_sha256 = _atomic_write_utf8(prompts_path, prompts_text)
    return PreparedRunArtifact(
        role=identity.dataset.items[0].role,
        run_path=str(run_path),
        run_sha256=identity.sha256,
        prompts_path=str(prompts_path),
        prompts_sha256=prompts_sha256,
        item_count=len(identity.dataset.items),
        sample_count=len(identity.expected_keys),
        dataset_sha256=identity.dataset.sha256,
        profile_sha256=identity.profile.sha256,
    )


@dataclass(frozen=True)
class PreparedRunArtifact:
    """Pinned manifest and prompt-context bundle written for a single run role."""

    role: str
    run_path: str
    run_sha256: str
    prompts_path: str
    prompts_sha256: str
    item_count: int
    sample_count: int
    dataset_sha256: str
    profile_sha256: str


@dataclass(frozen=True)
class PreparedPilotReceipt:
    """Receipt emitted after preparing a WP02a MIT GSM8K behavioral pilot."""

    mode: str
    seed: int
    source_rows_total: int
    selected_item_count: int
    projection_sha256: str
    artifact: PreparedRunArtifact
    commands: dict[str, str]
    schema_version: int = field(default=1, init=False)
    record_type: str = field(default="prepared_gsm8k_pilot", init=False)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class PreparedTrainSplitsReceipt:
    """Receipt emitted after partitioning local MIT math train rows into disjoint roles."""

    mode: str
    seed: int
    source_rows_total: int
    unique_rows_available: int
    artifacts: dict[str, PreparedRunArtifact]
    disjoint_verified: bool
    excluded_item_count: int = 0
    excluded_manifest_sha256s: tuple[str, ...] = ()
    schema_version: int = field(default=1, init=False)
    record_type: str = "prepared_gsm8k_train_splits"
    min_difficulty: float | None = None
    max_difficulty: float | None = None
    min_pass_rate: int | None = None
    max_pass_rate: int | None = None
    libs_mode: str | None = None
    context_target_tokens: int | None = None
    coding_temperature: float | None = None

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["excluded_manifest_sha256s"] = list(self.excluded_manifest_sha256s)
        if self.min_difficulty is None:
            payload.pop("min_difficulty", None)
        if self.max_difficulty is None:
            payload.pop("max_difficulty", None)
        if self.min_pass_rate is None:
            payload.pop("min_pass_rate", None)
        if self.max_pass_rate is None:
            payload.pop("max_pass_rate", None)
        if self.libs_mode is None:
            payload.pop("libs_mode", None)
        if self.context_target_tokens is None:
            payload.pop("context_target_tokens", None)
        if self.coding_temperature is None:
            payload.pop("coding_temperature", None)
        return payload


def prepare_gsm8k_pilot(
    gsm8k_test_jsonl: str | Path,
    output_dir: str | Path,
    *,
    tokenizer_path: str | Path | None = None,
    render_prompt_fn: Callable[[str], tuple[tuple[int, ...], bool]] | None = None,
    item_count: int | None = 32,
    seed: int = 0,
    samples_per_item: int = 2,
    backend: str = "vllm",
    backend_version: str = "0.20.1+7124b12a.nv26.5.50625635",
    dtype: str = "bfloat16",
    max_new_tokens: int = 32768,
    max_model_len: int = 34816,
    track: Literal["source_reproduction", "validated_repair"] = "source_reproduction",
    dependency_lock_sha256: str = "0" * 64,
    git_commit: str = "0" * 40,
    model_repo: str = SOURCE_MODEL_REPO,
    model_revision: str = SOURCE_MODEL_REVISION,
    chat_template_sha256: str = SOURCE_CHAT_TEMPLATE_SHA256,
    allow_unpinned_chat_template: bool = False,
    eos_token_ids: tuple[int, ...] = QWEN35_EXPECTED_EOS_TOKEN_IDS,
    quarantined_prompt_sha256: Sequence[str] = (),
    quarantined_normalized_prompt_sha256: Sequence[str] = (),
) -> PreparedPilotReceipt:
    """Freeze a bounded WP02a MIT GSM8K test pilot manifest and prompt contexts for NGC + CPU."""
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    if item_count is not None and (type(item_count) is not int or item_count < 1):
        raise ValueError("item_count must be a positive integer or None")
    if type(samples_per_item) is not int or not 1 <= samples_per_item <= 16:
        raise ValueError("samples_per_item must be an integer between 1 and 16")
    _validate_sha256(dependency_lock_sha256, "dependency_lock_sha256")
    _validate_sha256(chat_template_sha256, "chat_template_sha256")
    _validate_git_commit(git_commit)
    q_raw = set(_validate_quarantine_markers(quarantined_prompt_sha256, "quarantined_prompt_sha256"))
    q_norm = set(_validate_quarantine_markers(quarantined_normalized_prompt_sha256, "quarantined_normalized_prompt_sha256"))
    if (tokenizer_path is None) == (render_prompt_fn is None):
        raise ValueError("Provide exactly one of tokenizer_path or render_prompt_fn")

    rows = load_gsm8k_jsonl(gsm8k_test_jsonl)
    if len(rows) > 1319:
        raise ValueError("Source GSM8K test projection supports at most 1,319 rows")
    raw_items = tuple(
        EvaluationItem(
            f"gsm8k-main-test-{idx:04d}",
            "openai/gsm8k:main/test",
            SOURCE_GSM8K_REVISION,
            "benchmark",
            question,
            raw_answer,
        )
        for idx, (question, raw_answer) in enumerate(rows)
    )
    projection = SourceGsm8kProjection(DatasetManifest(raw_items), expected_item_count=len(raw_items))
    projected_items = projection.projected_manifest.items
    for item in projected_items:
        _check_quarantine(item.prompt, q_raw, q_norm)

    if item_count is None or item_count == len(projected_items):
        selected_items = projected_items
    else:
        if item_count > len(projected_items):
            raise ValueError(f"Requested item_count ({item_count}) exceeds available rows ({len(projected_items)})")
        ranked = sorted(
            projected_items,
            key=lambda it: hashlib.sha256(f"{seed}:{it.item_id}".encode("utf-8")).hexdigest(),
        )
        selected_items = tuple(sorted(ranked[:item_count], key=lambda it: it.item_id))

    profile = EvaluationProfile(
        track=track,
        task="gsm8k",
        model_repo=model_repo,
        model_revision=model_revision,
        tokenizer_repo=model_repo,
        tokenizer_revision=model_revision,
        chat_template_sha256=chat_template_sha256,
        backend=backend,
        backend_version=backend_version,
        dtype=dtype,
        max_new_tokens=max_new_tokens,
        max_model_len=max_model_len,
        grader="math-verify",
        grader_version="0.9.0",
        dependency_lock_sha256=dependency_lock_sha256,
        eos_token_ids=eos_token_ids,
        samples_per_item=samples_per_item,
    )
    identity = EvaluationRunIdentity(DatasetManifest(selected_items), profile, git_commit)

    renderer = (
        render_prompt_fn
        if render_prompt_fn is not None
        else _build_local_tokenizer_renderer(
            tokenizer_path,
            expected_chat_template_sha256=None if allow_unpinned_chat_template else chat_template_sha256,
        )
    )
    out = Path(output_dir)
    artifact = _render_and_write_run_bundle(identity, out, renderer, require_thinking_open=True)
    if backend == "llama_server":
        gen_base_cmd = (
            f"llm-loop-fix generate-gguf-records --run-manifest {artifact.run_path} "
            f"--expected-run-sha256 {artifact.run_sha256} "
            f"--expected-prompt-contexts {artifact.prompts_path} "
            f"--expected-prompt-contexts-sha256 {artifact.prompts_sha256} "
            f"--candidate-id base --server-url http://127.0.0.1:8080 "
            f"--backend-version {backend_version} "
            f"--output-jsonl {out / 'base.jsonl'} --telemetry-out {out / 'base.telemetry.json'}"
        )
        gen_edit_cmd = (
            f"llm-loop-fix generate-gguf-records --run-manifest {artifact.run_path} "
            f"--expected-run-sha256 {artifact.run_sha256} "
            f"--expected-prompt-contexts {artifact.prompts_path} "
            f"--expected-prompt-contexts-sha256 {artifact.prompts_sha256} "
            f"--candidate-id wp13_gguf_pinned --server-url http://127.0.0.1:8080 "
            f"--backend-version {backend_version} "
            f"--output-jsonl {out / 'edit.jsonl'} --telemetry-out {out / 'edit.telemetry.json'}"
        )
    else:
        gen_base_cmd = (
            f"llm-loop-fix generate-records --run-manifest {artifact.run_path} "
            f"--expected-run-sha256 {artifact.run_sha256} "
            f"--expected-prompt-contexts {artifact.prompts_path} "
            f"--expected-prompt-contexts-sha256 {artifact.prompts_sha256} "
            f"--candidate-id base --model /path/to/qwen35-base "
            f"--backend-version {backend_version} "
            f"--output-jsonl {out / 'base.jsonl'} --telemetry-out {out / 'base.telemetry.json'}"
        )
        gen_edit_cmd = (
            f"llm-loop-fix generate-records --run-manifest {artifact.run_path} "
            f"--expected-run-sha256 {artifact.run_sha256} "
            f"--expected-prompt-contexts {artifact.prompts_path} "
            f"--expected-prompt-contexts-sha256 {artifact.prompts_sha256} "
            f"--candidate-id wp01_replay --model /path/to/qwen35-wp01-replay "
            f"--backend-version {backend_version} "
            f"--output-jsonl {out / 'edit.jsonl'} --telemetry-out {out / 'edit.telemetry.json'}"
        )
    commands = {
        "ngc_generate_base": gen_base_cmd,
        "ngc_generate_edit": gen_edit_cmd,
        "cpu_compare": (
            f"llm-loop-fix compare-records --run-manifest {artifact.run_path} "
            f"--expected-run-sha256 {artifact.run_sha256} "
            f"--expected-prompt-contexts {artifact.prompts_path} "
            f"--expected-prompt-contexts-sha256 {artifact.prompts_sha256} "
            f"--baseline-generations {out / 'base.jsonl'} --baseline-candidate-id base "
            f"--candidate-generations {out / 'edit.jsonl'} --candidate-id wp01_replay "
            f"--envelope profile --allow-gsm8k-projection-bridge"
        ),
    }
    receipt = PreparedPilotReceipt(
        mode="pilot",
        seed=seed,
        source_rows_total=len(rows),
        selected_item_count=len(selected_items),
        projection_sha256=projection.sha256,
        artifact=artifact,
        commands=commands,
    )
    _atomic_write_utf8(
        out / "pilot_receipt.json",
        json.dumps(receipt.to_dict(), sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n",
    )
    return receipt


def _extract_excluded_manifest_markers(
    manifest_paths: Sequence[str | Path],
) -> tuple[tuple[str, ...], set[str], set[str]]:
    if type(manifest_paths) not in (tuple, list) or len(manifest_paths) > 64:
        raise ValueError("excluded_run_manifests must be a bounded tuple/list of at most 64 paths")
    manifest_shas: list[str] = []
    excluded_ids: set[str] = set()
    excluded_norm_digests: set[str] = set()
    for raw_path in manifest_paths:
        text = _read_regular_utf8_text(Path(raw_path), max_bytes=64 * 1048576)
        identity = EvaluationRunIdentity.from_json(text, max_bytes=64 * 1048576)
        manifest_shas.append(identity.sha256)
        for item in identity.dataset.items:
            excluded_ids.add(item.item_id)
            if item.prompt is not None:
                excluded_norm_digests.add(hashlib.sha256(_normalize_question(item.prompt).encode("utf-8")).hexdigest())
            for message in item.messages:
                excluded_norm_digests.add(hashlib.sha256(_normalize_question(message.content).encode("utf-8")).hexdigest())
    return tuple(sorted(set(manifest_shas))), excluded_ids, excluded_norm_digests


def prepare_gsm8k_train_splits(
    gsm8k_train_jsonl: str | Path,
    output_dir: str | Path,
    *,
    diagnostic_count: int = 64,
    development_count: int = 128,
    confirmation_count: int = 128,
    tokenizer_path: str | Path | None = None,
    render_prompt_fn: Callable[[str], tuple[tuple[int, ...], bool]] | None = None,
    seed: int = 0,
    samples_per_item: int = 2,
    backend: str = "vllm",
    backend_version: str = "0.20.1+7124b12a.nv26.5.50625635",
    dtype: str = "bfloat16",
    max_new_tokens: int = 32768,
    max_model_len: int = 34816,
    dependency_lock_sha256: str = "0" * 64,
    git_commit: str = "0" * 40,
    model_repo: str = SOURCE_MODEL_REPO,
    model_revision: str = SOURCE_MODEL_REVISION,
    chat_template_sha256: str = SOURCE_CHAT_TEMPLATE_SHA256,
    allow_unpinned_chat_template: bool = False,
    eos_token_ids: tuple[int, ...] = QWEN35_EXPECTED_EOS_TOKEN_IDS,
    quarantined_prompt_sha256: Sequence[str] = (),
    quarantined_normalized_prompt_sha256: Sequence[str] = (),
    excluded_run_manifests: Sequence[str | Path] = (),
    excluded_item_ids: Sequence[str] = (),
) -> PreparedTrainSplitsReceipt:
    """Deterministically partition MIT GSM8K train rows into strictly disjoint role manifests."""
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    for name, count in (
        ("diagnostic_count", diagnostic_count),
        ("development_count", development_count),
        ("confirmation_count", confirmation_count),
    ):
        if type(count) is not int or count < 1:
            raise ValueError(f"{name} must be a positive integer")
    if type(samples_per_item) is not int or not 1 <= samples_per_item <= 16:
        raise ValueError("samples_per_item must be an integer between 1 and 16")
    _validate_sha256(dependency_lock_sha256, "dependency_lock_sha256")
    _validate_sha256(chat_template_sha256, "chat_template_sha256")
    _validate_git_commit(git_commit)
    q_raw = set(_validate_quarantine_markers(quarantined_prompt_sha256, "quarantined_prompt_sha256"))
    q_norm = set(_validate_quarantine_markers(quarantined_normalized_prompt_sha256, "quarantined_normalized_prompt_sha256"))
    if type(excluded_item_ids) not in (tuple, list) or len(excluded_item_ids) > 10000:
        raise ValueError("excluded_item_ids must be a bounded tuple/list of at most 10000 item IDs")
    explicit_excluded_ids: set[str] = set()
    for raw_id in excluded_item_ids:
        if type(raw_id) is not str or not raw_id.strip():
            raise ValueError("excluded_item_ids entries must be nonempty strings")
        explicit_excluded_ids.add(raw_id.strip())
    excluded_manifest_shas, manifest_excluded_ids, manifest_excluded_norm_digests = (
        _extract_excluded_manifest_markers(excluded_run_manifests)
    )
    all_excluded_ids = explicit_excluded_ids | manifest_excluded_ids
    if (tokenizer_path is None) == (render_prompt_fn is None):
        raise ValueError("Provide exactly one of tokenizer_path or render_prompt_fn")

    rows = load_gsm8k_jsonl(gsm8k_train_jsonl)
    # Deduplicate by normalized question text in order-invariant manner and fail closed on quarantine hits.
    by_norm: dict[str, tuple[str, str]] = {}
    for question, raw_answer in rows:
        _check_quarantine(question, q_raw, q_norm)
        norm_q = _normalize_question(question)
        if not norm_q:
            raise ValueError("GSM8K train row produced an empty normalized question")
        extracted = _extract_gsm8k_answer(raw_answer)
        existing = by_norm.get(norm_q)
        if existing is None or question < existing[0]:
            by_norm[norm_q] = (question, extracted)

    excluded_count = 0
    if all_excluded_ids or manifest_excluded_norm_digests:
        filtered_by_norm: dict[str, tuple[str, str]] = {}
        for norm_q, pair in by_norm.items():
            norm_digest = hashlib.sha256(norm_q.encode("utf-8")).hexdigest()
            candidate_item_id = f"gsm8k-train-{norm_digest[:16]}"
            if candidate_item_id in all_excluded_ids or norm_digest in manifest_excluded_norm_digests:
                excluded_count += 1
                continue
            filtered_by_norm[norm_q] = pair
        by_norm = filtered_by_norm

    total_needed = diagnostic_count + development_count + confirmation_count
    if total_needed > len(by_norm):
        raise ValueError(
            f"Requested split total ({total_needed}) exceeds unique available train rows ({len(by_norm)})"
        )

    ordered_norms = sorted(
        by_norm,
        key=lambda norm_q: hashlib.sha256(f"{seed}:{norm_q}".encode("utf-8")).hexdigest(),
    )
    slices = {
        "diagnostic": ordered_norms[:diagnostic_count],
        "development": ordered_norms[diagnostic_count:diagnostic_count + development_count],
        "confirmation": ordered_norms[diagnostic_count + development_count:total_needed],
    }

    # Explicit pairwise disjointness verification across normalized prompts, item IDs, and excluded holdouts.
    seen_norms: set[str] = set()
    seen_ids: set[str] = set()
    role_items: dict[str, tuple[EvaluationItem, ...]] = {}
    for role, norm_list in slices.items():
        items_for_role = []
        for norm_q in norm_list:
            if norm_q in seen_norms:
                raise ValueError(f"Normalized prompt overlap detected while building {role} split")
            seen_norms.add(norm_q)
            question, answer = by_norm[norm_q]
            norm_digest = hashlib.sha256(norm_q.encode("utf-8")).hexdigest()
            item_id = f"gsm8k-train-{norm_digest[:16]}"
            if item_id in all_excluded_ids or norm_digest in manifest_excluded_norm_digests:
                raise ValueError(f"Excluded holdout item leaked into {role} split: {item_id}")
            if item_id in seen_ids:
                raise ValueError(f"Item ID collision detected while building {role} split: {item_id}")
            seen_ids.add(item_id)
            items_for_role.append(EvaluationItem(
                item_id,
                "openai/gsm8k:main/train",
                SOURCE_GSM8K_REVISION,
                role,
                question,
                answer,
                evaluator_id="math-verify",
            ))
        role_items[role] = tuple(sorted(items_for_role, key=lambda it: it.item_id))

    profile = EvaluationProfile(
        track="validated_repair",
        task="gsm8k",
        model_repo=model_repo,
        model_revision=model_revision,
        tokenizer_repo=model_repo,
        tokenizer_revision=model_revision,
        chat_template_sha256=chat_template_sha256,
        backend=backend,
        backend_version=backend_version,
        dtype=dtype,
        max_new_tokens=max_new_tokens,
        max_model_len=max_model_len,
        grader="math-verify",
        grader_version="0.9.0",
        dependency_lock_sha256=dependency_lock_sha256,
        eos_token_ids=eos_token_ids,
        samples_per_item=samples_per_item,
    )
    renderer = (
        render_prompt_fn
        if render_prompt_fn is not None
        else _build_local_tokenizer_renderer(
            tokenizer_path,
            expected_chat_template_sha256=None if allow_unpinned_chat_template else chat_template_sha256,
        )
    )

    out = Path(output_dir)
    artifacts: dict[str, PreparedRunArtifact] = {}
    for role in ("diagnostic", "development", "confirmation"):
        identity = EvaluationRunIdentity(DatasetManifest(role_items[role]), profile, git_commit)
        artifacts[role] = _render_and_write_run_bundle(identity, out / role, renderer, require_thinking_open=True)

    receipt = PreparedTrainSplitsReceipt(
        mode="train-splits",
        seed=seed,
        source_rows_total=len(rows),
        unique_rows_available=len(by_norm),
        artifacts=artifacts,
        disjoint_verified=True,
        excluded_item_count=excluded_count,
        excluded_manifest_sha256s=excluded_manifest_shas,
    )
    _atomic_write_utf8(
        out / "splits_receipt.json",
        json.dumps(receipt.to_dict(), sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n",
    )
    return receipt


def load_deepmath_jsonl(path: str | Path) -> tuple[tuple[str, str, float | None], ...]:
    """Load and validate a local MIT DeepMath-103K JSONL file with question/final_answer rows."""
    target = Path(path)
    if target.is_symlink():
        raise ValueError(f"DeepMath JSONL path must not be a symlink: {target}")
    fd = os.open(os.fspath(target), os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or not 0 < info.st_size <= _MAX_DEEPMATH_INPUT_BYTES:
            raise ValueError(f"DeepMath JSONL must be a regular file up to {_MAX_DEEPMATH_INPUT_BYTES} bytes: {target}")
        with os.fdopen(fd, "rb") as stream:
            raw = stream.read(_MAX_DEEPMATH_INPUT_BYTES + 1)
            fd = -1
    finally:
        if fd >= 0:
            os.close(fd)
    if len(raw) > _MAX_DEEPMATH_INPUT_BYTES:
        raise ValueError(f"DeepMath JSONL exceeded {_MAX_DEEPMATH_INPUT_BYTES} bytes: {target}")

    rows: list[tuple[str, str, float | None]] = []
    for line_no, line in enumerate(_split_jsonl_lines(raw.decode("utf-8")), 1):
        stripped = line.strip()
        if not stripped:
            continue
        parsed = json.loads(stripped, object_pairs_hook=_unique_object, parse_constant=_reject_constant)
        if not isinstance(parsed, dict):
            raise ValueError(f"DeepMath JSONL line {line_no} must be a JSON object")
        question = parsed.get("question")
        answer = parsed.get("final_answer")
        if type(question) is not str or not question.strip():
            raise ValueError(f"DeepMath JSONL line {line_no} is missing a nonempty string 'question'")
        if type(answer) is not str or not answer.strip():
            raise ValueError(f"DeepMath JSONL line {line_no} is missing a nonempty string 'final_answer'")
        raw_diff = parsed.get("difficulty")
        diff: float | None = None
        if raw_diff is not None and not isinstance(raw_diff, bool):
            val = float(raw_diff)
            if math.isfinite(val):
                diff = val
        rows.append((question, answer.strip(), diff))
        if len(rows) > _MAX_DEEPMATH_ROWS:
            raise ValueError(f"DeepMath JSONL exceeded {_MAX_DEEPMATH_ROWS} rows")
    if not rows:
        raise ValueError(f"DeepMath JSONL contains zero rows: {target}")
    return tuple(rows)


def prepare_deepmath_train_splits(
    deepmath_train_jsonl: str | Path,
    output_dir: str | Path,
    *,
    diagnostic_count: int = 32,
    development_count: int = 16,
    confirmation_count: int = 32,
    tokenizer_path: str | Path | None = None,
    render_prompt_fn: Callable[[str], tuple[tuple[int, ...], bool]] | None = None,
    seed: int = 0,
    samples_per_item: int = 2,
    min_difficulty: float | None = None,
    max_difficulty: float | None = None,
    backend: str = "vllm",
    backend_version: str = "0.20.1+7124b12a.nv26.5.50625635",
    dtype: str = "bfloat16",
    max_new_tokens: int = 32768,
    max_model_len: int = 34816,
    dependency_lock_sha256: str = "0" * 64,
    git_commit: str = "0" * 40,
    model_repo: str = SOURCE_MODEL_REPO,
    model_revision: str = SOURCE_MODEL_REVISION,
    chat_template_sha256: str = SOURCE_CHAT_TEMPLATE_SHA256,
    allow_unpinned_chat_template: bool = False,
    eos_token_ids: tuple[int, ...] = QWEN35_EXPECTED_EOS_TOKEN_IDS,
    quarantined_prompt_sha256: Sequence[str] = (),
    quarantined_normalized_prompt_sha256: Sequence[str] = (),
    excluded_run_manifests: Sequence[str | Path] = (),
    excluded_item_ids: Sequence[str] = (),
) -> PreparedTrainSplitsReceipt:
    """Deterministically partition MIT DeepMath-103K train rows into strictly disjoint role manifests."""
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    for name, count in (
        ("diagnostic_count", diagnostic_count),
        ("development_count", development_count),
        ("confirmation_count", confirmation_count),
    ):
        if type(count) is not int or count < 1:
            raise ValueError(f"{name} must be a positive integer")
    if type(samples_per_item) is not int or not 1 <= samples_per_item <= 16:
        raise ValueError("samples_per_item must be an integer between 1 and 16")
    for label, val in (("min_difficulty", min_difficulty), ("max_difficulty", max_difficulty)):
        if val is not None:
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
                raise ValueError(f"{label} must be None or a finite number")
    if min_difficulty is not None and max_difficulty is not None and float(min_difficulty) > float(max_difficulty):
        raise ValueError("min_difficulty must not exceed max_difficulty")
    min_d = float(min_difficulty) if min_difficulty is not None else None
    max_d = float(max_difficulty) if max_difficulty is not None else None

    _validate_sha256(dependency_lock_sha256, "dependency_lock_sha256")
    _validate_sha256(chat_template_sha256, "chat_template_sha256")
    _validate_git_commit(git_commit)
    q_raw = set(_validate_quarantine_markers(quarantined_prompt_sha256, "quarantined_prompt_sha256"))
    q_norm = set(_validate_quarantine_markers(quarantined_normalized_prompt_sha256, "quarantined_normalized_prompt_sha256"))
    if type(excluded_item_ids) not in (tuple, list) or len(excluded_item_ids) > 10000:
        raise ValueError("excluded_item_ids must be a bounded tuple/list of at most 10000 item IDs")
    explicit_excluded_ids: set[str] = set()
    for raw_id in excluded_item_ids:
        if type(raw_id) is not str or not raw_id.strip():
            raise ValueError("excluded_item_ids entries must be nonempty strings")
        explicit_excluded_ids.add(raw_id.strip())
    excluded_manifest_shas, manifest_excluded_ids, manifest_excluded_norm_digests = (
        _extract_excluded_manifest_markers(excluded_run_manifests)
    )
    all_excluded_ids = explicit_excluded_ids | manifest_excluded_ids
    if (tokenizer_path is None) == (render_prompt_fn is None):
        raise ValueError("Provide exactly one of tokenizer_path or render_prompt_fn")

    rows = load_deepmath_jsonl(deepmath_train_jsonl)
    by_norm: dict[str, tuple[str, str]] = {}
    for question, final_answer, diff in rows:
        if min_d is not None and (diff is None or diff < min_d):
            continue
        if max_d is not None and (diff is None or diff > max_d):
            continue
        _check_quarantine(question, q_raw, q_norm)
        norm_q = _normalize_question(question)
        if not norm_q:
            continue
        existing = by_norm.get(norm_q)
        if existing is None or question < existing[0]:
            by_norm[norm_q] = (question, final_answer)

    excluded_count = 0
    if all_excluded_ids or manifest_excluded_norm_digests:
        filtered_by_norm: dict[str, tuple[str, str]] = {}
        for norm_q, pair in by_norm.items():
            norm_digest = hashlib.sha256(norm_q.encode("utf-8")).hexdigest()
            candidate_item_id = f"deepmath-train-{norm_digest[:16]}"
            if candidate_item_id in all_excluded_ids or norm_digest in manifest_excluded_norm_digests:
                excluded_count += 1
                continue
            filtered_by_norm[norm_q] = pair
        by_norm = filtered_by_norm

    total_needed = diagnostic_count + development_count + confirmation_count
    if total_needed > len(by_norm):
        raise ValueError(
            f"Requested DeepMath split total ({total_needed}) exceeds unique available rows ({len(by_norm)})"
        )

    ordered_norms = sorted(
        by_norm,
        key=lambda norm_q: hashlib.sha256(f"{seed}:{norm_q}".encode("utf-8")).hexdigest(),
    )
    slices = {
        "diagnostic": ordered_norms[:diagnostic_count],
        "development": ordered_norms[diagnostic_count:diagnostic_count + development_count],
        "confirmation": ordered_norms[diagnostic_count + development_count:total_needed],
    }

    seen_norms: set[str] = set()
    seen_ids: set[str] = set()
    role_items: dict[str, tuple[EvaluationItem, ...]] = {}
    for role, norm_list in slices.items():
        items_for_role = []
        for norm_q in norm_list:
            if norm_q in seen_norms:
                raise ValueError(f"Normalized prompt overlap detected while building {role} split")
            seen_norms.add(norm_q)
            question, answer = by_norm[norm_q]
            norm_digest = hashlib.sha256(norm_q.encode("utf-8")).hexdigest()
            item_id = f"deepmath-train-{norm_digest[:16]}"
            if item_id in all_excluded_ids or norm_digest in manifest_excluded_norm_digests:
                raise ValueError(f"Excluded holdout item leaked into {role} split: {item_id}")
            if item_id in seen_ids:
                raise ValueError(f"Item ID collision detected while building {role} split: {item_id}")
            seen_ids.add(item_id)
            items_for_role.append(EvaluationItem(
                item_id,
                MIT_DEEPMATH_SOURCE,
                MIT_DEEPMATH_REVISION,
                role,
                question,
                answer,
                evaluator_id="math-verify",
            ))
        role_items[role] = tuple(sorted(items_for_role, key=lambda it: it.item_id))

    profile = EvaluationProfile(
        track="validated_repair",
        task="deepmath",
        model_repo=model_repo,
        model_revision=model_revision,
        tokenizer_repo=model_repo,
        tokenizer_revision=model_revision,
        chat_template_sha256=chat_template_sha256,
        backend=backend,
        backend_version=backend_version,
        dtype=dtype,
        max_new_tokens=max_new_tokens,
        max_model_len=max_model_len,
        grader="math-verify",
        grader_version="0.9.0",
        dependency_lock_sha256=dependency_lock_sha256,
        eos_token_ids=eos_token_ids,
        samples_per_item=samples_per_item,
    )
    renderer = (
        render_prompt_fn
        if render_prompt_fn is not None
        else _build_local_tokenizer_renderer(
            tokenizer_path,
            expected_chat_template_sha256=None if allow_unpinned_chat_template else chat_template_sha256,
        )
    )

    out = Path(output_dir)
    artifacts: dict[str, PreparedRunArtifact] = {}
    for role in ("diagnostic", "development", "confirmation"):
        identity = EvaluationRunIdentity(DatasetManifest(role_items[role]), profile, git_commit)
        artifacts[role] = _render_and_write_run_bundle(identity, out / role, renderer, require_thinking_open=True)

    receipt = PreparedTrainSplitsReceipt(
        mode="train-splits",
        seed=seed,
        source_rows_total=len(rows),
        unique_rows_available=len(by_norm),
        artifacts=artifacts,
        disjoint_verified=True,
        excluded_item_count=excluded_count,
        excluded_manifest_sha256s=excluded_manifest_shas,
        record_type="prepared_deepmath_train_splits",
        min_difficulty=min_d,
        max_difficulty=max_d,
    )
    _atomic_write_utf8(
        out / "splits_receipt.json",
        json.dumps(receipt.to_dict(), sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n",
    )
    return receipt


def load_polaris_jsonl(path: str | Path) -> tuple[tuple[str, str, int | None], ...]:
    """Load and validate a local Apache-2.0 Polaris-Dataset-53K JSONL file."""
    from .pilot import parse_polaris_pass_numerator

    target = Path(path)
    if target.is_symlink():
        raise ValueError(f"Polaris JSONL path must not be a symlink: {target}")
    fd = os.open(os.fspath(target), os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or not 0 < info.st_size <= _MAX_DEEPMATH_INPUT_BYTES:
            raise ValueError(f"Polaris JSONL must be a regular file up to {_MAX_DEEPMATH_INPUT_BYTES} bytes: {target}")
        with os.fdopen(fd, "rb") as stream:
            raw = stream.read(_MAX_DEEPMATH_INPUT_BYTES + 1)
            fd = -1
    finally:
        if fd >= 0:
            os.close(fd)
    if len(raw) > _MAX_DEEPMATH_INPUT_BYTES:
        raise ValueError(f"Polaris JSONL exceeded {_MAX_DEEPMATH_INPUT_BYTES} bytes: {target}")

    rows: list[tuple[str, str, int | None]] = []
    for line_no, line in enumerate(_split_jsonl_lines(raw.decode("utf-8")), 1):
        stripped = line.strip()
        if not stripped:
            continue
        parsed = json.loads(stripped, object_pairs_hook=_unique_object, parse_constant=_reject_constant)
        if not isinstance(parsed, dict):
            raise ValueError(f"Polaris JSONL line {line_no} must be a JSON object")
        problem = parsed.get("problem")
        answer = parsed.get("answer")
        if type(problem) is not str or not problem.strip():
            raise ValueError(f"Polaris JSONL line {line_no} is missing a nonempty string 'problem'")
        if type(answer) is not str or not answer.strip():
            raise ValueError(f"Polaris JSONL line {line_no} is missing a nonempty string 'answer'")
        pass_num = parse_polaris_pass_numerator(
            parsed.get("pass_rate_numerator") if "pass_rate_numerator" in parsed else parsed.get("difficulty")
        )
        rows.append((problem, answer.strip(), pass_num))
        if len(rows) > _MAX_DEEPMATH_ROWS:
            raise ValueError(f"Polaris JSONL exceeded {_MAX_DEEPMATH_ROWS} rows")
    if not rows:
        raise ValueError(f"Polaris JSONL contains zero rows: {target}")
    return tuple(rows)


def prepare_polaris_train_splits(
    polaris_train_jsonl: str | Path,
    output_dir: str | Path,
    *,
    diagnostic_count: int = 32,
    development_count: int = 16,
    confirmation_count: int = 32,
    tokenizer_path: str | Path | None = None,
    render_prompt_fn: Callable[[str], tuple[tuple[int, ...], bool]] | None = None,
    seed: int = 0,
    samples_per_item: int = 2,
    min_pass_rate: int | None = None,
    max_pass_rate: int | None = None,
    backend: str = "vllm",
    backend_version: str = "0.20.1+7124b12a.nv26.5.50625635",
    dtype: str = "bfloat16",
    max_new_tokens: int = 32768,
    max_model_len: int = 34816,
    dependency_lock_sha256: str = "0" * 64,
    git_commit: str = "0" * 40,
    model_repo: str = SOURCE_MODEL_REPO,
    model_revision: str = SOURCE_MODEL_REVISION,
    chat_template_sha256: str = SOURCE_CHAT_TEMPLATE_SHA256,
    allow_unpinned_chat_template: bool = False,
    eos_token_ids: tuple[int, ...] = QWEN35_EXPECTED_EOS_TOKEN_IDS,
    quarantined_prompt_sha256: Sequence[str] = (),
    quarantined_normalized_prompt_sha256: Sequence[str] = (),
    excluded_run_manifests: Sequence[str | Path] = (),
    excluded_item_ids: Sequence[str] = (),
) -> PreparedTrainSplitsReceipt:
    """Deterministically partition Apache-2.0 Polaris-Dataset-53K rows into strictly disjoint role manifests."""
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    for name, count in (
        ("diagnostic_count", diagnostic_count),
        ("development_count", development_count),
        ("confirmation_count", confirmation_count),
    ):
        if type(count) is not int or count < 1:
            raise ValueError(f"{name} must be a positive integer")
    if type(samples_per_item) is not int or not 1 <= samples_per_item <= 16:
        raise ValueError("samples_per_item must be an integer between 1 and 16")
    for label, val in (("min_pass_rate", min_pass_rate), ("max_pass_rate", max_pass_rate)):
        if val is not None and (type(val) is not int or not 0 <= val <= 7):
            raise ValueError(f"{label} must be None or an integer in 0..7")
    if min_pass_rate is not None and max_pass_rate is not None and min_pass_rate > max_pass_rate:
        raise ValueError("min_pass_rate must not exceed max_pass_rate")

    _validate_sha256(dependency_lock_sha256, "dependency_lock_sha256")
    _validate_sha256(chat_template_sha256, "chat_template_sha256")
    _validate_git_commit(git_commit)
    q_raw = set(_validate_quarantine_markers(quarantined_prompt_sha256, "quarantined_prompt_sha256"))
    q_norm = set(_validate_quarantine_markers(quarantined_normalized_prompt_sha256, "quarantined_normalized_prompt_sha256"))
    if type(excluded_item_ids) not in (tuple, list) or len(excluded_item_ids) > 10000:
        raise ValueError("excluded_item_ids must be a bounded tuple/list of at most 10000 item IDs")
    explicit_excluded_ids: set[str] = set()
    for raw_id in excluded_item_ids:
        if type(raw_id) is not str or not raw_id.strip():
            raise ValueError("excluded_item_ids entries must be nonempty strings")
        explicit_excluded_ids.add(raw_id.strip())
    excluded_manifest_shas, manifest_excluded_ids, manifest_excluded_norm_digests = (
        _extract_excluded_manifest_markers(excluded_run_manifests)
    )
    all_excluded_ids = explicit_excluded_ids | manifest_excluded_ids
    if (tokenizer_path is None) == (render_prompt_fn is None):
        raise ValueError("Provide exactly one of tokenizer_path or render_prompt_fn")

    rows = load_polaris_jsonl(polaris_train_jsonl)
    by_norm: dict[str, tuple[str, str]] = {}
    for problem, answer, pass_num in rows:
        if min_pass_rate is not None and (pass_num is None or pass_num < min_pass_rate):
            continue
        if max_pass_rate is not None and (pass_num is None or pass_num > max_pass_rate):
            continue
        _check_quarantine(problem, q_raw, q_norm)
        norm_q = _normalize_question(problem)
        if not norm_q:
            continue
        existing = by_norm.get(norm_q)
        if existing is None or problem < existing[0]:
            by_norm[norm_q] = (problem, answer)

    excluded_count = 0
    if all_excluded_ids or manifest_excluded_norm_digests:
        filtered_by_norm: dict[str, tuple[str, str]] = {}
        for norm_q, pair in by_norm.items():
            norm_digest = hashlib.sha256(norm_q.encode("utf-8")).hexdigest()
            candidate_item_id = f"polaris-train-{norm_digest[:16]}"
            if candidate_item_id in all_excluded_ids or norm_digest in manifest_excluded_norm_digests:
                excluded_count += 1
                continue
            filtered_by_norm[norm_q] = pair
        by_norm = filtered_by_norm

    total_needed = diagnostic_count + development_count + confirmation_count
    if total_needed > len(by_norm):
        raise ValueError(
            f"Requested Polaris split total ({total_needed}) exceeds unique available rows ({len(by_norm)})"
        )

    ordered_norms = sorted(
        by_norm,
        key=lambda norm_q: hashlib.sha256(f"polaris-split:{seed}:{norm_q}".encode("utf-8")).hexdigest(),
    )
    slices = {
        "diagnostic": ordered_norms[:diagnostic_count],
        "development": ordered_norms[diagnostic_count:diagnostic_count + development_count],
        "confirmation": ordered_norms[diagnostic_count + development_count:total_needed],
    }

    seen_norms: set[str] = set()
    seen_ids: set[str] = set()
    role_items: dict[str, tuple[EvaluationItem, ...]] = {}
    for role, norm_list in slices.items():
        items_for_role = []
        for norm_q in norm_list:
            if norm_q in seen_norms:
                raise ValueError(f"Normalized prompt overlap detected while building {role} split")
            seen_norms.add(norm_q)
            problem, answer = by_norm[norm_q]
            norm_digest = hashlib.sha256(norm_q.encode("utf-8")).hexdigest()
            item_id = f"polaris-train-{norm_digest[:16]}"
            if item_id in all_excluded_ids or norm_digest in manifest_excluded_norm_digests:
                raise ValueError(f"Excluded holdout item leaked into {role} split: {item_id}")
            if item_id in seen_ids:
                raise ValueError(f"Item ID collision detected while building {role} split: {item_id}")
            seen_ids.add(item_id)
            items_for_role.append(EvaluationItem(
                item_id,
                APACHE_POLARIS_SOURCE,
                APACHE_POLARIS_REVISION,
                role,
                problem,
                answer,
                evaluator_id="math-verify",
            ))
        role_items[role] = tuple(sorted(items_for_role, key=lambda it: it.item_id))

    profile = EvaluationProfile(
        track="validated_repair",
        task="polaris",
        model_repo=model_repo,
        model_revision=model_revision,
        tokenizer_repo=model_repo,
        tokenizer_revision=model_revision,
        chat_template_sha256=chat_template_sha256,
        backend=backend,
        backend_version=backend_version,
        dtype=dtype,
        max_new_tokens=max_new_tokens,
        max_model_len=max_model_len,
        grader="math-verify",
        grader_version="0.9.0",
        dependency_lock_sha256=dependency_lock_sha256,
        eos_token_ids=eos_token_ids,
        samples_per_item=samples_per_item,
    )
    renderer = (
        render_prompt_fn
        if render_prompt_fn is not None
        else _build_local_tokenizer_renderer(
            tokenizer_path,
            expected_chat_template_sha256=None if allow_unpinned_chat_template else chat_template_sha256,
        )
    )

    out = Path(output_dir)
    artifacts: dict[str, PreparedRunArtifact] = {}
    for role in ("diagnostic", "development", "confirmation"):
        identity = EvaluationRunIdentity(DatasetManifest(role_items[role]), profile, git_commit)
        artifacts[role] = _render_and_write_run_bundle(identity, out / role, renderer, require_thinking_open=True)

    receipt = PreparedTrainSplitsReceipt(
        mode="train-splits",
        seed=seed,
        source_rows_total=len(rows),
        unique_rows_available=len(by_norm),
        artifacts=artifacts,
        disjoint_verified=True,
        excluded_item_count=excluded_count,
        excluded_manifest_sha256s=excluded_manifest_shas,
        record_type="prepared_polaris_train_splits",
        min_pass_rate=min_pass_rate,
        max_pass_rate=max_pass_rate,
    )
    _atomic_write_utf8(
        out / "splits_receipt.json",
        json.dumps(receipt.to_dict(), sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n",
    )
    return receipt


def load_bigcodebench_jsonl(path: str | Path) -> tuple[dict[str, Any], ...]:
    """Load and validate a local canonical Apache-2.0 BigCodeBench JSONL file."""
    target = Path(path)
    text = _read_regular_utf8_text(target, max_bytes=_MAX_DEEPMATH_INPUT_BYTES)
    rows: list[dict[str, Any]] = []
    for line_no, line in enumerate(_split_jsonl_lines(text), 1):
        stripped = line.strip()
        if not stripped:
            continue
        parsed = json.loads(stripped, object_pairs_hook=_unique_object, parse_constant=_reject_constant)
        if not isinstance(parsed, dict):
            raise ValueError(f"BigCodeBench JSONL line {line_no} must be a JSON object")
        task_id = parsed.get("task_id")
        prompt = parsed.get("prompt")
        test_code = parsed.get("test")
        entry_point = parsed.get("entry_point") or "task_func"
        code_prompt = parsed.get("code_prompt") or ""
        if type(task_id) is not str or not task_id.strip():
            raise ValueError(f"BigCodeBench JSONL line {line_no} is missing a nonempty string 'task_id'")
        if type(prompt) is not str or not prompt.strip():
            raise ValueError(f"BigCodeBench JSONL line {line_no} is missing a nonempty string 'prompt'")
        if type(test_code) is not str or not test_code.strip():
            raise ValueError(f"BigCodeBench JSONL line {line_no} is missing a nonempty string 'test'")
        if type(code_prompt) is not str:
            raise ValueError(f"BigCodeBench JSONL line {line_no} 'code_prompt' must be a string")
        if type(entry_point) is not str or not entry_point.strip():
            raise ValueError(f"BigCodeBench JSONL line {line_no} 'entry_point' must be a nonempty string")
        rows.append(
            {
                "task_id": task_id.strip(),
                "prompt": prompt.strip(),
                "code_prompt": code_prompt,
                "test": test_code,
                "entry_point": entry_point.strip(),
            }
        )
        if len(rows) > _MAX_GSM8K_ROWS:
            raise ValueError(f"BigCodeBench JSONL exceeded {_MAX_GSM8K_ROWS} rows")
    if not rows:
        raise ValueError(f"BigCodeBench JSONL contains zero rows: {target}")
    return tuple(rows)


def prepare_bigcodebench_train_splits(
    bigcodebench_jsonl: str | Path,
    output_dir: str | Path,
    *,
    diagnostic_count: int = 32,
    development_count: int = 16,
    confirmation_count: int = 32,
    tokenizer_path: str | Path | None = None,
    render_prompt_fn: Callable[[str], tuple[tuple[int, ...], bool]] | None = None,
    seed: int = 0,
    samples_per_item: int = 2,
    libs_mode: str = "available",
    context_target_tokens: int = 0,
    temperature: float = 0.6,
    thinking: bool = True,
    backend: str = "vllm",
    backend_version: str = "0.20.1+7124b12a.nv26.5.50625635",
    dtype: str = "bfloat16",
    max_new_tokens: int = 32768,
    max_model_len: int = 34816,
    dependency_lock_sha256: str = "0" * 64,
    git_commit: str = "0" * 40,
    model_repo: str = SOURCE_MODEL_REPO,
    model_revision: str = SOURCE_MODEL_REVISION,
    chat_template_sha256: str = SOURCE_CHAT_TEMPLATE_SHA256,
    allow_unpinned_chat_template: bool = False,
    eos_token_ids: tuple[int, ...] = QWEN35_EXPECTED_EOS_TOKEN_IDS,
    quarantined_prompt_sha256: Sequence[str] = (),
    quarantined_normalized_prompt_sha256: Sequence[str] = (),
    excluded_run_manifests: Sequence[str | Path] = (),
    excluded_item_ids: Sequence[str] = (),
) -> PreparedTrainSplitsReceipt:
    """Deterministically partition Apache-2.0 BigCodeBench tasks into strictly disjoint role manifests."""
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    for name, count in (
        ("diagnostic_count", diagnostic_count),
        ("development_count", development_count),
        ("confirmation_count", confirmation_count),
    ):
        if type(count) is not int or count < 1:
            raise ValueError(f"{name} must be a positive integer")
    if type(samples_per_item) is not int or not 1 <= samples_per_item <= 16:
        raise ValueError("samples_per_item must be an integer between 1 and 16")
    if type(context_target_tokens) is not int or context_target_tokens < 0:
        raise ValueError("context_target_tokens must be 0 or an integer in 1024..220000")
    if context_target_tokens > 0:
        prompt_template = format_agentic_coding_prompt_template(context_target_tokens)
        effective_max_model_len = max(
            max_model_len,
            context_target_tokens + max(4096, context_target_tokens // 6) + max_new_tokens,
        )
    else:
        prompt_template = "coding_python_v1"
        effective_max_model_len = max_model_len
    if (
        type(temperature) not in (int, float)
        or not math.isfinite(temperature)
        or not 0.0 <= float(temperature) <= 2.0
    ):
        raise ValueError("temperature must be a finite float in 0.0..2.0")
    resolved_temperature = float(temperature)
    if resolved_temperature == 0.0:
        resolved_top_p = 1.0
        resolved_top_k = 1
    else:
        resolved_top_p = 0.95
        resolved_top_k = 20
    if type(thinking) is not bool:
        raise ValueError("thinking must be a boolean")

    _validate_sha256(dependency_lock_sha256, "dependency_lock_sha256")
    _validate_sha256(chat_template_sha256, "chat_template_sha256")
    _validate_git_commit(git_commit)
    q_raw = set(_validate_quarantine_markers(quarantined_prompt_sha256, "quarantined_prompt_sha256"))
    q_norm = set(_validate_quarantine_markers(quarantined_normalized_prompt_sha256, "quarantined_normalized_prompt_sha256"))
    if type(excluded_item_ids) not in (tuple, list) or len(excluded_item_ids) > 10000:
        raise ValueError("excluded_item_ids must be a bounded tuple/list of at most 10000 item IDs")
    explicit_excluded_ids: set[str] = set()
    for raw_id in excluded_item_ids:
        if type(raw_id) is not str or not raw_id.strip():
            raise ValueError("excluded_item_ids entries must be nonempty strings")
        explicit_excluded_ids.add(raw_id.strip())
    excluded_manifest_shas, manifest_excluded_ids, manifest_excluded_norm_digests = (
        _extract_excluded_manifest_markers(excluded_run_manifests)
    )
    all_excluded_ids = explicit_excluded_ids | manifest_excluded_ids
    if (tokenizer_path is None) == (render_prompt_fn is None):
        raise ValueError("Provide exactly one of tokenizer_path or render_prompt_fn")

    rows = load_bigcodebench_jsonl(bigcodebench_jsonl)
    by_norm: dict[str, dict[str, Any]] = {}
    for row in rows:
        prompt = row["prompt"]
        _check_quarantine(prompt, q_raw, q_norm)
        norm_q = _normalize_question(prompt)
        if not norm_q or norm_q in by_norm:
            continue
        by_norm[norm_q] = row

    eligible_norms: list[str] = []
    excluded_count = 0
    for norm_q in sorted(by_norm.keys()):
        row = by_norm[norm_q]
        norm_digest = hashlib.sha256(norm_q.encode("utf-8")).hexdigest()
        item_id = f"bigcodebench-{norm_digest[:16]}"
        if item_id in all_excluded_ids or row["task_id"] in all_excluded_ids or norm_digest in manifest_excluded_norm_digests:
            excluded_count += 1
            continue
        eligible_norms.append(norm_q)

    needed = diagnostic_count + development_count + confirmation_count
    if len(eligible_norms) < needed:
        raise ValueError(
            f"BigCodeBench has only {len(eligible_norms)} eligible unique tasks after excluding {excluded_count} items; need {needed}"
        )

    ordered = sorted(
        eligible_norms,
        key=lambda norm_q: hashlib.sha256(f"bigcodebench-splits:seed={seed}:{norm_q}".encode("utf-8")).hexdigest(),
    )
    slices = {
        "diagnostic": ordered[:diagnostic_count],
        "development": ordered[diagnostic_count : diagnostic_count + development_count],
        "confirmation": ordered[diagnostic_count + development_count : needed],
    }

    seen_norms: set[str] = set()
    seen_ids: set[str] = set()
    role_items: dict[str, tuple[EvaluationItem, ...]] = {}
    for role, norm_list in slices.items():
        items_for_role = []
        for norm_q in norm_list:
            if norm_q in seen_norms:
                raise ValueError(f"Normalized prompt overlap detected while building {role} split")
            seen_norms.add(norm_q)
            row = by_norm[norm_q]
            norm_digest = hashlib.sha256(norm_q.encode("utf-8")).hexdigest()
            item_id = f"bigcodebench-{norm_digest[:16]}"
            if item_id in all_excluded_ids or norm_digest in manifest_excluded_norm_digests:
                raise ValueError(f"Excluded holdout item leaked into {role} split: {item_id}")
            if item_id in seen_ids:
                raise ValueError(f"Item ID collision detected while building {role} split: {item_id}")
            seen_ids.add(item_id)
            ref_json = json.dumps(
                {
                    "task_id": row["task_id"],
                    "entry_point": row["entry_point"],
                    "code_prompt": row["code_prompt"],
                    "test": row["test"],
                },
                sort_keys=True,
                separators=(",", ":"),
                ensure_ascii=False,
            )
            items_for_role.append(
                EvaluationItem(
                    item_id,
                    APACHE_BIGCODEBENCH_SOURCE,
                    APACHE_BIGCODEBENCH_REVISION,
                    role,
                    row["prompt"],
                    ref_json,
                    evaluator_id="python-unittest",
                    subject=row["task_id"],
                )
            )
        role_items[role] = tuple(sorted(items_for_role, key=lambda it: it.item_id))

    profile = EvaluationProfile(
        track="validated_repair",
        task="bigcodebench",
        model_repo=model_repo,
        model_revision=model_revision,
        tokenizer_repo=model_repo,
        tokenizer_revision=model_revision,
        chat_template_sha256=chat_template_sha256,
        backend=backend,
        backend_version=backend_version,
        dtype=dtype,
        thinking=thinking,
        temperature=resolved_temperature,
        top_p=resolved_top_p,
        top_k=resolved_top_k,
        presence_penalty=0.0,
        max_new_tokens=max_new_tokens,
        max_model_len=effective_max_model_len,
        grader="python-unittest",
        grader_version="1.0",
        prompt_template=prompt_template,
        extraction_version="code-fenced-v1",
        dependency_lock_sha256=dependency_lock_sha256,
        eos_token_ids=eos_token_ids,
        samples_per_item=samples_per_item,
    )
    renderer = (
        render_prompt_fn
        if render_prompt_fn is not None
        else _build_local_tokenizer_renderer(
            tokenizer_path,
            expected_chat_template_sha256=None if allow_unpinned_chat_template else chat_template_sha256,
            enable_thinking=thinking,
        )
    )

    out = Path(output_dir)
    artifacts: dict[str, PreparedRunArtifact] = {}
    for role in ("diagnostic", "development", "confirmation"):
        identity = EvaluationRunIdentity(DatasetManifest(role_items[role]), profile, git_commit)
        artifacts[role] = _render_and_write_run_bundle(
            identity, out / role, renderer, require_thinking_open=thinking
        )

    receipt = PreparedTrainSplitsReceipt(
        mode="train-splits",
        seed=seed,
        source_rows_total=len(rows),
        unique_rows_available=len(by_norm),
        artifacts=artifacts,
        disjoint_verified=True,
        excluded_item_count=excluded_count,
        excluded_manifest_sha256s=excluded_manifest_shas,
        record_type="prepared_bigcodebench_train_splits",
        libs_mode=libs_mode,
        context_target_tokens=context_target_tokens if context_target_tokens > 0 else None,
        coding_temperature=resolved_temperature if resolved_temperature != 0.6 else None,
    )
    _atomic_write_utf8(
        out / "splits_receipt.json",
        json.dumps(receipt.to_dict(), sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n",
    )
    return receipt


BUILTIN_MIT_CLEAN_SOURCE = "llm-loop-fix:builtin-mit-clean-v1"

BUILTIN_MIT_CLEAN_ITEMS: tuple[tuple[str, str, str], ...] = (
    ("clean-mit-0001", "How many bits are in one byte?", "8"),
    ("clean-mit-0002", "How many letters are in the standard English alphabet?", "26"),
    ("clean-mit-0003", "How many days are in a leap year in the Gregorian calendar?", "366"),
    ("clean-mit-0004", "How many squares are on a standard chessboard?", "64"),
    ("clean-mit-0005", "What is the freezing point of pure water in degrees Celsius at standard atmospheric pressure?", "0"),
    ("clean-mit-0006", "What is the boiling point of pure water in degrees Celsius at standard atmospheric pressure?", "100"),
    ("clean-mit-0007", "How many seconds are in one minute?", "60"),
    ("clean-mit-0008", "How many hours are in one standard day?", "24"),
    ("clean-mit-0009", "How many months are in one calendar year?", "12"),
    ("clean-mit-0010", "How many days are in one week?", "7"),
    ("clean-mit-0011", "How many sides does a regular hexagon have?", "6"),
    ("clean-mit-0012", "How many faces does a standard cube have?", "6"),
    ("clean-mit-0013", "How many vertices does a tetrahedron have?", "4"),
    ("clean-mit-0014", "How many bytes are in one kibibyte (KiB)?", "1024"),
    ("clean-mit-0015", 'In Python, what integer does len("protocol") evaluate to?', "8"),
    ("clean-mit-0016", "In Python, what integer does len([10, 20, 30, 40, 50]) evaluate to?", "5"),
    ("clean-mit-0017", "What is the decimal value of the unsigned binary number 10101?", "21"),
    ("clean-mit-0018", "What is the decimal value of the hexadecimal number 2F?", "47"),
    ("clean-mit-0019", "How many minutes are in one hour?", "60"),
    ("clean-mit-0020", "How many degrees are in a right angle?", "90"),
    ("clean-mit-0021", "How many degrees are in a full circle?", "360"),
    ("clean-mit-0022", "How many planets are currently recognized in our Solar System by the IAU?", "8"),
    ("clean-mit-0023", "What is the atomic number of carbon?", "6"),
    ("clean-mit-0024", "What is the atomic number of oxygen?", "8"),
    ("clean-mit-0025", "How many players from one team are on the field at the start of a standard association football match?", "11"),
    ("clean-mit-0026", "How many strings does a standard acoustic guitar have?", "6"),
    ("clean-mit-0027", "How many keys are on a standard full-size piano keyboard?", "88"),
    ("clean-mit-0028", "In ASCII, what decimal code represents the uppercase letter A?", "65"),
    ("clean-mit-0029", "How many centimeters are in one meter?", "100"),
    ("clean-mit-0030", "How many millimeters are in one centimeter?", "10"),
    ("clean-mit-0031", "How many days are in the month of April?", "30"),
    ("clean-mit-0032", 'In Python, what integer does "banana".count("a") evaluate to?', "3"),
)

BUILTIN_MIT_CLEAN_REVISION = hashlib.sha1(
    json.dumps(BUILTIN_MIT_CLEAN_ITEMS, separators=(",", ":"), ensure_ascii=True).encode("ascii")
).hexdigest()


@dataclass(frozen=True)
class CleanCorpusReceipt:
    """Receipt emitted after freezing a WP07 clean_reference preservation corpus."""

    mode: str
    source: str
    source_revision: str
    license_id: str
    seed: int
    source_rows_total: int
    selected_item_count: int
    quarantined_manifest_count: int
    artifact: PreparedRunArtifact
    clean_profile: Literal["v1_thinking", "v2_greedy_nothink"] = "v1_thinking"
    schema_version: int = field(default=1, init=False)
    record_type: str = field(default="prepared_clean_corpus", init=False)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _load_clean_jsonl(path: str | Path) -> tuple[tuple[str | None, str, str], ...]:
    text = _read_regular_utf8_text(Path(path), max_bytes=_MAX_GSM8K_INPUT_BYTES)
    lines = _split_jsonl_lines(text)
    if not lines:
        raise ValueError("Clean corpus JSONL input must be nonempty")
    rows: list[tuple[str | None, str, str]] = []
    for line_no, raw_line in enumerate(lines, 1):
        if not raw_line.strip():
            raise ValueError(f"Blank line {line_no} in clean corpus JSONL input")
        if len(rows) >= _MAX_GSM8K_ROWS:
            raise ValueError(f"Clean corpus JSONL exceeds {_MAX_GSM8K_ROWS}-row bound")
        try:
            obj = json.loads(raw_line, object_pairs_hook=_unique_object, parse_constant=_reject_constant)
        except (json.JSONDecodeError, RecursionError) as error:
            raise ValueError(f"Invalid JSON on line {line_no} of clean corpus JSONL") from error
        if type(obj) is not dict:
            raise ValueError(f"Line {line_no} of clean corpus JSONL must be a JSON object")
        prompt = obj.get("prompt") if "prompt" in obj else obj.get("question")
        answer = obj.get("reference_answer") if "reference_answer" in obj else obj.get("answer")
        item_id = obj.get("item_id") if "item_id" in obj else obj.get("id")
        if type(prompt) is not str or not prompt.strip():
            raise ValueError(f"Line {line_no} of clean corpus JSONL requires a nonempty string 'prompt' or 'question'")
        if type(answer) is not str or not answer.strip():
            raise ValueError(f"Line {line_no} of clean corpus JSONL requires a nonempty string 'reference_answer' or 'answer'")
        if item_id is not None and (type(item_id) is not str or not item_id.strip()):
            raise ValueError(f"Line {line_no} of clean corpus JSONL has invalid 'item_id'")
        rows.append((item_id, prompt, answer.strip()))
    return tuple(rows)


def _extract_manifest_quarantine_digests(manifest_paths: Sequence[str | Path]) -> tuple[set[str], set[str]]:
    if type(manifest_paths) not in (tuple, list) or len(manifest_paths) > 64:
        raise ValueError("quarantined_run_manifests must be a bounded tuple/list of at most 64 paths")
    raw_digests: set[str] = set()
    norm_digests: set[str] = set()
    for raw_path in manifest_paths:
        text = _read_regular_utf8_text(Path(raw_path), max_bytes=64 * 1048576)
        identity = EvaluationRunIdentity.from_json(text, max_bytes=64 * 1048576)
        for item in identity.dataset.items:
            if item.prompt is not None:
                raw_digests.add(hashlib.sha256(item.prompt.encode("utf-8")).hexdigest())
                norm_digests.add(hashlib.sha256(_normalize_question(item.prompt).encode("utf-8")).hexdigest())
            for message in item.messages:
                raw_digests.add(hashlib.sha256(message.content.encode("utf-8")).hexdigest())
                norm_digests.add(hashlib.sha256(_normalize_question(message.content).encode("utf-8")).hexdigest())
    return raw_digests, norm_digests


def prepare_clean_corpus(
    output_dir: str | Path,
    *,
    use_builtin_mit_corpus: bool = False,
    input_jsonl: str | Path | None = None,
    source_name: str | None = None,
    source_revision: str | None = None,
    license_id: str = "MIT",
    tokenizer_path: str | Path | None = None,
    render_prompt_fn: Callable[[str], tuple[tuple[int, ...], bool]] | None = None,
    item_count: int | None = None,
    seed: int = 0,
    samples_per_item: int = 1,
    backend: str = "vllm",
    backend_version: str = "0.20.1+7124b12a.nv26.5.50625635",
    dtype: str = "bfloat16",
    max_new_tokens: int = 32768,
    max_model_len: int = 34816,
    clean_profile: Literal["v1_thinking", "v2_greedy_nothink"] = "v1_thinking",
    dependency_lock_sha256: str = "0" * 64,
    git_commit: str = "0" * 40,
    model_repo: str = SOURCE_MODEL_REPO,
    model_revision: str = SOURCE_MODEL_REVISION,
    chat_template_sha256: str = SOURCE_CHAT_TEMPLATE_SHA256,
    allow_unpinned_chat_template: bool = False,
    eos_token_ids: tuple[int, ...] = QWEN35_EXPECTED_EOS_TOKEN_IDS,
    quarantined_run_manifests: Sequence[str | Path] = (),
    quarantined_prompt_sha256: Sequence[str] = (),
    quarantined_normalized_prompt_sha256: Sequence[str] = (),
) -> CleanCorpusReceipt:
    """Freeze a deterministic clean_reference preservation corpus for WP07 selection/confirmation."""
    if type(use_builtin_mit_corpus) is not bool:
        raise ValueError("use_builtin_mit_corpus must be a boolean")
    if use_builtin_mit_corpus == (input_jsonl is not None):
        raise ValueError("Provide exactly one of use_builtin_mit_corpus=True or input_jsonl")
    if type(license_id) is not str or not license_id.strip():
        raise ValueError("license_id must be a nonempty string")
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    if item_count is not None and (type(item_count) is not int or item_count < 1):
        raise ValueError("item_count must be a positive integer or None")
    if type(samples_per_item) is not int or not 1 <= samples_per_item <= 16:
        raise ValueError("samples_per_item must be an integer between 1 and 16")
    if type(clean_profile) is not str or clean_profile not in CLEAN_CORPUS_PROFILES:
        raise ValueError(f"clean_profile must be one of {CLEAN_CORPUS_PROFILES}")
    _validate_sha256(dependency_lock_sha256, "dependency_lock_sha256")
    _validate_sha256(chat_template_sha256, "chat_template_sha256")
    _validate_git_commit(git_commit)
    if (tokenizer_path is None) == (render_prompt_fn is None):
        raise ValueError("Provide exactly one of tokenizer_path or render_prompt_fn")

    q_raw = set(_validate_quarantine_markers(quarantined_prompt_sha256, "quarantined_prompt_sha256"))
    q_norm = set(_validate_quarantine_markers(quarantined_normalized_prompt_sha256, "quarantined_normalized_prompt_sha256"))
    manifest_raw, manifest_norm = _extract_manifest_quarantine_digests(quarantined_run_manifests)
    q_raw |= manifest_raw
    q_norm |= manifest_norm

    if use_builtin_mit_corpus:
        resolved_source = BUILTIN_MIT_CLEAN_SOURCE
        resolved_revision = BUILTIN_MIT_CLEAN_REVISION
        raw_rows: tuple[tuple[str | None, str, str], ...] = BUILTIN_MIT_CLEAN_ITEMS
    else:
        assert input_jsonl is not None
        if not isinstance(source_name, str) or not source_name.strip():
            raise ValueError("Custom clean corpus JSONL requires a nonempty source_name")
        if source_revision is None:
            raw_bytes = _read_regular_utf8_text(Path(input_jsonl), max_bytes=_MAX_GSM8K_INPUT_BYTES).encode("utf-8")
            resolved_revision = hashlib.sha1(raw_bytes).hexdigest()
        else:
            if type(source_revision) is not str or len(source_revision) != 40 or any(ch not in "0123456789abcdef" for ch in source_revision):
                raise ValueError("source_revision must be a 40-character lowercase hex digest")
            resolved_revision = source_revision
        resolved_source = source_name.strip()
        raw_rows = _load_clean_jsonl(input_jsonl)

    by_norm: dict[str, tuple[str, str, str]] = {}
    seen_ids: set[str] = set()
    for raw_id, prompt, answer in raw_rows:
        _check_quarantine(prompt, q_raw, q_norm)
        norm_q = _normalize_question(prompt)
        if not norm_q:
            raise ValueError("Clean corpus row produced an empty normalized prompt")
        if norm_q in by_norm:
            raise ValueError(f"Duplicate normalized prompt in clean corpus: {prompt!r}")
        norm_digest = hashlib.sha256(norm_q.encode("utf-8")).hexdigest()
        item_id = raw_id if raw_id is not None else f"clean-ref-{norm_digest[:16]}"
        if item_id in seen_ids:
            raise ValueError(f"Duplicate item ID in clean corpus: {item_id}")
        seen_ids.add(item_id)
        by_norm[norm_q] = (item_id, prompt, answer)

    all_items = tuple(
        sorted(
            (
                EvaluationItem(
                    item_id=item_id,
                    source=resolved_source,
                    source_revision=resolved_revision,
                    role="clean_reference",
                    prompt=prompt,
                    reference_answer=answer,
                    evaluator_id="math-verify",
                )
                for item_id, prompt, answer in by_norm.values()
            ),
            key=lambda it: it.item_id,
        )
    )
    if item_count is None or item_count == len(all_items):
        selected_items = all_items
    else:
        if item_count > len(all_items):
            raise ValueError(f"Requested item_count ({item_count}) exceeds available clean items ({len(all_items)})")
        ranked = sorted(
            all_items,
            key=lambda it: hashlib.sha256(f"{seed}:{it.item_id}".encode("utf-8")).hexdigest(),
        )
        selected_items = tuple(sorted(ranked[:item_count], key=lambda it: it.item_id))

    if clean_profile == "v2_greedy_nothink":
        clean_thinking = False
        clean_temperature = 0.0
        clean_top_p = 1.0
        clean_top_k = 1
        clean_presence_penalty = 0.0
        clean_max_new_tokens = min(max_new_tokens, V2_CLEAN_MAX_NEW_TOKENS)
    else:
        clean_thinking = True
        clean_temperature = 0.6
        clean_top_p = 0.95
        clean_top_k = 20
        clean_presence_penalty = 1.5
        clean_max_new_tokens = max_new_tokens

    profile = EvaluationProfile(
        track="validated_repair",
        task="gsm8k",
        model_repo=model_repo,
        model_revision=model_revision,
        tokenizer_repo=model_repo,
        tokenizer_revision=model_revision,
        chat_template_sha256=chat_template_sha256,
        backend=backend,
        backend_version=backend_version,
        dtype=dtype,
        thinking=clean_thinking,
        temperature=clean_temperature,
        top_p=clean_top_p,
        top_k=clean_top_k,
        presence_penalty=clean_presence_penalty,
        max_new_tokens=clean_max_new_tokens,
        max_model_len=max_model_len,
        grader="math-verify",
        grader_version="0.9.0",
        dependency_lock_sha256=dependency_lock_sha256,
        eos_token_ids=eos_token_ids,
        samples_per_item=samples_per_item,
    )
    identity = EvaluationRunIdentity(DatasetManifest(selected_items), profile, git_commit)
    renderer = (
        render_prompt_fn
        if render_prompt_fn is not None
        else _build_local_tokenizer_renderer(
            tokenizer_path,
            expected_chat_template_sha256=None if allow_unpinned_chat_template else chat_template_sha256,
            enable_thinking=clean_thinking,
        )
    )
    out = Path(output_dir)
    artifact = _render_and_write_run_bundle(identity, out, renderer, require_thinking_open=clean_thinking)
    receipt = CleanCorpusReceipt(
        mode="builtin-mit" if use_builtin_mit_corpus else "custom-jsonl",
        source=resolved_source,
        source_revision=resolved_revision,
        license_id=license_id.strip(),
        seed=seed,
        source_rows_total=len(raw_rows),
        selected_item_count=len(selected_items),
        quarantined_manifest_count=len(quarantined_run_manifests),
        artifact=artifact,
        clean_profile=clean_profile,
    )
    _atomic_write_utf8(
        out / "clean_corpus_receipt.json",
        json.dumps(receipt.to_dict(), sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n",
    )
    return receipt

