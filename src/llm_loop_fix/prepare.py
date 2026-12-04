"""Deterministic MIT GSM8K pilot and disjoint train-split preparation for NGC + CPU workflows."""

from dataclasses import asdict, dataclass, field
import hashlib
import json
import os
from pathlib import Path
import stat
import tempfile
from typing import Any, Callable, Sequence
import unicodedata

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
    _unique_object,
)
from .runner import QWEN35_EXPECTED_EOS_TOKEN_IDS

_MAX_GSM8K_INPUT_BYTES = 32 * 1048576
_MAX_GSM8K_ROWS = 10000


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
    lines = text.splitlines()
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


def _build_local_tokenizer_renderer(
    tokenizer_path: str | Path,
    *,
    expected_chat_template_sha256: str | None,
) -> Callable[[str], tuple[tuple[int, ...], bool]]:
    from transformers import AutoTokenizer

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
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=True,
        )
        thinking_open = (
            isinstance(rendered_text, str)
            and "<think>" in rendered_text
            and "</think>" not in rendered_text.rsplit("<think>", 1)[-1]
        )
        token_ids = tokenizer.apply_chat_template(
            messages, tokenize=True, return_dict=False, add_generation_prompt=True, enable_thinking=True,
        )
        if not isinstance(token_ids, (list, tuple)) or not token_ids:
            raise ValueError("Tokenizer failed to render nonempty prompt token IDs")
        return tuple(int(tok) for tok in token_ids), thinking_open

    return render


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
        token_ids, thinking_open = renderer(item.prompt)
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
    """Receipt emitted after partitioning local MIT GSM8K train rows into disjoint roles."""

    mode: str
    seed: int
    source_rows_total: int
    unique_rows_available: int
    artifacts: dict[str, PreparedRunArtifact]
    disjoint_verified: bool
    schema_version: int = field(default=1, init=False)
    record_type: str = field(default="prepared_gsm8k_train_splits", init=False)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def prepare_gsm8k_pilot(
    gsm8k_test_jsonl: str | Path,
    output_dir: str | Path,
    *,
    tokenizer_path: str | Path | None = None,
    render_prompt_fn: Callable[[str], tuple[tuple[int, ...], bool]] | None = None,
    item_count: int | None = 32,
    seed: int = 0,
    samples_per_item: int = 2,
    backend_version: str = "0.20.1+7124b12a.nv26.5.50625635",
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
        track="source_reproduction",
        task="gsm8k",
        model_repo=model_repo,
        model_revision=model_revision,
        tokenizer_repo=model_repo,
        tokenizer_revision=model_revision,
        chat_template_sha256=chat_template_sha256,
        backend="vllm",
        backend_version=backend_version,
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
    commands = {
        "ngc_generate_base": (
            f"llm-loop-fix generate-records --run-manifest {artifact.run_path} "
            f"--expected-run-sha256 {artifact.run_sha256} "
            f"--expected-prompt-contexts {artifact.prompts_path} "
            f"--expected-prompt-contexts-sha256 {artifact.prompts_sha256} "
            f"--candidate-id base --model /path/to/qwen35-base "
            f"--backend-version {backend_version} "
            f"--output-jsonl {out / 'base.jsonl'} --telemetry-out {out / 'base.telemetry.json'}"
        ),
        "ngc_generate_edit": (
            f"llm-loop-fix generate-records --run-manifest {artifact.run_path} "
            f"--expected-run-sha256 {artifact.run_sha256} "
            f"--expected-prompt-contexts {artifact.prompts_path} "
            f"--expected-prompt-contexts-sha256 {artifact.prompts_sha256} "
            f"--candidate-id wp01_replay --model /path/to/qwen35-wp01-replay "
            f"--backend-version {backend_version} "
            f"--output-jsonl {out / 'edit.jsonl'} --telemetry-out {out / 'edit.telemetry.json'}"
        ),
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
    backend_version: str = "0.20.1+7124b12a.nv26.5.50625635",
    dependency_lock_sha256: str = "0" * 64,
    git_commit: str = "0" * 40,
    model_repo: str = SOURCE_MODEL_REPO,
    model_revision: str = SOURCE_MODEL_REVISION,
    chat_template_sha256: str = SOURCE_CHAT_TEMPLATE_SHA256,
    allow_unpinned_chat_template: bool = False,
    eos_token_ids: tuple[int, ...] = QWEN35_EXPECTED_EOS_TOKEN_IDS,
    quarantined_prompt_sha256: Sequence[str] = (),
    quarantined_normalized_prompt_sha256: Sequence[str] = (),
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

    # Explicit pairwise disjointness verification across normalized prompts and item IDs.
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
                evaluator_id="math-verify-0.9.0",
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
        backend="vllm",
        backend_version=backend_version,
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
    )
    _atomic_write_utf8(
        out / "splits_receipt.json",
        json.dumps(receipt.to_dict(), sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n",
    )
    return receipt
