"""WP13 Slice 3: Zero-trust llama-server GGUF evaluation backend & Empirical Gate G2.

Pure-Python (stdlib-only, zero torch/numpy/requests dependencies):
- Part A (Zero-Trust llama-server GGUF Backend):
  * ``admit_llama_server_runtime``: probes ``/health``, ``/props``, and optional
    ``/tokenize``, audits embedded GGUF chat templates against oversized or
    in-band prompt-injection control markers, and enforces ``n_ctx`` headroom.
  * ``run_resumable_llama_server_generation``: streams crash-resumable,
    per-item ``fsync``-checkpointed ``GenerationRecord`` JSONL by sending raw
    pre-tokenized integer ``prompt_token_ids`` directly to ``POST /completion``
    (bypassing community GGUF Jinja templates).
  * ``measure_llama_server_clean_perplexity``: computes exact clean-corpus NLL
    and ``exp(mean_nll)`` perplexity over frozen ``clean_reference`` token IDs
    via ``POST /completion`` with ``n_predict=0``.
- Part B (Empirical Gate G2: Quantization-Survival Confirmation):
  * ``evaluate_quant_survival_gate_g2``: validates a confirmed BF16 WP07
    ``ConfirmationReport`` reference, pairs quantized baseline vs pinned
    candidate records on a disjoint confirmation split, computes problem-
    clustered sign-flip statistics, and checks Gate G2 thresholds (>=95% BF16
    net rescue retention, p < 0.05, 0 new tail degenerations, clean PPL ratio
    <= 1.03, optional >=70% backtrack reduction, and optional unpinned-vs-pinned
    ablation flagging >25% unpinned rescue collapse).
  * ``validate_quant_survival_gate_g2_report``: fail-closed cryptographic and
    statistical invariant verifier for stored Gate G2 JSON reports.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
import hashlib
import json
import math
import os
from pathlib import Path
import re
import stat
import time
from typing import Any, Callable, Literal, Mapping, Sequence
import urllib.error
import urllib.parse
import urllib.request

from .export import validate_wp07_confirmation_report
from .records import (
    BatchLimits,
    DatasetManifest,
    EvaluationRunIdentity,
    GenerationRecord,
    SampleKey,
    audit_dataset_overlaps,
    pair_generation_records,
    record_to_json,
)
from .runner import (
    ResumableGenerationSummary,
    _scan_existing_checkpoint,
    _write_atomic_json,
)
from .selection import (
    ProblemClusteredStats,
    _summarize_paired_batch,
    _tail_degeneration_flag,
    compute_problem_clustered_stats,
)

LLAMA_SERVER_ADMISSION_SCHEMA = "llm-loop-fix/llama-server-admission/1"
LLAMA_SERVER_PERPLEXITY_SCHEMA = "llm-loop-fix/llama-server-clean-perplexity/1"
QUANT_SURVIVAL_GATE_G2_SCHEMA = "llm-loop-fix/quant-survival-gate-g2/1"
QUANT_EVAL_CLAIM_SCOPE = "quantized_gguf_evaluation_and_empirical_gate_g2"

_MAX_HTTP_RESPONSE_BYTES = 16 * 1024 * 1024
_MAX_EMBEDDED_TEMPLATE_SAFE_BYTES = 64 * 1024
_HEX_CHARS = frozenset("0123456789abcdef")

# In-band prompt-injection / bloated multi-mode template markers audited on community GGUFs.
_SUSPICIOUS_TEMPLATE_MARKERS: tuple[tuple[str, str], ...] = (
    ("{REASON:", "in_band_reason_control_marker"),
    ("AI Construct", "embedded_persona_construct_marker"),
    ("AGI Construct", "embedded_agi_construct_marker"),
)

# Case-insensitive anti-overthinking backtrack trigger phrases.
DEFAULT_BACKTRACK_PATTERN = re.compile(
    r"\b(?:but\s+wait|wait|hold\s+on|let\s+me\s+(?:re-?check|double-?check|re-?verify|reconsider))\b",
    re.IGNORECASE,
)


def _canonical_json(payload: Mapping[str, Any]) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _digest_object(payload: Mapping[str, Any]) -> str:
    return hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()


def _unique_object_hook(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in pairs:
        if key in out:
            raise ValueError(f"Duplicate JSON key: {key}")
        out[key] = value
    return out


def _reject_nonfinite(value: str) -> Any:
    raise ValueError(f"Non-finite JSON constant not allowed: {value}")


def _is_plain_finite(value: Any) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(float(value))


def _validate_sha256(value: Any, label: str) -> str:
    if type(value) is not str or len(value) != 64 or any(ch not in _HEX_CHARS for ch in value):
        raise ValueError(f"{label} must be a 64-character lowercase hex SHA-256")
    return value


def _validate_server_url(server_url: str) -> str:
    if type(server_url) is not str or not server_url.strip():
        raise ValueError("server_url must be a nonempty HTTP/HTTPS URL")
    cleaned = server_url.strip().rstrip("/")
    if any(ch.isspace() or ord(ch) < 32 for ch in cleaned):
        raise ValueError("server_url must not contain whitespace or control characters")
    parsed = urllib.parse.urlparse(cleaned)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError("server_url must use http:// or https:// with a valid host")
    if parsed.params or parsed.query or parsed.fragment:
        raise ValueError("server_url must not include query parameters or fragments")
    return cleaned


def _http_json_request(
    url: str,
    *,
    method: Literal["GET", "POST"] = "GET",
    payload: Mapping[str, Any] | None = None,
    timeout_seconds: float = 30.0,
    http_opener: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    if not _is_plain_finite(timeout_seconds) or float(timeout_seconds) <= 0.0:
        raise ValueError("timeout_seconds must be a positive finite number")
    headers = {
        "Accept": "application/json",
        "User-Agent": "llm-loop-fix/wp13-llama-server",
    }
    data: bytes | None = None
    if payload is not None:
        data = _canonical_json(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    opener = urllib.request.urlopen if http_opener is None else http_opener
    try:
        with opener(req, timeout=float(timeout_seconds)) as resp:
            status = getattr(resp, "status", None)
            if status is None and hasattr(resp, "getcode"):
                status = resp.getcode()
            if status is not None and int(status) != 200:
                raise RuntimeError(f"llama-server HTTP {status} from {url}")
            raw = resp.read(_MAX_HTTP_RESPONSE_BYTES + 1)
    except urllib.error.HTTPError as exc:
        body_snippet = ""
        try:
            body_snippet = exc.read(512).decode("utf-8", errors="replace").strip()
        except Exception:
            body_snippet = ""
        detail = f": {body_snippet}" if body_snippet else ""
        raise RuntimeError(f"llama-server HTTP {exc.code} from {url}{detail}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"llama-server connection failed for {url}: {exc.reason}") from exc

    if not raw:
        raise ValueError(f"llama-server returned empty response from {url}")
    if len(raw) > _MAX_HTTP_RESPONSE_BYTES:
        raise ValueError(f"llama-server response from {url} exceeded {_MAX_HTTP_RESPONSE_BYTES}-byte limit")
    parsed = json.loads(
        raw.decode("utf-8"),
        object_pairs_hook=_unique_object_hook,
        parse_constant=_reject_nonfinite,
    )
    if type(parsed) is not dict:
        raise ValueError(f"llama-server response from {url} must be a JSON object")
    return parsed


def _audit_embedded_chat_template(template: str | None) -> dict[str, Any]:
    if template is None:
        return {
            "present": False,
            "byte_length": 0,
            "sha256": None,
            "warnings": [],
            "suspicious": False,
        }
    encoded = template.encode("utf-8")
    warnings_found: list[str] = []
    if len(encoded) > _MAX_EMBEDDED_TEMPLATE_SAFE_BYTES:
        warnings_found.append("oversized_embedded_chat_template_gt_64kib")
    for marker, code in _SUSPICIOUS_TEMPLATE_MARKERS:
        if marker in template:
            warnings_found.append(code)
    return {
        "present": True,
        "byte_length": len(encoded),
        "sha256": hashlib.sha256(encoded).hexdigest(),
        "warnings": warnings_found,
        "suspicious": bool(warnings_found),
    }


@dataclass(frozen=True)
class LlamaServerAdmissionReceipt:
    """Fail-closed runtime admission receipt for a live llama-server GGUF endpoint."""

    server_url: str
    health_status: str
    model_path: str | None
    model_alias: str | None
    n_ctx: int | None
    total_slots: int | None
    build_info: str | None
    raw_token_id_prompting_enforced: bool
    embedded_chat_template_audit: dict[str, Any]
    tokenize_probe_ok: bool | None
    tokenize_probe_token_count: int | None
    schema: str = field(default=LLAMA_SERVER_ADMISSION_SCHEMA, init=False)
    schema_version: int = field(default=1, init=False)
    record_type: str = field(default="llama_server_admission_receipt", init=False)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @property
    def sha256(self) -> str:
        return _digest_object(self.to_dict())

    def to_json(self) -> str:
        payload = self.to_dict()
        payload["receipt_sha256"] = self.sha256
        return _canonical_json(payload)


def admit_llama_server_runtime(
    server_url: str,
    *,
    expected_min_ctx: int | None = None,
    expected_model_substring: str | None = None,
    expected_chat_template_sha256: str | None = None,
    reject_suspicious_embedded_template: bool = False,
    probe_tokenize_text: str | None = None,
    timeout_seconds: float = 15.0,
    output_json: str | Path | None = None,
    http_opener: Callable[..., Any] | None = None,
) -> LlamaServerAdmissionReceipt:
    """Probe llama-server /health and /props, auditing context capacity and GGUF template safety."""
    base_url = _validate_server_url(server_url)
    if expected_min_ctx is not None and (type(expected_min_ctx) is not int or expected_min_ctx < 1):
        raise ValueError("expected_min_ctx must be a positive integer or None")
    if expected_model_substring is not None and (
        type(expected_model_substring) is not str or not expected_model_substring.strip()
    ):
        raise ValueError("expected_model_substring must be a nonempty string or None")
    if expected_chat_template_sha256 is not None:
        _validate_sha256(expected_chat_template_sha256, "expected_chat_template_sha256")
    if type(reject_suspicious_embedded_template) is not bool:
        raise ValueError("reject_suspicious_embedded_template must be a boolean")

    health = _http_json_request(
        f"{base_url}/health",
        method="GET",
        timeout_seconds=timeout_seconds,
        http_opener=http_opener,
    )
    health_status = health.get("status")
    if health_status != "ok":
        raise RuntimeError(f"llama-server /health is not ready: status={health_status!r}")

    props = _http_json_request(
        f"{base_url}/props",
        method="GET",
        timeout_seconds=timeout_seconds,
        http_opener=http_opener,
    )
    raw_model_path = props.get("model_path")
    model_path = raw_model_path if isinstance(raw_model_path, str) and raw_model_path.strip() else None
    raw_alias = props.get("model_alias")
    model_alias = raw_alias if isinstance(raw_alias, str) and raw_alias.strip() else None

    n_ctx: int | None = None
    default_gen = props.get("default_generation_settings")
    if isinstance(default_gen, dict) and type(default_gen.get("n_ctx")) is int:
        n_ctx = int(default_gen["n_ctx"])
    elif type(props.get("n_ctx")) is int:
        n_ctx = int(props["n_ctx"])

    total_slots = int(props["total_slots"]) if type(props.get("total_slots")) is int else None
    raw_build = props.get("build_info")
    build_info = raw_build if isinstance(raw_build, str) and raw_build.strip() else None

    if expected_min_ctx is not None:
        if n_ctx is None or n_ctx < expected_min_ctx:
            raise ValueError(
                f"llama-server n_ctx ({n_ctx}) is below required expected_min_ctx ({expected_min_ctx})"
            )

    if expected_model_substring is not None:
        haystack = " ".join(part for part in (model_path, model_alias) if part)
        if expected_model_substring not in haystack:
            raise ValueError(
                f"llama-server loaded model ({haystack!r}) does not match expected_model_substring={expected_model_substring!r}"
            )

    raw_template = props.get("chat_template")
    template_str = raw_template if isinstance(raw_template, str) else None
    template_audit = _audit_embedded_chat_template(template_str)
    if expected_chat_template_sha256 is not None:
        if template_audit["sha256"] != expected_chat_template_sha256:
            raise ValueError(
                f"llama-server embedded chat_template SHA-256 ({template_audit['sha256']}) "
                f"does not match expected pin ({expected_chat_template_sha256})"
            )
    if reject_suspicious_embedded_template and template_audit["suspicious"]:
        raise ValueError(
            "llama-server embedded GGUF chat_template failed zero-trust audit: "
            + ", ".join(template_audit["warnings"])
        )

    tokenize_ok: bool | None = None
    tokenize_count: int | None = None
    if probe_tokenize_text is not None:
        if type(probe_tokenize_text) is not str or not probe_tokenize_text:
            raise ValueError("probe_tokenize_text must be a nonempty string")
        tok_resp = _http_json_request(
            f"{base_url}/tokenize",
            method="POST",
            payload={"content": probe_tokenize_text, "add_special": False},
            timeout_seconds=timeout_seconds,
            http_opener=http_opener,
        )
        tokens = tok_resp.get("tokens")
        if not isinstance(tokens, list) or any(type(t) is not int or t < 0 for t in tokens):
            raise ValueError("llama-server /tokenize returned invalid token list")
        tokenize_ok = True
        tokenize_count = len(tokens)

    receipt = LlamaServerAdmissionReceipt(
        server_url=base_url,
        health_status=str(health_status),
        model_path=model_path,
        model_alias=model_alias,
        n_ctx=n_ctx,
        total_slots=total_slots,
        build_info=build_info,
        raw_token_id_prompting_enforced=True,
        embedded_chat_template_audit=template_audit,
        tokenize_probe_ok=tokenize_ok,
        tokenize_probe_token_count=tokenize_count,
    )
    if output_json is not None:
        payload = receipt.to_dict()
        payload["receipt_sha256"] = receipt.sha256
        _write_atomic_json(Path(output_json), payload)
    return receipt


def _extract_llama_server_completion(
    response: Mapping[str, Any],
    *,
    max_new_tokens: int,
    eos_token_ids: tuple[int, ...],
    stop_sequences: tuple[str, ...],
) -> tuple[tuple[int, ...], str, Literal["stop", "length", "cancelled", "error"], str, int | str | None]:
    raw_content = response.get("content")
    if type(raw_content) is not str:
        raise ValueError("llama-server /completion response missing string 'content'")
    raw_tokens = response.get("tokens")
    if not isinstance(raw_tokens, list) or any(type(t) is not int or t < 0 for t in raw_tokens):
        raise ValueError(
            "llama-server /completion response must include nonnegative integer 'tokens' "
            "(ensure return_tokens=true is supported by llama-server)"
        )
    if len(raw_tokens) > max_new_tokens:
        raise ValueError(
            f"llama-server returned {len(raw_tokens)} tokens, exceeding profile max_new_tokens ({max_new_tokens})"
        )
    gen_tokens = tuple(int(t) for t in raw_tokens)
    eos_set = set(eos_token_ids)
    stop_set = set(stop_sequences)

    stop_type = response.get("stop_type")
    stopped_eos = bool(response.get("stopped_eos", False))
    stopped_limit = bool(response.get("stopped_limit", False))
    stopped_word = bool(response.get("stopped_word", False))
    stopping_word = response.get("stopping_word")

    finish_reason: Literal["stop", "length", "cancelled", "error"]
    backend_finish_reason: str
    backend_stop_reason: int | str | None = None

    if stop_type == "eos" or (stop_type is None and stopped_eos):
        finish_reason = "stop"
        backend_finish_reason = "stop"
        if gen_tokens and gen_tokens[-1] in eos_set:
            backend_stop_reason = gen_tokens[-1]
    elif stop_type == "word" or (stop_type is None and stopped_word):
        finish_reason = "stop"
        backend_finish_reason = "stop"
        if type(stopping_word) is str and stopping_word in stop_set:
            backend_stop_reason = stopping_word
    elif stop_type == "limit" or (stop_type is None and stopped_limit):
        finish_reason = "length"
        backend_finish_reason = "length"
    elif gen_tokens and gen_tokens[-1] in eos_set:
        finish_reason = "stop"
        backend_finish_reason = "stop"
        backend_stop_reason = gen_tokens[-1]
    elif len(gen_tokens) >= max_new_tokens:
        finish_reason = "length"
        backend_finish_reason = "length"
    else:
        finish_reason = "stop"
        backend_finish_reason = "stop"

    return gen_tokens, raw_content, finish_reason, backend_finish_reason, backend_stop_reason


def run_resumable_llama_server_generation(
    run_identity: EvaluationRunIdentity,
    *,
    candidate_id: str,
    expected_prompt_contexts: dict[str, tuple[tuple[int, ...], bool]],
    output_jsonl_path: str | Path,
    server_url: str,
    backend_version: str,
    telemetry_path: str | Path | None = None,
    limits: BatchLimits | None = None,
    timeout_seconds: float = 120.0,
    http_opener: Callable[..., Any] | None = None,
) -> ResumableGenerationSummary:
    """Execute crash-resumable GGUF generation over raw prompt_token_ids via llama-server /completion."""
    if type(run_identity) is not EvaluationRunIdentity:
        raise ValueError("Resumable llama-server generation requires a frozen EvaluationRunIdentity")
    if run_identity.profile.track == "source_reproduction":
        raise ValueError("llama-server GGUF evaluation is forbidden on strict source_reproduction profiles")
    if run_identity.profile.backend != "llama_server" or run_identity.profile.backend_version != backend_version:
        raise ValueError(
            "llama-server backend/version does not match the frozen profile "
            f"(profile={run_identity.profile.backend!r}@{run_identity.profile.backend_version!r}, "
            f"supplied='llama_server'@{backend_version!r})"
        )
    if type(candidate_id) is not str or not candidate_id.strip() or len(candidate_id.encode("utf-8")) > 256:
        raise ValueError("candidate_id must be nonempty and at most 256 UTF-8 bytes")

    base_url = _validate_server_url(server_url)
    effective_limits = BatchLimits.for_run(run_identity) if limits is None else limits
    if type(effective_limits) is not BatchLimits:
        raise ValueError("Resumable generation limits must be a BatchLimits instance")
    if len(run_identity.expected_keys) > effective_limits.max_samples:
        raise ValueError("Run sample count exceeds configured BatchLimits.max_samples")

    contexts = run_identity.snapshot_prompt_contexts(expected_prompt_contexts, limits=effective_limits)
    if contexts is None:
        raise ValueError("Resumable llama-server generation requires explicit expected_prompt_contexts")

    output_path = Path(output_jsonl_path)
    if output_path.is_symlink():
        raise ValueError(f"Output JSONL path must not be a symlink: {output_path}")
    telem_path = Path(telemetry_path) if telemetry_path is not None else None
    if telem_path is not None and telem_path.is_symlink():
        raise ValueError(f"Telemetry path must not be a symlink: {telem_path}")

    completed_items, total_records, cap_hits, total_prompt_tokens, total_generated_tokens = _scan_existing_checkpoint(
        output_path,
        run_identity,
        candidate_id=candidate_id,
        contexts=contexts,
        limits=effective_limits,
    )
    ordered_items = tuple(sorted(run_identity.dataset.items, key=lambda item: item.item_id))
    pending_items = tuple(item for item in ordered_items if item.item_id not in completed_items)

    profile = run_identity.profile
    is_greedy = profile.temperature == 0.0
    started = time.monotonic()
    newly_generated_items = 0
    newly_generated_tokens = 0

    def emit_telemetry(status: str) -> None:
        if telem_path is None:
            return
        elapsed = max(0.0, time.monotonic() - started)
        tps = (newly_generated_tokens / elapsed) if elapsed > 0 and newly_generated_tokens > 0 else None
        payload = {
            "schema_version": 1,
            "record_type": "resumable_generation_telemetry",
            "status": status,
            "backend": "llama_server",
            "backend_version": backend_version,
            "server_url": base_url,
            "raw_token_id_prompting_enforced": True,
            "run_sha256": run_identity.sha256,
            "candidate_id": candidate_id,
            "total_items": len(ordered_items),
            "completed_items": len(completed_items) + newly_generated_items,
            "remaining_items": len(ordered_items) - len(completed_items) - newly_generated_items,
            "resumed_items": len(completed_items),
            "newly_generated_items": newly_generated_items,
            "total_records": total_records,
            "cap_hits": cap_hits,
            "total_prompt_tokens": total_prompt_tokens,
            "total_generated_tokens": total_generated_tokens,
            "elapsed_seconds": round(elapsed, 6),
            "tokens_per_second": round(tps, 4) if tps is not None else None,
        }
        _write_atomic_json(telem_path, payload)

    if pending_items:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        open_flags = os.O_WRONLY | os.O_CREAT | os.O_APPEND | getattr(os, "O_NOFOLLOW", 0)
        for item in pending_items:
            prompt_ids, thinking_open = contexts[item.item_id]
            request_id = f"{run_identity.sha256[:12]}:{candidate_id}:{item.item_id}"
            item_records: list[GenerationRecord] = []
            item_lines: list[bytes] = []

            for sample_idx in range(profile.samples_per_item):
                sample_seed = (profile.sampling_seed + sample_idx) & 0x7FFFFFFF
                req_payload: dict[str, Any] = {
                    "prompt": list(prompt_ids),
                    "n_predict": int(profile.max_new_tokens),
                    "temperature": 0.0 if is_greedy else float(profile.temperature),
                    "top_p": 1.0 if is_greedy else float(profile.top_p),
                    "top_k": 1 if is_greedy else int(profile.top_k),
                    "presence_penalty": float(profile.presence_penalty),
                    "seed": int(sample_seed),
                    "return_tokens": True,
                    "cache_prompt": False,
                }
                if profile.stop_sequences:
                    req_payload["stop"] = list(profile.stop_sequences)

                resp = _http_json_request(
                    f"{base_url}/completion",
                    method="POST",
                    payload=req_payload,
                    timeout_seconds=timeout_seconds,
                    http_opener=http_opener,
                )
                gen_tokens, text, finish_reason, backend_finish_reason, backend_stop_reason = (
                    _extract_llama_server_completion(
                        resp,
                        max_new_tokens=profile.max_new_tokens,
                        eos_token_ids=profile.eos_token_ids,
                        stop_sequences=profile.stop_sequences,
                    )
                )
                record = GenerationRecord(
                    run_identity.sha256,
                    candidate_id,
                    profile.sha256,
                    SampleKey(item.item_id, sample_idx, profile.sampling_seed),
                    len(prompt_ids),
                    gen_tokens,
                    text,
                    finish_reason,
                    thinking_open_from_prompt=thinking_open,
                    prompt_token_ids=prompt_ids,
                    backend_request_id=request_id,
                    backend_finish_reason=backend_finish_reason,
                    backend_stop_reason=backend_stop_reason,
                )
                run_identity.validate_generation(item, record)
                encoded = (record_to_json(record) + "\n").encode("utf-8")
                if len(encoded) - 1 > effective_limits.max_line_bytes:
                    raise ValueError(
                        f"Serialized generation record ({len(encoded) - 1} bytes) exceeds "
                        f"BatchLimits.max_line_bytes ({effective_limits.max_line_bytes} bytes)"
                    )
                item_records.append(record)
                item_lines.append(encoded)

            fd = os.open(os.fspath(output_path), open_flags, 0o644)
            try:
                if not stat.S_ISREG(os.fstat(fd).st_mode):
                    raise ValueError("Output JSONL path must be a regular non-symlink file")
                stream = os.fdopen(fd, "wb")
            except BaseException:
                os.close(fd)
                raise
            with stream:
                for line in item_lines:
                    stream.write(line)
                stream.flush()
                os.fsync(stream.fileno())

            newly_generated_items += 1
            total_records += len(item_records)
            for rec in item_records:
                cap_hits += int(rec.finish_reason == "length")
                total_prompt_tokens += rec.prompt_tokens
                gen_len = len(rec.generated_token_ids)
                total_generated_tokens += gen_len
                newly_generated_tokens += gen_len
            emit_telemetry("in_progress")

    elapsed = max(0.0, time.monotonic() - started)
    tps = (newly_generated_tokens / elapsed) if elapsed > 0 and newly_generated_tokens > 0 else None
    emit_telemetry("completed")
    return ResumableGenerationSummary(
        run_sha256=run_identity.sha256,
        candidate_id=candidate_id,
        output_jsonl_path=os.fspath(output_path),
        telemetry_path=os.fspath(telem_path) if telem_path is not None else None,
        total_items=len(ordered_items),
        resumed_items=len(completed_items),
        newly_generated_items=newly_generated_items,
        total_records=total_records,
        cap_hits=cap_hits,
        total_prompt_tokens=total_prompt_tokens,
        total_generated_tokens=total_generated_tokens,
        elapsed_seconds=round(elapsed, 6),
        tokens_per_second=round(tps, 4) if tps is not None else None,
        peak_vram_bytes=None,
    )


def _extract_prompt_token_logprobs(response: Mapping[str, Any], token_ids: tuple[int, ...]) -> list[float]:
    """Extract per-token log-probabilities for predicted positions token_ids[1:]."""
    expected_full = len(token_ids)
    expected_shifted = expected_full - 1

    def _entry_logprob(entry: Any, target_id: int) -> float:
        if _is_plain_finite(entry):
            return float(entry)
        if isinstance(entry, dict):
            if _is_plain_finite(entry.get("logprob")):
                return float(entry["logprob"])
            if _is_plain_finite(entry.get("prob")):
                prob = float(entry["prob"])
                if prob <= 0.0:
                    raise ValueError("Non-positive token probability in llama-server response")
                return math.log(prob)
            top = entry.get("top_logprobs") or entry.get("probs")
            if isinstance(top, list):
                for item in top:
                    if isinstance(item, dict) and item.get("id") == target_id:
                        if _is_plain_finite(item.get("logprob")):
                            return float(item["logprob"])
                        if _is_plain_finite(item.get("prob")):
                            prob = float(item["prob"])
                            if prob <= 0.0:
                                raise ValueError("Non-positive token probability in llama-server response")
                            return math.log(prob)
                if len(top) == 1 and isinstance(top[0], dict):
                    top_id = top[0].get("id")
                    if top_id is not None and top_id != target_id:
                        raise ValueError(
                            f"llama-server returned logprob for token id={top_id!r}, "
                            f"not target prompt token id={target_id!r}"
                        )
                    if _is_plain_finite(top[0].get("logprob")):
                        return float(top[0]["logprob"])
                    if _is_plain_finite(top[0].get("prob")):
                        prob = float(top[0]["prob"])
                        if prob <= 0.0:
                            raise ValueError("Non-positive token probability in llama-server response")
                        return math.log(prob)
        raise ValueError("Unable to extract finite logprob from llama-server response entry")

    raw_series: Any = None
    if isinstance(response.get("prompt_logprobs"), list):
        raw_series = response["prompt_logprobs"]
    elif isinstance(response.get("completion_probabilities"), list):
        raw_series = response["completion_probabilities"]
    elif isinstance(response.get("probs"), list):
        raw_series = response["probs"]

    if raw_series is None:
        raise ValueError(
            "llama-server /completion response missing prompt_logprobs / completion_probabilities"
        )

    if len(raw_series) == expected_full:
        entries = raw_series[1:]
    elif len(raw_series) == expected_shifted:
        entries = raw_series
    else:
        raise ValueError(
            f"llama-server returned {len(raw_series)} logprob entries for a {expected_full}-token sequence"
        )

    logprobs: list[float] = []
    for target_tok, entry in zip(token_ids[1:], entries):
        lp = _entry_logprob(entry, target_tok)
        if not math.isfinite(lp) or lp > 1e-6:
            raise ValueError(f"Invalid log-probability returned by llama-server: {lp!r}")
        logprobs.append(min(0.0, lp))
    return logprobs


@dataclass(frozen=True)
class LlamaServerCleanPerplexityReceipt:
    """Clean-corpus perplexity receipt measured via llama-server, compatible with CleanPerplexityReceipt."""

    run_sha256: str
    prompts_sha256: str
    model_label: str
    dtype: str
    server_url: str
    sequence_count: int
    total_predicted_tokens: int
    mean_nll: float
    clean_perplexity: float
    backend: str = field(default="llama_server", init=False)
    schema: str = field(default=LLAMA_SERVER_PERPLEXITY_SCHEMA, init=False)
    schema_version: int = field(default=1, init=False)
    record_type: str = field(default="clean_perplexity_receipt", init=False)

    def __post_init__(self) -> None:
        _validate_sha256(self.run_sha256, "run_sha256")
        _validate_sha256(self.prompts_sha256, "prompts_sha256")
        if not isinstance(self.model_label, str) or not self.model_label.strip():
            raise ValueError("model_label must be a nonempty string")
        if not isinstance(self.dtype, str) or not self.dtype.strip():
            raise ValueError("dtype must be a nonempty string")
        _validate_server_url(self.server_url)
        if type(self.sequence_count) is not int or self.sequence_count < 1:
            raise ValueError("sequence_count must be a positive integer")
        if type(self.total_predicted_tokens) is not int or self.total_predicted_tokens < 1:
            raise ValueError("total_predicted_tokens must be a positive integer")
        if not _is_plain_finite(self.mean_nll) or float(self.mean_nll) < 0.0:
            raise ValueError("mean_nll must be finite and >= 0.0")
        if not _is_plain_finite(self.clean_perplexity) or float(self.clean_perplexity) < 1.0:
            raise ValueError("clean_perplexity must be finite and >= 1.0")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @property
    def sha256(self) -> str:
        return _digest_object(self.to_dict())

    def to_json(self) -> str:
        payload = self.to_dict()
        payload["receipt_sha256"] = self.sha256
        return _canonical_json(payload)


def measure_llama_server_clean_perplexity(
    run_identity: EvaluationRunIdentity,
    prompt_contexts: dict[str, tuple[tuple[int, ...], bool]],
    *,
    server_url: str,
    model_label: str = "gguf_llama_server",
    dtype: str = "gguf",
    prompts_sha256: str | None = None,
    limits: BatchLimits | None = None,
    timeout_seconds: float = 120.0,
    output_json: str | Path | None = None,
    http_opener: Callable[..., Any] | None = None,
) -> LlamaServerCleanPerplexityReceipt:
    """Measure exact clean-reference perplexity via llama-server prompt log-probabilities."""
    if type(run_identity) is not EvaluationRunIdentity:
        raise ValueError("measure_llama_server_clean_perplexity requires a frozen EvaluationRunIdentity")
    if run_identity.profile.track != "validated_repair":
        raise ValueError("Clean perplexity measurement requires a validated_repair profile")
    if any(item.role != "clean_reference" for item in run_identity.dataset.items):
        raise ValueError("Clean perplexity measurement requires a pure clean_reference run manifest")
    base_url = _validate_server_url(server_url)
    validated = run_identity.snapshot_prompt_contexts(prompt_contexts, limits=limits)
    if validated is None:
        raise ValueError("Clean perplexity measurement requires complete pinned prompt contexts")

    ordered_ids = sorted(item.item_id for item in run_identity.dataset.items)
    total_nll = 0.0
    total_predicted_tokens = 0
    for item_id in ordered_ids:
        token_ids, _thinking_open = validated[item_id]
        if len(token_ids) < 2:
            raise ValueError(f"Clean reference item {item_id} requires at least 2 tokens for perplexity")
        resp = _http_json_request(
            f"{base_url}/completion",
            method="POST",
            payload={
                "prompt": list(token_ids),
                "n_predict": 0,
                "n_probs": 1,
                "post_sampling_probs": False,
                "cache_prompt": False,
                "logits_all": True,
            },
            timeout_seconds=timeout_seconds,
            http_opener=http_opener,
        )
        logprobs = _extract_prompt_token_logprobs(resp, token_ids)
        total_nll += sum(-lp for lp in logprobs)
        total_predicted_tokens += len(logprobs)

    mean_nll = total_nll / total_predicted_tokens
    try:
        ppl = math.exp(mean_nll)
    except OverflowError as exc:
        raise ValueError("Measured clean perplexity overflowed finite float representation") from exc
    if not math.isfinite(ppl) or ppl < 1.0:
        raise ValueError("Measured clean perplexity must be finite and >= 1.0")

    if prompts_sha256 is None:
        serialized = {item_id: [list(validated[item_id][0]), validated[item_id][1]] for item_id in ordered_ids}
        prompts_sha256 = hashlib.sha256(_canonical_json(serialized).encode("utf-8")).hexdigest()
    else:
        _validate_sha256(prompts_sha256, "prompts_sha256")

    receipt = LlamaServerCleanPerplexityReceipt(
        run_sha256=run_identity.sha256,
        prompts_sha256=prompts_sha256,
        model_label=model_label,
        dtype=dtype,
        server_url=base_url,
        sequence_count=len(ordered_ids),
        total_predicted_tokens=total_predicted_tokens,
        mean_nll=round(mean_nll, 8),
        clean_perplexity=ppl,
    )
    if output_json is not None:
        payload = receipt.to_dict()
        payload["receipt_sha256"] = receipt.sha256
        _write_atomic_json(Path(output_json), payload)
    return receipt


# ---------------------------------------------------------------------------
# Part B — Empirical Gate G2: Quantization-Survival Confirmation
# ---------------------------------------------------------------------------


def _summarize_backtrack_and_loops(
    pairs: Sequence[tuple[GenerationRecord, GenerationRecord]],
    *,
    pattern: re.Pattern[str] = DEFAULT_BACKTRACK_PATTERN,
) -> dict[str, Any]:
    base_markers = 0
    cand_markers = 0
    base_records_with_markers = 0
    cand_records_with_markers = 0
    base_cap_hits = 0
    cand_cap_hits = 0
    base_tail_degen = 0
    cand_tail_degen = 0
    tail_all_observed = True

    for orig, edit in pairs:
        b_hits = len(pattern.findall(orig.generated_text))
        c_hits = len(pattern.findall(edit.generated_text))
        base_markers += b_hits
        cand_markers += c_hits
        if b_hits > 0:
            base_records_with_markers += 1
        if c_hits > 0:
            cand_records_with_markers += 1
        if orig.finish_reason == "length":
            base_cap_hits += 1
        if edit.finish_reason == "length":
            cand_cap_hits += 1
        ot = _tail_degeneration_flag(orig)
        et = _tail_degeneration_flag(edit)
        if ot is None or et is None:
            tail_all_observed = False
        else:
            if ot:
                base_tail_degen += 1
            if et:
                cand_tail_degen += 1

    backtrack_reduction = (
        (base_markers - cand_markers) / base_markers if base_markers > 0 else None
    )
    cap_hit_reduction = (
        (base_cap_hits - cand_cap_hits) / base_cap_hits if base_cap_hits > 0 else None
    )
    tail_reduction = (
        (base_tail_degen - cand_tail_degen) / base_tail_degen
        if (tail_all_observed and base_tail_degen > 0)
        else None
    )
    return {
        "baseline_backtrack_markers": base_markers,
        "candidate_backtrack_markers": cand_markers,
        "baseline_records_with_backtracks": base_records_with_markers,
        "candidate_records_with_backtracks": cand_records_with_markers,
        "backtrack_reduction_fraction": backtrack_reduction,
        "baseline_cap_hits": base_cap_hits,
        "candidate_cap_hits": cand_cap_hits,
        "cap_hit_reduction_fraction": cap_hit_reduction,
        "baseline_tail_degenerations": base_tail_degen if tail_all_observed else None,
        "candidate_tail_degenerations": cand_tail_degen if tail_all_observed else None,
        "tail_degeneration_reduction_fraction": tail_reduction,
    }


@dataclass(frozen=True)
class QuantSurvivalGateG2Policy:
    """Falsifiable policy governing Empirical Gate G2 (Quantization Survival of Weight Surgery)."""

    min_problems: int = 32
    confidence_level: float = 0.95
    permutation_replicates: int = 4096
    permutation_seed: int = 0
    min_bf16_rescue_retention_ratio: float = 0.95
    max_permutation_p_value: float = 0.05
    min_ci_lower_bound: float = 0.0
    require_usable_answers: bool = True
    max_usability_regressions: int = 0
    max_new_tail_degenerations: int = 0
    allow_unavailable_tail_health: bool = False
    require_clean_perplexity: bool = False
    max_clean_perplexity_ratio: float = 1.03
    min_backtrack_reduction_fraction: float | None = None
    unpinned_collapse_retention_threshold: float = 0.75

    def __post_init__(self) -> None:
        if type(self.min_problems) is not int or self.min_problems < 16:
            raise ValueError("min_problems must be an integer >= 16")
        if not _is_plain_finite(self.confidence_level) or not 0.5 < float(self.confidence_level) <= 0.9999:
            raise ValueError("confidence_level must be finite and in (0.5, 0.9999]")
        if type(self.permutation_replicates) is not int or not 512 <= self.permutation_replicates <= 100000:
            raise ValueError("permutation_replicates must be an integer in [512, 100000]")
        if type(self.permutation_seed) is not int or not 0 <= self.permutation_seed < 2 ** 32:
            raise ValueError("permutation_seed must be a bounded plain integer")
        if not _is_plain_finite(self.min_bf16_rescue_retention_ratio) or not 0.0 < float(self.min_bf16_rescue_retention_ratio) <= 1.0:
            raise ValueError("min_bf16_rescue_retention_ratio must be finite and in (0.0, 1.0]")
        if not _is_plain_finite(self.max_permutation_p_value) or not 0.0 < float(self.max_permutation_p_value) <= 0.25:
            raise ValueError("max_permutation_p_value must be finite and in (0.0, 0.25]")
        if not _is_plain_finite(self.min_ci_lower_bound) or float(self.min_ci_lower_bound) < 0.0:
            raise ValueError("min_ci_lower_bound must be finite and >= 0.0")
        for flag_name in ("require_usable_answers", "allow_unavailable_tail_health", "require_clean_perplexity"):
            if type(getattr(self, flag_name)) is not bool:
                raise ValueError(f"{flag_name} must be a boolean")
        for count_name in ("max_usability_regressions", "max_new_tail_degenerations"):
            if type(getattr(self, count_name)) is not int or getattr(self, count_name) < 0:
                raise ValueError(f"{count_name} must be a nonnegative integer")
        if not _is_plain_finite(self.max_clean_perplexity_ratio) or float(self.max_clean_perplexity_ratio) < 1.0:
            raise ValueError("max_clean_perplexity_ratio must be finite and >= 1.0")
        if self.min_backtrack_reduction_fraction is not None:
            if not _is_plain_finite(self.min_backtrack_reduction_fraction) or not 0.0 < float(self.min_backtrack_reduction_fraction) <= 1.0:
                raise ValueError("min_backtrack_reduction_fraction must be finite in (0.0, 1.0] or None")
        if not _is_plain_finite(self.unpinned_collapse_retention_threshold) or not 0.0 < float(self.unpinned_collapse_retention_threshold) < 1.0:
            raise ValueError("unpinned_collapse_retention_threshold must be finite and in (0.0, 1.0)")

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "min_problems": self.min_problems,
            "confidence_level": float(self.confidence_level),
            "permutation_replicates": self.permutation_replicates,
            "permutation_seed": self.permutation_seed,
            "min_bf16_rescue_retention_ratio": float(self.min_bf16_rescue_retention_ratio),
            "max_permutation_p_value": float(self.max_permutation_p_value),
            "min_ci_lower_bound": float(self.min_ci_lower_bound),
            "require_usable_answers": self.require_usable_answers,
            "max_usability_regressions": self.max_usability_regressions,
            "max_new_tail_degenerations": self.max_new_tail_degenerations,
            "allow_unavailable_tail_health": self.allow_unavailable_tail_health,
            "require_clean_perplexity": self.require_clean_perplexity,
            "max_clean_perplexity_ratio": float(self.max_clean_perplexity_ratio),
            "min_backtrack_reduction_fraction": (
                None if self.min_backtrack_reduction_fraction is None else float(self.min_backtrack_reduction_fraction)
            ),
            "unpinned_collapse_retention_threshold": float(self.unpinned_collapse_retention_threshold),
        }
        return payload

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "QuantSurvivalGateG2Policy":
        if not isinstance(data, Mapping):
            raise ValueError("QuantSurvivalGateG2Policy requires a JSON object")
        return cls(**dict(data))

    @property
    def sha256(self) -> str:
        return _digest_object(self.to_dict())


@dataclass(frozen=True)
class QuantSurvivalGateG2Report:
    """Immutable hash-pinned WP13 Empirical Gate G2 report."""

    bf16_confirmation_report_sha256: str
    bf16_confirmation_run_sha256: str
    bf16_confirmation_dataset_sha256: str
    quant_confirmation_run_sha256: str
    quant_confirmation_dataset_sha256: str
    overlap_disjoint: bool
    quant_format_label: str
    baseline_candidate_id: str
    pinned_candidate_id: str
    unpinned_candidate_id: str | None
    policy: QuantSurvivalGateG2Policy
    bf16_reference_net_accuracy_gain: float
    pinned_net_accuracy_gain: float | None
    bf16_rescue_retention_ratio: float | None
    pinned_stats: ProblemClusteredStats | None
    pinned_summary: dict[str, Any] | None
    pinned_backtrack_metrics: dict[str, Any] | None
    clean_perplexity_baseline: float | None
    clean_perplexity_candidate: float | None
    clean_perplexity_ratio: float | None
    unpinned_ablation: dict[str, Any] | None
    provenance: dict[str, Any]
    outcome: Literal[
        "confirmed_quant_survival",
        "rejected_quant_survival",
        "insufficient_evidence",
        "validation_failed",
    ]
    empirical_quant_gate_g2_passed: bool
    failure_reasons: tuple[str, ...]
    schema: str = field(default=QUANT_SURVIVAL_GATE_G2_SCHEMA, init=False)
    schema_version: int = field(default=1, init=False)
    record_type: Literal["wp13_quant_survival_gate_g2_report"] = field(
        default="wp13_quant_survival_gate_g2_report", init=False
    )
    claim_scope: str = field(default=QUANT_EVAL_CLAIM_SCOPE, init=False)

    def to_dict(self) -> dict[str, Any]:
        pinned_summary_copy = None
        if self.pinned_summary is not None:
            pinned_summary_copy = dict(self.pinned_summary)
            pinned_summary_copy["by_item"] = list(pinned_summary_copy["by_item"])
        return {
            "schema": self.schema,
            "schema_version": self.schema_version,
            "record_type": self.record_type,
            "claim_scope": self.claim_scope,
            "bf16_confirmation_report_sha256": self.bf16_confirmation_report_sha256,
            "bf16_confirmation_run_sha256": self.bf16_confirmation_run_sha256,
            "bf16_confirmation_dataset_sha256": self.bf16_confirmation_dataset_sha256,
            "quant_confirmation_run_sha256": self.quant_confirmation_run_sha256,
            "quant_confirmation_dataset_sha256": self.quant_confirmation_dataset_sha256,
            "overlap_disjoint": self.overlap_disjoint,
            "quant_format_label": self.quant_format_label,
            "baseline_candidate_id": self.baseline_candidate_id,
            "pinned_candidate_id": self.pinned_candidate_id,
            "unpinned_candidate_id": self.unpinned_candidate_id,
            "policy_sha256": self.policy.sha256,
            "policy": self.policy.to_dict(),
            "bf16_reference_net_accuracy_gain": float(self.bf16_reference_net_accuracy_gain),
            "pinned_net_accuracy_gain": self.pinned_net_accuracy_gain,
            "bf16_rescue_retention_ratio": self.bf16_rescue_retention_ratio,
            "pinned_stats": None if self.pinned_stats is None else self.pinned_stats.to_dict(),
            "pinned_summary": pinned_summary_copy,
            "pinned_backtrack_metrics": self.pinned_backtrack_metrics,
            "clean_perplexity_baseline": self.clean_perplexity_baseline,
            "clean_perplexity_candidate": self.clean_perplexity_candidate,
            "clean_perplexity_ratio": self.clean_perplexity_ratio,
            "unpinned_ablation": self.unpinned_ablation,
            "provenance": dict(self.provenance),
            "outcome": self.outcome,
            "empirical_quant_gate_g2_passed": self.empirical_quant_gate_g2_passed,
            "failure_reasons": list(self.failure_reasons),
        }

    @property
    def sha256(self) -> str:
        return _digest_object(self.to_dict())

    def to_json(self) -> str:
        payload = self.to_dict()
        payload["report_sha256"] = self.sha256
        return _canonical_json(payload)


def evaluate_quant_survival_gate_g2(
    bf16_confirmation_report: Mapping[str, Any],
    *,
    bf16_confirmation_run: EvaluationRunIdentity,
    quant_confirmation_run: EvaluationRunIdentity,
    quant_baseline_records: Sequence[GenerationRecord],
    quant_pinned_records: Sequence[GenerationRecord],
    baseline_candidate_id: str,
    pinned_candidate_id: str,
    quant_format_label: str = "quantized_q8_0_pinned",
    policy: QuantSurvivalGateG2Policy | None = None,
    expected_bf16_report_sha256: str | None = None,
    quant_prompt_contexts: dict[str, tuple[tuple[int, ...], bool]] | None = None,
    limits: BatchLimits | None = None,
    baseline_clean_perplexity: float | None = None,
    candidate_clean_perplexity: float | None = None,
    quant_unpinned_records: Sequence[GenerationRecord] | None = None,
    unpinned_candidate_id: str | None = None,
    provenance: Mapping[str, Any] | None = None,
) -> QuantSurvivalGateG2Report:
    """Evaluate Empirical Gate G2: Quantization Survival of Weight Surgery.

    Requires a cryptographically verified, confirmed BF16 WP07 ConfirmationReport and its
    matching prior BF16 confirmation run manifest, enforces strict dataset/prompt
    disjointness against that spent WP07 holdout, then audits the quantized pinned candidate
    (and optional unpinned ablation arm) on a fresh frozen confirmation split.
    """
    validated_bf16 = validate_wp07_confirmation_report(
        bf16_confirmation_report,
        expected_report_sha256=expected_bf16_report_sha256,
    )
    bf16_report_sha = str(validated_bf16["report_sha256"])
    bf16_conf_run_sha = _validate_sha256(
        validated_bf16.get("confirmation_run_sha256"),
        "bf16_confirmation_report.confirmation_run_sha256",
    )
    bf16_mean_delta = float(validated_bf16["stats"]["mean_delta"])
    if not math.isfinite(bf16_mean_delta) or bf16_mean_delta <= 0.0:
        raise ValueError("Confirmed BF16 reference report must have strictly positive stats.mean_delta")

    if type(bf16_confirmation_run) is not EvaluationRunIdentity:
        raise ValueError("Gate G2 requires a frozen EvaluationRunIdentity for prior BF16 confirmation")
    if bf16_confirmation_run.sha256 != bf16_conf_run_sha:
        raise ValueError(
            f"bf16_confirmation_run sha256 {bf16_confirmation_run.sha256} does not match "
            f"BF16 confirmation_report.confirmation_run_sha256 {bf16_conf_run_sha}"
        )
    if any(item.role != "confirmation" for item in bf16_confirmation_run.dataset.items):
        raise ValueError("Gate G2 bf16_confirmation_run must contain only confirmation-role items")

    if type(quant_confirmation_run) is not EvaluationRunIdentity:
        raise ValueError("Gate G2 requires a frozen EvaluationRunIdentity for quantized confirmation")
    if quant_confirmation_run.profile.track != "validated_repair":
        raise ValueError("Gate G2 quantized confirmation requires a validated_repair profile")
    if any(item.role != "confirmation" for item in quant_confirmation_run.dataset.items):
        raise ValueError("Gate G2 quant_confirmation_run must contain only confirmation-role items")

    if type(quant_format_label) is not str or not quant_format_label.strip():
        raise ValueError("quant_format_label must be a nonempty string")
    if type(baseline_candidate_id) is not str or not baseline_candidate_id.strip():
        raise ValueError("baseline_candidate_id must be a nonempty string")
    if type(pinned_candidate_id) is not str or not pinned_candidate_id.strip():
        raise ValueError("pinned_candidate_id must be a nonempty string")
    if baseline_candidate_id == pinned_candidate_id:
        raise ValueError("baseline_candidate_id and pinned_candidate_id must be distinct")

    if (quant_unpinned_records is None) != (unpinned_candidate_id is None):
        raise ValueError("quant_unpinned_records and unpinned_candidate_id must be provided together")
    if unpinned_candidate_id is not None:
        if type(unpinned_candidate_id) is not str or not unpinned_candidate_id.strip():
            raise ValueError("unpinned_candidate_id must be a nonempty string")
        if unpinned_candidate_id in (baseline_candidate_id, pinned_candidate_id):
            raise ValueError("unpinned_candidate_id must be distinct from baseline and pinned candidate IDs")

    active_policy = QuantSurvivalGateG2Policy() if policy is None else policy
    if type(active_policy) is not QuantSurvivalGateG2Policy:
        raise ValueError("policy must be a QuantSurvivalGateG2Policy")
    if limits is not None and type(limits) is not BatchLimits:
        raise ValueError("limits must be a BatchLimits instance")

    if baseline_clean_perplexity is not None:
        if not _is_plain_finite(baseline_clean_perplexity) or float(baseline_clean_perplexity) < 1.0:
            raise ValueError("baseline_clean_perplexity must be finite and >= 1.0")
        baseline_clean_perplexity = float(baseline_clean_perplexity)
    if candidate_clean_perplexity is not None:
        if not _is_plain_finite(candidate_clean_perplexity) or float(candidate_clean_perplexity) < 1.0:
            raise ValueError("candidate_clean_perplexity must be finite and >= 1.0")
        candidate_clean_perplexity = float(candidate_clean_perplexity)

    def _build_overlap_failure(reason: str) -> QuantSurvivalGateG2Report:
        return QuantSurvivalGateG2Report(
            bf16_confirmation_report_sha256=bf16_report_sha,
            bf16_confirmation_run_sha256=bf16_confirmation_run.sha256,
            bf16_confirmation_dataset_sha256=bf16_confirmation_run.dataset.sha256,
            quant_confirmation_run_sha256=quant_confirmation_run.sha256,
            quant_confirmation_dataset_sha256=quant_confirmation_run.dataset.sha256,
            overlap_disjoint=False,
            quant_format_label=quant_format_label.strip(),
            baseline_candidate_id=baseline_candidate_id,
            pinned_candidate_id=pinned_candidate_id,
            unpinned_candidate_id=unpinned_candidate_id,
            policy=active_policy,
            bf16_reference_net_accuracy_gain=bf16_mean_delta,
            pinned_net_accuracy_gain=None,
            bf16_rescue_retention_ratio=None,
            pinned_stats=None,
            pinned_summary=None,
            pinned_backtrack_metrics=None,
            clean_perplexity_baseline=baseline_clean_perplexity,
            clean_perplexity_candidate=candidate_clean_perplexity,
            clean_perplexity_ratio=None,
            unpinned_ablation=None,
            provenance=dict(provenance) if provenance is not None else {},
            outcome="validation_failed",
            empirical_quant_gate_g2_passed=False,
            failure_reasons=(reason,),
        )

    # Strict disjointness audit: Gate G2 must use a fresh confirmation split disjoint from
    # the already-spent BF16 WP07 confirmation split (dataset SHA, item IDs, exact & near-duplicate prompts).
    if bf16_confirmation_run.dataset.sha256 == quant_confirmation_run.dataset.sha256:
        return _build_overlap_failure("bf16_quant_confirmation_dataset_reused")
    bf16_ids = {item.item_id for item in bf16_confirmation_run.dataset.items}
    quant_ids = {item.item_id for item in quant_confirmation_run.dataset.items}
    if bf16_ids & quant_ids:
        return _build_overlap_failure("bf16_quant_confirmation_item_id_overlap")
    bf16_contents = {(item.prompt, item.messages) for item in bf16_confirmation_run.dataset.items}
    quant_contents = {(item.prompt, item.messages) for item in quant_confirmation_run.dataset.items}
    if bf16_contents & quant_contents:
        return _build_overlap_failure("bf16_quant_confirmation_prompt_overlap")

    bf16_policy = validated_bf16.get("policy")
    near_dup_threshold = 0.9
    if isinstance(bf16_policy, Mapping) and _is_plain_finite(bf16_policy.get("near_duplicate_threshold")):
        cand_thresh = float(bf16_policy["near_duplicate_threshold"])
        if 0.0 < cand_thresh <= 1.0:
            near_dup_threshold = cand_thresh
    # audit_dataset_overlaps compares items across distinct roles; relabel the prior
    # BF16 confirmation items strictly for cross-split near-duplicate checking.
    relabeled_bf16_items = tuple(
        replace(item, role="development") for item in bf16_confirmation_run.dataset.items
    )
    combined_manifest = DatasetManifest(relabeled_bf16_items + quant_confirmation_run.dataset.items)
    n_combined = len(combined_manifest.items)
    max_cmp = max(100000, n_combined * (n_combined - 1) // 2)
    overlap_audit = audit_dataset_overlaps(
        combined_manifest,
        near_duplicate_threshold=near_dup_threshold,
        max_comparisons=max_cmp,
    )
    if overlap_audit.review_required:
        return _build_overlap_failure("bf16_quant_confirmation_prompt_overlap")

    effective_limits = BatchLimits.for_run(quant_confirmation_run) if limits is None else limits
    conf_contexts = quant_confirmation_run.snapshot_prompt_contexts(quant_prompt_contexts, limits=effective_limits)
    val_base = quant_confirmation_run.validate_generations(
        quant_baseline_records,
        candidate_id=baseline_candidate_id,
        expected_prompt_contexts=conf_contexts,
        limits=effective_limits,
    )
    val_pinned = quant_confirmation_run.validate_generations(
        quant_pinned_records,
        candidate_id=pinned_candidate_id,
        expected_prompt_contexts=conf_contexts,
        limits=effective_limits,
    )
    pinned_pairs = pair_generation_records(
        val_base, val_pinned, expected_keys=quant_confirmation_run.expected_keys
    )
    pinned_summary = _summarize_paired_batch(pinned_pairs)
    pinned_backtracks = _summarize_backtrack_and_loops(pinned_pairs)

    validation_failures: list[str] = []
    insufficient_reasons: list[str] = []
    gate_failures: list[str] = []

    if not pinned_summary["quality_complete"]:
        validation_failures.append("quant_quality_incomplete")

    if active_policy.require_usable_answers:
        if not pinned_summary["usability_complete"]:
            validation_failures.append("quant_usability_incomplete")
        else:
            if pinned_summary["unusable_rescued_answers"] > 0:
                gate_failures.append("quant_unusable_rescued_answer")
            if pinned_summary["usable_regressions"] > active_policy.max_usability_regressions:
                gate_failures.append("quant_usability_regression_exceeded")

    if not pinned_summary["tail_health_complete"]:
        if not active_policy.allow_unavailable_tail_health:
            validation_failures.append("quant_tail_health_unavailable")
    elif pinned_summary["new_tail_degenerations"] > active_policy.max_new_tail_degenerations:
        gate_failures.append("quant_new_tail_degeneration_exceeded")

    pinned_stats: ProblemClusteredStats | None = None
    pinned_net_gain: float | None = None
    retention_ratio: float | None = None

    if pinned_summary["problem_count"] < active_policy.min_problems:
        insufficient_reasons.append("below_min_quant_confirmation_problems")
    elif pinned_summary["quality_complete"]:
        problem_deltas = [row["accuracy_delta"] for row in pinned_summary["by_item"]]
        pinned_stats = compute_problem_clustered_stats(
            problem_deltas,
            confidence_level=active_policy.confidence_level,
            permutation_replicates=active_policy.permutation_replicates,
            permutation_seed=active_policy.permutation_seed,
        )
        pinned_net_gain = float(pinned_stats.mean_delta)
        retention_ratio = pinned_net_gain / bf16_mean_delta
        if retention_ratio < active_policy.min_bf16_rescue_retention_ratio:
            gate_failures.append("quant_bf16_rescue_retention_below_threshold")
        if not (pinned_stats.ci_lower > active_policy.min_ci_lower_bound):
            gate_failures.append("quant_ci_lower_not_positive")
        if pinned_stats.permutation_p_value >= active_policy.max_permutation_p_value:
            gate_failures.append("quant_permutation_p_exceeded")

    ppl_ratio: float | None = None
    if baseline_clean_perplexity is not None and candidate_clean_perplexity is not None:
        ppl_ratio = candidate_clean_perplexity / baseline_clean_perplexity
        if not math.isfinite(ppl_ratio) or ppl_ratio > active_policy.max_clean_perplexity_ratio:
            gate_failures.append("quant_clean_perplexity_ratio_exceeded")
    elif active_policy.require_clean_perplexity or (
        (baseline_clean_perplexity is None) != (candidate_clean_perplexity is None)
    ):
        validation_failures.append("quant_clean_perplexity_missing")

    if active_policy.min_backtrack_reduction_fraction is not None:
        bt_frac = pinned_backtracks["backtrack_reduction_fraction"]
        if bt_frac is None:
            gate_failures.append("quant_backtrack_baseline_zero")
        elif bt_frac < active_policy.min_backtrack_reduction_fraction:
            gate_failures.append("quant_backtrack_reduction_below_threshold")

    unpinned_ablation: dict[str, Any] | None = None
    if quant_unpinned_records is not None and unpinned_candidate_id is not None:
        val_unpinned = quant_confirmation_run.validate_generations(
            quant_unpinned_records,
            candidate_id=unpinned_candidate_id,
            expected_prompt_contexts=conf_contexts,
            limits=effective_limits,
        )
        unpinned_pairs = pair_generation_records(
            val_base, val_unpinned, expected_keys=quant_confirmation_run.expected_keys
        )
        unpinned_summary = _summarize_paired_batch(unpinned_pairs)
        unpinned_backtracks = _summarize_backtrack_and_loops(unpinned_pairs)
        unpinned_stats: ProblemClusteredStats | None = None
        unpinned_mean_delta: float | None = None
        unpinned_retention: float | None = None
        rescue_loss_fraction: float | None = None
        unpinned_collapsed: bool | None = None
        pinning_recovery_delta: float | None = None

        if unpinned_summary["quality_complete"] and unpinned_summary["problem_count"] >= 2:
            u_deltas = [row["accuracy_delta"] for row in unpinned_summary["by_item"]]
            unpinned_stats = compute_problem_clustered_stats(
                u_deltas,
                confidence_level=active_policy.confidence_level,
                permutation_replicates=active_policy.permutation_replicates,
                permutation_seed=active_policy.permutation_seed,
            )
            unpinned_mean_delta = float(unpinned_stats.mean_delta)
            unpinned_retention = unpinned_mean_delta / bf16_mean_delta
            rescue_loss_fraction = 1.0 - unpinned_retention
            unpinned_collapsed = unpinned_retention < active_policy.unpinned_collapse_retention_threshold
            if pinned_net_gain is not None:
                pinning_recovery_delta = pinned_net_gain - unpinned_mean_delta

        unpinned_ablation = {
            "candidate_id": unpinned_candidate_id,
            "net_accuracy_gain": unpinned_mean_delta,
            "bf16_rescue_retention_ratio": unpinned_retention,
            "rescue_loss_fraction": rescue_loss_fraction,
            "collapse_threshold_retention": float(active_policy.unpinned_collapse_retention_threshold),
            "unpinned_collapsed": unpinned_collapsed,
            "unpinned_verdict": (
                None
                if unpinned_collapsed is None
                else ("rejected_collapse_gt_25pct" if unpinned_collapsed else "survived_unpinned")
            ),
            "pinning_recovery_delta": pinning_recovery_delta,
            "stats": None if unpinned_stats is None else unpinned_stats.to_dict(),
            "backtrack_metrics": unpinned_backtracks,
            "new_tail_degenerations": unpinned_summary["new_tail_degenerations"],
        }

    all_reasons = tuple(validation_failures + insufficient_reasons + gate_failures)
    if validation_failures:
        outcome: Literal[
            "confirmed_quant_survival",
            "rejected_quant_survival",
            "insufficient_evidence",
            "validation_failed",
        ] = "validation_failed"
    elif insufficient_reasons:
        outcome = "insufficient_evidence"
    elif gate_failures:
        outcome = "rejected_quant_survival"
    else:
        outcome = "confirmed_quant_survival"

    return QuantSurvivalGateG2Report(
        bf16_confirmation_report_sha256=bf16_report_sha,
        bf16_confirmation_run_sha256=bf16_confirmation_run.sha256,
        bf16_confirmation_dataset_sha256=bf16_confirmation_run.dataset.sha256,
        quant_confirmation_run_sha256=quant_confirmation_run.sha256,
        quant_confirmation_dataset_sha256=quant_confirmation_run.dataset.sha256,
        overlap_disjoint=True,
        quant_format_label=quant_format_label.strip(),
        baseline_candidate_id=baseline_candidate_id,
        pinned_candidate_id=pinned_candidate_id,
        unpinned_candidate_id=unpinned_candidate_id,
        policy=active_policy,
        bf16_reference_net_accuracy_gain=bf16_mean_delta,
        pinned_net_accuracy_gain=pinned_net_gain,
        bf16_rescue_retention_ratio=retention_ratio,
        pinned_stats=pinned_stats,
        pinned_summary=pinned_summary,
        pinned_backtrack_metrics=pinned_backtracks,
        clean_perplexity_baseline=baseline_clean_perplexity,
        clean_perplexity_candidate=candidate_clean_perplexity,
        clean_perplexity_ratio=ppl_ratio,
        unpinned_ablation=unpinned_ablation,
        provenance=dict(provenance) if provenance is not None else {},
        outcome=outcome,
        empirical_quant_gate_g2_passed=(outcome == "confirmed_quant_survival"),
        failure_reasons=all_reasons,
    )


def validate_quant_survival_gate_g2_report(
    report: Mapping[str, Any],
    *,
    expected_report_sha256: str | None = None,
    require_confirmed: bool = True,
) -> dict[str, Any]:
    """Fail-closed cryptographic and statistical verifier for a stored Gate G2 report."""
    if not isinstance(report, Mapping):
        raise ValueError("Gate G2 verification requires a JSON object")
    data = dict(report)
    if (
        data.get("schema") != QUANT_SURVIVAL_GATE_G2_SCHEMA
        or data.get("schema_version") != 1
        or data.get("record_type") != "wp13_quant_survival_gate_g2_report"
    ):
        raise ValueError("Unsupported or invalid Gate G2 report schema/record_type")

    recorded_sha = _validate_sha256(data.get("report_sha256"), "gate_g2.report_sha256")
    recomputed_sha = _digest_object({k: v for k, v in data.items() if k != "report_sha256"})
    if recorded_sha != recomputed_sha:
        raise ValueError("gate_g2.report_sha256 integrity mismatch")
    if expected_report_sha256 is not None:
        pinned = _validate_sha256(expected_report_sha256, "expected_report_sha256")
        if recorded_sha != pinned:
            raise ValueError("gate_g2.report_sha256 does not match expected pin")

    _validate_sha256(data.get("bf16_confirmation_report_sha256"), "gate_g2.bf16_confirmation_report_sha256")
    _validate_sha256(data.get("bf16_confirmation_run_sha256"), "gate_g2.bf16_confirmation_run_sha256")
    bf16_ds_sha = _validate_sha256(
        data.get("bf16_confirmation_dataset_sha256"), "gate_g2.bf16_confirmation_dataset_sha256"
    )
    _validate_sha256(data.get("quant_confirmation_run_sha256"), "gate_g2.quant_confirmation_run_sha256")
    quant_ds_sha = _validate_sha256(
        data.get("quant_confirmation_dataset_sha256"), "gate_g2.quant_confirmation_dataset_sha256"
    )
    overlap_disjoint = data.get("overlap_disjoint")
    if type(overlap_disjoint) is not bool:
        raise ValueError("Gate G2 report missing boolean overlap_disjoint")

    raw_policy = data.get("policy")
    if not isinstance(raw_policy, dict):
        raise ValueError("Gate G2 report missing policy object")
    policy = QuantSurvivalGateG2Policy.from_dict(raw_policy)
    policy_sha = _validate_sha256(data.get("policy_sha256"), "gate_g2.policy_sha256")
    if policy.sha256 != policy_sha:
        raise ValueError("gate_g2.policy_sha256 integrity mismatch")

    outcome = data.get("outcome")
    passed = data.get("empirical_quant_gate_g2_passed")
    if type(passed) is not bool or passed != (outcome == "confirmed_quant_survival"):
        raise ValueError("Gate G2 report empirical_quant_gate_g2_passed disagrees with outcome")

    if require_confirmed:
        if outcome != "confirmed_quant_survival":
            raise ValueError(f"Gate G2 not confirmed: outcome={outcome!r}")
        if overlap_disjoint is not True:
            raise ValueError("Confirmed Gate G2 report must have overlap_disjoint=True")
        if bf16_ds_sha == quant_ds_sha:
            raise ValueError("Confirmed Gate G2 report cannot reuse BF16 confirmation dataset")
        failure_reasons = data.get("failure_reasons")
        if not isinstance(failure_reasons, list) or len(failure_reasons) != 0:
            raise ValueError(f"Confirmed Gate G2 report has non-empty failure_reasons={failure_reasons!r}")
        stats = data.get("pinned_stats")
        if not isinstance(stats, dict):
            raise ValueError("Confirmed Gate G2 report missing pinned_stats")
        if type(stats.get("problem_count")) is not int or stats["problem_count"] < policy.min_problems:
            raise ValueError("Confirmed Gate G2 problem_count below policy.min_problems")
        if not _is_plain_finite(stats.get("ci_lower")) or float(stats["ci_lower"]) <= policy.min_ci_lower_bound:
            raise ValueError("Confirmed Gate G2 ci_lower does not exceed policy.min_ci_lower_bound")
        if (
            not _is_plain_finite(stats.get("permutation_p_value"))
            or float(stats["permutation_p_value"]) >= policy.max_permutation_p_value
        ):
            raise ValueError("Confirmed Gate G2 permutation_p_value violates policy.max_permutation_p_value")
        retention = data.get("bf16_rescue_retention_ratio")
        if not _is_plain_finite(retention) or float(retention) < policy.min_bf16_rescue_retention_ratio:
            raise ValueError("Confirmed Gate G2 bf16_rescue_retention_ratio below policy minimum")
        if policy.require_clean_perplexity:
            ppl_ratio = data.get("clean_perplexity_ratio")
            if not _is_plain_finite(ppl_ratio) or float(ppl_ratio) > policy.max_clean_perplexity_ratio:
                raise ValueError("Confirmed Gate G2 clean_perplexity_ratio violates policy bound")

    return data
