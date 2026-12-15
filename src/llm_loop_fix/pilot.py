"""Turnkey WP02a MIT GSM8K exporter, prospective pilot budget contract, and feasibility summarizer.

This module is strictly pure-Python and torch-free so it runs identically in the
locked CPU environment, CI, and bare Python hosts without modifying dependency locks.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import ast
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import ssl
import stat
import sys
import tempfile
from typing import Any, Callable, Literal
import urllib.request

from .records import (
    SOURCE_GSM8K_REVISION,
    SOURCE_MODEL_REPO,
    SOURCE_MODEL_REVISION,
    _reject_constant,
    _split_jsonl_lines,
    _unique_object,
)
from .runner import _validate_vllm_runtime_options

PINNED_GSM8K_HF_REPO = "openai/gsm8k"
PINNED_GSM8K_HF_REVISION = SOURCE_GSM8K_REVISION
PINNED_GSM8K_UPSTREAM_REPO = "openai/grade-school-math"
PINNED_GSM8K_UPSTREAM_COMMIT = "3101c7d5072418e28b9008a6636bde82a006892c"
GSM8K_SPLIT_EXPECTED_ROWS: dict[str, int] = {"test": 1319, "train": 7473}
DEFAULT_FULL_GSM8K_TEST_ITEMS = 1319
MIT_DEEPMATH_HF_REPO = "zwhe99/DeepMath-103K"
MIT_DEEPMATH_HF_REVISION = "d5c865cdfbd4244cfeeec669bc7c7173a552a8f8"
MIT_DEEPMATH_TOTAL_SHARDS = 10
APACHE_POLARIS_HF_REPO = "POLARIS-Project/Polaris-Dataset-53K"
APACHE_POLARIS_HF_REVISION = "296f8e34132e63f4a1d70e0dcc8bddebb43f03e4"
APACHE_POLARIS_FILENAME = "polaris-data-53K.jsonl"
APACHE_BIGCODEBENCH_HF_REPO = "bigcode/bigcodebench"
APACHE_BIGCODEBENCH_HF_REVISION = "b74c0d0bf70d2c0bc459be537895cca163007f1a"
APACHE_BIGCODEBENCH_FILENAME = "data/v0.1.4-00000-of-00001.parquet"
BIGCODEBENCH_LIBS_MODES = ("available", "stdlib", "all")
_MAX_EXPORT_BYTES = 32 * 1048576
_MAX_POLARIS_EXPORT_BYTES = 64 * 1048576
_MAX_JSON_RECEIPT_BYTES = 16 * 1048576
_NGC_IMAGE_RE = re.compile(r"^nvcr\.io/nvidia/vllm@sha256:[0-9a-f]{64}$")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_COMMIT_RE = re.compile(r"^[0-9a-f]{40}$")


def _validate_sha256(value: str, label: str) -> str:
    if type(value) is not str or not _SHA256_RE.fullmatch(value):
        raise ValueError(f"{label} must be a 64-character lowercase hex SHA-256")
    return value


def _validate_commit(value: str, label: str) -> str:
    if type(value) is not str or not _COMMIT_RE.fullmatch(value):
        raise ValueError(f"{label} must be a 40-character lowercase hex commit SHA")
    return value


def _validate_ngc_image(value: str) -> str:
    if type(value) is not str or not _NGC_IMAGE_RE.fullmatch(value):
        raise ValueError(
            "ngc_image must be a digest-pinned nvcr.io/nvidia/vllm@sha256:<64-hex> reference"
        )
    return value


def _canonical_json_bytes(payload: dict[str, Any]) -> bytes:
    return (
        json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
    ).encode("utf-8")


def _digest_dict(payload: dict[str, Any]) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode(
        "utf-8"
    )
    return hashlib.sha256(encoded).hexdigest()


def _read_regular_bytes(path: Path, max_bytes: int) -> bytes:
    flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(os.fspath(path), flags)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"Expected a regular non-symlink file: {path}")
        if st.st_size > max_bytes:
            raise ValueError(f"File exceeds {max_bytes}-byte limit: {path}")
        stream = os.fdopen(fd, "rb")
    except BaseException:
        os.close(fd)
        raise
    with stream:
        data = stream.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise ValueError(f"File exceeds {max_bytes}-byte limit: {path}")
    return data


def _read_json_object(path: str | Path, *, max_bytes: int = _MAX_JSON_RECEIPT_BYTES) -> dict[str, Any]:
    raw = _read_regular_bytes(Path(path), max_bytes)
    parsed = json.loads(
        raw.decode("utf-8"),
        object_pairs_hook=_unique_object,
        parse_constant=_reject_constant,
    )
    if not isinstance(parsed, dict):
        raise ValueError(f"Expected JSON object in {path}")
    return parsed


def _write_atomic_bytes(path: Path, payload: bytes) -> None:
    if path.is_symlink():
        raise ValueError(f"Refusing to overwrite symlink: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=os.fspath(path.parent),
        prefix=f".{path.name}.",
        suffix=".tmp",
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        if tmp_path.exists():
            tmp_path.unlink()
        raise


def _parse_and_validate_gsm8k_rows(
    rows: list[dict[str, Any]],
    *,
    expected_row_count: int | None,
) -> list[dict[str, str]]:
    if not rows:
        raise ValueError("GSM8K dataset export contains zero rows")
    if expected_row_count is not None and len(rows) != expected_row_count:
        raise ValueError(
            f"GSM8K row count mismatch: expected {expected_row_count}, observed {len(rows)}"
        )
    cleaned: list[dict[str, str]] = []
    for idx, row in enumerate(rows):
        if not isinstance(row, dict):
            raise ValueError(f"GSM8K row {idx} must be an object")
        question = row.get("question")
        answer = row.get("answer")
        if type(question) is not str or not question.strip():
            raise ValueError(f"GSM8K row {idx} has empty or non-string question")
        if type(answer) is not str or "####" not in answer:
            raise ValueError(f"GSM8K row {idx} is missing required '####' final answer delimiter")
        final_answer = answer.rsplit("####", 1)[1].strip()
        if not final_answer:
            raise ValueError(f"GSM8K row {idx} has an empty final answer after '####'")
        cleaned.append({"question": question, "answer": answer})
    return cleaned


def _parse_jsonl_bytes(raw: bytes) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line_no, line in enumerate(_split_jsonl_lines(raw.decode("utf-8")), 1):
        stripped = line.strip()
        if not stripped:
            continue
        parsed = json.loads(
            stripped,
            object_pairs_hook=_unique_object,
            parse_constant=_reject_constant,
        )
        if not isinstance(parsed, dict):
            raise ValueError(f"GSM8K JSONL line {line_no} must be a JSON object")
        rows.append(parsed)
    return rows


def _read_parquet_rows(parquet_path: Path) -> list[dict[str, Any]]:
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise ImportError(
            "Reading a .parquet file requires pyarrow (available inside the NGC container or host Python); "
            "alternatively use --source-mode github_jsonl for zero-dependency stdlib export"
        ) from exc
    table = pq.read_table(os.fspath(parquet_path), columns=["question", "answer"])
    return table.to_pylist()


def _default_fetch_https_bytes(url: str, max_bytes: int) -> bytes:
    if not url.startswith("https://"):
        raise ValueError("Remote export URL must use https://")
    ctx = ssl.create_default_context()
    req = urllib.request.Request(url, headers={"User-Agent": "llm-loop-fix/wp02a-exporter"})
    with urllib.request.urlopen(req, timeout=60, context=ctx) as resp:
        data = resp.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise ValueError(f"Downloaded payload exceeds {max_bytes}-byte cap")
    return data


def read_pinned_ngc_image(devcontainer_json: str | Path) -> str:
    """Read and validate the digest-pinned NVIDIA NGC vLLM image from a devcontainer profile."""
    payload = _read_json_object(devcontainer_json)
    image = payload.get("image")
    if not isinstance(image, str):
        raise ValueError(f"Missing string 'image' field in {devcontainer_json}")
    return _validate_ngc_image(image)


@dataclass(frozen=True)
class Gsm8kExportReceipt:
    """Provenance receipt for a verified local MIT GSM8K JSONL export."""

    split: str
    source_kind: str
    source_ref: str
    source_revision: str
    license_id: str
    row_count: int
    source_sha256: str
    output_jsonl: str
    output_jsonl_sha256: str
    from_cache: bool
    schema_version: int = 1
    record_type: str = "mit_gsm8k_export_receipt"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def export_mit_gsm8k_jsonl(
    output_jsonl: str | Path,
    *,
    split: Literal["test", "train"] = "test",
    local_source: str | Path | None = None,
    source_mode: Literal["auto", "hf_parquet", "github_jsonl"] = "auto",
    expected_row_count: int | None = None,
    expected_source_sha256: str | None = None,
    expected_output_sha256: str | None = None,
    receipt_path: str | Path | None = None,
    fetch_bytes_fn: Callable[[str, int], bytes] | None = None,
) -> Gsm8kExportReceipt:
    """Export and verify canonical MIT GSM8K JSONL with SHA-256 provenance and zero lock changes."""
    if split not in GSM8K_SPLIT_EXPECTED_ROWS:
        raise ValueError("split must be 'test' or 'train'")
    if source_mode not in ("auto", "hf_parquet", "github_jsonl"):
        raise ValueError("source_mode must be 'auto', 'hf_parquet', or 'github_jsonl'")
    if expected_source_sha256 is not None:
        _validate_sha256(expected_source_sha256, "expected_source_sha256")
    if expected_output_sha256 is not None:
        _validate_sha256(expected_output_sha256, "expected_output_sha256")

    target_rows = GSM8K_SPLIT_EXPECTED_ROWS[split] if expected_row_count is None else expected_row_count
    if type(target_rows) is not int or target_rows < 1:
        raise ValueError("expected_row_count must be a positive integer")

    out_path = Path(output_jsonl)
    if out_path.is_symlink():
        raise ValueError(f"Output JSONL path must not be a symlink: {out_path}")
    rec_path = (
        Path(receipt_path)
        if receipt_path is not None
        else out_path.with_suffix(".export_receipt.json")
    )
    if rec_path.is_symlink():
        raise ValueError(f"Export receipt path must not be a symlink: {rec_path}")

    # Offline idempotent reuse if both verified output JSONL and matching receipt already exist.
    if out_path.is_file() and rec_path.is_file() and local_source is None:
        existing_receipt = _read_json_object(rec_path)
        existing_bytes = _read_regular_bytes(out_path, _MAX_EXPORT_BYTES)
        existing_sha = hashlib.sha256(existing_bytes).hexdigest()
        expected_source_kind = {
            "github_jsonl": "github_mit_jsonl",
            "hf_parquet": "hf_parquet",
        }.get(source_mode)
        if (
            existing_receipt.get("record_type") == "mit_gsm8k_export_receipt"
            and existing_receipt.get("split") == split
            and existing_receipt.get("license_id") == "MIT"
            and existing_receipt.get("row_count") == target_rows
            and existing_receipt.get("output_jsonl_sha256") == existing_sha
            and (expected_output_sha256 is None or existing_sha == expected_output_sha256)
            and (
                expected_source_sha256 is None
                or existing_receipt.get("source_sha256") == expected_source_sha256
            )
            and (
                expected_source_kind is None
                or existing_receipt.get("source_kind") == expected_source_kind
            )
        ):
            return Gsm8kExportReceipt(
                split=str(existing_receipt["split"]),
                source_kind=str(existing_receipt["source_kind"]),
                source_ref=str(existing_receipt["source_ref"]),
                source_revision=str(existing_receipt["source_revision"]),
                license_id="MIT",
                row_count=int(existing_receipt["row_count"]),
                source_sha256=str(existing_receipt["source_sha256"]),
                output_jsonl=str(out_path),
                output_jsonl_sha256=existing_sha,
                from_cache=True,
            )

    raw_rows: list[dict[str, Any]]
    if local_source is not None:
        src_path = Path(local_source)
        raw_bytes = _read_regular_bytes(src_path, _MAX_EXPORT_BYTES)
        source_sha = hashlib.sha256(raw_bytes).hexdigest()
        if expected_source_sha256 is not None and source_sha != expected_source_sha256:
            raise ValueError(
                f"Local GSM8K source SHA-256 mismatch: expected {expected_source_sha256}, observed {source_sha}"
            )
        if src_path.suffix == ".parquet":
            raw_rows = _read_parquet_rows(src_path)
            source_kind = "local_parquet"
        else:
            raw_rows = _parse_jsonl_bytes(raw_bytes)
            source_kind = "local_jsonl"
        source_ref = str(src_path)
        source_revision = PINNED_GSM8K_HF_REVISION
    else:
        use_hf = False
        if source_mode == "hf_parquet":
            use_hf = True
        elif source_mode == "auto" and fetch_bytes_fn is None:
            try:
                import huggingface_hub  # noqa: F401
                import pyarrow.parquet  # noqa: F401

                use_hf = True
            except ImportError:
                use_hf = False

        hf_loaded = False
        if use_hf:
            try:
                from huggingface_hub import hf_hub_download

                downloaded = Path(
                    hf_hub_download(
                        repo_id=PINNED_GSM8K_HF_REPO,
                        repo_type="dataset",
                        revision=PINNED_GSM8K_HF_REVISION,
                        filename=f"main/{split}-00000-of-00001.parquet",
                    )
                )
                raw_bytes = _read_regular_bytes(downloaded.resolve(), _MAX_EXPORT_BYTES)
                source_sha = hashlib.sha256(raw_bytes).hexdigest()
                if expected_source_sha256 is not None and source_sha != expected_source_sha256:
                    raise ValueError(
                        f"Pinned HF GSM8K Parquet SHA-256 mismatch: expected {expected_source_sha256}, observed {source_sha}"
                    )
                raw_rows = _read_parquet_rows(downloaded.resolve())
                source_kind = "hf_parquet"
                source_ref = f"{PINNED_GSM8K_HF_REPO}:main/{split}-00000-of-00001.parquet"
                source_revision = PINNED_GSM8K_HF_REVISION
                hf_loaded = True
            except (OSError, ValueError, ImportError):
                if source_mode != "auto" or expected_source_sha256 is not None:
                    raise
                hf_loaded = False
        if not hf_loaded:
            url = (
                f"https://raw.githubusercontent.com/{PINNED_GSM8K_UPSTREAM_REPO}/"
                f"{PINNED_GSM8K_UPSTREAM_COMMIT}/grade_school_math/data/{split}.jsonl"
            )
            fetcher = _default_fetch_https_bytes if fetch_bytes_fn is None else fetch_bytes_fn
            raw_bytes = fetcher(url, _MAX_EXPORT_BYTES)
            source_sha = hashlib.sha256(raw_bytes).hexdigest()
            if expected_source_sha256 is not None and source_sha != expected_source_sha256:
                raise ValueError(
                    f"Upstream MIT GSM8K JSONL SHA-256 mismatch: expected {expected_source_sha256}, observed {source_sha}"
                )
            raw_rows = _parse_jsonl_bytes(raw_bytes)
            source_kind = "github_mit_jsonl"
            source_ref = f"{PINNED_GSM8K_UPSTREAM_REPO}:grade_school_math/data/{split}.jsonl"
            source_revision = PINNED_GSM8K_UPSTREAM_COMMIT

    cleaned = _parse_and_validate_gsm8k_rows(raw_rows, expected_row_count=target_rows)
    canonical_lines = [
        json.dumps(row, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        for row in cleaned
    ]
    out_bytes = ("\n".join(canonical_lines) + "\n").encode("utf-8")
    out_sha = hashlib.sha256(out_bytes).hexdigest()
    if expected_output_sha256 is not None and out_sha != expected_output_sha256:
        raise ValueError(
            f"Exported GSM8K JSONL SHA-256 mismatch: expected {expected_output_sha256}, observed {out_sha}"
        )

    _write_atomic_bytes(out_path, out_bytes)
    receipt = Gsm8kExportReceipt(
        split=split,
        source_kind=source_kind,
        source_ref=source_ref,
        source_revision=source_revision,
        license_id="MIT",
        row_count=len(cleaned),
        source_sha256=source_sha,
        output_jsonl=str(out_path),
        output_jsonl_sha256=out_sha,
        from_cache=False,
    )
    _write_atomic_bytes(rec_path, _canonical_json_bytes(receipt.to_dict()))
    return receipt


def _sha256_file(path: Path) -> str:
    """Compute streaming SHA-256 hex digest of a regular non-symlink file."""
    if path.is_symlink():
        raise ValueError(f"Expected a regular non-symlink file: {path}")
    fd = os.open(os.fspath(path), os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            raise ValueError(f"Expected a regular file: {path}")
        digest = hashlib.sha256()
        with os.fdopen(fd, "rb") as stream:
            fd = -1
            while True:
                chunk = stream.read(1048576)
                if not chunk:
                    break
                digest.update(chunk)
        return digest.hexdigest()
    finally:
        if fd >= 0:
            os.close(fd)


def _read_deepmath_parquet_rows(parquet_path: Path) -> list[dict[str, Any]]:
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise ImportError(
            "Reading a DeepMath-103K .parquet shard requires pyarrow (available on Colab/NGC); "
            "alternatively supply a pre-exported --local-source .jsonl file"
        ) from exc
    schema_names = set(pq.read_schema(os.fspath(parquet_path)).names)
    want_cols = [c for c in ("question", "final_answer", "difficulty", "topic") if c in schema_names]
    if "question" not in want_cols or "final_answer" not in want_cols:
        raise ValueError(
            f"DeepMath parquet {parquet_path} must contain 'question' and 'final_answer' columns (found {sorted(schema_names)})"
        )
    table = pq.read_table(os.fspath(parquet_path), columns=want_cols)
    return table.to_pylist()


def _parse_and_filter_deepmath_rows(
    rows: list[dict[str, Any]],
    *,
    min_difficulty: float | None = None,
    max_difficulty: float | None = None,
) -> list[dict[str, Any]]:
    if not rows:
        raise ValueError("DeepMath-103K export source contains zero rows")
    cleaned: list[dict[str, Any]] = []
    for idx, row in enumerate(rows):
        if not isinstance(row, dict):
            raise ValueError(f"DeepMath row {idx} must be an object")
        question = row.get("question")
        final_answer = row.get("final_answer")
        if type(question) is not str or not question.strip():
            continue
        if type(final_answer) is not str or not final_answer.strip():
            continue
        # Guard against oversized prompts exceeding EvaluationItem/chat-template bounds.
        if len(question.encode("utf-8")) > 32768 or len(final_answer.encode("utf-8")) > 2048:
            continue
        raw_diff = row.get("difficulty")
        difficulty: float | None = None
        if raw_diff is not None and not isinstance(raw_diff, bool):
            try:
                val = float(raw_diff)
                if math.isfinite(val):
                    difficulty = val
            except (TypeError, ValueError):
                difficulty = None
        if min_difficulty is not None and (difficulty is None or difficulty < min_difficulty):
            continue
        if max_difficulty is not None and (difficulty is None or difficulty > max_difficulty):
            continue
        topic = row.get("topic")
        entry: dict[str, Any] = {
            "question": question,
            "final_answer": final_answer.strip(),
        }
        if difficulty is not None:
            entry["difficulty"] = difficulty
        if isinstance(topic, str) and topic.strip():
            entry["topic"] = topic.strip()
        cleaned.append(entry)
    if not cleaned:
        raise ValueError(
            f"DeepMath-103K filter yielded zero usable rows (min_difficulty={min_difficulty}, max_difficulty={max_difficulty})"
        )
    return cleaned


@dataclass(frozen=True)
class DeepMathExportReceipt:
    """Provenance receipt for a verified local MIT DeepMath-103K JSONL export."""

    split: str
    source_kind: str
    source_ref: str
    source_revision: str
    license_id: str
    shard_count: int
    min_difficulty: float | None
    max_difficulty: float | None
    row_count: int
    source_sha256: str
    output_jsonl: str
    output_jsonl_sha256: str
    from_cache: bool
    schema_version: int = 1
    record_type: str = "mit_deepmath_export_receipt"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def export_mit_deepmath_jsonl(
    output_jsonl: str | Path,
    *,
    local_source: str | Path | None = None,
    shard_count: int = 1,
    min_difficulty: float | None = 5.0,
    max_difficulty: float | None = 9.5,
    receipt_path: str | Path | None = None,
    fetch_shard_fn: Callable[[int], Path] | None = None,
) -> DeepMathExportReceipt:
    """Export and verify canonical MIT DeepMath-103K JSONL filtered by difficulty band."""
    if type(shard_count) is not int or not 1 <= shard_count <= MIT_DEEPMATH_TOTAL_SHARDS:
        raise ValueError(f"shard_count must be an integer between 1 and {MIT_DEEPMATH_TOTAL_SHARDS}")
    for label, val in (("min_difficulty", min_difficulty), ("max_difficulty", max_difficulty)):
        if val is not None:
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
                raise ValueError(f"{label} must be None or a finite number")
    if min_difficulty is not None and max_difficulty is not None and float(min_difficulty) > float(max_difficulty):
        raise ValueError("min_difficulty must not exceed max_difficulty")
    min_d = float(min_difficulty) if min_difficulty is not None else None
    max_d = float(max_difficulty) if max_difficulty is not None else None

    out_path = Path(output_jsonl)
    if out_path.is_symlink():
        raise ValueError(f"Refusing to write to symlinked export path: {out_path}")
    rec_path = (
        Path(receipt_path)
        if receipt_path is not None
        else out_path.with_name(f"{out_path.stem}.export_receipt.json")
    )
    if rec_path.is_symlink():
        raise ValueError(f"Refusing to write to symlinked receipt path: {rec_path}")

    # Idempotent cache reuse if existing JSONL + receipt match exact filter & digest.
    if out_path.is_file() and rec_path.is_file():
        try:
            existing = _read_json_object(rec_path)
            if (
                existing.get("record_type") == "mit_deepmath_export_receipt"
                and existing.get("license_id") == "MIT"
                and existing.get("split") == "train"
                and existing.get("shard_count") == shard_count
                and existing.get("min_difficulty") == min_d
                and existing.get("max_difficulty") == max_d
                and _sha256_file(out_path) == existing.get("output_jsonl_sha256")
            ):
                return DeepMathExportReceipt(
                    split="train",
                    source_kind=str(existing["source_kind"]),
                    source_ref=str(existing["source_ref"]),
                    source_revision=str(existing["source_revision"]),
                    license_id="MIT",
                    shard_count=shard_count,
                    min_difficulty=min_d,
                    max_difficulty=max_d,
                    row_count=int(existing["row_count"]),
                    source_sha256=str(existing["source_sha256"]),
                    output_jsonl=str(out_path),
                    output_jsonl_sha256=str(existing["output_jsonl_sha256"]),
                    from_cache=True,
                )
        except (OSError, ValueError, KeyError, TypeError):
            pass

    raw_rows: list[dict[str, Any]] = []
    source_hasher = hashlib.sha256()
    if local_source is not None:
        src_path = Path(local_source)
        if src_path.is_symlink() or not src_path.is_file():
            raise ValueError(f"local_source must be a regular non-symlink file: {src_path}")
        source_sha = _sha256_file(src_path)
        if src_path.suffix.lower() == ".parquet":
            raw_rows = _read_deepmath_parquet_rows(src_path)
            source_kind = "local_parquet"
        else:
            raw_rows = _parse_jsonl_bytes(src_path.read_bytes())
            source_kind = "local_jsonl"
        source_ref = str(src_path)
        source_revision = MIT_DEEPMATH_HF_REVISION
    else:
        for shard_idx in range(shard_count):
            if fetch_shard_fn is not None:
                shard_path = Path(fetch_shard_fn(shard_idx))
            else:
                from huggingface_hub import hf_hub_download

                fname = f"data/train-{shard_idx:05d}-of-{MIT_DEEPMATH_TOTAL_SHARDS:05d}.parquet"
                shard_path = Path(
                    hf_hub_download(
                        repo_id=MIT_DEEPMATH_HF_REPO,
                        repo_type="dataset",
                        revision=MIT_DEEPMATH_HF_REVISION,
                        filename=fname,
                    )
                )
            resolved_shard = shard_path.resolve()
            source_hasher.update(_sha256_file(resolved_shard).encode("ascii"))
            raw_rows.extend(_read_deepmath_parquet_rows(resolved_shard))
        source_sha = source_hasher.hexdigest()
        source_kind = "hf_parquet"
        source_ref = f"{MIT_DEEPMATH_HF_REPO}:data/train-00000..{shard_count - 1:05d}-of-{MIT_DEEPMATH_TOTAL_SHARDS:05d}.parquet"
        source_revision = MIT_DEEPMATH_HF_REVISION

    cleaned = _parse_and_filter_deepmath_rows(raw_rows, min_difficulty=min_d, max_difficulty=max_d)
    canonical_lines = [
        json.dumps(row, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        for row in cleaned
    ]
    out_bytes = ("\n".join(canonical_lines) + "\n").encode("utf-8")
    out_sha = hashlib.sha256(out_bytes).hexdigest()
    _write_atomic_bytes(out_path, out_bytes)

    receipt = DeepMathExportReceipt(
        split="train",
        source_kind=source_kind,
        source_ref=source_ref,
        source_revision=source_revision,
        license_id="MIT",
        shard_count=shard_count,
        min_difficulty=min_d,
        max_difficulty=max_d,
        row_count=len(cleaned),
        source_sha256=source_sha,
        output_jsonl=str(out_path),
        output_jsonl_sha256=out_sha,
        from_cache=False,
    )
    _write_atomic_bytes(rec_path, _canonical_json_bytes(receipt.to_dict()))
    return receipt


def parse_polaris_pass_numerator(raw: Any) -> int | None:
    """Parse Polaris difficulty string like '0/8'..'7/8' (or int 0..7) to integer numerator."""
    if isinstance(raw, bool):
        return None
    if isinstance(raw, int) and 0 <= raw <= 8:
        return raw
    if isinstance(raw, str):
        cleaned = raw.strip()
        if "/" in cleaned:
            num_s, den_s = cleaned.split("/", 1)
            if num_s.strip().isdigit() and den_s.strip().isdigit():
                num, den = int(num_s.strip()), int(den_s.strip())
                if den == 8 and 0 <= num <= 8:
                    return num
        elif cleaned.isdigit():
            num = int(cleaned)
            if 0 <= num <= 8:
                return num
    return None


def _parse_and_filter_polaris_rows(
    rows: list[dict[str, Any]],
    *,
    min_pass_rate: int = 0,
    max_pass_rate: int = 0,
) -> list[dict[str, Any]]:
    if not rows:
        raise ValueError("Polaris-Dataset-53K export source contains zero rows")
    cleaned: list[dict[str, Any]] = []
    for idx, row in enumerate(rows):
        if not isinstance(row, dict):
            raise ValueError(f"Polaris row {idx} must be an object")
        problem = row.get("problem")
        answer = row.get("answer")
        if type(problem) is not str or not problem.strip():
            continue
        if type(answer) is not str or not answer.strip():
            continue
        # Guard against oversized prompts or multi-sentence proof fragments.
        if len(problem.encode("utf-8")) > 32768 or len(answer.encode("utf-8")) > 512:
            continue
        pass_num = parse_polaris_pass_numerator(row.get("difficulty"))
        if pass_num is None:
            continue
        if pass_num < min_pass_rate or pass_num > max_pass_rate:
            continue
        cleaned.append(
            {
                "problem": problem,
                "answer": answer.strip(),
                "difficulty": f"{pass_num}/8",
                "pass_rate_numerator": pass_num,
            }
        )
    if not cleaned:
        raise ValueError(
            f"Polaris-Dataset-53K filter [{min_pass_rate}/8, {max_pass_rate}/8] matched zero rows"
        )
    return cleaned


@dataclass(frozen=True)
class PolarisExportReceipt:
    """Provenance receipt for a canonicalized Apache-2.0 POLARIS-Project/Polaris-Dataset-53K JSONL export."""

    split: str
    source_kind: str
    source_ref: str
    source_revision: str
    license_id: str
    min_pass_rate: int
    max_pass_rate: int
    row_count: int
    source_sha256: str
    output_jsonl: str
    output_jsonl_sha256: str
    from_cache: bool
    schema_version: int = 1
    record_type: str = "apache_polaris_export_receipt"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def export_apache_polaris_jsonl(
    output_jsonl: str | Path,
    *,
    local_source: str | Path | None = None,
    min_pass_rate: int = 0,
    max_pass_rate: int = 0,
    receipt_path: str | Path | None = None,
    fetch_bytes_fn: Callable[[str, int], bytes] | None = None,
) -> PolarisExportReceipt:
    """Export and verify canonical Apache-2.0 Polaris-Dataset-53K JSONL filtered by pass-rate tier (0/8..7/8)."""
    if type(min_pass_rate) is not int or not 0 <= min_pass_rate <= 7:
        raise ValueError("min_pass_rate must be an integer between 0 and 7")
    if type(max_pass_rate) is not int or not 0 <= max_pass_rate <= 7:
        raise ValueError("max_pass_rate must be an integer between 0 and 7")
    if min_pass_rate > max_pass_rate:
        raise ValueError("min_pass_rate must not exceed max_pass_rate")

    out_path = Path(output_jsonl)
    rec_path = Path(receipt_path) if receipt_path is not None else out_path.with_suffix(".export_receipt.json")

    if out_path.is_file() and rec_path.is_file() and not out_path.is_symlink() and not rec_path.is_symlink():
        try:
            existing = json.loads(
                _read_regular_bytes(rec_path, _MAX_JSON_RECEIPT_BYTES).decode("utf-8"),
                object_pairs_hook=_unique_object,
                parse_constant=_reject_constant,
            )
            if (
                isinstance(existing, dict)
                and existing.get("record_type") == "apache_polaris_export_receipt"
                and existing.get("license_id") == "Apache-2.0"
                and existing.get("min_pass_rate") == min_pass_rate
                and existing.get("max_pass_rate") == max_pass_rate
                and _sha256_file(out_path) == existing.get("output_jsonl_sha256")
            ):
                return PolarisExportReceipt(
                    split=str(existing["split"]),
                    source_kind=str(existing["source_kind"]),
                    source_ref=str(existing["source_ref"]),
                    source_revision=str(existing["source_revision"]),
                    license_id="Apache-2.0",
                    min_pass_rate=min_pass_rate,
                    max_pass_rate=max_pass_rate,
                    row_count=int(existing["row_count"]),
                    source_sha256=str(existing["source_sha256"]),
                    output_jsonl=str(out_path),
                    output_jsonl_sha256=str(existing["output_jsonl_sha256"]),
                    from_cache=True,
                )
        except (OSError, ValueError, KeyError, TypeError):
            pass

    if local_source is not None:
        src_path = Path(local_source)
        if src_path.is_symlink() or not src_path.is_file():
            raise ValueError(f"local_source must be a regular non-symlink file: {src_path}")
        raw_bytes = _read_regular_bytes(src_path, _MAX_POLARIS_EXPORT_BYTES)
        source_sha = hashlib.sha256(raw_bytes).hexdigest()
        raw_rows = _parse_jsonl_bytes(raw_bytes)
        source_kind = "local_jsonl"
        source_ref = str(src_path)
        source_revision = APACHE_POLARIS_HF_REVISION
    else:
        hf_loaded = False
        if fetch_bytes_fn is None:
            try:
                from huggingface_hub import hf_hub_download

                downloaded = Path(
                    hf_hub_download(
                        repo_id=APACHE_POLARIS_HF_REPO,
                        repo_type="dataset",
                        revision=APACHE_POLARIS_HF_REVISION,
                        filename=APACHE_POLARIS_FILENAME,
                    )
                )
                raw_bytes = _read_regular_bytes(downloaded.resolve(), _MAX_POLARIS_EXPORT_BYTES)
                source_sha = hashlib.sha256(raw_bytes).hexdigest()
                raw_rows = _parse_jsonl_bytes(raw_bytes)
                source_kind = "hf_jsonl"
                source_ref = f"{APACHE_POLARIS_HF_REPO}:{APACHE_POLARIS_FILENAME}"
                source_revision = APACHE_POLARIS_HF_REVISION
                hf_loaded = True
            except (OSError, ValueError, ImportError):
                hf_loaded = False
        if not hf_loaded:
            url = (
                f"https://huggingface.co/datasets/{APACHE_POLARIS_HF_REPO}/resolve/"
                f"{APACHE_POLARIS_HF_REVISION}/{APACHE_POLARIS_FILENAME}"
            )
            fetcher = _default_fetch_https_bytes if fetch_bytes_fn is None else fetch_bytes_fn
            raw_bytes = fetcher(url, _MAX_POLARIS_EXPORT_BYTES)
            source_sha = hashlib.sha256(raw_bytes).hexdigest()
            raw_rows = _parse_jsonl_bytes(raw_bytes)
            source_kind = "hf_https_jsonl"
            source_ref = f"{APACHE_POLARIS_HF_REPO}:{APACHE_POLARIS_FILENAME}"
            source_revision = APACHE_POLARIS_HF_REVISION

    cleaned = _parse_and_filter_polaris_rows(
        raw_rows, min_pass_rate=min_pass_rate, max_pass_rate=max_pass_rate
    )
    canonical_lines = [
        json.dumps(row, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        for row in cleaned
    ]
    out_bytes = ("\n".join(canonical_lines) + "\n").encode("utf-8")
    out_sha = hashlib.sha256(out_bytes).hexdigest()
    _write_atomic_bytes(out_path, out_bytes)

    receipt = PolarisExportReceipt(
        split="train",
        source_kind=source_kind,
        source_ref=source_ref,
        source_revision=source_revision,
        license_id="Apache-2.0",
        min_pass_rate=min_pass_rate,
        max_pass_rate=max_pass_rate,
        row_count=len(cleaned),
        source_sha256=source_sha,
        output_jsonl=str(out_path),
        output_jsonl_sha256=out_sha,
        from_cache=False,
    )
    _write_atomic_bytes(rec_path, _canonical_json_bytes(receipt.to_dict()))
    return receipt


def _read_bigcodebench_parquet_rows(path: Path) -> list[dict[str, Any]]:
    try:
        import pyarrow.parquet as pq
    except ImportError as error:
        raise ValueError(
            "pyarrow is required to read BigCodeBench parquet shards (install pyarrow or pass a local JSONL)"
        ) from error
    table = pq.read_table(path)
    return list(table.to_pylist())


def _parse_bigcodebench_libs(raw_libs: Any) -> list[str]:
    if raw_libs is None:
        return []
    if isinstance(raw_libs, (list, tuple)):
        items = list(raw_libs)
    elif isinstance(raw_libs, str):
        text = raw_libs.strip()
        if not text:
            return []
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            try:
                parsed = ast.literal_eval(text)
            except (SyntaxError, ValueError):
                return [part.strip() for part in text.split(",") if part.strip()]
        if isinstance(parsed, (list, tuple)):
            items = list(parsed)
        else:
            return []
    else:
        return []
    return [str(x).strip() for x in items if isinstance(x, str) and x.strip()]


def _bigcodebench_libs_allowed(
    libs: list[str],
    *,
    libs_mode: Literal["available", "stdlib", "all"],
    available_cache: dict[str, bool],
) -> bool:
    if libs_mode == "all":
        return True
    stdlib_names = getattr(sys, "stdlib_module_names", frozenset())
    for lib in libs:
        top = lib.split(".", 1)[0].strip()
        if not top:
            continue
        if libs_mode == "stdlib":
            if top not in stdlib_names:
                return False
        else:
            if top in stdlib_names:
                continue
            cached = available_cache.get(top)
            if cached is None:
                try:
                    cached = importlib.util.find_spec(top) is not None
                except (ImportError, ValueError):
                    cached = False
                available_cache[top] = cached
            if not cached:
                return False
    return True


def _parse_and_filter_bigcodebench_rows(
    rows: list[dict[str, Any]],
    *,
    libs_mode: Literal["available", "stdlib", "all"] = "available",
) -> list[dict[str, Any]]:
    if not rows:
        raise ValueError("BigCodeBench export source contains zero rows")
    cleaned: list[dict[str, Any]] = []
    available_cache: dict[str, bool] = {}
    for idx, row in enumerate(rows):
        if not isinstance(row, dict):
            raise ValueError(f"BigCodeBench row {idx} must be an object")
        task_id = row.get("task_id")
        prompt = row.get("instruct_prompt") or row.get("prompt") or row.get("complete_prompt")
        code_prompt = row.get("code_prompt") or ""
        test_code = row.get("test")
        entry_point = row.get("entry_point") or "task_func"
        if type(task_id) is not str or not task_id.strip():
            continue
        if type(prompt) is not str or not prompt.strip():
            continue
        if type(test_code) is not str or not test_code.strip():
            continue
        if type(code_prompt) is not str:
            code_prompt = ""
        if type(entry_point) is not str or not entry_point.strip():
            entry_point = "task_func"
        if len(prompt.encode("utf-8")) > 32768 or len(test_code.encode("utf-8")) > 32768:
            continue
        libs = _parse_bigcodebench_libs(row.get("libs"))
        if not _bigcodebench_libs_allowed(libs, libs_mode=libs_mode, available_cache=available_cache):
            continue
        cleaned.append(
            {
                "task_id": task_id.strip(),
                "prompt": prompt.strip(),
                "code_prompt": code_prompt,
                "test": test_code,
                "entry_point": entry_point.strip(),
                "libs": libs,
            }
        )
    if not cleaned:
        raise ValueError(f"BigCodeBench filter (libs_mode={libs_mode}) matched zero rows")
    cleaned.sort(key=lambda r: r["task_id"])
    return cleaned


@dataclass(frozen=True)
class BigCodeBenchExportReceipt:
    """Provenance receipt for a canonicalized Apache-2.0 bigcode/bigcodebench JSONL export."""

    split: str
    source_kind: str
    source_ref: str
    source_revision: str
    license_id: str
    libs_mode: str
    row_count: int
    source_sha256: str
    output_jsonl: str
    output_jsonl_sha256: str
    from_cache: bool
    schema_version: int = 1
    record_type: str = "apache_bigcodebench_export_receipt"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def export_apache_bigcodebench_jsonl(
    output_jsonl: str | Path,
    *,
    local_source: str | Path | None = None,
    libs_mode: Literal["available", "stdlib", "all"] = "available",
    receipt_path: str | Path | None = None,
    fetch_file_fn: Callable[[], Path] | None = None,
) -> BigCodeBenchExportReceipt:
    """Export and verify canonical Apache-2.0 BigCodeBench v0.1.4 JSONL filtered by library availability."""
    if type(libs_mode) is not str or libs_mode not in BIGCODEBENCH_LIBS_MODES:
        raise ValueError(f"libs_mode must be one of {BIGCODEBENCH_LIBS_MODES}")

    out_path = Path(output_jsonl)
    if out_path.is_symlink():
        raise ValueError(f"Refusing to write to symlinked export path: {out_path}")
    rec_path = (
        Path(receipt_path)
        if receipt_path is not None
        else out_path.with_name(f"{out_path.stem}.export_receipt.json")
    )
    if rec_path.is_symlink():
        raise ValueError(f"Refusing to write to symlinked receipt path: {rec_path}")

    if out_path.is_file() and rec_path.is_file():
        try:
            existing = json.loads(
                _read_regular_bytes(rec_path, _MAX_JSON_RECEIPT_BYTES).decode("utf-8"),
                object_pairs_hook=_unique_object,
                parse_constant=_reject_constant,
            )
            if (
                isinstance(existing, dict)
                and existing.get("record_type") == "apache_bigcodebench_export_receipt"
                and existing.get("license_id") == "Apache-2.0"
                and existing.get("libs_mode") == libs_mode
                and _sha256_file(out_path) == existing.get("output_jsonl_sha256")
            ):
                return BigCodeBenchExportReceipt(
                    split=str(existing["split"]),
                    source_kind=str(existing["source_kind"]),
                    source_ref=str(existing["source_ref"]),
                    source_revision=str(existing["source_revision"]),
                    license_id="Apache-2.0",
                    libs_mode=libs_mode,
                    row_count=int(existing["row_count"]),
                    source_sha256=str(existing["source_sha256"]),
                    output_jsonl=str(out_path),
                    output_jsonl_sha256=str(existing["output_jsonl_sha256"]),
                    from_cache=True,
                )
        except (OSError, ValueError, KeyError, TypeError):
            pass

    def _is_parquet_file(original_path: Path, resolved_path: Path) -> bool:
        if original_path.suffix.lower() == ".parquet" or resolved_path.suffix.lower() == ".parquet":
            return True
        with resolved_path.open("rb") as fh:
            return fh.read(4) == b"PAR1"

    if local_source is not None:
        src_path = Path(local_source)
        if src_path.is_symlink() or not src_path.is_file():
            raise ValueError(f"local_source must be a regular non-symlink file: {src_path}")
        source_sha = _sha256_file(src_path)
        if _is_parquet_file(src_path, src_path):
            raw_rows = _read_bigcodebench_parquet_rows(src_path)
            source_kind = "local_parquet"
        else:
            raw_rows = _parse_jsonl_bytes(_read_regular_bytes(src_path, _MAX_POLARIS_EXPORT_BYTES))
            source_kind = "local_jsonl"
        source_ref = str(src_path)
        source_revision = APACHE_BIGCODEBENCH_HF_REVISION
    else:
        if fetch_file_fn is not None:
            downloaded = Path(fetch_file_fn())
        else:
            from huggingface_hub import hf_hub_download

            downloaded = Path(
                hf_hub_download(
                    repo_id=APACHE_BIGCODEBENCH_HF_REPO,
                    repo_type="dataset",
                    revision=APACHE_BIGCODEBENCH_HF_REVISION,
                    filename=APACHE_BIGCODEBENCH_FILENAME,
                )
            )
        resolved = downloaded.resolve()
        source_sha = _sha256_file(resolved)
        if _is_parquet_file(downloaded, resolved):
            raw_rows = _read_bigcodebench_parquet_rows(resolved)
            source_kind = "hf_parquet"
        else:
            raw_rows = _parse_jsonl_bytes(_read_regular_bytes(resolved, _MAX_POLARIS_EXPORT_BYTES))
            source_kind = "hf_jsonl"
        source_ref = f"{APACHE_BIGCODEBENCH_HF_REPO}:{APACHE_BIGCODEBENCH_FILENAME}"
        source_revision = APACHE_BIGCODEBENCH_HF_REVISION

    cleaned = _parse_and_filter_bigcodebench_rows(raw_rows, libs_mode=libs_mode)
    canonical_lines = [
        json.dumps(row, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        for row in cleaned
    ]
    out_bytes = ("\n".join(canonical_lines) + "\n").encode("utf-8")
    out_sha = hashlib.sha256(out_bytes).hexdigest()
    _write_atomic_bytes(out_path, out_bytes)

    receipt = BigCodeBenchExportReceipt(
        split="train",
        source_kind=source_kind,
        source_ref=source_ref,
        source_revision=source_revision,
        license_id="Apache-2.0",
        libs_mode=libs_mode,
        row_count=len(cleaned),
        source_sha256=source_sha,
        output_jsonl=str(out_path),
        output_jsonl_sha256=out_sha,
        from_cache=False,
    )
    _write_atomic_bytes(rec_path, _canonical_json_bytes(receipt.to_dict()))
    return receipt


@dataclass(frozen=True)
class PilotBudgetContract:
    """Prospective experiment budget contract required before live WP02a GPU execution."""

    experiment_id: str
    claim_scope: str
    repair_acceptance_validated: bool
    ngc_image: str | None
    model_repo: str
    model_revision: str
    dataset_source: str
    dataset_revision: str
    dataset_license: str
    dataset_jsonl_sha256: str
    run_sha256: str
    prompts_sha256: str
    item_count: int
    samples_per_item: int
    max_samples_per_arm: int
    max_total_samples: int
    max_new_tokens_per_sample: int
    max_total_generated_tokens: int
    max_wall_minutes_per_arm: int
    max_disk_gib: float
    gpu_memory_utilization: float
    enforce_eager: bool
    max_attempts: int
    retention_dir: str
    cleanup_policy: str
    stop_conditions: tuple[str, ...]
    contract_sha256: str
    runtime_label: str | None = None
    schema_version: int = 1
    record_type: str = "wp02a_prospective_budget_contract"

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["stop_conditions"] = list(self.stop_conditions)
        return data


def write_wp02a_budget_contract(
    output_path: str | Path,
    *,
    ngc_image: str | None = None,
    runtime_label: str | None = None,
    dataset_jsonl_sha256: str,
    run_sha256: str,
    prompts_sha256: str,
    item_count: int = 16,
    samples_per_item: int = 2,
    max_new_tokens_per_sample: int = 32768,
    max_wall_minutes_per_arm: int = 90,
    max_disk_gib: float = 2.0,
    gpu_memory_utilization: float = 0.80,
    enforce_eager: bool = True,
    max_attempts: int = 1,
    experiment_id: str | None = None,
    model_repo: str = SOURCE_MODEL_REPO,
    model_revision: str = SOURCE_MODEL_REVISION,
    dataset_source: str = PINNED_GSM8K_HF_REPO,
    dataset_revision: str = PINNED_GSM8K_HF_REVISION,
    dataset_license: str = "MIT",
    retention_dir: str = ".runs/wp02a",
) -> PilotBudgetContract:
    """Validate and atomically write a prospective WP02a pilot budget contract."""
    pinned_image: str | None = None
    cleaned_runtime_label: str | None = None
    if runtime_label is not None:
        if type(runtime_label) is not str or not runtime_label.strip() or len(runtime_label.encode("utf-8")) > 256:
            raise ValueError("runtime_label must be a nonempty UTF-8 string of at most 256 bytes")
        cleaned_runtime_label = runtime_label.strip()
    if ngc_image is not None:
        pinned_image = _validate_ngc_image(ngc_image)
    elif cleaned_runtime_label is None:
        raise ValueError("Either ngc_image or runtime_label must be provided")
    _validate_commit(model_revision, "model_revision")
    _validate_commit(dataset_revision, "dataset_revision")
    _validate_sha256(dataset_jsonl_sha256, "dataset_jsonl_sha256")
    _validate_sha256(run_sha256, "run_sha256")
    _validate_sha256(prompts_sha256, "prompts_sha256")
    if dataset_license != "MIT":
        raise ValueError("WP02a pilot budget contract requires MIT-licensed dataset provenance")
    if type(item_count) is not int or not 1 <= item_count <= 64:
        raise ValueError("Pilot item_count must be an integer between 1 and 64")
    if type(samples_per_item) is not int or not 1 <= samples_per_item <= 4:
        raise ValueError("Pilot samples_per_item must be an integer between 1 and 4")
    if type(max_new_tokens_per_sample) is not int or not 1 <= max_new_tokens_per_sample <= 32768:
        raise ValueError("max_new_tokens_per_sample must be an integer between 1 and 32768")
    if type(max_wall_minutes_per_arm) is not int or not 1 <= max_wall_minutes_per_arm <= 240:
        raise ValueError("max_wall_minutes_per_arm must be an integer between 1 and 240")
    if (
        isinstance(max_disk_gib, bool)
        or not isinstance(max_disk_gib, (int, float))
        or not math.isfinite(max_disk_gib)
        or not 0.1 <= float(max_disk_gib) <= 32.0
    ):
        raise ValueError("max_disk_gib must be a finite float between 0.1 and 32.0")
    _validate_vllm_runtime_options(gpu_memory_utilization, enforce_eager)
    if type(max_attempts) is not int or max_attempts != 1:
        raise ValueError("Prospective WP02a pilot budget allows max_attempts=1 (resume does not expand scope)")

    exp_id = experiment_id or f"wp02a-gsm8k-pilot-{item_count}x{samples_per_item}"
    if type(exp_id) is not str or not exp_id.strip():
        raise ValueError("experiment_id must be a nonempty string")

    max_samples_per_arm = item_count * samples_per_item
    max_total_samples = 2 * max_samples_per_arm
    max_total_tokens = max_total_samples * max_new_tokens_per_sample
    stop_conditions = (
        "stop_on_oom",
        "stop_on_admission_failure",
        "stop_on_identity_or_hash_mismatch",
        "stop_on_wall_or_token_cap_exhaustion",
        "no_silent_retry_or_profile_relaxation",
    )
    body: dict[str, Any] = {
        "schema_version": 1,
        "record_type": "wp02a_prospective_budget_contract",
        "experiment_id": exp_id,
        "claim_scope": "source_reproduction_pilot_only",
        "repair_acceptance_validated": False,
        "ngc_image": pinned_image,
        "runtime_label": cleaned_runtime_label,
        "model_repo": model_repo,
        "model_revision": model_revision,
        "dataset_source": dataset_source,
        "dataset_revision": dataset_revision,
        "dataset_license": dataset_license,
        "dataset_jsonl_sha256": dataset_jsonl_sha256,
        "run_sha256": run_sha256,
        "prompts_sha256": prompts_sha256,
        "item_count": item_count,
        "samples_per_item": samples_per_item,
        "max_samples_per_arm": max_samples_per_arm,
        "max_total_samples": max_total_samples,
        "max_new_tokens_per_sample": max_new_tokens_per_sample,
        "max_total_generated_tokens": max_total_tokens,
        "max_wall_minutes_per_arm": max_wall_minutes_per_arm,
        "max_disk_gib": float(max_disk_gib),
        "gpu_memory_utilization": float(gpu_memory_utilization),
        "enforce_eager": enforce_eager,
        "max_attempts": max_attempts,
        "retention_dir": retention_dir,
        "cleanup_policy": "Keep all raw outputs under git-ignored .runs/wp02a/; commit only compact verified summaries with rights.",
        "stop_conditions": list(stop_conditions),
    }
    digest = _digest_dict(body)
    contract = PilotBudgetContract(
        experiment_id=exp_id,
        claim_scope="source_reproduction_pilot_only",
        repair_acceptance_validated=False,
        ngc_image=pinned_image,
        runtime_label=cleaned_runtime_label,
        model_repo=model_repo,
        model_revision=model_revision,
        dataset_source=dataset_source,
        dataset_revision=dataset_revision,
        dataset_license=dataset_license,
        dataset_jsonl_sha256=dataset_jsonl_sha256,
        run_sha256=run_sha256,
        prompts_sha256=prompts_sha256,
        item_count=item_count,
        samples_per_item=samples_per_item,
        max_samples_per_arm=max_samples_per_arm,
        max_total_samples=max_total_samples,
        max_new_tokens_per_sample=max_new_tokens_per_sample,
        max_total_generated_tokens=max_total_tokens,
        max_wall_minutes_per_arm=max_wall_minutes_per_arm,
        max_disk_gib=float(max_disk_gib),
        gpu_memory_utilization=float(gpu_memory_utilization),
        enforce_eager=enforce_eager,
        max_attempts=max_attempts,
        retention_dir=retention_dir,
        cleanup_policy=body["cleanup_policy"],
        stop_conditions=stop_conditions,
        contract_sha256=digest,
    )
    _write_atomic_bytes(Path(output_path), _canonical_json_bytes(contract.to_dict()))
    return contract


def _validate_arm_telemetry(
    telemetry: dict[str, Any],
    *,
    expected_run_sha256: str,
    expected_candidate_id: str,
    expected_item_count: int,
    max_samples_per_arm: int,
    label: str,
) -> dict[str, Any]:
    if telemetry.get("record_type") != "resumable_generation_telemetry":
        raise ValueError(f"{label} telemetry has unexpected record_type")
    if telemetry.get("status") != "completed":
        raise ValueError(f"{label} telemetry is not completed (status={telemetry.get('status')!r})")
    if telemetry.get("run_sha256") != expected_run_sha256:
        raise ValueError(f"{label} telemetry run_sha256 mismatch")
    if telemetry.get("candidate_id") != expected_candidate_id:
        raise ValueError(f"{label} telemetry candidate_id mismatch")
    total_items = telemetry.get("total_items")
    completed_items = telemetry.get("completed_items")
    total_records = telemetry.get("total_records")
    if total_items != expected_item_count or completed_items != expected_item_count:
        raise ValueError(
            f"{label} telemetry item completion mismatch: expected {expected_item_count}, "
            f"got completed={completed_items}/{total_items}"
        )
    if type(total_records) is not int or total_records < 1 or total_records > max_samples_per_arm:
        raise ValueError(
            f"{label} telemetry total_records={total_records} violates max_samples_per_arm={max_samples_per_arm}"
        )
    elapsed = float(telemetry.get("elapsed_seconds", 0.0))
    peak_bytes = telemetry.get("peak_vram_bytes")
    peak_mib = round(peak_bytes / (1024.0 * 1024.0), 2) if isinstance(peak_bytes, int) else None
    cap_hits = int(telemetry.get("cap_hits", 0))
    return {
        "candidate_id": expected_candidate_id,
        "completed_items": completed_items,
        "total_records": total_records,
        "cap_hits": cap_hits,
        "cap_hit_rate": round(cap_hits / total_records, 6),
        "total_prompt_tokens": int(telemetry.get("total_prompt_tokens", 0)),
        "total_generated_tokens": int(telemetry.get("total_generated_tokens", 0)),
        "elapsed_seconds": round(elapsed, 4),
        "tokens_per_second": telemetry.get("tokens_per_second"),
        "peak_vram_bytes": peak_bytes,
        "peak_vram_mib": peak_mib,
        "device_name": (telemetry.get("runtime_env") or {}).get("device_name"),
    }


def summarize_wp02a_pilot(
    *,
    pilot_receipt_path: str | Path,
    budget_contract_path: str | Path,
    admission_receipt_path: str | Path,
    base_telemetry_path: str | Path,
    candidate_telemetry_path: str | Path,
    comparison_report_path: str | Path,
    output_json_path: str | Path,
    output_md_path: str | Path | None = None,
    base_graded_summary_path: str | Path | None = None,
    candidate_graded_summary_path: str | Path | None = None,
    full_benchmark_items: int = DEFAULT_FULL_GSM8K_TEST_ITEMS,
) -> dict[str, Any]:
    """Validate all WP02a pilot receipts and build a consolidated behavioral + hardware summary."""
    if type(full_benchmark_items) is not int or full_benchmark_items < 1:
        raise ValueError("full_benchmark_items must be a positive integer")

    pilot = _read_json_object(pilot_receipt_path)
    budget = _read_json_object(budget_contract_path)
    admission = _read_json_object(admission_receipt_path)
    base_telem = _read_json_object(base_telemetry_path)
    cand_telem = _read_json_object(candidate_telemetry_path)
    comparison = _read_json_object(comparison_report_path)

    if pilot.get("record_type") != "prepared_gsm8k_pilot":
        raise ValueError("pilot_receipt_path must be a prepared_gsm8k_pilot receipt")
    if budget.get("record_type") != "wp02a_prospective_budget_contract":
        raise ValueError("budget_contract_path must be a wp02a_prospective_budget_contract")
    budget_without_sha = {k: v for k, v in budget.items() if k != "contract_sha256"}
    if budget.get("contract_sha256") != _digest_dict(budget_without_sha):
        raise ValueError("Prospective budget contract SHA-256 verification failed")

    if admission.get("record_type") != "ngc_runtime_admission" or admission.get("admitted") is not True:
        raise ValueError(
            f"NGC runtime admission receipt must pass before pilot summary (admitted={admission.get('admitted')!r})"
        )

    artifact = pilot.get("artifact")
    if not isinstance(artifact, dict):
        raise ValueError("pilot receipt is missing artifact metadata")
    run_sha = _validate_sha256(str(artifact.get("run_sha256", "")), "pilot.run_sha256")
    prompts_sha = _validate_sha256(str(artifact.get("prompts_sha256", "")), "pilot.prompts_sha256")
    item_count = int(artifact["item_count"])
    if budget.get("run_sha256") != run_sha or budget.get("prompts_sha256") != prompts_sha:
        raise ValueError("Budget contract run_sha256/prompts_sha256 does not match pilot receipt")
    if budget.get("item_count") != item_count:
        raise ValueError("Budget contract item_count does not match pilot receipt")

    if comparison.get("record_type") != "recorded_comparison":
        raise ValueError("comparison_report_path must be a recorded_comparison report")
    if comparison.get("run_sha256") != run_sha:
        raise ValueError("Comparison report run_sha256 does not match pilot receipt")
    if comparison.get("repair_acceptance_validated") is not False:
        raise ValueError("Source reproduction pilot comparison must keep repair_acceptance_validated=False")

    base_cid = str(comparison["baseline_candidate_id"])
    cand_cid = str(comparison["candidate_id"])
    max_per_arm = int(budget["max_samples_per_arm"])

    base_hw = _validate_arm_telemetry(
        base_telem,
        expected_run_sha256=run_sha,
        expected_candidate_id=base_cid,
        expected_item_count=item_count,
        max_samples_per_arm=max_per_arm,
        label="baseline",
    )
    cand_hw = _validate_arm_telemetry(
        cand_telem,
        expected_run_sha256=run_sha,
        expected_candidate_id=cand_cid,
        expected_item_count=item_count,
        max_samples_per_arm=max_per_arm,
        label="candidate",
    )

    scale = full_benchmark_items / float(item_count)
    base_full_hours = round((base_hw["elapsed_seconds"] * scale) / 3600.0, 3)
    cand_full_hours = round((cand_hw["elapsed_seconds"] * scale) / 3600.0, 3)

    mean_acc = comparison.get("mean_accuracy") or {}
    base_acc = mean_acc.get("baseline")
    cand_acc = mean_acc.get("candidate")
    acc_delta = (
        round(float(cand_acc) - float(base_acc), 6)
        if isinstance(base_acc, (int, float)) and isinstance(cand_acc, (int, float))
        else None
    )
    quality = comparison.get("quality") or {}
    transitions = quality.get("transitions") or {}

    graded_health: dict[str, Any] = {}
    for arm_key, expected_cid, graded_path in (
        ("baseline", base_cid, base_graded_summary_path),
        ("candidate", cand_cid, candidate_graded_summary_path),
    ):
        if graded_path is None:
            continue
        gs = _read_json_object(graded_path)
        if gs.get("record_type") != "graded_generation_summary":
            raise ValueError(f"{arm_key} graded summary has unexpected record_type")
        if gs.get("run_sha256") != run_sha or gs.get("candidate_id") != expected_cid:
            raise ValueError(f"{arm_key} graded summary identity mismatch")
        graded_health[arm_key] = gs.get("counts")

    summary: dict[str, Any] = {
        "schema_version": 1,
        "record_type": "wp02a_pilot_summary",
        "claim_scope": "source_reproduction_pilot_only",
        "repair_acceptance_validated": False,
        "experiment_id": budget["experiment_id"],
        "ngc_image": budget.get("ngc_image"),
        "runtime_label": budget.get("runtime_label"),
        "run_sha256": run_sha,
        "prompts_sha256": prompts_sha,
        "budget_contract_sha256": budget["contract_sha256"],
        "pilot_item_count": item_count,
        "samples_per_item": int(budget["samples_per_item"]),
        "gsm8k_projection_bridge_used": bool(comparison.get("gsm8k_projection_bridge_used", False)),
        "behavioral": {
            "baseline_candidate_id": base_cid,
            "candidate_candidate_id": cand_cid,
            "baseline_accuracy": base_acc,
            "candidate_accuracy": cand_acc,
            "accuracy_delta": acc_delta,
            "both_correct": int(transitions.get("both_correct", 0)),
            "rescued": int(transitions.get("rescued", 0)),
            "regressed": int(transitions.get("regressed", 0)),
            "both_wrong": int(transitions.get("both_wrong", 0)),
            "not_comparable": int(transitions.get("not_comparable", 0)),
        },
        "hardware": {
            "baseline": base_hw,
            "candidate": cand_hw,
            "full_benchmark_items": full_benchmark_items,
            "extrapolated_full_hours_baseline": base_full_hours,
            "extrapolated_full_hours_candidate": cand_full_hours,
            "extrapolated_full_hours_total": round(base_full_hours + cand_full_hours, 3),
        },
    }
    if graded_health:
        summary["graded_health"] = graded_health
    summary["summary_sha256"] = _digest_dict(summary)

    _write_atomic_bytes(Path(output_json_path), _canonical_json_bytes(summary))
    if output_md_path is not None:
        md_lines = [
            f"# WP02a Pilot Summary ({budget['experiment_id']})",
            "",
            "- **Scope:** `source_reproduction_pilot_only` (`repair_acceptance_validated: false`)",
            f"- **Run SHA-256:** `{run_sha}`",
            f"- **Budget Contract SHA-256:** `{budget['contract_sha256']}`",
            f"- **Cohort:** {item_count} GSM8K test items x {budget['samples_per_item']} samples/item ({max_per_arm} samples/arm)",
        ]
        if budget.get("runtime_label"):
            md_lines.append(f"- **Runtime:** `{budget['runtime_label']}`")
        if budget.get("ngc_image"):
            md_lines.append(f"- **NGC Image:** `{budget['ngc_image']}`")
        device_name = base_hw.get("device_name") or cand_hw.get("device_name")
        if device_name:
            md_lines.append(f"- **GPU Device:** `{device_name}`")
        md_lines.extend([
            "",
            "## Behavioral Comparison",
            "",
            "| Metric | Baseline (`" + base_cid + "`) | Candidate (`" + cand_cid + "`) | Delta / Paired |",
            "| --- | --- | --- | --- |",
            f"| Accuracy | {base_acc} | {cand_acc} | {acc_delta} |",
            f"| Cap hits | {base_hw['cap_hits']} ({base_hw['cap_hit_rate']:.1%}) | {cand_hw['cap_hits']} ({cand_hw['cap_hit_rate']:.1%}) | {cand_hw['cap_hits'] - base_hw['cap_hits']:+d} |",
            f"| Rescued / Regressed | - | - | +{transitions.get('rescued', 0)} / -{transitions.get('regressed', 0)} |",
            "",
            "## Hardware Telemetry & Full-1,319 Extrapolation",
            "",
            "| Arm | Wall Time (s) | Tokens Generated | Tokens/s | Peak VRAM (MiB) | Extrapolated 1,319-Item Hours |",
            "| --- | --- | --- | --- | --- | --- |",
            f"| `{base_cid}` | {base_hw['elapsed_seconds']} | {base_hw['total_generated_tokens']} | {base_hw['tokens_per_second']} | {base_hw['peak_vram_mib']} | {base_full_hours} h |",
            f"| `{cand_cid}` | {cand_hw['elapsed_seconds']} | {cand_hw['total_generated_tokens']} | {cand_hw['tokens_per_second']} | {cand_hw['peak_vram_mib']} | {cand_full_hours} h |",
            "",
            f"- **Estimated Total Full-GSM8K Wall Time (Both Arms):** {round(base_full_hours + cand_full_hours, 3)} hours",
        ])
        _write_atomic_bytes(Path(output_md_path), ("\n".join(md_lines) + "\n").encode("utf-8"))
    return summary
