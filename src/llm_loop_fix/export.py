"""WP08/WP09 strict confirmation-bound validated checkpoint and exact-patch export.

Pure-Python safetensors byte-level verification and atomic export:
- Requires a cryptographically self-consistent WP07 confirmation report with
  ``outcome == "confirmed"``, ``failure_reasons == []``, ``overlap_disjoint == True``,
  ``eligible_for_validated_export == True``, and re-verified policy/stat invariants.
- Preserves all untouched and auxiliary (e.g., MTP) tensors bit-for-bit across
  single-shard and multi-shard HuggingFace checkpoint directories.
- Stages outputs atomically with fresh-load SHA-256 verification and refuses
  overwrites, symlinks, wrong bases, tampered artifacts, or repeat applications.
"""

from __future__ import annotations

import ctypes
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import stat
import struct
import sys
import tempfile
from typing import Any, Mapping

VALIDATED_EXPORT_SCHEMA = "llm-loop-fix/validated-checkpoint-export/1"
VALIDATED_PATCH_SCHEMA = "llm-loop-fix/validated-exact-patch/1"
TRIAL_CHECKPOINT_SCHEMA = "llm-loop-fix/unvalidated-trial-checkpoint/1"

_MAX_MANIFEST_BYTES = 2 * 1024 * 1024
_MAX_SAFETENSORS_HEADER_BYTES = 16 * 1024 * 1024
_HEX_CHARS = frozenset("0123456789abcdef")

_DTYPE_ELEMENT_BYTES: dict[str, int] = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "F8_E4M3": 1,
    "F8_E5M2": 1,
    "F16": 2,
    "BF16": 2,
    "I16": 2,
    "U16": 2,
    "F32": 4,
    "I32": 4,
    "U32": 4,
    "F64": 8,
    "I64": 8,
    "U64": 8,
}
_EDITABLE_DTYPES = frozenset(("BF16", "F16", "F32"))


def _canonical_json_bytes(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def _digest_object(obj: Any) -> str:
    return hashlib.sha256(_canonical_json_bytes(obj)).hexdigest()


def _unique_object_hook(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, val in pairs:
        if key in out:
            raise ValueError(f"Duplicate JSON key: {key}")
        out[key] = val
    return out


def _reject_nonfinite(value: str) -> Any:
    raise ValueError(f"Non-finite JSON constant not allowed: {value}")


def _is_plain_finite(value: Any) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(float(value))


def _validate_sha256(value: Any, label: str) -> str:
    if type(value) is not str or len(value) != 64 or any(ch not in _HEX_CHARS for ch in value):
        raise ValueError(f"Invalid SHA-256 digest for {label}")
    return value


def _validate_plain_filename(name: str, label: str = "filename") -> str:
    if (
        type(name) is not str
        or not name
        or name in (".", "..")
        or any(ch in name for ch in ("/", "\\", "\0"))
    ):
        raise ValueError(f"{label} must be a plain nonempty filename")
    return name


def _load_json_strict(path: str | Path, *, expected_file_sha256: str | None = None) -> dict[str, Any]:
    p = Path(path)
    fd = os.open(p, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW)
    with os.fdopen(fd, "rb") as fh:
        info = os.fstat(fh.fileno())
        if not stat.S_ISREG(info.st_mode) or not 0 < info.st_size <= _MAX_MANIFEST_BYTES:
            raise ValueError(f"JSON artifact must be a bounded regular file: {p}")
        raw = fh.read(_MAX_MANIFEST_BYTES + 1)
    if not 0 < len(raw) <= _MAX_MANIFEST_BYTES:
        raise ValueError(f"JSON artifact byte budget exceeded: {p}")
    if expected_file_sha256 is not None:
        pinned = _validate_sha256(expected_file_sha256, f"expected_file_sha256({p.name})")
        if hashlib.sha256(raw).hexdigest() != pinned:
            raise ValueError(f"JSON artifact file SHA-256 mismatch: {p}")
    data = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique_object_hook, parse_constant=_reject_nonfinite)
    if type(data) is not dict:
        raise ValueError(f"Expected JSON object in {p}")
    return data


def _hash_range(fh: Any, offset: int, length: int) -> str:
    fh.seek(offset)
    digest = hashlib.sha256()
    remaining = length
    while remaining > 0:
        chunk = fh.read(min(remaining, 1024 * 1024))
        if not chunk:
            raise ValueError("Truncated safetensors data")
        digest.update(chunk)
        remaining -= len(chunk)
    return digest.hexdigest()


def read_safetensors_layout(path: str | Path) -> tuple[dict[str, Any], int, int]:
    """Pure-Python strict Safetensors header parser and byte-layout verifier."""
    p = Path(path)
    if p.is_symlink() or not p.is_file():
        raise ValueError(f"Safetensors path must be a regular non-symlink file: {p}")
    size = p.stat().st_size
    with p.open("rb") as fh:
        prefix = fh.read(8)
        if len(prefix) != 8:
            raise ValueError(f"Missing safetensors header length: {p}")
        header_size = struct.unpack("<Q", prefix)[0]
        if not 0 < header_size <= _MAX_SAFETENSORS_HEADER_BYTES or 8 + header_size > size:
            raise ValueError(f"Invalid or oversized safetensors header: {p}")
        raw_header = fh.read(header_size)
    header = json.loads(
        raw_header.decode("utf-8"),
        object_pairs_hook=_unique_object_hook,
        parse_constant=_reject_nonfinite,
    )
    if type(header) is not dict:
        raise ValueError(f"Safetensors header must be a JSON object: {p}")

    data_start = 8 + header_size
    data_len = size - data_start
    spans: list[tuple[int, int, str]] = []
    for name, meta in header.items():
        if name == "__metadata__":
            if not isinstance(meta, dict):
                raise ValueError(f"Safetensors __metadata__ must be an object: {p}")
            continue
        if not isinstance(meta, dict):
            raise ValueError(f"Safetensors tensor entry must be an object: {name}")
        dtype = meta.get("dtype")
        shape = meta.get("shape")
        offsets = meta.get("data_offsets")
        if dtype not in _DTYPE_ELEMENT_BYTES:
            raise ValueError(f"Unsupported safetensors dtype {dtype!r} for {name}")
        if not isinstance(shape, list) or any(type(d) is not int or d < 0 for d in shape):
            raise ValueError(f"Invalid safetensors shape for {name}")
        if (
            not isinstance(offsets, list)
            or len(offsets) != 2
            or type(offsets[0]) is not int
            or type(offsets[1]) is not int
            or offsets[0] < 0
            or offsets[1] < offsets[0]
            or offsets[1] > data_len
        ):
            raise ValueError(f"Invalid safetensors data_offsets for {name}")
        numel = 1
        for dim in shape:
            numel *= dim
        expected_bytes = numel * _DTYPE_ELEMENT_BYTES[dtype]
        if offsets[1] - offsets[0] != expected_bytes:
            raise ValueError(f"Safetensors byte length mismatch for {name}")
        spans.append((offsets[0], offsets[1], name))

    spans.sort()
    prev_end = 0
    for begin, end, name in spans:
        if begin < prev_end:
            raise ValueError(f"Overlapping safetensors byte span for {name}")
        prev_end = end
    return header, data_start, size


def audit_safetensors_pure(path: str | Path) -> dict[str, Any]:
    """Pure-Python safetensors file and per-tensor SHA-256 auditor."""
    p = Path(path)
    header, data_start, size = read_safetensors_layout(p)
    tensors: dict[str, dict[str, Any]] = {}
    with p.open("rb") as fh:
        file_sha = _hash_range(fh, 0, size)
        for name in sorted(k for k in header if k != "__metadata__"):
            info = header[name]
            begin, end = info["data_offsets"]
            tensors[name] = {
                "dtype": info["dtype"],
                "shape": list(info["shape"]),
                "sha256": _hash_range(fh, data_start + begin, end - begin),
            }
    return {
        "file_sha256": file_sha,
        "size_bytes": size,
        "tensors": tensors,
    }


def write_safetensors_pure(
    path: str | Path,
    tensors: Mapping[str, tuple[str, list[int], bytes]],
    *,
    metadata: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Pure-Python deterministic safetensors writer (zero torch/safetensors dependency)."""
    header: dict[str, Any] = {}
    if metadata is not None:
        header["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}
    ordered_names = sorted(tensors)
    chunks: list[bytes] = []
    offset = 0
    for name in ordered_names:
        dtype, shape, raw = tensors[name]
        if dtype not in _DTYPE_ELEMENT_BYTES:
            raise ValueError(f"Unsupported safetensors dtype: {dtype}")
        if not isinstance(shape, list) or any(type(d) is not int or d < 0 for d in shape):
            raise ValueError(f"Invalid tensor shape for {name}")
        numel = 1
        for dim in shape:
            numel *= dim
        expected_len = numel * _DTYPE_ELEMENT_BYTES[dtype]
        if type(raw) is not bytes or len(raw) != expected_len:
            raise ValueError(f"Raw tensor bytes length mismatch for {name}: expected {expected_len}, got {len(raw)}")
        begin = offset
        end = offset + expected_len
        header[name] = {
            "dtype": dtype,
            "shape": list(shape),
            "data_offsets": [begin, end],
        }
        chunks.append(raw)
        offset = end

    header_bytes = json.dumps(header, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    out_path = Path(path)
    with out_path.open("wb") as fh:
        fh.write(struct.pack("<Q", len(header_bytes)))
        fh.write(header_bytes)
        for chunk in chunks:
            fh.write(chunk)
        fh.flush()
        os.fsync(fh.fileno())
    return audit_safetensors_pure(out_path)


def _read_tensor_bytes(path: Path, header: dict[str, Any], data_start: int, name: str) -> bytes:
    begin, end = header[name]["data_offsets"]
    with path.open("rb") as fh:
        fh.seek(data_start + begin)
        raw = fh.read(end - begin)
    if len(raw) != end - begin:
        raise ValueError(f"Truncated tensor bytes for {name} in {path}")
    return raw


def _extract_columns_raw(
    raw: bytes,
    *,
    rows: int,
    cols: int,
    elem_bytes: int,
    selected_columns: list[int],
) -> bytes:
    row_stride = cols * elem_bytes
    if len(raw) != rows * row_stride:
        raise ValueError("Tensor byte length does not match 2D shape")
    out = bytearray(rows * len(selected_columns) * elem_bytes)
    pos = 0
    for r in range(rows):
        row_base = r * row_stride
        for c in selected_columns:
            src_start = row_base + c * elem_bytes
            out[pos : pos + elem_bytes] = raw[src_start : src_start + elem_bytes]
            pos += elem_bytes
    return bytes(out)


def _verify_unselected_columns_identical(
    base_raw: bytes,
    edited_raw: bytes,
    *,
    rows: int,
    cols: int,
    elem_bytes: int,
    selected_columns: list[int],
    tensor_name: str,
) -> None:
    row_stride = cols * elem_bytes
    if len(base_raw) != rows * row_stride or len(edited_raw) != rows * row_stride:
        raise ValueError(f"Tensor byte length mismatch for {tensor_name}")
    selected_set = set(selected_columns)
    # Build contiguous unselected spans per row so verification is O(rows * spans) in C memoryviews.
    unselected_spans: list[tuple[int, int]] = []
    span_start: int | None = None
    for c in range(cols):
        if c not in selected_set:
            if span_start is None:
                span_start = c
        elif span_start is not None:
            unselected_spans.append((span_start * elem_bytes, c * elem_bytes))
            span_start = None
    if span_start is not None:
        unselected_spans.append((span_start * elem_bytes, cols * elem_bytes))

    mv_base = memoryview(base_raw)
    mv_edit = memoryview(edited_raw)
    for r in range(rows):
        row_base = r * row_stride
        for s_off, e_off in unselected_spans:
            if mv_base[row_base + s_off : row_base + e_off] != mv_edit[row_base + s_off : row_base + e_off]:
                raise ValueError(
                    f"Unselected column bytes differ between base and candidate for {tensor_name} at row {r}"
                )


def _apply_columns_raw(
    base_raw: bytes,
    slice_raw: bytes,
    *,
    rows: int,
    cols: int,
    elem_bytes: int,
    selected_columns: list[int],
) -> bytes:
    row_stride = cols * elem_bytes
    k = len(selected_columns)
    if len(base_raw) != rows * row_stride:
        raise ValueError("Base tensor byte length mismatch")
    if len(slice_raw) != rows * k * elem_bytes:
        raise ValueError("Patch slice byte length mismatch")
    out = bytearray(base_raw)
    pos = 0
    for r in range(rows):
        row_base = r * row_stride
        for c in selected_columns:
            dst_start = row_base + c * elem_bytes
            out[dst_start : dst_start + elem_bytes] = slice_raw[pos : pos + elem_bytes]
            pos += elem_bytes
    return bytes(out)


def _promote_directory(staging: Path, destination: Path) -> None:
    if sys.platform == "linux":
        library = ctypes.CDLL(None, use_errno=True)
        rename = getattr(library, "renameat2", None)
        if rename is not None:
            rename.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
            rename.restype = ctypes.c_int
            if rename(-100, os.fsencode(staging), -100, os.fsencode(destination), 1) != 0:
                err = ctypes.get_errno()
                raise OSError(err, os.strerror(err), str(destination))
            return
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"Refusing to overwrite existing destination: {destination}")
    os.rename(staging, destination)


def validate_wp07_confirmation_report(
    report: Mapping[str, Any],
    *,
    expected_report_sha256: str | None = None,
    expected_proposal_sha256: str | None = None,
    expected_candidate_id: str | None = None,
) -> dict[str, Any]:
    """Strictly validate a WP07 ConfirmationReport before permitting validated export."""
    if not isinstance(report, Mapping):
        raise ValueError("Validated export requires a wp07_confirmation_report JSON object")
    data = dict(report)
    if data.get("schema_version") != 1 or data.get("record_type") != "wp07_confirmation_report":
        raise ValueError("Validated export requires a schema_version=1 wp07_confirmation_report")

    recorded_sha = _validate_sha256(data.get("report_sha256"), "confirmation_report.report_sha256")
    recomputed_sha = _digest_object({k: v for k, v in data.items() if k != "report_sha256"})
    if recorded_sha != recomputed_sha:
        raise ValueError("confirmation_report.report_sha256 integrity mismatch")
    if expected_report_sha256 is not None:
        pinned = _validate_sha256(expected_report_sha256, "expected_report_sha256")
        if recorded_sha != pinned:
            raise ValueError("confirmation_report.report_sha256 does not match expected pin")

    policy = data.get("policy")
    if not isinstance(policy, dict):
        raise ValueError("confirmation_report missing policy object")
    policy_sha = _validate_sha256(data.get("policy_sha256"), "confirmation_report.policy_sha256")
    if _digest_object(policy) != policy_sha:
        raise ValueError("confirmation_report.policy_sha256 integrity mismatch")

    _validate_sha256(data.get("selection_artifact_sha256"), "confirmation_report.selection_artifact_sha256")
    _validate_sha256(data.get("development_run_sha256"), "confirmation_report.development_run_sha256")
    _validate_sha256(data.get("confirmation_run_sha256"), "confirmation_report.confirmation_run_sha256")
    proposal_sha = _validate_sha256(
        data.get("selected_proposal_sha256"), "confirmation_report.selected_proposal_sha256"
    )
    cand_id = data.get("selected_candidate_id")
    if type(cand_id) is not str or not cand_id.strip():
        raise ValueError("confirmation_report missing selected_candidate_id")

    if data.get("outcome") != "confirmed":
        raise ValueError(
            f"Validated export refused: confirmation_report outcome is {data.get('outcome')!r}, not 'confirmed'"
        )
    if data.get("eligible_for_validated_export") is not True:
        raise ValueError("Validated export refused: confirmation_report.eligible_for_validated_export is not True")
    if data.get("overlap_disjoint") is not True:
        raise ValueError("Validated export refused: confirmation_report.overlap_disjoint is not True")
    failure_reasons = data.get("failure_reasons")
    if not isinstance(failure_reasons, list) or len(failure_reasons) != 0:
        raise ValueError(f"Validated export refused: confirmation_report has failure_reasons={failure_reasons!r}")

    # Independently re-verify key statistical and clean-preservation gates against policy.
    stats = data.get("stats")
    if not isinstance(stats, dict):
        raise ValueError("Validated export refused: confirmation_report missing stats")
    min_problems = policy.get("min_problems")
    min_ci_lower = policy.get("min_ci_lower_bound")
    max_p = policy.get("max_permutation_p_value")
    if type(min_problems) is not int or min_problems < 16:
        raise ValueError("Invalid policy.min_problems in confirmation_report")
    if not _is_plain_finite(min_ci_lower) or not _is_plain_finite(max_p):
        raise ValueError("Invalid policy statistical bounds in confirmation_report")
    if type(stats.get("problem_count")) is not int or stats["problem_count"] < min_problems:
        raise ValueError("Validated export refused: confirmation problem_count below policy.min_problems")
    if not _is_plain_finite(stats.get("ci_lower")) or float(stats["ci_lower"]) <= float(min_ci_lower):
        raise ValueError("Validated export refused: confirmation ci_lower does not exceed policy.min_ci_lower_bound")
    if not _is_plain_finite(stats.get("permutation_p_value")) or float(stats["permutation_p_value"]) > float(max_p):
        raise ValueError("Validated export refused: confirmation permutation_p_value exceeds policy bound")

    if policy.get("require_clean_perplexity") is True:
        ppl_ratio = data.get("clean_perplexity_ratio")
        max_ppl = policy.get("max_clean_perplexity_ratio")
        if not _is_plain_finite(ppl_ratio) or not _is_plain_finite(max_ppl) or float(ppl_ratio) > float(max_ppl):
            raise ValueError("Validated export refused: clean_perplexity_ratio fails policy bound")
    if policy.get("require_clean_preservation") is True:
        clean_summary = data.get("clean_preservation_summary")
        if not isinstance(clean_summary, dict) or data.get("clean_run_sha256") is None:
            raise ValueError("Validated export refused: missing clean_preservation_summary")
        _validate_sha256(data.get("clean_run_sha256"), "confirmation_report.clean_run_sha256")
        max_clean_reg = policy.get("max_clean_correctness_regressions")
        max_clean_u_reg = policy.get("max_clean_usability_regressions")
        if type(max_clean_reg) is not int or type(clean_summary.get("regressed")) is not int or clean_summary["regressed"] > max_clean_reg:
            raise ValueError("Validated export refused: clean correctness regressions exceed policy bound")
        if type(max_clean_u_reg) is not int or type(clean_summary.get("usable_regressions")) is not int or clean_summary["usable_regressions"] > max_clean_u_reg:
            raise ValueError("Validated export refused: clean usability regressions exceed policy bound")
        max_net_u_drop = policy.get("max_clean_net_usability_drop")
        if max_net_u_drop is not None:
            u_resc = clean_summary.get("usable_rescues")
            if type(max_net_u_drop) is not int or type(u_resc) is not int or (clean_summary["usable_regressions"] - u_resc) > max_net_u_drop:
                raise ValueError("Validated export refused: clean net usability drop exceeds policy bound")
        min_clean_gain = policy.get("min_clean_net_accuracy_gain")
        if min_clean_gain is not None:
            net_gain = clean_summary.get("net_accuracy_gain")
            if not _is_plain_finite(min_clean_gain) or not _is_plain_finite(net_gain) or float(net_gain) < float(min_clean_gain):
                raise ValueError("Validated export refused: clean net accuracy gain below policy bound")

    conf_summary = data.get("confirmation_summary")
    if isinstance(conf_summary, dict):
        max_conf_u_reg = policy.get("max_confirmation_usability_regressions")
        if type(max_conf_u_reg) is int and type(conf_summary.get("usable_regressions")) is int:
            if conf_summary["usable_regressions"] > max_conf_u_reg:
                raise ValueError("Validated export refused: confirmation usability regressions exceed policy bound")
        if policy.get("require_usable_answers") is True:
            if type(conf_summary.get("unusable_rescued_answers")) is int and conf_summary["unusable_rescued_answers"] > 0:
                raise ValueError("Validated export refused: confirmation has unusable rescued answers")

    if expected_proposal_sha256 is not None:
        if proposal_sha != _validate_sha256(expected_proposal_sha256, "expected_proposal_sha256"):
            raise ValueError("confirmation_report.selected_proposal_sha256 does not match proposal")
    if expected_candidate_id is not None and cand_id != expected_candidate_id:
        raise ValueError("confirmation_report.selected_candidate_id does not match candidate_id")
    return data


def _validate_selection_artifact_for_export(
    selection: Mapping[str, Any],
    confirmation: Mapping[str, Any],
) -> dict[str, Any]:
    data = dict(selection)
    if data.get("schema_version") != 1 or data.get("record_type") != "wp07_development_selection":
        raise ValueError("Expected schema_version=1 wp07_development_selection artifact")
    recorded_sha = _validate_sha256(data.get("artifact_sha256"), "selection_artifact.artifact_sha256")
    if recorded_sha != _digest_object({k: v for k, v in data.items() if k != "artifact_sha256"}):
        raise ValueError("selection_artifact.artifact_sha256 integrity mismatch")
    if recorded_sha != confirmation["selection_artifact_sha256"]:
        raise ValueError("selection_artifact.artifact_sha256 does not match confirmation_report")
    if data.get("outcome") != "selected":
        raise ValueError(f"selection_artifact outcome must be 'selected' (got {data.get('outcome')!r})")
    if data.get("selected_candidate_id") != confirmation["selected_candidate_id"]:
        raise ValueError("selection_artifact selected_candidate_id mismatch")
    if data.get("selected_proposal_sha256") != confirmation["selected_proposal_sha256"]:
        raise ValueError("selection_artifact selected_proposal_sha256 mismatch")
    if data.get("development_run_sha256") != confirmation["development_run_sha256"]:
        raise ValueError("selection_artifact development_run_sha256 mismatch")
    return data


def _validate_trial_manifest_for_export(
    trial_manifest: Mapping[str, Any],
    confirmation: Mapping[str, Any],
) -> dict[str, Any]:
    data = dict(trial_manifest)
    if data.get("schema") != TRIAL_CHECKPOINT_SCHEMA:
        raise ValueError(f"Expected trial_manifest schema {TRIAL_CHECKPOINT_SCHEMA!r}")
    recorded_sha = _validate_sha256(data.get("manifest_sha256"), "trial_manifest.manifest_sha256")
    if recorded_sha != _digest_object({k: v for k, v in data.items() if k != "manifest_sha256"}):
        raise ValueError("trial_manifest.manifest_sha256 integrity mismatch")
    if data.get("arm") != "targeted":
        raise ValueError(f"Refusing to export non-targeted arm {data.get('arm')!r}")
    if data.get("candidate_id") != confirmation["selected_candidate_id"]:
        raise ValueError("trial_manifest.candidate_id does not match confirmed candidate")
    if data.get("proposal_sha256") != confirmation["selected_proposal_sha256"]:
        raise ValueError("trial_manifest.proposal_sha256 does not match confirmed proposal")
    _validate_sha256(data.get("baseline_sha256"), "trial_manifest.baseline_sha256")
    shards = data.get("shards")
    edited = data.get("edited_tensors")
    if not isinstance(shards, dict) or not shards:
        raise ValueError("trial_manifest missing shards mapping")
    if not isinstance(edited, list) or not edited:
        raise ValueError("trial_manifest missing edited_tensors list")
    return data


def validate_validated_export_manifest(manifest: Mapping[str, Any]) -> None:
    """Strict validator for WP08 validated_export_manifest.json."""
    if not isinstance(manifest, Mapping):
        raise ValueError("Export manifest must be a JSON object")
    data = dict(manifest)
    if data.get("schema") != VALIDATED_EXPORT_SCHEMA:
        raise ValueError(f"Unsupported validated export manifest schema: {data.get('schema')!r}")
    if data.get("repair_acceptance_validated") is not True:
        raise ValueError("Validated export manifest must declare repair_acceptance_validated=true")
    if data.get("claim_scope") != "wp08_confirmed_repair_export":
        raise ValueError("Unexpected validated export claim_scope")
    for digest_key in (
        "baseline_sha256",
        "proposal_sha256",
        "trial_manifest_sha256",
        "selection_artifact_sha256",
        "confirmation_report_sha256",
        "confirmation_run_sha256",
        "development_run_sha256",
        "manifest_sha256",
    ):
        _validate_sha256(data.get(digest_key), digest_key)
    if data.get("clean_run_sha256") is not None:
        _validate_sha256(data["clean_run_sha256"], "clean_run_sha256")
    shards = data.get("shards")
    if not isinstance(shards, dict) or not shards:
        raise ValueError("Validated export manifest missing shards")
    for shard_name, shard_info in shards.items():
        _validate_plain_filename(shard_name, "shard_name")
        if not isinstance(shard_info, dict):
            raise ValueError(f"Invalid shard metadata for {shard_name}")
        _validate_sha256(shard_info.get("base_file_sha256"), f"shards[{shard_name}].base_file_sha256")
        _validate_sha256(shard_info.get("output_file_sha256"), f"shards[{shard_name}].output_file_sha256")
    edited = data.get("edited_tensors")
    if not isinstance(edited, list) or not edited:
        raise ValueError("Validated export manifest missing edited_tensors")
    for entry in edited:
        if not isinstance(entry, dict):
            raise ValueError("Invalid edited_tensors entry")
        if entry.get("shard") not in shards:
            raise ValueError("edited_tensors entry references unknown shard")
        if entry.get("dtype") not in _EDITABLE_DTYPES:
            raise ValueError(f"Unsupported edited tensor dtype: {entry.get('dtype')!r}")
        base_sha = _validate_sha256(entry.get("base_sha256"), "edited_tensors.base_sha256")
        edit_sha = _validate_sha256(entry.get("edited_sha256"), "edited_tensors.edited_sha256")
        if base_sha == edit_sha:
            raise ValueError("Validated export manifest cannot carry a no-op tensor edit")
    recorded_sha = data["manifest_sha256"]
    if recorded_sha != _digest_object({k: v for k, v in data.items() if k != "manifest_sha256"}):
        raise ValueError("validated_export_manifest.json SHA-256 integrity mismatch")


def validate_validated_patch_manifest(manifest: Mapping[str, Any]) -> None:
    """Strict validator for WP09 validated_patch_manifest.json."""
    if not isinstance(manifest, Mapping):
        raise ValueError("Patch manifest must be a JSON object")
    data = dict(manifest)
    if data.get("schema") != VALIDATED_PATCH_SCHEMA:
        raise ValueError(f"Unsupported validated patch manifest schema: {data.get('schema')!r}")
    if data.get("repair_acceptance_validated") is not True:
        raise ValueError("Validated patch manifest must declare repair_acceptance_validated=true")
    if data.get("claim_scope") != "wp09_validated_exact_patch_distribution":
        raise ValueError("Unexpected validated patch claim_scope")
    for text_key in (
        "base_model_repo",
        "base_model_revision",
        "base_model_license",
        "patch_license",
        "attribution",
        "slices_filename",
    ):
        val = data.get(text_key)
        if type(val) is not str or not val.strip():
            raise ValueError(f"Validated patch manifest requires nonempty {text_key}")
    _validate_plain_filename(data["slices_filename"], "slices_filename")
    for digest_key in (
        "baseline_sha256",
        "proposal_sha256",
        "selection_artifact_sha256",
        "confirmation_report_sha256",
        "export_manifest_sha256",
        "slices_file_sha256",
        "manifest_sha256",
    ):
        _validate_sha256(data.get(digest_key), digest_key)
    shards = data.get("shards")
    if not isinstance(shards, dict) or not shards:
        raise ValueError("Validated patch manifest missing shards mapping")
    for shard_name, shard_info in shards.items():
        _validate_plain_filename(shard_name, "shard_name")
        if not isinstance(shard_info, dict):
            raise ValueError(f"Invalid shard info for {shard_name}")
        _validate_sha256(shard_info.get("base_file_sha256"), f"shards[{shard_name}].base_file_sha256")
        _validate_sha256(shard_info.get("expected_output_file_sha256"), f"shards[{shard_name}].expected_output_file_sha256")
    payload_bytes = data.get("payload_bytes")
    if type(payload_bytes) is not int or payload_bytes <= 0:
        raise ValueError("Validated patch payload_bytes must be a positive integer")
    tensors = data.get("tensors")
    if not isinstance(tensors, list) or not tensors:
        raise ValueError("Validated patch tensors must be nonempty")
    seen: set[tuple[str, str]] = set()
    total_payload = 0
    for entry in tensors:
        if not isinstance(entry, dict):
            raise ValueError("Validated patch tensor entry must be a JSON object")
        shard = entry.get("shard")
        ckpt_name = entry.get("checkpoint_name")
        dtype = entry.get("dtype")
        shape = entry.get("shape")
        cols = entry.get("selected_columns")
        eb = entry.get("payload_bytes")
        if shard not in shards or type(ckpt_name) is not str or not ckpt_name:
            raise ValueError("Validated patch tensor missing valid shard/checkpoint_name")
        if (shard, ckpt_name) in seen:
            raise ValueError(f"Duplicate tensor in patch manifest: {shard}:{ckpt_name}")
        seen.add((shard, ckpt_name))
        if dtype not in _EDITABLE_DTYPES:
            raise ValueError(f"Unsupported patch dtype: {dtype!r}")
        if not isinstance(shape, list) or len(shape) != 2 or any(type(d) is not int or d <= 0 for d in shape):
            raise ValueError(f"Invalid 2D shape for {ckpt_name}")
        if (
            not isinstance(cols, list)
            or not cols
            or any(type(c) is not int or not 0 <= c < shape[1] for c in cols)
            or len(set(cols)) != len(cols)
            or cols != sorted(cols)
        ):
            raise ValueError(f"selected_columns must be strictly increasing in-range ints for {ckpt_name}")
        expected_eb = shape[0] * len(cols) * _DTYPE_ELEMENT_BYTES[dtype]
        if type(eb) is not int or eb != expected_eb:
            raise ValueError(f"payload_bytes mismatch for {ckpt_name}")
        total_payload += eb
        bsha = _validate_sha256(entry.get("base_sha256"), f"{ckpt_name}.base_sha256")
        esha = _validate_sha256(entry.get("edited_sha256"), f"{ckpt_name}.edited_sha256")
        if bsha == esha:
            raise ValueError(f"Patch tensor cannot be a no-op: {ckpt_name}")
    if total_payload != payload_bytes:
        raise ValueError("Validated patch payload_bytes does not equal sum of tensor payload_bytes")
    recorded_sha = data["manifest_sha256"]
    if recorded_sha != _digest_object({k: v for k, v in data.items() if k != "manifest_sha256"}):
        raise ValueError("validated_patch_manifest.json SHA-256 integrity mismatch")


def export_validated_repair(
    *,
    base_model_dir: str | Path,
    trial_dir: str | Path,
    selection_artifact_path: str | Path,
    confirmation_report_path: str | Path,
    output_dir: str | Path | None = None,
    patch_output_dir: str | Path | None = None,
    expected_confirmation_report_sha256: str | None = None,
    base_model_repo: str = "Qwen/Qwen3.5-0.8B",
    base_model_revision: str = "2fc06364715b967f1860aea9cf38778875588b17",
    base_model_license: str = "Apache-2.0",
    patch_license: str = "MIT",
    attribution: str = "llm-loop-fix validated weight-space repair",
    manifest_filename: str = "validated_export_manifest.json",
    patch_slices_filename: str = "patch_slices.safetensors",
    patch_manifest_filename: str = "validated_patch_manifest.json",
    emit_quantization_recipe: bool = True,
    quantization_recipe_filename: str = "quantization_recipe.json",
    emit_functional_patch_spec: bool = True,
    functional_patch_spec_filename: str = "functional_patch_spec.json",
) -> dict[str, Any]:
    """Atomically export a WP08 validated checkpoint dir and/or WP09 compact exact patch."""
    if output_dir is None and patch_output_dir is None:
        raise ValueError("At least one of output_dir or patch_output_dir must be specified")
    _validate_plain_filename(manifest_filename, "manifest_filename")
    _validate_plain_filename(patch_slices_filename, "patch_slices_filename")
    _validate_plain_filename(patch_manifest_filename, "patch_manifest_filename")
    _validate_plain_filename(quantization_recipe_filename, "quantization_recipe_filename")
    _validate_plain_filename(functional_patch_spec_filename, "functional_patch_spec_filename")
    if patch_slices_filename == patch_manifest_filename:
        raise ValueError("patch_slices_filename and patch_manifest_filename must differ")
    reserved_names = {manifest_filename, patch_slices_filename, patch_manifest_filename}
    if emit_quantization_recipe and quantization_recipe_filename in reserved_names:
        raise ValueError("quantization_recipe_filename must be distinct from manifest and slice filenames")
    if emit_functional_patch_spec and functional_patch_spec_filename in reserved_names:
        raise ValueError("functional_patch_spec_filename must be distinct from manifest and slice filenames")
    if (
        emit_quantization_recipe
        and emit_functional_patch_spec
        and quantization_recipe_filename == functional_patch_spec_filename
    ):
        raise ValueError("quantization_recipe_filename and functional_patch_spec_filename must differ")

    base_dir = Path(base_model_dir)
    t_dir = Path(trial_dir)
    if base_dir.is_symlink() or not base_dir.is_dir():
        raise ValueError(f"base_model_dir must be a real non-symlink directory: {base_dir}")
    if t_dir.is_symlink() or not t_dir.is_dir():
        raise ValueError(f"trial_dir must be a real non-symlink directory: {t_dir}")
    if base_dir.resolve() == t_dir.resolve():
        raise ValueError("trial_dir cannot equal base_model_dir")

    out_path = Path(output_dir) if output_dir is not None else None
    patch_out_path = Path(patch_output_dir) if patch_output_dir is not None else None
    for dest_label, dest in (("output_dir", out_path), ("patch_output_dir", patch_out_path)):
        if dest is not None:
            if dest.exists() or dest.is_symlink():
                raise FileExistsError(f"{dest_label} already exists; refusing overwrite: {dest}")
            if dest.resolve() == base_dir.resolve() or dest.resolve() == t_dir.resolve():
                raise FileExistsError(f"{dest_label} cannot collide with base_model_dir or trial_dir")
    if out_path is not None and patch_out_path is not None and out_path.resolve() == patch_out_path.resolve():
        raise ValueError("output_dir and patch_output_dir must be distinct directories")

    # 1. Strictly verify confirmation -> selection -> trial_manifest provenance chain.
    raw_conf = _load_json_strict(confirmation_report_path)
    conf = validate_wp07_confirmation_report(
        raw_conf,
        expected_report_sha256=expected_confirmation_report_sha256,
    )
    raw_sel = _load_json_strict(selection_artifact_path)
    sel = _validate_selection_artifact_for_export(raw_sel, conf)
    raw_tm = _load_json_strict(t_dir / "trial_manifest.json")
    tm = _validate_trial_manifest_for_export(raw_tm, conf)

    # 2. Audit base & trial directories and verify every shard and tensor bit-for-bit.
    base_entries = sorted(base_dir.iterdir(), key=lambda p: p.name)
    for entry in base_entries:
        if entry.is_symlink():
            raise ValueError(f"base_model_dir must not contain symlinks: {entry}")
    base_shards = {p.name: p for p in base_entries if p.is_file() and p.suffix == ".safetensors"}
    if not base_shards:
        raise ValueError(f"No .safetensors shards found in base_model_dir: {base_dir}")

    declared_shards: dict[str, dict[str, str]] = tm["shards"]
    if set(base_shards) != set(declared_shards):
        raise ValueError("base_model_dir shard set does not match trial_manifest.shards")

    edited_by_shard: dict[str, dict[str, dict[str, Any]]] = {}
    for entry in tm["edited_tensors"]:
        s_name = entry.get("shard")
        c_name = entry.get("checkpoint_name")
        if s_name not in base_shards or type(c_name) is not str or not c_name:
            raise ValueError("trial_manifest.edited_tensors has invalid shard or checkpoint_name")
        if c_name in edited_by_shard.get(s_name, {}):
            raise ValueError(f"Duplicate edited tensor entry: {s_name}:{c_name}")
        edited_by_shard.setdefault(s_name, {})[c_name] = entry

    base_audits: dict[str, dict[str, Any]] = {}
    trial_audits: dict[str, dict[str, Any]] = {}
    export_shard_digests: dict[str, dict[str, Any]] = {}
    export_edited_entries: list[dict[str, Any]] = []
    patch_shard_digests: dict[str, dict[str, str]] = {}
    patch_slice_tensors: dict[str, tuple[str, list[int], bytes]] = {}
    patch_tensor_entries: list[dict[str, Any]] = []
    quant_tensor_audits: list[dict[str, Any]] = []
    functional_target_entries: list[dict[str, Any]] = []
    total_patch_payload_bytes = 0
    total_tensors_verified = 0
    untouched_tensors_verified = 0

    if emit_quantization_recipe:
        from .quant_audit import (
            DEFAULT_QUANT_FORMATS,
            _audit_raw_pair,
            build_quantization_recipe_from_tensor_audits,
            validate_quantization_recipe,
        )
    if emit_functional_patch_spec:
        from .quant_patch import (
            _build_functional_entry_from_raw,
            build_functional_patch_spec,
            validate_functional_patch_spec,
        )

    for shard_name in sorted(base_shards):
        b_shard = base_shards[shard_name]
        t_shard = t_dir / shard_name
        if t_shard.is_symlink() or not t_shard.is_file():
            raise FileNotFoundError(
                f"Trial shard missing or symlinked (rematerialize before export if pruned): {t_shard}"
            )
        b_audit = audit_safetensors_pure(b_shard)
        t_audit = audit_safetensors_pure(t_shard)
        base_audits[shard_name] = b_audit
        trial_audits[shard_name] = t_audit

        decl = declared_shards[shard_name]
        if b_audit["file_sha256"] != decl.get("base_file_sha256"):
            raise ValueError(f"Base shard SHA-256 mismatch against trial_manifest for {shard_name}")
        if t_audit["file_sha256"] != decl.get("trial_file_sha256"):
            raise ValueError(f"Trial shard SHA-256 mismatch against trial_manifest for {shard_name}")
        if set(b_audit["tensors"]) != set(t_audit["tensors"]):
            raise ValueError(f"Base and trial tensor key sets differ for {shard_name}")

        shard_edits = edited_by_shard.get(shard_name, {})
        b_header, b_data_start, _ = read_safetensors_layout(b_shard)
        t_header, t_data_start, _ = read_safetensors_layout(t_shard)
        if b_header != t_header or b_data_start != t_data_start:
            raise ValueError(f"Safetensors header/layout drifted between base and trial for {shard_name}")

        for ckpt_name, b_info in b_audit["tensors"].items():
            total_tensors_verified += 1
            t_info = t_audit["tensors"][ckpt_name]
            if ckpt_name not in shard_edits:
                if t_info != b_info:
                    raise ValueError(f"Untouched tensor drifted between base and trial: {shard_name}:{ckpt_name}")
                untouched_tensors_verified += 1
                continue

            e_entry = shard_edits[ckpt_name]
            dtype = b_info["dtype"]
            if dtype not in _EDITABLE_DTYPES or t_info["dtype"] != dtype:
                raise ValueError(f"Unsupported or mismatched dtype for edited tensor {ckpt_name}")
            if e_entry.get("dtype") is not None and e_entry.get("dtype") != dtype:
                raise ValueError(f"trial_manifest dtype mismatch for edited tensor {ckpt_name}")
            if b_info["shape"] != e_entry.get("shape") or t_info["shape"] != b_info["shape"]:
                raise ValueError(f"Shape mismatch for edited tensor {ckpt_name}")
            if len(b_info["shape"]) != 2:
                raise ValueError(f"Edited tensor must be 2D: {ckpt_name}")
            if b_info["sha256"] != e_entry.get("base_sha256") or t_info["sha256"] != e_entry.get("edited_sha256"):
                raise ValueError(f"Tensor SHA-256 mismatch against trial_manifest for {ckpt_name}")
            if b_info["sha256"] == t_info["sha256"]:
                raise ValueError(f"Edited tensor is a no-op: {ckpt_name}")

            rows, cols = b_info["shape"]
            raw_cols = e_entry.get("selected_columns")
            if not isinstance(raw_cols, list) or not raw_cols or any(type(c) is not int or not 0 <= c < cols for c in raw_cols):
                raise ValueError(f"Invalid selected_columns for {ckpt_name}")
            sorted_cols = sorted(set(raw_cols))
            if len(sorted_cols) != len(raw_cols):
                raise ValueError(f"Duplicate selected_columns for {ckpt_name}")

            elem_bytes = _DTYPE_ELEMENT_BYTES[dtype]
            base_raw = _read_tensor_bytes(b_shard, b_header, b_data_start, ckpt_name)
            trial_raw = _read_tensor_bytes(t_shard, t_header, t_data_start, ckpt_name)
            _verify_unselected_columns_identical(
                base_raw,
                trial_raw,
                rows=rows,
                cols=cols,
                elem_bytes=elem_bytes,
                selected_columns=sorted_cols,
                tensor_name=ckpt_name,
            )

            export_edited_entries.append(
                {
                    "shard": shard_name,
                    "checkpoint_name": ckpt_name,
                    "runtime_name": e_entry.get("runtime_name", ckpt_name),
                    "dtype": dtype,
                    "shape": [rows, cols],
                    "selected_columns": sorted_cols,
                    "base_sha256": b_info["sha256"],
                    "edited_sha256": t_info["sha256"],
                }
            )
            if emit_quantization_recipe:
                quant_tensor_audits.append(
                    _audit_raw_pair(
                        checkpoint_name=ckpt_name,
                        shard=shard_name,
                        dtype=dtype,
                        rows=rows,
                        cols=cols,
                        selected_columns=sorted_cols,
                        base_raw=base_raw,
                        edit_raw=trial_raw,
                        formats=DEFAULT_QUANT_FORMATS,
                        use_numpy=None,
                    )
                )
            if emit_functional_patch_spec:
                functional_target_entries.append(
                    _build_functional_entry_from_raw(
                        checkpoint_name=ckpt_name,
                        shard=shard_name,
                        dtype=dtype,
                        rows=rows,
                        cols=cols,
                        selected_columns=sorted_cols,
                        base_raw=base_raw,
                        edit_raw=trial_raw,
                        declared_alpha=float(conf["selected_alpha"]),
                    )
                )

            if patch_out_path is not None:
                slice_raw = _extract_columns_raw(
                    trial_raw,
                    rows=rows,
                    cols=cols,
                    elem_bytes=elem_bytes,
                    selected_columns=sorted_cols,
                )
                col_bytes = struct.pack(f"<{len(sorted_cols)}q", *sorted_cols)
                key_prefix = f"{shard_name}::{ckpt_name}"
                patch_slice_tensors[f"{key_prefix}::columns"] = ("I64", [len(sorted_cols)], col_bytes)
                patch_slice_tensors[f"{key_prefix}::values"] = (dtype, [rows, len(sorted_cols)], slice_raw)
                total_patch_payload_bytes += len(slice_raw)
                patch_tensor_entries.append(
                    {
                        "shard": shard_name,
                        "checkpoint_name": ckpt_name,
                        "runtime_name": e_entry.get("runtime_name", ckpt_name),
                        "dtype": dtype,
                        "shape": [rows, cols],
                        "selected_columns": sorted_cols,
                        "payload_bytes": len(slice_raw),
                        "base_sha256": b_info["sha256"],
                        "edited_sha256": t_info["sha256"],
                    }
                )

        export_shard_digests[shard_name] = {
            "base_file_sha256": b_audit["file_sha256"],
            "output_file_sha256": t_audit["file_sha256"],
            "tensor_count": len(b_audit["tensors"]),
            "edited_tensor_count": len(shard_edits),
        }
        patch_shard_digests[shard_name] = {
            "base_file_sha256": b_audit["file_sha256"],
            "expected_output_file_sha256": t_audit["file_sha256"],
        }

    # Build canonical WP08 export manifest body (used both for full export and as binding digest for WP09 patch).
    export_manifest: dict[str, Any] = {
        "schema": VALIDATED_EXPORT_SCHEMA,
        "claim_scope": "wp08_confirmed_repair_export",
        "repair_acceptance_validated": True,
        "candidate_id": conf["selected_candidate_id"],
        "alpha": float(conf["selected_alpha"]),
        "baseline_sha256": tm["baseline_sha256"],
        "proposal_sha256": conf["selected_proposal_sha256"],
        "trial_manifest_sha256": tm["manifest_sha256"],
        "selection_artifact_sha256": sel["artifact_sha256"],
        "confirmation_report_sha256": conf["report_sha256"],
        "confirmation_policy_sha256": conf["policy_sha256"],
        "development_run_sha256": conf["development_run_sha256"],
        "confirmation_run_sha256": conf["confirmation_run_sha256"],
        "clean_run_sha256": conf.get("clean_run_sha256"),
        "stored_delta_frobenius_norm": float(tm["stored_delta_frobenius_norm"]),
        "bitwise_changed_entries": int(tm["bitwise_changed_entries"]),
        "total_tensors_verified": total_tensors_verified,
        "untouched_tensors_verified": untouched_tensors_verified,
        "shards": export_shard_digests,
        "edited_tensors": export_edited_entries,
    }
    export_manifest["manifest_sha256"] = _digest_object(export_manifest)
    validate_validated_export_manifest(export_manifest)

    quant_recipe: dict[str, Any] | None = None
    if emit_quantization_recipe:
        quant_recipe = build_quantization_recipe_from_tensor_audits(
            quant_tensor_audits,
            formats=DEFAULT_QUANT_FORMATS,
            candidate_id=conf["selected_candidate_id"],
            alpha=float(conf["selected_alpha"]),
            source_schema=VALIDATED_EXPORT_SCHEMA,
            source_manifest_sha256=export_manifest["manifest_sha256"],
            base_model_repo=base_model_repo,
            base_model_revision=base_model_revision,
        )
        validate_quantization_recipe(quant_recipe)

    func_spec: dict[str, Any] | None = None
    if emit_functional_patch_spec:
        func_spec = build_functional_patch_spec(
            functional_target_entries,
            candidate_id=conf["selected_candidate_id"],
            alpha=float(conf["selected_alpha"]),
            source_schema=VALIDATED_EXPORT_SCHEMA,
            source_manifest_sha256=export_manifest["manifest_sha256"],
            confirmation_report_sha256=conf["report_sha256"],
            repair_acceptance_validated=True,
            base_model_repo=base_model_repo,
            base_model_revision=base_model_revision,
            base_model_license=base_model_license,
            patch_license=patch_license,
            attribution=attribution,
        )
        validate_functional_patch_spec(func_spec)

    result: dict[str, Any] = {
        "export_manifest": export_manifest,
        "output_dir": None,
        "patch_manifest": None,
        "patch_output_dir": None,
        "quantization_recipe": quant_recipe,
        "functional_patch_spec": func_spec,
    }

    # 3. Atomically stage & fresh-load verify full validated checkpoint directory (if requested).
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        staging = Path(tempfile.mkdtemp(prefix=f".{out_path.name}.", suffix=".wp08", dir=out_path.parent))
        try:
            skip_base_names = {"trial_manifest.json", manifest_filename}
            if emit_quantization_recipe:
                skip_base_names.add(quantization_recipe_filename)
            if emit_functional_patch_spec:
                skip_base_names.add(functional_patch_spec_filename)
            for entry in base_entries:
                if entry.is_file() and entry.suffix != ".safetensors" and entry.name not in skip_base_names:
                    shutil.copyfile(entry, staging / entry.name)
            for shard_name in sorted(base_shards):
                staged_shard = staging / shard_name
                shutil.copyfile(t_dir / shard_name, staged_shard)
                fresh = audit_safetensors_pure(staged_shard)
                if fresh != trial_audits[shard_name]:
                    raise ValueError(f"Fresh-load verification failed for exported shard {shard_name}")
            # Confirm immutable base shards were untouched.
            for shard_name, b_shard in sorted(base_shards.items()):
                if audit_safetensors_pure(b_shard)["file_sha256"] != base_audits[shard_name]["file_sha256"]:
                    raise ValueError(f"Immutable base shard modified during export: {shard_name}")
            staged_manifest_path = staging / manifest_filename
            staged_manifest_path.write_text(
                json.dumps(export_manifest, indent=2, sort_keys=True, allow_nan=False) + "\n",
                encoding="utf-8",
            )
            validate_validated_export_manifest(_load_json_strict(staged_manifest_path))
            if quant_recipe is not None:
                staged_recipe_path = staging / quantization_recipe_filename
                staged_recipe_path.write_text(
                    json.dumps(quant_recipe, indent=2, sort_keys=True, allow_nan=False) + "\n",
                    encoding="utf-8",
                )
                validate_quantization_recipe(_load_json_strict(staged_recipe_path))
            if func_spec is not None:
                staged_spec_path = staging / functional_patch_spec_filename
                staged_spec_path.write_text(
                    json.dumps(func_spec, indent=2, sort_keys=True, allow_nan=False) + "\n",
                    encoding="utf-8",
                )
                validate_functional_patch_spec(_load_json_strict(staged_spec_path))
            _promote_directory(staging, out_path)
            result["output_dir"] = str(out_path)
        finally:
            if staging.exists():
                shutil.rmtree(staging, ignore_errors=True)

    # 4. Atomically stage & fresh-load verify compact WP09 exact patch directory (if requested).
    if patch_out_path is not None:
        patch_out_path.parent.mkdir(parents=True, exist_ok=True)
        p_staging = Path(tempfile.mkdtemp(prefix=f".{patch_out_path.name}.", suffix=".wp09", dir=patch_out_path.parent))
        try:
            staged_slices = p_staging / patch_slices_filename
            slices_audit = write_safetensors_pure(
                staged_slices,
                patch_slice_tensors,
                metadata={"schema": VALIDATED_PATCH_SCHEMA},
            )
            # Fresh-load check every slice tensor hash matches exact extracted bytes.
            for t_name, (_dt, _sh, expected_raw) in patch_slice_tensors.items():
                if slices_audit["tensors"][t_name]["sha256"] != hashlib.sha256(expected_raw).hexdigest():
                    raise ValueError(f"Fresh-load slice hash mismatch for {t_name}")

            patch_manifest: dict[str, Any] = {
                "schema": VALIDATED_PATCH_SCHEMA,
                "claim_scope": "wp09_validated_exact_patch_distribution",
                "repair_acceptance_validated": True,
                "candidate_id": conf["selected_candidate_id"],
                "alpha": float(conf["selected_alpha"]),
                "base_model_repo": base_model_repo,
                "base_model_revision": base_model_revision,
                "base_model_license": base_model_license,
                "patch_license": patch_license,
                "attribution": attribution,
                "baseline_sha256": tm["baseline_sha256"],
                "proposal_sha256": conf["selected_proposal_sha256"],
                "selection_artifact_sha256": sel["artifact_sha256"],
                "confirmation_report_sha256": conf["report_sha256"],
                "export_manifest_sha256": export_manifest["manifest_sha256"],
                "slices_filename": patch_slices_filename,
                "slices_file_sha256": slices_audit["file_sha256"],
                "payload_bytes": total_patch_payload_bytes,
                "shards": patch_shard_digests,
                "tensors": patch_tensor_entries,
            }
            patch_manifest["manifest_sha256"] = _digest_object(patch_manifest)
            staged_p_manifest = p_staging / patch_manifest_filename
            staged_p_manifest.write_text(
                json.dumps(patch_manifest, indent=2, sort_keys=True, allow_nan=False) + "\n",
                encoding="utf-8",
            )
            validate_validated_patch_manifest(_load_json_strict(staged_p_manifest))
            if quant_recipe is not None:
                staged_p_recipe = p_staging / quantization_recipe_filename
                staged_p_recipe.write_text(
                    json.dumps(quant_recipe, indent=2, sort_keys=True, allow_nan=False) + "\n",
                    encoding="utf-8",
                )
                validate_quantization_recipe(_load_json_strict(staged_p_recipe))
            if func_spec is not None:
                staged_p_spec = p_staging / functional_patch_spec_filename
                staged_p_spec.write_text(
                    json.dumps(func_spec, indent=2, sort_keys=True, allow_nan=False) + "\n",
                    encoding="utf-8",
                )
                validate_functional_patch_spec(_load_json_strict(staged_p_spec))
            _promote_directory(p_staging, patch_out_path)
            result["patch_manifest"] = patch_manifest
            result["patch_output_dir"] = str(patch_out_path)
        finally:
            if p_staging.exists():
                shutil.rmtree(p_staging, ignore_errors=True)

    return result


def apply_validated_patch(
    *,
    base_model_dir: str | Path,
    patch_dir: str | Path,
    output_dir: str | Path,
    patch_manifest_filename: str = "validated_patch_manifest.json",
    expected_patch_manifest_file_sha256: str | None = None,
) -> dict[str, Any]:
    """Reconstruct a bit-exact validated checkpoint directory from an immutable base + WP09 patch."""
    _validate_plain_filename(patch_manifest_filename, "patch_manifest_filename")
    base_dir = Path(base_model_dir)
    p_dir = Path(patch_dir)
    out_dir = Path(output_dir)

    if base_dir.is_symlink() or not base_dir.is_dir():
        raise ValueError(f"base_model_dir must be a real non-symlink directory: {base_dir}")
    if p_dir.is_symlink() or not p_dir.is_dir():
        raise ValueError(f"patch_dir must be a real non-symlink directory: {p_dir}")
    if out_dir.exists() or out_dir.is_symlink():
        raise FileExistsError(f"output_dir already exists; refusing overwrite: {out_dir}")
    if out_dir.resolve() == base_dir.resolve() or out_dir.resolve() == p_dir.resolve():
        raise FileExistsError("output_dir cannot collide with base_model_dir or patch_dir")

    p_manifest = _load_json_strict(
        p_dir / patch_manifest_filename,
        expected_file_sha256=expected_patch_manifest_file_sha256,
    )
    validate_validated_patch_manifest(p_manifest)

    slices_path = p_dir / p_manifest["slices_filename"]
    slices_audit = audit_safetensors_pure(slices_path)
    if slices_audit["file_sha256"] != p_manifest["slices_file_sha256"]:
        raise ValueError("Patch slices file SHA-256 mismatch")
    s_header, s_data_start, _ = read_safetensors_layout(slices_path)

    base_entries = sorted(base_dir.iterdir(), key=lambda p: p.name)
    for entry in base_entries:
        if entry.is_symlink():
            raise ValueError(f"base_model_dir must not contain symlinks: {entry}")
    base_shards = {p.name: p for p in base_entries if p.is_file() and p.suffix == ".safetensors"}
    declared_shards: dict[str, dict[str, str]] = p_manifest["shards"]
    if set(base_shards) != set(declared_shards):
        raise ValueError("Wrong base checkpoint: shard filename set does not match patch manifest")

    base_audits: dict[str, dict[str, Any]] = {}
    all_already_applied = True
    for shard_name in sorted(base_shards):
        b_audit = audit_safetensors_pure(base_shards[shard_name])
        base_audits[shard_name] = b_audit
        if b_audit["file_sha256"] != declared_shards[shard_name]["expected_output_file_sha256"]:
            all_already_applied = False
    if all_already_applied:
        raise ValueError("Patch already applied to base_model_dir; refusing repeat application")

    for shard_name, b_audit in sorted(base_audits.items()):
        if b_audit["file_sha256"] != declared_shards[shard_name]["base_file_sha256"]:
            raise ValueError(f"Wrong base checkpoint: SHA-256 mismatch for shard {shard_name}")

    edits_by_shard: dict[str, list[dict[str, Any]]] = {}
    for t_entry in p_manifest["tensors"]:
        edits_by_shard.setdefault(t_entry["shard"], []).append(t_entry)

    out_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{out_dir.name}.", suffix=".apply", dir=out_dir.parent))
    try:
        for entry in base_entries:
            if entry.is_file() and entry.suffix != ".safetensors" and entry.name != "trial_manifest.json":
                shutil.copyfile(entry, staging / entry.name)

        verified_shards: dict[str, dict[str, str]] = {}
        for shard_name in sorted(base_shards):
            b_shard = base_shards[shard_name]
            staged_shard = staging / shard_name
            shutil.copyfile(b_shard, staged_shard)
            shard_edits = edits_by_shard.get(shard_name, [])
            if shard_edits:
                b_header, b_data_start, _ = read_safetensors_layout(staged_shard)
                with staged_shard.open("r+b") as dest:
                    for t_entry in shard_edits:
                        ckpt_name = t_entry["checkpoint_name"]
                        dtype = t_entry["dtype"]
                        rows, cols = t_entry["shape"]
                        expected_cols = t_entry["selected_columns"]
                        elem_bytes = _DTYPE_ELEMENT_BYTES[dtype]

                        key_prefix = f"{shard_name}::{ckpt_name}"
                        col_key = f"{key_prefix}::columns"
                        val_key = f"{key_prefix}::values"
                        if col_key not in s_header or val_key not in s_header:
                            raise ValueError(f"Patch slices missing tensor keys for {key_prefix}")
                        col_raw = _read_tensor_bytes(slices_path, s_header, s_data_start, col_key)
                        decoded_cols = list(struct.unpack(f"<{len(col_raw) // 8}q", col_raw))
                        if decoded_cols != expected_cols:
                            raise ValueError(f"Patch column indices mismatch manifest for {ckpt_name}")
                        val_info = s_header[val_key]
                        if val_info["dtype"] != dtype or val_info["shape"] != [rows, len(expected_cols)]:
                            raise ValueError(f"Patch value slice metadata mismatch for {ckpt_name}")
                        slice_raw = _read_tensor_bytes(slices_path, s_header, s_data_start, val_key)

                        base_raw = _read_tensor_bytes(b_shard, b_header, b_data_start, ckpt_name)
                        if hashlib.sha256(base_raw).hexdigest() != t_entry["base_sha256"]:
                            raise ValueError(f"Base tensor digest mismatch for {ckpt_name}")
                        patched_raw = _apply_columns_raw(
                            base_raw,
                            slice_raw,
                            rows=rows,
                            cols=cols,
                            elem_bytes=elem_bytes,
                            selected_columns=expected_cols,
                        )
                        if hashlib.sha256(patched_raw).hexdigest() != t_entry["edited_sha256"]:
                            raise ValueError(f"Reconstructed tensor digest mismatch for {ckpt_name}")
                        begin, end = b_header[ckpt_name]["data_offsets"]
                        if end - begin != len(patched_raw):
                            raise ValueError(f"Safetensors byte span mismatch for {ckpt_name}")
                        dest.seek(b_data_start + begin)
                        dest.write(patched_raw)
                    dest.flush()
                    os.fsync(dest.fileno())

            fresh = audit_safetensors_pure(staged_shard)
            expected_out_sha = declared_shards[shard_name]["expected_output_file_sha256"]
            if fresh["file_sha256"] != expected_out_sha:
                raise ValueError(
                    f"Fresh-load reconstructed shard SHA-256 mismatch for {shard_name}: "
                    f"got {fresh['file_sha256']}, expected {expected_out_sha}"
                )
            verified_shards[shard_name] = {
                "base_file_sha256": base_audits[shard_name]["file_sha256"],
                "output_file_sha256": fresh["file_sha256"],
            }

        # Verify immutable base shards remained byte-for-byte untouched.
        for shard_name, b_shard in sorted(base_shards.items()):
            if audit_safetensors_pure(b_shard)["file_sha256"] != base_audits[shard_name]["file_sha256"]:
                raise ValueError(f"Immutable base shard modified during patch application: {shard_name}")

        apply_receipt = {
            "schema": "llm-loop-fix/validated-patch-apply-receipt/1",
            "repair_acceptance_validated": True,
            "patch_manifest_sha256": p_manifest["manifest_sha256"],
            "confirmation_report_sha256": p_manifest["confirmation_report_sha256"],
            "export_manifest_sha256": p_manifest["export_manifest_sha256"],
            "proposal_sha256": p_manifest["proposal_sha256"],
            "candidate_id": p_manifest["candidate_id"],
            "shards": verified_shards,
        }
        apply_receipt["receipt_sha256"] = _digest_object(apply_receipt)
        (staging / "validated_patch_apply_receipt.json").write_text(
            json.dumps(apply_receipt, indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        companion_recipe = p_dir / "quantization_recipe.json"
        if companion_recipe.is_file() and not companion_recipe.is_symlink():
            from .quant_audit import validate_quantization_recipe as _validate_qr

            parsed_recipe = _validate_qr(_load_json_strict(companion_recipe))
            (staging / "quantization_recipe.json").write_text(
                json.dumps(parsed_recipe, indent=2, sort_keys=True, allow_nan=False) + "\n",
                encoding="utf-8",
            )
        companion_spec = p_dir / "functional_patch_spec.json"
        if companion_spec.is_file() and not companion_spec.is_symlink():
            from .quant_patch import validate_functional_patch_spec as _validate_fps

            parsed_spec = _validate_fps(_load_json_strict(companion_spec))
            (staging / "functional_patch_spec.json").write_text(
                json.dumps(parsed_spec, indent=2, sort_keys=True, allow_nan=False) + "\n",
                encoding="utf-8",
            )
        _promote_directory(staging, out_dir)
        return apply_receipt
    finally:
        if staging.exists():
            shutil.rmtree(staging, ignore_errors=True)
