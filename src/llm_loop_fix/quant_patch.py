"""WP13 Slice 2: Portable functional patch specs and surgical GGUF / HF quant patchers.

Extends WP09's exact BF16 byte-slice patch with a portable functional intervention
representation (``functional_patch_spec.json``) storing the unit edit direction ``u``,
``selected_columns``, effective ``alpha``, and HF/GGUF target tensor names, enabling
surgical post-hoc patching of *already-quantized* models without re-quantizing the whole
checkpoint:

- **GGUF v2/v3 surgical patcher** (``apply_functional_patch_to_gguf``): parses any standard
  GGUF file, copies 99.5%+ of untouched tensors byte-for-byte (including arbitrary IQ/K/ternary
  quants like ``IQ3_XXS``, ``IQ4_XS``, ``TQ1_0``), dequantizes ONLY the 2-4 edited tensors
  (exact GGML decoders for ``F32``, ``F16``, ``BF16``, ``Q8_0``, ``Q4_0``, ``Q4_1``,
  ``Q4_K``, ``Q6_K``), applies ``W[:, j] <- W[:, j] - alpha * u * (u^T W[:, j])`` in FP32,
  and automatically promotes sub-8-bit edited tensors to ``Q8_0`` (or ``BF16``/``F16``/``F32``)
  so the surgical edit does not collapse under 4-bit block rounding.
- **HF safetensors surgical patcher** (``apply_functional_patch_to_safetensors``): applies a
  portable functional patch directly to ``BF16``/``F16``/``F32`` or block-scaled ``F8_E4M3``
  HuggingFace checkpoints, optionally promoting edited ``F8_E4M3`` tensors to ``BF16`` and
  updating ``config.json`` ``quantization_config`` ignore lists while preserving all untouched
  tensors (including MTP/vision weights) byte-for-byte.

Scope boundary: applying a functional patch to a quantized checkpoint produces an
``unvalidated_quantized_patch_artifact`` until it passes empirical Gate G2 confirmation
(WP13 Slice 3).
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import stat
import struct
import tempfile
from typing import Any, BinaryIO, Mapping, Sequence

from .export import (
    TRIAL_CHECKPOINT_SCHEMA,
    VALIDATED_EXPORT_SCHEMA,
    VALIDATED_PATCH_SCHEMA,
    _DTYPE_ELEMENT_BYTES,
    _EDITABLE_DTYPES,
    _apply_columns_raw,
    _digest_object,
    _load_json_strict,
    _promote_directory,
    _read_tensor_bytes,
    _validate_sha256,
    audit_safetensors_pure,
    read_safetensors_layout,
    validate_validated_export_manifest,
    validate_validated_patch_manifest,
    write_safetensors_pure,
)
from .quant_audit import (
    _FP8_E4M3FN_MAX,
    _decode_raw_tensor_f32_py,
    _infer_direction_u_py,
    _quantize_fp8_nearest_scalar,
    _write_json_atomic,
    hf_tensor_to_gguf_name,
)

FUNCTIONAL_PATCH_SPEC_SCHEMA = "llm-loop-fix/functional-patch-spec/1"
FUNCTIONAL_PATCH_SPEC_FILENAME = "functional_patch_spec.json"
GGUF_PATCH_RECEIPT_SCHEMA = "llm-loop-fix/gguf-patch-apply-receipt/1"
HF_QUANT_PATCH_RECEIPT_SCHEMA = "llm-loop-fix/hf-quant-patch-apply-receipt/1"
QUANT_PATCH_CLAIM_SCOPE = "unvalidated_quantized_patch_pending_gate_g2"

GGUF_MAGIC = b"GGUF"
GGUF_SUPPORTED_VERSIONS = frozenset((2, 3))
GGUF_DEFAULT_ALIGNMENT = 32
_GGUF_MAX_HEADER_STRINGS = 1_000_000
_GGUF_COPY_CHUNK_BYTES = 4 * 1024 * 1024

# GGUF metadata value type enum (gguf.h)
GGUF_TYPE_UINT8 = 0
GGUF_TYPE_INT8 = 1
GGUF_TYPE_UINT16 = 2
GGUF_TYPE_INT16 = 3
GGUF_TYPE_UINT32 = 4
GGUF_TYPE_INT32 = 5
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_BOOL = 7
GGUF_TYPE_STRING = 8
GGUF_TYPE_ARRAY = 9
GGUF_TYPE_UINT64 = 10
GGUF_TYPE_INT64 = 11
GGUF_TYPE_FLOAT64 = 12

_GGUF_SCALAR_FORMATS: dict[int, str] = {
    GGUF_TYPE_UINT8: "<B",
    GGUF_TYPE_INT8: "<b",
    GGUF_TYPE_UINT16: "<H",
    GGUF_TYPE_INT16: "<h",
    GGUF_TYPE_UINT32: "<I",
    GGUF_TYPE_INT32: "<i",
    GGUF_TYPE_FLOAT32: "<f",
    GGUF_TYPE_BOOL: "<?",
    GGUF_TYPE_UINT64: "<Q",
    GGUF_TYPE_INT64: "<q",
    GGUF_TYPE_FLOAT64: "<d",
}

# Official GGML tensor types: type_id -> (name, block_size, type_size_bytes)
GGML_TYPE_INFO: dict[int, tuple[str, int, int]] = {
    0: ("F32", 1, 4),
    1: ("F16", 1, 2),
    2: ("Q4_0", 32, 18),
    3: ("Q4_1", 32, 20),
    6: ("Q5_0", 32, 22),
    7: ("Q5_1", 32, 24),
    8: ("Q8_0", 32, 34),
    9: ("Q8_1", 32, 36),
    10: ("Q2_K", 256, 84),
    11: ("Q3_K", 256, 110),
    12: ("Q4_K", 256, 144),
    13: ("Q5_K", 256, 176),
    14: ("Q6_K", 256, 210),
    15: ("Q8_K", 256, 292),
    16: ("IQ2_XXS", 256, 66),
    17: ("IQ2_XS", 256, 74),
    18: ("IQ3_XXS", 256, 98),
    19: ("IQ1_S", 256, 50),
    20: ("IQ4_NL", 32, 18),
    21: ("IQ3_S", 256, 110),
    22: ("IQ2_S", 256, 82),
    23: ("IQ4_XS", 256, 136),
    24: ("I8", 1, 1),
    25: ("I16", 1, 2),
    26: ("I32", 1, 4),
    27: ("I64", 1, 8),
    28: ("F64", 1, 8),
    29: ("IQ1_M", 256, 56),
    30: ("BF16", 1, 2),
    34: ("TQ1_0", 256, 54),
    35: ("TQ2_0", 256, 66),
    39: ("MXFP4", 32, 17),
}
GGML_NAME_TO_TYPE: dict[str, int] = {name: tid for tid, (name, _, _) in GGML_TYPE_INFO.items()}
SUPPORTED_GGUF_DEQUANT_TYPES: frozenset[str] = frozenset(
    ("F32", "F16", "BF16", "Q8_0", "Q4_0", "Q4_1", "Q4_K", "Q6_K")
)
SUPPORTED_GGUF_PROMOTE_MODES: frozenset[str] = frozenset(
    ("auto_q8_0", "Q8_0", "BF16", "F16", "F32")
)
_HIGH_PRECISION_GGML_TYPES: frozenset[str] = frozenset(("Q8_0", "F16", "BF16", "F32"))


def _f32_round(val: float) -> float:
    return float(struct.unpack("<f", struct.pack("<f", float(val)))[0])


def _f32_to_bf16_u16(val: float) -> int:
    bits = struct.unpack("<I", struct.pack("<f", float(val)))[0]
    lsb = (bits >> 16) & 1
    return ((bits + 0x7FFF + lsb) >> 16) & 0xFFFF


def _bf16_u16_to_f32(u16: int) -> float:
    return float(struct.unpack("<f", struct.pack("<I", (u16 & 0xFFFF) << 16))[0])


def _f32_to_f16_bytes(val: float) -> bytes:
    clamped = max(-65504.0, min(65504.0, float(val)))
    return struct.pack("<e", clamped)


def _decode_fp8_e4m3fn_byte(b: int) -> float:
    sign = -1.0 if (b & 0x80) else 1.0
    exp = (b >> 3) & 0x0F
    mant = b & 0x07
    if exp == 15 and mant == 7:
        raise ValueError("Encountered NaN byte (0x7F/0xFF) in F8_E4M3 weight tensor")
    if exp == 0:
        mag = (mant / 8.0) * (2.0**-6)
    else:
        mag = (1.0 + mant / 8.0) * (2.0 ** (exp - 7))
    return sign * mag


def _build_fp8_e4m3fn_encode_table() -> dict[float, int]:
    table: dict[float, int] = {}
    for exp in range(16):
        max_mant = 7 if exp == 15 else 8
        for mant in range(max_mant):
            if exp == 0:
                mag = (mant / 8.0) * (2.0**-6)
            else:
                mag = (1.0 + mant / 8.0) * (2.0 ** (exp - 7))
            code = (exp << 3) | mant
            table[float(mag)] = code
    return table


_FP8_POS_TO_BYTE: dict[float, int] = _build_fp8_e4m3fn_encode_table()


def _encode_fp8_e4m3fn_scalar(val: float) -> int:
    sign_bit = 0x80 if val < 0.0 else 0x00
    nearest_mag = _quantize_fp8_nearest_scalar(abs(val))
    code = _FP8_POS_TO_BYTE[nearest_mag]
    if code == 0:
        return 0
    return sign_bit | code


def _direction_u_sha256(direction_u: Sequence[float]) -> str:
    raw = struct.pack(f"<{len(direction_u)}f", *(float(x) for x in direction_u))
    return hashlib.sha256(raw).hexdigest()


# ---------------------------------------------------------------------------
# 1. Portable Functional Patch Spec (llm-loop-fix/functional-patch-spec/1)
# ---------------------------------------------------------------------------


def _build_functional_entry_from_raw(
    *,
    checkpoint_name: str,
    shard: str | None,
    dtype: str,
    rows: int,
    cols: int,
    selected_columns: Sequence[int],
    base_raw: bytes,
    edit_raw: bytes,
    declared_alpha: float | None = None,
) -> dict[str, Any]:
    wb = _decode_raw_tensor_f32_py(base_raw, dtype, rows, cols)
    we = _decode_raw_tensor_f32_py(edit_raw, dtype, rows, cols)
    sorted_cols = sorted(set(int(c) for c in selected_columns))
    if not sorted_cols or any(not (0 <= c < cols) for c in sorted_cols):
        raise ValueError(f"Invalid selected_columns for {checkpoint_name}")

    delta = [[we[r][c] - wb[r][c] for c in range(cols)] for r in range(rows)]
    u_raw = _infer_direction_u_py(delta, sorted_cols)
    u_f32 = [_f32_round(x) for x in u_raw]
    u_norm = math.sqrt(sum(x * x for x in u_f32))
    if u_norm <= 0.0:
        raise ValueError(f"Cannot extract non-zero edit direction u for {checkpoint_name}")
    u = [_f32_round(x / u_norm) for x in u_f32]

    # Measure rank-1 fit & infer effective alpha from W_base and ΔW on selected columns:
    # ΔW[:, j] ≈ -alpha * (u^T W_base[:, j]) * u
    delta_sel_norm_sq = 0.0
    rank1_norm_sq = 0.0
    num = 0.0
    den = 0.0
    for c in sorted_cols:
        base_proj = sum(u[r] * wb[r][c] for r in range(rows))
        delta_proj = sum(u[r] * delta[r][c] for r in range(rows))
        col_norm_sq = sum(delta[r][c] * delta[r][c] for r in range(rows))
        delta_sel_norm_sq += col_norm_sq
        rank1_norm_sq += delta_proj * delta_proj
        num += base_proj * delta_proj
        den += base_proj * base_proj

    rank1_fit = (rank1_norm_sq / delta_sel_norm_sq) if delta_sel_norm_sq > 0.0 else 0.0
    inferred_alpha = (-num / den) if den > 1e-24 else (float(declared_alpha) if declared_alpha is not None else 0.0)
    effective_alpha = float(declared_alpha) if declared_alpha is not None else float(inferred_alpha)

    mapping = hf_tensor_to_gguf_name(checkpoint_name)
    return {
        "checkpoint_name": checkpoint_name,
        "hf_module_name": mapping["hf_module_name"],
        "gguf_name": mapping["gguf_name"],
        "gguf_regex": mapping["gguf_regex"],
        "family": mapping["family"],
        "shard": shard,
        "source_dtype": dtype,
        "shape": [rows, cols],
        "selected_columns": sorted_cols,
        "alpha": round(float(effective_alpha), 8),
        "inferred_alpha": round(float(inferred_alpha), 8),
        "rank1_explained_variance": round(float(min(1.0, max(0.0, rank1_fit))), 6),
        "source_delta_frobenius_norm": round(float(math.sqrt(delta_sel_norm_sq)), 6),
        "direction_u_dtype": "F32",
        "direction_u_sha256": _direction_u_sha256(u),
        "direction_u": u,
    }


def build_functional_patch_spec(
    targets: Sequence[Mapping[str, Any]],
    *,
    candidate_id: str | None = None,
    alpha: float | None = None,
    source_schema: str | None = None,
    source_manifest_sha256: str | None = None,
    confirmation_report_sha256: str | None = None,
    repair_acceptance_validated: bool = False,
    base_model_repo: str | None = None,
    base_model_revision: str | None = None,
    base_model_license: str | None = None,
    patch_license: str = "MIT",
    attribution: str = "llm-loop-fix portable functional weight-space patch",
) -> dict[str, Any]:
    """Build a canonical, SHA-256-verified ``functional_patch_spec.json`` payload."""
    if not targets:
        raise ValueError("targets must be nonempty")
    normalized_targets: list[dict[str, Any]] = []
    seen_names: set[str] = set()
    for t in targets:
        ckpt_name = t["checkpoint_name"]
        if ckpt_name in seen_names:
            raise ValueError(f"Duplicate target checkpoint_name: {ckpt_name}")
        seen_names.add(ckpt_name)
        rows, cols = [int(x) for x in t["shape"]]
        if rows <= 0 or cols <= 0:
            raise ValueError(f"Invalid shape for {ckpt_name}: {[rows, cols]}")
        u = [_f32_round(x) for x in t["direction_u"]]
        if len(u) != rows:
            raise ValueError(f"direction_u length {len(u)} != rows {rows} for {ckpt_name}")
        u_norm = math.sqrt(sum(x * x for x in u))
        if not (0.99 <= u_norm <= 1.01):
            raise ValueError(f"direction_u must be unit-normalized for {ckpt_name}, got norm {u_norm}")
        sel_cols = sorted(set(int(c) for c in t["selected_columns"]))
        if not sel_cols or any(not (0 <= c < cols) for c in sel_cols):
            raise ValueError(f"Invalid selected_columns for {ckpt_name}")
        t_alpha = float(t["alpha"])
        if not math.isfinite(t_alpha) or t_alpha <= 0.0:
            raise ValueError(f"alpha must be positive finite for {ckpt_name}")
        mapping = hf_tensor_to_gguf_name(ckpt_name)
        normalized_targets.append(
            {
                "checkpoint_name": ckpt_name,
                "hf_module_name": t.get("hf_module_name", mapping["hf_module_name"]),
                "gguf_name": t.get("gguf_name", mapping["gguf_name"]),
                "gguf_regex": t.get("gguf_regex", mapping["gguf_regex"]),
                "family": t.get("family", mapping["family"]),
                "shard": t.get("shard"),
                "source_dtype": t.get("source_dtype", "BF16"),
                "shape": [rows, cols],
                "selected_columns": sel_cols,
                "alpha": round(t_alpha, 8),
                "inferred_alpha": round(float(t.get("inferred_alpha", t_alpha)), 8),
                "rank1_explained_variance": round(float(t.get("rank1_explained_variance", 1.0)), 6),
                "source_delta_frobenius_norm": round(float(t.get("source_delta_frobenius_norm", 0.0)), 6),
                "direction_u_dtype": "F32",
                "direction_u_sha256": _direction_u_sha256(u),
                "direction_u": u,
            }
        )

    spec: dict[str, Any] = {
        "schema": FUNCTIONAL_PATCH_SPEC_SCHEMA,
        "claim_scope": (
            "wp13_portable_functional_patch_from_confirmed_bf16"
            if repair_acceptance_validated
            else "wp13_portable_functional_patch_unvalidated"
        ),
        "source_bf16_repair_validated": bool(repair_acceptance_validated),
        "empirical_quant_gate_g2_passed": False,
        "candidate_id": candidate_id,
        "alpha": float(alpha) if alpha is not None else float(normalized_targets[0]["alpha"]),
        "source_schema": source_schema,
        "source_manifest_sha256": source_manifest_sha256,
        "confirmation_report_sha256": confirmation_report_sha256,
        "base_model_repo": base_model_repo,
        "base_model_revision": base_model_revision,
        "base_model_license": base_model_license,
        "patch_license": patch_license,
        "attribution": attribution,
        "edit_operator": "rank1_orthogonal_projection_selected_columns",
        "recommended_gguf_promote_dtype": "Q8_0",
        "target_count": len(normalized_targets),
        "targets": normalized_targets,
    }
    spec["spec_sha256"] = _digest_object(spec)
    return spec


def validate_functional_patch_spec(
    spec: Mapping[str, Any],
    *,
    expected_spec_sha256: str | None = None,
) -> dict[str, Any]:
    """Fail-closed validation of ``functional_patch_spec.json`` structure and digests."""
    if not isinstance(spec, Mapping):
        raise ValueError("Functional patch spec must be a JSON object")
    if spec.get("schema") != FUNCTIONAL_PATCH_SPEC_SCHEMA:
        raise ValueError(f"Unsupported functional patch spec schema: {spec.get('schema')!r}")
    if spec.get("edit_operator") != "rank1_orthogonal_projection_selected_columns":
        raise ValueError(f"Unsupported edit_operator: {spec.get('edit_operator')!r}")
    if spec.get("empirical_quant_gate_g2_passed") is not False:
        raise ValueError("Functional patch spec must keep empirical_quant_gate_g2_passed=False")

    digest = _validate_sha256(spec.get("spec_sha256"), "spec_sha256")
    body = {k: v for k, v in spec.items() if k != "spec_sha256"}
    computed = _digest_object(body)
    if computed != digest:
        raise ValueError(f"spec_sha256 integrity mismatch: expected {computed}, got {digest}")
    if expected_spec_sha256 is not None:
        exp = _validate_sha256(expected_spec_sha256, "expected_spec_sha256")
        if digest != exp:
            raise ValueError(f"spec_sha256 {digest} does not match expected {exp}")

    targets = spec.get("targets")
    if not isinstance(targets, list) or not targets:
        raise ValueError("Functional patch spec must include nonempty targets")
    if spec.get("target_count") != len(targets):
        raise ValueError("target_count does not match len(targets)")

    for t in targets:
        if not isinstance(t, Mapping):
            raise ValueError("Target entry must be an object")
        shape = t.get("shape")
        if not isinstance(shape, list) or len(shape) != 2 or any(type(x) is not int or x <= 0 for x in shape):
            raise ValueError(f"Invalid target shape: {shape!r}")
        rows, cols = shape
        sel_cols = t.get("selected_columns")
        if not isinstance(sel_cols, list) or not sel_cols or any(type(c) is not int or not (0 <= c < cols) for c in sel_cols):
            raise ValueError(f"Invalid selected_columns for {t.get('checkpoint_name')!r}")
        if len(set(sel_cols)) != len(sel_cols):
            raise ValueError(f"Duplicate selected_columns for {t.get('checkpoint_name')!r}")
        u = t.get("direction_u")
        if not isinstance(u, list) or len(u) != rows or any(isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(float(x)) for x in u):
            raise ValueError(f"Invalid direction_u vector for {t.get('checkpoint_name')!r}")
        u_norm = math.sqrt(sum(float(x) * float(x) for x in u))
        if not (0.99 <= u_norm <= 1.01):
            raise ValueError(f"direction_u must be unit-normalized for {t.get('checkpoint_name')!r}")
        u_sha = _validate_sha256(t.get("direction_u_sha256"), "direction_u_sha256")
        if _direction_u_sha256(u) != u_sha:
            raise ValueError(f"direction_u_sha256 mismatch for {t.get('checkpoint_name')!r}")
        alpha = t.get("alpha")
        if isinstance(alpha, bool) or not isinstance(alpha, (int, float)) or not math.isfinite(float(alpha)) or float(alpha) <= 0.0:
            raise ValueError(f"Invalid alpha for {t.get('checkpoint_name')!r}")

    return dict(spec)


def extract_functional_patch_spec(
    *,
    base_model_dir: str | Path,
    edited_model_dir: str | Path | None = None,
    patch_dir: str | Path | None = None,
    manifest_path: str | Path | None = None,
    output_json: str | Path | None = None,
) -> dict[str, Any]:
    """Extract a portable ``functional_patch_spec.json`` from an edited checkpoint or WP09 patch."""
    if (edited_model_dir is None) == (patch_dir is None):
        raise ValueError("Provide exactly one of edited_model_dir or patch_dir")
    base_dir = Path(base_model_dir)
    if base_dir.is_symlink() or not base_dir.is_dir():
        raise ValueError(f"base_model_dir must be a real non-symlink directory: {base_dir}")

    entries: list[dict[str, Any]] = []
    candidate_id: str | None = None
    alpha: float | None = None
    source_schema: str | None = None
    source_manifest_sha256: str | None = None
    confirmation_report_sha256: str | None = None
    repair_validated = False
    base_repo: str | None = None
    base_rev: str | None = None
    base_lic: str | None = None

    if patch_dir is not None:
        p_dir = Path(patch_dir)
        if p_dir.is_symlink() or not p_dir.is_dir():
            raise ValueError(f"patch_dir must be a real non-symlink directory: {p_dir}")
        p_manifest_path = Path(manifest_path) if manifest_path is not None else (p_dir / "validated_patch_manifest.json")
        pm = _load_json_strict(p_manifest_path)
        validate_validated_patch_manifest(pm)

        slices_path = p_dir / pm["slices_filename"]
        if audit_safetensors_pure(slices_path)["file_sha256"] != pm["slices_file_sha256"]:
            raise ValueError("Patch slices SHA-256 mismatch")
        s_header, s_data_start, _ = read_safetensors_layout(slices_path)

        candidate_id = pm["candidate_id"]
        alpha = float(pm["alpha"])
        source_schema = VALIDATED_PATCH_SCHEMA
        source_manifest_sha256 = pm["manifest_sha256"]
        confirmation_report_sha256 = pm["confirmation_report_sha256"]
        repair_validated = bool(pm["repair_acceptance_validated"])
        base_repo = pm.get("base_model_repo")
        base_rev = pm.get("base_model_revision")
        base_lic = pm.get("base_model_license")

        base_layouts: dict[str, tuple[dict[str, Any], int]] = {}
        for t_entry in pm["tensors"]:
            shard_name = t_entry["shard"]
            ckpt_name = t_entry["checkpoint_name"]
            dtype = t_entry["dtype"]
            rows, cols = t_entry["shape"]
            sel_cols = t_entry["selected_columns"]
            elem_bytes = _DTYPE_ELEMENT_BYTES[dtype]

            b_shard = base_dir / shard_name
            if shard_name not in base_layouts:
                b_header, b_data_start, _ = read_safetensors_layout(b_shard)
                base_layouts[shard_name] = (b_header, b_data_start)
            b_header, b_data_start = base_layouts[shard_name]

            base_raw = _read_tensor_bytes(b_shard, b_header, b_data_start, ckpt_name)
            if hashlib.sha256(base_raw).hexdigest() != t_entry["base_sha256"]:
                raise ValueError(f"Base tensor SHA-256 mismatch for {ckpt_name}")
            val_key = f"{shard_name}::{ckpt_name}::values"
            slice_raw = _read_tensor_bytes(slices_path, s_header, s_data_start, val_key)
            edit_raw = _apply_columns_raw(
                base_raw,
                slice_raw,
                rows=rows,
                cols=cols,
                elem_bytes=elem_bytes,
                selected_columns=sel_cols,
            )
            if hashlib.sha256(edit_raw).hexdigest() != t_entry["edited_sha256"]:
                raise ValueError(f"Edited tensor SHA-256 mismatch for {ckpt_name}")

            entries.append(
                _build_functional_entry_from_raw(
                    checkpoint_name=ckpt_name,
                    shard=shard_name,
                    dtype=dtype,
                    rows=rows,
                    cols=cols,
                    selected_columns=sel_cols,
                    base_raw=base_raw,
                    edit_raw=edit_raw,
                    declared_alpha=alpha,
                )
            )
    else:
        assert edited_model_dir is not None
        e_dir = Path(edited_model_dir)
        if e_dir.is_symlink() or not e_dir.is_dir():
            raise ValueError(f"edited_model_dir must be a real non-symlink directory: {e_dir}")
        if manifest_path is not None:
            m_path = Path(manifest_path)
        elif (e_dir / "validated_export_manifest.json").is_file():
            m_path = e_dir / "validated_export_manifest.json"
        elif (e_dir / "trial_manifest.json").is_file():
            m_path = e_dir / "trial_manifest.json"
        else:
            raise FileNotFoundError(f"No validated_export_manifest.json or trial_manifest.json found in {e_dir}")
        manifest = _load_json_strict(m_path)
        schema = manifest.get("schema")
        if schema == VALIDATED_EXPORT_SCHEMA:
            validate_validated_export_manifest(manifest)
            repair_validated = bool(manifest.get("repair_acceptance_validated"))
            confirmation_report_sha256 = manifest.get("confirmation_report_sha256")
        elif schema == TRIAL_CHECKPOINT_SCHEMA:
            digest = _validate_sha256(manifest.get("manifest_sha256"), "trial_manifest.manifest_sha256")
            body = {k: v for k, v in manifest.items() if k != "manifest_sha256"}
            if _digest_object(body) != digest:
                raise ValueError("trial_manifest.json manifest_sha256 integrity mismatch")
        else:
            raise ValueError(f"Unsupported checkpoint manifest schema: {schema!r}")

        candidate_id = manifest.get("candidate_id")
        alpha = float(manifest["alpha"]) if manifest.get("alpha") is not None else None
        source_schema = schema
        source_manifest_sha256 = manifest.get("manifest_sha256")

        base_layouts = {}
        edit_layouts: dict[str, tuple[dict[str, Any], int]] = {}
        for entry in manifest["edited_tensors"]:
            shard_name = entry["shard"]
            ckpt_name = entry["checkpoint_name"]
            sel_cols = entry["selected_columns"]
            b_shard = base_dir / shard_name
            e_shard = e_dir / shard_name
            if shard_name not in base_layouts:
                b_header, b_data_start, _ = read_safetensors_layout(b_shard)
                base_layouts[shard_name] = (b_header, b_data_start)
            if shard_name not in edit_layouts:
                e_header, e_data_start, _ = read_safetensors_layout(e_shard)
                edit_layouts[shard_name] = (e_header, e_data_start)
            b_header, b_data_start = base_layouts[shard_name]
            e_header, e_data_start = edit_layouts[shard_name]
            dtype = b_header[ckpt_name]["dtype"]
            if dtype not in _EDITABLE_DTYPES:
                raise ValueError(f"Unsupported dtype {dtype!r} for {ckpt_name}")
            rows, cols = b_header[ckpt_name]["shape"]
            base_raw = _read_tensor_bytes(b_shard, b_header, b_data_start, ckpt_name)
            edit_raw = _read_tensor_bytes(e_shard, e_header, e_data_start, ckpt_name)
            entries.append(
                _build_functional_entry_from_raw(
                    checkpoint_name=ckpt_name,
                    shard=shard_name,
                    dtype=dtype,
                    rows=rows,
                    cols=cols,
                    selected_columns=sel_cols,
                    base_raw=base_raw,
                    edit_raw=edit_raw,
                    declared_alpha=alpha,
                )
            )

    spec = build_functional_patch_spec(
        entries,
        candidate_id=candidate_id,
        alpha=alpha,
        source_schema=source_schema,
        source_manifest_sha256=source_manifest_sha256,
        confirmation_report_sha256=confirmation_report_sha256,
        repair_acceptance_validated=repair_validated,
        base_model_repo=base_repo,
        base_model_revision=base_rev,
        base_model_license=base_lic,
    )
    validate_functional_patch_spec(spec)
    if output_json is not None:
        out_p = Path(output_json)
        if out_p.is_symlink():
            raise ValueError(f"Refusing to write through symlink: {out_p}")
        if out_p.exists() and not stat.S_ISREG(out_p.stat().st_mode):
            raise ValueError(f"output_json must be a regular file path: {out_p}")
        _write_json_atomic(out_p, spec)
    return spec


# ---------------------------------------------------------------------------
# 2. Pure-Python GGML Dequantizers & Quantizers (bit-accurate to ggml-quants.c)
# ---------------------------------------------------------------------------


def ggml_tensor_nbytes(ggml_type: int, dims: Sequence[int]) -> int:
    """Compute exact byte size of a GGML tensor from its type ID and GGUF ``ne`` dims."""
    info = GGML_TYPE_INFO.get(ggml_type)
    if info is None:
        raise ValueError(f"Unsupported/unknown GGML type ID: {ggml_type}")
    _name, block_size, type_size = info
    if not dims:
        return 0
    ne0 = int(dims[0])
    if ne0 % block_size != 0:
        raise ValueError(f"Innermost dimension ne[0]={ne0} is not divisible by block_size={block_size} for {_name}")
    n_rows = 1
    for d in dims[1:]:
        n_rows *= int(d)
    return n_rows * (ne0 // block_size) * type_size


def _get_scale_min_k4(j: int, scales: bytes) -> tuple[int, int]:
    if j < 4:
        return (scales[j] & 63, scales[j + 4] & 63)
    sc = (scales[j + 4] & 0x0F) | ((scales[j - 4] >> 6) << 4)
    mn = (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4)
    return (sc, mn)


def dequantize_ggml_2d(raw: bytes, ggml_type_name: str, rows: int, cols: int) -> list[list[float]]:
    """Dequantize a 2D GGML tensor (GGUF ne=(cols, rows) -> PyTorch (rows, cols)) to FP32 rows."""
    if ggml_type_name not in SUPPORTED_GGUF_DEQUANT_TYPES:
        raise ValueError(f"GGML dequantization not supported for type {ggml_type_name!r}")
    tid = GGML_NAME_TO_TYPE[ggml_type_name]
    expected_bytes = ggml_tensor_nbytes(tid, [cols, rows])
    if len(raw) != expected_bytes:
        raise ValueError(
            f"Raw byte length {len(raw)} does not match expected {expected_bytes} for {ggml_type_name} [{rows}, {cols}]"
        )

    if ggml_type_name in ("F32", "F16", "BF16"):
        return _decode_raw_tensor_f32_py(raw, ggml_type_name, rows, cols)

    if ggml_type_name == "Q8_0":
        blocks_per_row = cols // 32
        out: list[list[float]] = []
        off = 0
        for _ in range(rows):
            row: list[float] = []
            for _ in range(blocks_per_row):
                d = struct.unpack_from("<e", raw, off)[0]
                qs = struct.unpack_from("<32b", raw, off + 2)
                off += 34
                row.extend(float(d) * q for q in qs)
            out.append(row)
        return out

    if ggml_type_name == "Q4_0":
        blocks_per_row = cols // 32
        out = []
        off = 0
        for _ in range(rows):
            row = []
            for _ in range(blocks_per_row):
                d = float(struct.unpack_from("<e", raw, off)[0])
                qs = raw[off + 2 : off + 18]
                off += 18
                lo = [((b & 0x0F) - 8) * d for b in qs]
                hi = [((b >> 4) - 8) * d for b in qs]
                row.extend(lo)
                row.extend(hi)
            out.append(row)
        return out

    if ggml_type_name == "Q4_1":
        blocks_per_row = cols // 32
        out = []
        off = 0
        for _ in range(rows):
            row = []
            for _ in range(blocks_per_row):
                d, m = struct.unpack_from("<ee", raw, off)
                d_f = float(d)
                m_f = float(m)
                qs = raw[off + 4 : off + 20]
                off += 20
                lo = [(b & 0x0F) * d_f + m_f for b in qs]
                hi = [(b >> 4) * d_f + m_f for b in qs]
                row.extend(lo)
                row.extend(hi)
            out.append(row)
        return out

    if ggml_type_name == "Q4_K":
        blocks_per_row = cols // 256
        out = []
        off = 0
        for _ in range(rows):
            row = []
            for _ in range(blocks_per_row):
                d, dmin = struct.unpack_from("<ee", raw, off)
                d_f = float(d)
                dmin_f = float(dmin)
                scales = raw[off + 4 : off + 16]
                qs = raw[off + 16 : off + 144]
                off += 144
                for chunk in range(4):
                    is_idx = chunk * 2
                    sc1, m1 = _get_scale_min_k4(is_idx, scales)
                    sc2, m2 = _get_scale_min_k4(is_idx + 1, scales)
                    d1 = d_f * sc1
                    min1 = dmin_f * m1
                    d2 = d_f * sc2
                    min2 = dmin_f * m2
                    q_off = chunk * 32
                    for l_idx in range(32):
                        row.append(d1 * (qs[q_off + l_idx] & 0x0F) - min1)
                    for l_idx in range(32):
                        row.append(d2 * (qs[q_off + l_idx] >> 4) - min2)
            out.append(row)
        return out

    if ggml_type_name == "Q6_K":
        blocks_per_row = cols // 256
        out = []
        off = 0
        for _ in range(rows):
            row = []
            for _ in range(blocks_per_row):
                ql = raw[off : off + 128]
                qh = raw[off + 128 : off + 192]
                scales = struct.unpack_from("<16b", raw, off + 192)
                d_f = float(struct.unpack_from("<e", raw, off + 208)[0])
                off += 210
                blk = [0.0] * 256
                for half in range(2):
                    n_off = half * 128
                    ql_off = half * 64
                    qh_off = half * 32
                    sc_off = half * 8
                    for l_idx in range(32):
                        is_idx = l_idx // 16
                        q1 = ((ql[ql_off + l_idx] & 0x0F) | (((qh[qh_off + l_idx] >> 0) & 3) << 4)) - 32
                        q2 = ((ql[ql_off + l_idx + 32] & 0x0F) | (((qh[qh_off + l_idx] >> 2) & 3) << 4)) - 32
                        q3 = ((ql[ql_off + l_idx] >> 4) | (((qh[qh_off + l_idx] >> 4) & 3) << 4)) - 32
                        q4 = ((ql[ql_off + l_idx + 32] >> 4) | (((qh[qh_off + l_idx] >> 6) & 3) << 4)) - 32
                        blk[n_off + l_idx + 0] = d_f * scales[sc_off + is_idx + 0] * q1
                        blk[n_off + l_idx + 32] = d_f * scales[sc_off + is_idx + 2] * q2
                        blk[n_off + l_idx + 64] = d_f * scales[sc_off + is_idx + 4] * q3
                        blk[n_off + l_idx + 96] = d_f * scales[sc_off + is_idx + 6] * q4
                row.extend(blk)
            out.append(row)
        return out

    raise ValueError(f"Unhandled GGML type: {ggml_type_name}")


def quantize_ggml_2d(matrix: Sequence[Sequence[float]], ggml_type_name: str) -> bytes:
    """Encode a 2D FP32 matrix ``(rows, cols)`` into exact GGML binary bytes."""
    rows = len(matrix)
    cols = len(matrix[0]) if rows else 0
    if ggml_type_name == "F32":
        flat = [float(x) for row in matrix for x in row]
        return struct.pack(f"<{rows * cols}f", *flat)
    if ggml_type_name == "F16":
        flat = [max(-65504.0, min(65504.0, float(x))) for row in matrix for x in row]
        return struct.pack(f"<{rows * cols}e", *flat)
    if ggml_type_name == "BF16":
        u16s = [_f32_to_bf16_u16(x) for row in matrix for x in row]
        return struct.pack(f"<{rows * cols}H", *u16s)
    if ggml_type_name == "Q8_0":
        if cols % 32 != 0:
            raise ValueError(f"Q8_0 requires cols divisible by 32, got {cols}")
        out = bytearray()
        for row in matrix:
            for start in range(0, cols, 32):
                blk = row[start : start + 32]
                amax = max(abs(x) for x in blk)
                d_bytes = _f32_to_f16_bytes(amax / 127.0)
                d_eff = float(struct.unpack("<e", d_bytes)[0])
                out.extend(d_bytes)
                if d_eff == 0.0:
                    out.extend(b"\x00" * 32)
                else:
                    inv = 1.0 / d_eff
                    qs = [max(-127, min(127, int(round(x * inv)))) for x in blk]
                    out.extend(struct.pack("<32b", *qs))
        return bytes(out)
    if ggml_type_name == "Q4_0":
        if cols % 32 != 0:
            raise ValueError(f"Q4_0 requires cols divisible by 32, got {cols}")
        out = bytearray()
        for row in matrix:
            for start in range(0, cols, 32):
                blk = row[start : start + 32]
                amax = max(abs(x) for x in blk)
                d_bytes = _f32_to_f16_bytes(amax / 7.0)
                d_eff = float(struct.unpack("<e", d_bytes)[0])
                out.extend(d_bytes)
                if d_eff == 0.0:
                    out.extend(bytes([0x88] * 16))
                else:
                    inv = 1.0 / d_eff
                    qs = bytearray(16)
                    for j in range(16):
                        q0 = max(0, min(15, int(round(blk[j] * inv)) + 8))
                        q1 = max(0, min(15, int(round(blk[j + 16] * inv)) + 8))
                        qs[j] = q0 | (q1 << 4)
                    out.extend(qs)
        return bytes(out)
    if ggml_type_name == "Q4_1":
        if cols % 32 != 0:
            raise ValueError(f"Q4_1 requires cols divisible by 32, got {cols}")
        out = bytearray()
        for row in matrix:
            for start in range(0, cols, 32):
                blk = row[start : start + 32]
                mn = min(blk)
                mx = max(blk)
                d_bytes = _f32_to_f16_bytes((mx - mn) / 15.0)
                m_bytes = _f32_to_f16_bytes(mn)
                d_eff = float(struct.unpack("<e", d_bytes)[0])
                m_eff = float(struct.unpack("<e", m_bytes)[0])
                out.extend(d_bytes)
                out.extend(m_bytes)
                if d_eff == 0.0:
                    out.extend(b"\x00" * 16)
                else:
                    inv = 1.0 / d_eff
                    qs = bytearray(16)
                    for j in range(16):
                        q0 = max(0, min(15, int(round((blk[j] - m_eff) * inv))))
                        q1 = max(0, min(15, int(round((blk[j + 16] - m_eff) * inv))))
                        qs[j] = q0 | (q1 << 4)
                    out.extend(qs)
        return bytes(out)
    raise ValueError(f"Unsupported GGML encode type: {ggml_type_name!r}")


# ---------------------------------------------------------------------------
# 3. Pure-Python GGUF v2/v3 Binary Reader & Streaming Writer
# ---------------------------------------------------------------------------


def _read_exact(handle: BinaryIO, n: int) -> bytes:
    buf = handle.read(n)
    if len(buf) != n:
        raise ValueError(f"Unexpected EOF in GGUF stream: needed {n} bytes, got {len(buf)}")
    return buf


def _read_gguf_string(handle: BinaryIO) -> str:
    slen = struct.unpack("<Q", _read_exact(handle, 8))[0]
    if slen > 64 * 1024 * 1024:
        raise ValueError(f"GGUF string length exceeds safety bound: {slen}")
    return _read_exact(handle, slen).decode("utf-8")


def _write_gguf_string(handle: BinaryIO, text: str) -> None:
    raw = text.encode("utf-8")
    handle.write(struct.pack("<Q", len(raw)))
    handle.write(raw)


def _read_gguf_value(handle: BinaryIO, vtype: int) -> Any:
    if vtype == GGUF_TYPE_STRING:
        return _read_gguf_string(handle)
    if vtype == GGUF_TYPE_ARRAY:
        elem_type, count = struct.unpack("<IQ", _read_exact(handle, 12))
        if count > _GGUF_MAX_HEADER_STRINGS:
            raise ValueError(f"GGUF array length exceeds safety bound: {count}")
        return (elem_type, [_read_gguf_value(handle, elem_type) for _ in range(count)])
    fmt = _GGUF_SCALAR_FORMATS.get(vtype)
    if fmt is None:
        raise ValueError(f"Unsupported GGUF metadata value type: {vtype}")
    return struct.unpack(fmt, _read_exact(handle, struct.calcsize(fmt)))[0]


def _write_gguf_value(handle: BinaryIO, vtype: int, value: Any) -> None:
    if vtype == GGUF_TYPE_STRING:
        _write_gguf_string(handle, str(value))
        return
    if vtype == GGUF_TYPE_ARRAY:
        elem_type, items = value
        handle.write(struct.pack("<IQ", int(elem_type), len(items)))
        for item in items:
            _write_gguf_value(handle, int(elem_type), item)
        return
    fmt = _GGUF_SCALAR_FORMATS.get(vtype)
    if fmt is None:
        raise ValueError(f"Unsupported GGUF metadata value type: {vtype}")
    handle.write(struct.pack(fmt, value))


def _align_up(offset: int, alignment: int) -> int:
    rem = offset % alignment
    return offset if rem == 0 else offset + (alignment - rem)


def read_gguf_layout(path: str | Path) -> dict[str, Any]:
    """Parse GGUF v2/v3 header, metadata KVs, and tensor table without loading tensor payloads."""
    p = Path(path)
    if p.is_symlink() or not p.is_file():
        raise ValueError(f"GGUF path must be a real non-symlink file: {p}")
    file_size = p.stat().st_size
    with p.open("rb") as handle:
        magic = _read_exact(handle, 4)
        if magic != GGUF_MAGIC:
            raise ValueError(f"Invalid GGUF magic bytes: {magic!r}")
        version, tensor_count, kv_count = struct.unpack("<IQQ", _read_exact(handle, 20))
        if version not in GGUF_SUPPORTED_VERSIONS:
            raise ValueError(f"Unsupported GGUF version: {version}")
        if tensor_count > _GGUF_MAX_HEADER_STRINGS or kv_count > _GGUF_MAX_HEADER_STRINGS:
            raise ValueError("GGUF header counts exceed safety bounds")

        kv_entries: list[tuple[str, int, Any]] = []
        alignment = GGUF_DEFAULT_ALIGNMENT
        for _ in range(kv_count):
            key = _read_gguf_string(handle)
            vtype = struct.unpack("<I", _read_exact(handle, 4))[0]
            val = _read_gguf_value(handle, vtype)
            kv_entries.append((key, vtype, val))
            if key == "general.alignment" and isinstance(val, int) and val > 0:
                alignment = int(val)

        tensors: list[dict[str, Any]] = []
        seen_names: set[str] = set()
        for _ in range(tensor_count):
            name = _read_gguf_string(handle)
            if name in seen_names:
                raise ValueError(f"Duplicate GGUF tensor name: {name}")
            seen_names.add(name)
            n_dims = struct.unpack("<I", _read_exact(handle, 4))[0]
            if n_dims > 8:
                raise ValueError(f"Invalid GGUF tensor n_dims={n_dims} for {name}")
            dims = list(struct.unpack(f"<{n_dims}Q", _read_exact(handle, 8 * n_dims)))
            ggml_type, offset = struct.unpack("<IQ", _read_exact(handle, 12))
            if ggml_type not in GGML_TYPE_INFO:
                raise ValueError(f"Unsupported GGML tensor type {ggml_type} for {name}")
            type_name = GGML_TYPE_INFO[ggml_type][0]
            nbytes = ggml_tensor_nbytes(ggml_type, dims)
            tensors.append(
                {
                    "name": name,
                    "n_dims": n_dims,
                    "dims": dims,
                    "ggml_type": ggml_type,
                    "type_name": type_name,
                    "offset": offset,
                    "nbytes": nbytes,
                }
            )

        data_start = _align_up(handle.tell(), alignment)
        for t in tensors:
            abs_end = data_start + t["offset"] + t["nbytes"]
            if abs_end > file_size:
                raise ValueError(
                    f"GGUF tensor {t['name']} span exceeds file size ({abs_end} > {file_size})"
                )

    return {
        "version": version,
        "alignment": alignment,
        "data_start": data_start,
        "file_size": file_size,
        "kv_entries": kv_entries,
        "tensors": tensors,
        "tensor_map": {t["name"]: t for t in tensors},
    }


def write_gguf_file(
    output_path: str | Path,
    *,
    tensors: Sequence[tuple[str, Sequence[int], str, bytes]],
    kv_entries: Sequence[tuple[str, int, Any]] = (),
    version: int = 3,
    alignment: int = GGUF_DEFAULT_ALIGNMENT,
) -> dict[str, Any]:
    """Write a complete GGUF v2/v3 file atomically from ``(name, dims, type_name, raw_bytes)`` tuples."""
    if version not in GGUF_SUPPORTED_VERSIONS:
        raise ValueError(f"Unsupported GGUF version: {version}")
    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    prepared: list[tuple[str, list[int], int, bytes, int]] = []
    cur_off = 0
    for name, dims, type_name, raw in tensors:
        tid = GGML_NAME_TO_TYPE.get(type_name)
        if tid is None:
            raise ValueError(f"Unknown GGML type name: {type_name}")
        dims_list = [int(d) for d in dims]
        expected = ggml_tensor_nbytes(tid, dims_list)
        if len(raw) != expected:
            raise ValueError(f"Tensor {name} byte length {len(raw)} != expected {expected}")
        cur_off = _align_up(cur_off, alignment)
        prepared.append((name, dims_list, tid, raw, cur_off))
        cur_off += len(raw)

    fd, tmp_name = tempfile.mkstemp(prefix=f".{out_p.name}.", suffix=".gguf.tmp", dir=out_p.parent)
    tmp_p = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(GGUF_MAGIC)
            handle.write(struct.pack("<IQQ", version, len(prepared), len(kv_entries)))
            for key, vtype, val in kv_entries:
                _write_gguf_string(handle, key)
                handle.write(struct.pack("<I", int(vtype)))
                _write_gguf_value(handle, int(vtype), val)
            for name, dims_list, tid, _raw, off in prepared:
                _write_gguf_string(handle, name)
                handle.write(struct.pack("<I", len(dims_list)))
                handle.write(struct.pack(f"<{len(dims_list)}Q", *dims_list))
                handle.write(struct.pack("<IQ", tid, off))
            pad = _align_up(handle.tell(), alignment) - handle.tell()
            if pad:
                handle.write(b"\x00" * pad)
            data_start = handle.tell()
            for _name, _dims_list, _tid, raw, off in prepared:
                target_pos = data_start + off
                cur_pos = handle.tell()
                if target_pos > cur_pos:
                    handle.write(b"\x00" * (target_pos - cur_pos))
                handle.write(raw)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_p, out_p)
    finally:
        if tmp_p.exists():
            tmp_p.unlink(missing_ok=True)
    return read_gguf_layout(out_p)


def _sha256_file_span(handle: BinaryIO, start: int, length: int) -> str:
    h = hashlib.sha256()
    handle.seek(start)
    remaining = length
    while remaining > 0:
        chunk = handle.read(min(_GGUF_COPY_CHUNK_BYTES, remaining))
        if not chunk:
            raise ValueError("Unexpected EOF while hashing tensor span")
        h.update(chunk)
        remaining -= len(chunk)
    return h.hexdigest()


def _copy_file_span(src: BinaryIO, dst: BinaryIO, start: int, length: int) -> str:
    h = hashlib.sha256()
    src.seek(start)
    remaining = length
    while remaining > 0:
        chunk = src.read(min(_GGUF_COPY_CHUNK_BYTES, remaining))
        if not chunk:
            raise ValueError("Unexpected EOF while copying tensor span")
        dst.write(chunk)
        h.update(chunk)
        remaining -= len(chunk)
    return h.hexdigest()


def _apply_rank1_edit_inplace(
    matrix: list[list[float]],
    direction_u: Sequence[float],
    selected_columns: Sequence[int],
    alpha: float,
) -> float:
    """Apply ``W[:, j] <- W[:, j] - alpha * u * (u^T W[:, j])`` on selected columns; return delta Frob norm."""
    rows = len(matrix)
    delta_sq = 0.0
    for c in selected_columns:
        proj = sum(float(direction_u[r]) * matrix[r][c] for r in range(rows))
        scale = -alpha * proj
        for r in range(rows):
            d = scale * float(direction_u[r])
            matrix[r][c] += d
            delta_sq += d * d
    return math.sqrt(delta_sq)


def _resolve_gguf_target_dtype(source_type: str, promote_dtype: str) -> str:
    if promote_dtype not in SUPPORTED_GGUF_PROMOTE_MODES:
        raise ValueError(f"Unsupported promote_dtype {promote_dtype!r}; expected one of {sorted(SUPPORTED_GGUF_PROMOTE_MODES)}")
    if promote_dtype == "auto_q8_0":
        return source_type if source_type in _HIGH_PRECISION_GGML_TYPES else "Q8_0"
    return promote_dtype


def apply_functional_patch_to_gguf(
    *,
    input_gguf: str | Path,
    functional_patch_spec_path: str | Path,
    output_gguf: str | Path,
    promote_dtype: str = "auto_q8_0",
    expected_spec_sha256: str | None = None,
    add_provenance_metadata: bool = True,
) -> dict[str, Any]:
    """Surgically patch an existing GGUF file in streaming mode, promoting edited tensors to Q8_0.

    - Untouched tensors (99.5%+ of the model, including arbitrary IQ/K/ternary quants) are
      copied verbatim byte-for-byte and fresh-load SHA-256 verified.
    - Only the 2-4 edited tensors named in ``functional_patch_spec.json`` are dequantized,
      edited via rank-1 orthogonal projection on ``selected_columns``, and re-encoded at
      ``Q8_0`` (or higher if already ``F16``/``BF16``/``F32``).
    - Refuses overwriting ``output_gguf``, symlinks, missing targets, or shape mismatches.
    """
    if promote_dtype not in SUPPORTED_GGUF_PROMOTE_MODES:
        raise ValueError(f"Unsupported promote_dtype: {promote_dtype!r}")
    in_p = Path(input_gguf)
    out_p = Path(output_gguf)
    if in_p.is_symlink() or not in_p.is_file():
        raise ValueError(f"input_gguf must be a real non-symlink file: {in_p}")
    if out_p.exists() or out_p.is_symlink():
        raise FileExistsError(f"output_gguf already exists; refusing overwrite: {out_p}")
    if out_p.resolve() == in_p.resolve():
        raise FileExistsError("output_gguf cannot equal input_gguf")

    spec = validate_functional_patch_spec(
        _load_json_strict(functional_patch_spec_path),
        expected_spec_sha256=expected_spec_sha256,
    )
    layout = read_gguf_layout(in_p)
    tensor_map: dict[str, dict[str, Any]] = layout["tensor_map"]

    targets_by_gguf: dict[str, dict[str, Any]] = {}
    for t in spec["targets"]:
        g_name = t.get("gguf_name")
        if not g_name or g_name not in tensor_map:
            raise ValueError(f"Target GGUF tensor not found in {in_p.name}: {g_name!r} (from {t['checkpoint_name']})")
        t_info = tensor_map[g_name]
        rows, cols = t["shape"]
        # GGUF dims are reversed relative to PyTorch: ne = [cols, rows]
        if t_info["dims"] != [cols, rows]:
            raise ValueError(
                f"GGUF tensor {g_name} shape mismatch: file has ne={t_info['dims']}, "
                f"expected ne={[cols, rows]} for PyTorch shape {[rows, cols]}"
            )
        if t_info["type_name"] not in SUPPORTED_GGUF_DEQUANT_TYPES:
            raise ValueError(
                f"GGUF tensor {g_name} has unsupported source type {t_info['type_name']!r} "
                f"(supported: {sorted(SUPPORTED_GGUF_DEQUANT_TYPES)})"
            )
        targets_by_gguf[g_name] = t

    # Patch ONLY the target tensors in memory (2-4 matrices) before streaming the full output GGUF.
    patched_payloads: dict[str, tuple[str, bytes, dict[str, Any]]] = {}
    with in_p.open("rb") as src_f:
        for g_name, target in targets_by_gguf.items():
            t_info = tensor_map[g_name]
            rows, cols = target["shape"]
            src_f.seek(layout["data_start"] + t_info["offset"])
            src_raw = _read_exact(src_f, t_info["nbytes"])
            src_sha = hashlib.sha256(src_raw).hexdigest()

            mat = dequantize_ggml_2d(src_raw, t_info["type_name"], rows, cols)
            delta_frob = _apply_rank1_edit_inplace(
                mat,
                target["direction_u"],
                target["selected_columns"],
                float(target["alpha"]),
            )
            dst_type_name = _resolve_gguf_target_dtype(t_info["type_name"], promote_dtype)
            dst_raw = quantize_ggml_2d(mat, dst_type_name)
            dst_sha = hashlib.sha256(dst_raw).hexdigest()
            if dst_type_name == t_info["type_name"] and dst_sha == src_sha:
                raise ValueError(f"Patched GGUF tensor {g_name} resulted in a no-op")

            patched_payloads[g_name] = (
                dst_type_name,
                dst_raw,
                {
                    "gguf_name": g_name,
                    "checkpoint_name": target["checkpoint_name"],
                    "dims_gguf": [cols, rows],
                    "shape_pytorch": [rows, cols],
                    "selected_column_count": len(target["selected_columns"]),
                    "alpha": float(target["alpha"]),
                    "source_ggml_type": t_info["type_name"],
                    "target_ggml_type": dst_type_name,
                    "promoted_precision": dst_type_name != t_info["type_name"],
                    "source_nbytes": int(t_info["nbytes"]),
                    "target_nbytes": len(dst_raw),
                    "byte_delta": len(dst_raw) - int(t_info["nbytes"]),
                    "fp32_applied_delta_frobenius_norm": round(float(delta_frob), 6),
                    "source_tensor_sha256": src_sha,
                    "target_tensor_sha256": dst_sha,
                },
            )

    # Prepare updated metadata KVs (preserving all existing KVs verbatim)
    out_kvs = list(layout["kv_entries"])
    if add_provenance_metadata:
        prov_keys = {
            "llm_loop_fix.patched": (GGUF_TYPE_BOOL, True),
            "llm_loop_fix.functional_spec_sha256": (GGUF_TYPE_STRING, spec["spec_sha256"]),
            "llm_loop_fix.empirical_quant_gate_g2_passed": (GGUF_TYPE_BOOL, False),
            "llm_loop_fix.edited_tensor_count": (GGUF_TYPE_UINT32, len(patched_payloads)),
        }
        out_kvs = [kv for kv in out_kvs if kv[0] not in prov_keys]
        for k, (vt, v) in prov_keys.items():
            out_kvs.append((k, vt, v))

    alignment = layout["alignment"]
    new_descriptors: list[tuple[str, list[int], int, int, int]] = []
    cur_off = 0
    for t_info in layout["tensors"]:
        name = t_info["name"]
        cur_off = _align_up(cur_off, alignment)
        if name in patched_payloads:
            dst_type_name, dst_raw, _meta = patched_payloads[name]
            tid = GGML_NAME_TO_TYPE[dst_type_name]
            nbytes = len(dst_raw)
        else:
            tid = t_info["ggml_type"]
            nbytes = t_info["nbytes"]
        new_descriptors.append((name, t_info["dims"], tid, cur_off, nbytes))
        cur_off += nbytes

    out_p.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{out_p.name}.", suffix=".gguf.patch", dir=out_p.parent)
    tmp_p = Path(tmp_name)
    untouched_hashes: dict[str, str] = {}
    try:
        with in_p.open("rb") as src_f, os.fdopen(fd, "wb") as dst_f:
            dst_f.write(GGUF_MAGIC)
            dst_f.write(struct.pack("<IQQ", layout["version"], len(new_descriptors), len(out_kvs)))
            for key, vtype, val in out_kvs:
                _write_gguf_string(dst_f, key)
                dst_f.write(struct.pack("<I", int(vtype)))
                _write_gguf_value(dst_f, int(vtype), val)
            for name, dims_list, tid, off, _nbytes in new_descriptors:
                _write_gguf_string(dst_f, name)
                dst_f.write(struct.pack("<I", len(dims_list)))
                dst_f.write(struct.pack(f"<{len(dims_list)}Q", *dims_list))
                dst_f.write(struct.pack("<IQ", tid, off))
            pad = _align_up(dst_f.tell(), alignment) - dst_f.tell()
            if pad:
                dst_f.write(b"\x00" * pad)
            dst_data_start = dst_f.tell()

            for name, _dims_list, _tid, off, _nbytes in new_descriptors:
                target_pos = dst_data_start + off
                cur_pos = dst_f.tell()
                if target_pos > cur_pos:
                    dst_f.write(b"\x00" * (target_pos - cur_pos))
                if name in patched_payloads:
                    dst_f.write(patched_payloads[name][1])
                else:
                    src_t = tensor_map[name]
                    untouched_hashes[name] = _copy_file_span(
                        src_f, dst_f, layout["data_start"] + src_t["offset"], src_t["nbytes"]
                    )
            dst_f.flush()
            os.fsync(dst_f.fileno())

        # Fresh-load verification of staged GGUF before atomic promotion!
        fresh_layout = read_gguf_layout(tmp_p)
        if len(fresh_layout["tensors"]) != len(layout["tensors"]):
            raise ValueError("Fresh-load GGUF tensor count mismatch")
        with tmp_p.open("rb") as fresh_f:
            for t_info in fresh_layout["tensors"]:
                name = t_info["name"]
                got_sha = _sha256_file_span(fresh_f, fresh_layout["data_start"] + t_info["offset"], t_info["nbytes"])
                if name in patched_payloads:
                    expected_type, _raw, meta = patched_payloads[name]
                    if t_info["type_name"] != expected_type or got_sha != meta["target_tensor_sha256"]:
                        raise ValueError(f"Fresh-load patched GGUF tensor verification failed for {name}")
                else:
                    if got_sha != untouched_hashes[name]:
                        raise ValueError(f"Fresh-load untouched GGUF tensor drifted for {name}")

        os.replace(tmp_p, out_p)
    finally:
        if tmp_p.exists():
            tmp_p.unlink(missing_ok=True)

    edited_records = [patched_payloads[name][2] for name in sorted(patched_payloads)]
    total_byte_delta = sum(int(r["byte_delta"]) for r in edited_records)
    receipt: dict[str, Any] = {
        "schema": GGUF_PATCH_RECEIPT_SCHEMA,
        "claim_scope": QUANT_PATCH_CLAIM_SCOPE,
        "empirical_quant_gate_g2_passed": False,
        "functional_spec_sha256": spec["spec_sha256"],
        "source_bf16_repair_validated": bool(spec["source_bf16_repair_validated"]),
        "input_gguf": str(in_p),
        "output_gguf": str(out_p),
        "promote_dtype": promote_dtype,
        "total_tensors_verified": len(layout["tensors"]),
        "untouched_tensors_verified": len(untouched_hashes),
        "edited_tensor_count": len(edited_records),
        "total_byte_delta": int(total_byte_delta),
        "edited_tensors": edited_records,
    }
    receipt["receipt_sha256"] = _digest_object(receipt)
    return receipt


# ---------------------------------------------------------------------------
# 4. Surgical HF Safetensors Functional Patcher (BF16/F16/F32 & Block-FP8)
# ---------------------------------------------------------------------------


def _decode_fp8_tensor_with_scale(
    raw_fp8: bytes,
    rows: int,
    cols: int,
    scale_raw: bytes | None,
    scale_dtype: str | None,
    scale_shape: Sequence[int] | None,
) -> list[list[float]]:
    if len(raw_fp8) != rows * cols:
        raise ValueError(f"F8_E4M3 byte length {len(raw_fp8)} != {rows * cols}")

    if scale_raw is None or scale_dtype is None or scale_shape is None:
        return [
            [_decode_fp8_e4m3fn_byte(raw_fp8[r * cols + c]) for c in range(cols)]
            for r in range(rows)
        ]

    s_count = 1
    for d in scale_shape:
        s_count *= int(d)
    if scale_dtype == "F32":
        s_flat = list(struct.unpack(f"<{s_count}f", scale_raw))
    elif scale_dtype == "F16":
        s_flat = [float(x) for x in struct.unpack(f"<{s_count}e", scale_raw)]
    elif scale_dtype == "BF16":
        s_flat = [_bf16_u16_to_f32(u) for u in struct.unpack(f"<{s_count}H", scale_raw)]
    else:
        raise ValueError(f"Unsupported FP8 scale dtype: {scale_dtype!r}")

    if s_count == 1:
        sc = s_flat[0]
        return [
            [_decode_fp8_e4m3fn_byte(raw_fp8[r * cols + c]) * sc for c in range(cols)]
            for r in range(rows)
        ]
    if len(scale_shape) == 2:
        sr, sc_cols = int(scale_shape[0]), int(scale_shape[1])
        br = (rows + sr - 1) // sr
        bc = (cols + sc_cols - 1) // sc_cols
        out: list[list[float]] = []
        for r in range(rows):
            s_row_idx = min(sr - 1, r // br)
            row_vals: list[float] = []
            for c in range(cols):
                s_col_idx = min(sc_cols - 1, c // bc)
                sc_val = s_flat[s_row_idx * sc_cols + s_col_idx]
                row_vals.append(_decode_fp8_e4m3fn_byte(raw_fp8[r * cols + c]) * sc_val)
            out.append(row_vals)
        return out
    raise ValueError(f"Unsupported FP8 scale shape {list(scale_shape)} for tensor [{rows}, {cols}]")


def _encode_fp8_tensor_with_scale(
    matrix: Sequence[Sequence[float]],
    scale_dtype: str | None,
    scale_shape: Sequence[int] | None,
) -> tuple[bytes, bytes | None]:
    rows = len(matrix)
    cols = len(matrix[0]) if rows else 0
    if scale_dtype is None or scale_shape is None:
        raw = bytes(_encode_fp8_e4m3fn_scalar(x) for row in matrix for x in row)
        return raw, None

    s_count = 1
    for d in scale_shape:
        s_count *= int(d)

    def _pack_scales(vals: Sequence[float]) -> bytes:
        if scale_dtype == "F32":
            return struct.pack(f"<{len(vals)}f", *(float(v) for v in vals))
        if scale_dtype == "F16":
            return struct.pack(f"<{len(vals)}e", *(max(-65504.0, min(65504.0, float(v))) for v in vals))
        if scale_dtype == "BF16":
            return struct.pack(f"<{len(vals)}H", *(_f32_to_bf16_u16(v) for v in vals))
        raise ValueError(f"Unsupported FP8 scale dtype: {scale_dtype!r}")

    if s_count == 1:
        amax = max((abs(x) for row in matrix for x in row), default=0.0)
        sc = (amax / _FP8_E4M3FN_MAX) if amax > 0.0 else 1.0
        inv = (1.0 / sc) if amax > 0.0 else 0.0
        raw = bytes(_encode_fp8_e4m3fn_scalar(x * inv) for row in matrix for x in row)
        return raw, _pack_scales([sc])

    if len(scale_shape) == 2:
        sr, sc_cols = int(scale_shape[0]), int(scale_shape[1])
        br = (rows + sr - 1) // sr
        bc = (cols + sc_cols - 1) // sc_cols
        scales = [1.0] * (sr * sc_cols)
        fp8_buf = bytearray(rows * cols)
        for bi in range(sr):
            r0 = bi * br
            r1 = min(rows, r0 + br)
            for bj in range(sc_cols):
                c0 = bj * bc
                c1 = min(cols, c0 + bc)
                amax = 0.0
                for r in range(r0, r1):
                    for c in range(c0, c1):
                        v = abs(matrix[r][c])
                        if v > amax:
                            amax = v
                sc = (amax / _FP8_E4M3FN_MAX) if amax > 0.0 else 1.0
                inv = (1.0 / sc) if amax > 0.0 else 0.0
                scales[bi * sc_cols + bj] = sc
                for r in range(r0, r1):
                    row_base = r * cols
                    for c in range(c0, c1):
                        fp8_buf[row_base + c] = _encode_fp8_e4m3fn_scalar(matrix[r][c] * inv)
        return bytes(fp8_buf), _pack_scales(scales)

    raise ValueError(f"Unsupported FP8 scale shape: {list(scale_shape)}")


def apply_functional_patch_to_safetensors(
    *,
    input_model_dir: str | Path,
    functional_patch_spec_path: str | Path,
    output_dir: str | Path,
    promote_fp8_to_bf16: bool = True,
    expected_spec_sha256: str | None = None,
) -> dict[str, Any]:
    """Apply a portable functional patch to an HF BF16/F16/F32 or FP8 (``F8_E4M3``) safetensors checkpoint.

    - Copies all untouched shards verbatim and verifies every untouched tensor SHA-256 on fresh reload.
    - When editing an ``F8_E4M3`` tensor with ``promote_fp8_to_bf16=True`` (default), dequantizes via its
      companion ``weight_scale_inv``/``weight_scale`` tensor, applies the rank-1 edit in FP32, stores
      the patched tensor in ``BF16``, removes its obsolete scale tensor (and updates
      ``model.safetensors.index.json``), and appends the HF module name to ``config.json``
      ``quantization_config`` ignore/modules_to_not_convert lists for mixed-precision vLLM loading.
    """
    in_dir = Path(input_model_dir)
    out_dir = Path(output_dir)
    if in_dir.is_symlink() or not in_dir.is_dir():
        raise ValueError(f"input_model_dir must be a real non-symlink directory: {in_dir}")
    if out_dir.exists() or out_dir.is_symlink():
        raise FileExistsError(f"output_dir already exists; refusing overwrite: {out_dir}")
    if out_dir.resolve() == in_dir.resolve():
        raise FileExistsError("output_dir cannot equal input_model_dir")

    spec = validate_functional_patch_spec(
        _load_json_strict(functional_patch_spec_path),
        expected_spec_sha256=expected_spec_sha256,
    )
    entries = sorted(in_dir.iterdir(), key=lambda p: p.name)
    for entry in entries:
        if entry.is_symlink():
            raise ValueError(f"input_model_dir must not contain symlinks: {entry}")
    shards = {p.name: p for p in entries if p.is_file() and p.suffix == ".safetensors"}
    if not shards:
        raise ValueError(f"No .safetensors shards found in {in_dir}")

    # Map every tensor -> shard across the checkpoint
    shard_layouts: dict[str, tuple[dict[str, Any], int, dict[str, Any]]] = {}
    tensor_to_shard: dict[str, str] = {}
    for s_name, s_path in sorted(shards.items()):
        hdr, data_start, _ = read_safetensors_layout(s_path)
        audit = audit_safetensors_pure(s_path)
        shard_layouts[s_name] = (hdr, data_start, audit)
        for t_name in audit["tensors"]:
            tensor_to_shard[t_name] = s_name

    targets_by_shard: dict[str, list[dict[str, Any]]] = {}
    scale_info_for_target: dict[str, tuple[str, str]] = {}
    claimed_scales: dict[str, str] = {}
    for t in spec["targets"]:
        ckpt_name = t["checkpoint_name"]
        if ckpt_name not in tensor_to_shard:
            raise ValueError(f"Target tensor not found in safetensors checkpoint: {ckpt_name}")
        s_name = tensor_to_shard[ckpt_name]
        hdr, _ds, _au = shard_layouts[s_name]
        t_meta = hdr[ckpt_name]
        if t_meta["shape"] != t["shape"]:
            raise ValueError(f"Shape mismatch for {ckpt_name}: file has {t_meta['shape']}, spec has {t['shape']}")
        if t_meta["dtype"] not in (_EDITABLE_DTYPES | frozenset(("F8_E4M3",))):
            raise ValueError(f"Unsupported safetensors dtype {t_meta['dtype']!r} for {ckpt_name}")
        if t_meta["dtype"] == "F8_E4M3":
            for cand_suffix in ("_scale_inv", "_scale"):
                cand_key = ckpt_name + cand_suffix
                if cand_key in tensor_to_shard:
                    if cand_key in claimed_scales:
                        raise ValueError(
                            f"FP8 scale tensor {cand_key} claimed by multiple targets: "
                            f"{claimed_scales[cand_key]} and {ckpt_name}"
                        )
                    claimed_scales[cand_key] = ckpt_name
                    scale_info_for_target[ckpt_name] = (cand_key, tensor_to_shard[cand_key])
                    break
        targets_by_shard.setdefault(s_name, []).append(t)

    out_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{out_dir.name}.", suffix=".hfqpatch", dir=out_dir.parent))
    try:
        for entry in entries:
            if entry.is_file() and entry.suffix != ".safetensors":
                shutil.copyfile(entry, staging / entry.name)

        removed_scale_keys: set[str] = set()
        promoted_hf_modules: list[str] = []
        edited_records: list[dict[str, Any]] = []
        untouched_tensors_verified = 0
        total_tensors_verified = 0

        # Phase 1: Compute all edited weights and cross-shard FP8 scale updates/removals up front
        # so companion scale tensors stored in a different shard (earlier or later alphabetically)
        # are decoded accurately and rewritten/removed cleanly.
        edited_tensors_by_shard: dict[str, dict[str, tuple[str, list[int], bytes, str]]] = {}
        updated_scales_by_shard: dict[str, dict[str, tuple[str, list[int], bytes, str]]] = {}
        scales_to_remove_by_shard: dict[str, set[str]] = {}

        for s_name in sorted(targets_by_shard):
            s_path = shards[s_name]
            hdr, data_start, _src_audit = shard_layouts[s_name]
            for target in targets_by_shard[s_name]:
                t_name = target["checkpoint_name"]
                t_meta = hdr[t_name]
                rows, cols = target["shape"]
                src_dtype = t_meta["dtype"]
                src_raw = _read_tensor_bytes(s_path, hdr, data_start, t_name)
                src_sha = hashlib.sha256(src_raw).hexdigest()

                if src_dtype == "F8_E4M3":
                    scale_entry = scale_info_for_target.get(t_name)
                    if scale_entry is not None:
                        scale_key, scale_shard = scale_entry
                        scale_hdr, scale_data_start, _scale_audit = shard_layouts[scale_shard]
                        s_meta = scale_hdr[scale_key]
                        s_raw = _read_tensor_bytes(shards[scale_shard], scale_hdr, scale_data_start, scale_key)
                        mat = _decode_fp8_tensor_with_scale(
                            src_raw, rows, cols, s_raw, s_meta["dtype"], s_meta["shape"]
                        )
                    else:
                        scale_key = None
                        scale_shard = None
                        s_meta = None
                        mat = _decode_fp8_tensor_with_scale(src_raw, rows, cols, None, None, None)

                    delta_frob = _apply_rank1_edit_inplace(
                        mat, target["direction_u"], target["selected_columns"], float(target["alpha"])
                    )
                    if promote_fp8_to_bf16:
                        dst_dtype = "BF16"
                        dst_raw = quantize_ggml_2d(mat, "BF16")
                        if scale_key is not None and scale_shard is not None:
                            removed_scale_keys.add(scale_key)
                            scales_to_remove_by_shard.setdefault(scale_shard, set()).add(scale_key)
                        promoted_hf_modules.append(target["hf_module_name"])
                    else:
                        dst_dtype = "F8_E4M3"
                        dst_raw, new_s_raw = _encode_fp8_tensor_with_scale(
                            mat,
                            s_meta["dtype"] if s_meta is not None else None,
                            s_meta["shape"] if s_meta is not None else None,
                        )
                        if (
                            scale_key is not None
                            and scale_shard is not None
                            and new_s_raw is not None
                            and s_meta is not None
                        ):
                            updated_scales_by_shard.setdefault(scale_shard, {})[scale_key] = (
                                s_meta["dtype"],
                                list(s_meta["shape"]),
                                new_s_raw,
                                hashlib.sha256(new_s_raw).hexdigest(),
                            )
                else:
                    mat = _decode_raw_tensor_f32_py(src_raw, src_dtype, rows, cols)
                    delta_frob = _apply_rank1_edit_inplace(
                        mat, target["direction_u"], target["selected_columns"], float(target["alpha"])
                    )
                    dst_dtype = src_dtype
                    dst_raw = quantize_ggml_2d(mat, dst_dtype)

                dst_sha = hashlib.sha256(dst_raw).hexdigest()
                if dst_dtype == src_dtype and dst_sha == src_sha:
                    raise ValueError(f"Patched safetensors tensor {t_name} resulted in a no-op")
                edited_tensors_by_shard.setdefault(s_name, {})[t_name] = (
                    dst_dtype,
                    [rows, cols],
                    dst_raw,
                    dst_sha,
                )
                edited_records.append(
                    {
                        "shard": s_name,
                        "checkpoint_name": t_name,
                        "hf_module_name": target["hf_module_name"],
                        "shape": [rows, cols],
                        "selected_column_count": len(target["selected_columns"]),
                        "alpha": float(target["alpha"]),
                        "source_dtype": src_dtype,
                        "target_dtype": dst_dtype,
                        "promoted_precision": dst_dtype != src_dtype,
                        "fp32_applied_delta_frobenius_norm": round(float(delta_frob), 6),
                        "source_tensor_sha256": src_sha,
                        "target_tensor_sha256": dst_sha,
                    }
                )

        # Phase 2: Copy untouched shards verbatim and rewrite only shards with edited weights or scales.
        for s_name in sorted(shards):
            s_path = shards[s_name]
            hdr, data_start, src_audit = shard_layouts[s_name]
            staged_shard = staging / s_name
            shard_edits = edited_tensors_by_shard.get(s_name, {})
            shard_scale_updates = updated_scales_by_shard.get(s_name, {})
            shard_scale_removals = scales_to_remove_by_shard.get(s_name, set())
            if not shard_edits and not shard_scale_updates and not shard_scale_removals:
                shutil.copyfile(s_path, staged_shard)
                fresh = audit_safetensors_pure(staged_shard)
                if fresh != src_audit:
                    raise ValueError(f"Fresh-load verification failed for untouched shard {s_name}")
                untouched_tensors_verified += len(src_audit["tensors"])
                total_tensors_verified += len(src_audit["tensors"])
                continue

            new_tensors: dict[str, tuple[str, list[int], bytes]] = {}
            expected_untouched: dict[str, dict[str, Any]] = {}
            expected_edited_shas: dict[str, tuple[str, str]] = {}

            for t_name, t_meta in hdr.items():
                if t_name == "__metadata__":
                    continue
                if t_name in shard_scale_removals:
                    continue
                if t_name in shard_edits:
                    e_dt, e_shape, e_raw, e_sha = shard_edits[t_name]
                    new_tensors[t_name] = (e_dt, e_shape, e_raw)
                    expected_edited_shas[t_name] = (e_dt, e_sha)
                elif t_name in shard_scale_updates:
                    s_dt, s_shape, s_raw, s_sha = shard_scale_updates[t_name]
                    new_tensors[t_name] = (s_dt, s_shape, s_raw)
                    expected_edited_shas[t_name] = (s_dt, s_sha)
                else:
                    raw = _read_tensor_bytes(s_path, hdr, data_start, t_name)
                    new_tensors[t_name] = (t_meta["dtype"], list(t_meta["shape"]), raw)
                    expected_untouched[t_name] = src_audit["tensors"][t_name]

            raw_meta = hdr.get("__metadata__")
            meta_dict = {str(k): str(v) for k, v in raw_meta.items()} if isinstance(raw_meta, Mapping) else None
            fresh = write_safetensors_pure(staged_shard, new_tensors, metadata=meta_dict)
            for r_name in shard_scale_removals:
                if r_name in fresh["tensors"]:
                    raise ValueError(f"Removed FP8 scale tensor {r_name} still present in {s_name}")
            for u_name, u_info in expected_untouched.items():
                if fresh["tensors"].get(u_name) != u_info:
                    raise ValueError(f"Fresh-load untouched tensor drifted in {s_name}:{u_name}")
            for e_name, (e_dt, e_sha) in expected_edited_shas.items():
                got = fresh["tensors"].get(e_name)
                if got is None or got["dtype"] != e_dt or got["sha256"] != e_sha:
                    raise ValueError(f"Fresh-load edited tensor mismatch in {s_name}:{e_name}")
            untouched_tensors_verified += len(expected_untouched)
            total_tensors_verified += len(fresh["tensors"])

        # Update model.safetensors.index.json if obsolete FP8 scale tensors were removed
        index_path = staging / "model.safetensors.index.json"
        if removed_scale_keys and index_path.is_file():
            idx_obj = _load_json_strict(index_path)
            wmap = idx_obj.get("weight_map")
            if isinstance(wmap, dict):
                for rk in removed_scale_keys:
                    wmap.pop(rk, None)
                index_path.write_text(
                    json.dumps(idx_obj, indent=2, sort_keys=True, allow_nan=False) + "\n",
                    encoding="utf-8",
                )

        # Update config.json quantization_config ignore list when FP8 tensors were promoted to BF16
        config_path = staging / "config.json"
        if promoted_hf_modules and config_path.is_file():
            cfg = _load_json_strict(config_path)
            qcfg = cfg.get("quantization_config")
            if isinstance(qcfg, dict):
                for key in ("modules_to_not_convert", "ignore"):
                    if key in qcfg and isinstance(qcfg[key], list):
                        existing = list(qcfg[key])
                        for mod in promoted_hf_modules:
                            if mod not in existing:
                                existing.append(mod)
                        qcfg[key] = existing
                if "modules_to_not_convert" not in qcfg and "ignore" not in qcfg:
                    qcfg["modules_to_not_convert"] = sorted(set(promoted_hf_modules))
                config_path.write_text(
                    json.dumps(cfg, indent=2, sort_keys=True, allow_nan=False) + "\n",
                    encoding="utf-8",
                )

        receipt: dict[str, Any] = {
            "schema": HF_QUANT_PATCH_RECEIPT_SCHEMA,
            "claim_scope": QUANT_PATCH_CLAIM_SCOPE,
            "empirical_quant_gate_g2_passed": False,
            "functional_spec_sha256": spec["spec_sha256"],
            "source_bf16_repair_validated": bool(spec["source_bf16_repair_validated"]),
            "input_model_dir": str(in_dir),
            "output_dir": str(out_dir),
            "promote_fp8_to_bf16": bool(promote_fp8_to_bf16),
            "promoted_hf_modules": sorted(set(promoted_hf_modules)),
            "removed_scale_tensors": sorted(removed_scale_keys),
            "total_tensors_verified": total_tensors_verified,
            "untouched_tensors_verified": untouched_tensors_verified,
            "edited_tensor_count": len(edited_records),
            "edited_tensors": edited_records,
        }
        receipt["receipt_sha256"] = _digest_object(receipt)
        (staging / "hf_quant_patch_apply_receipt.json").write_text(
            json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        _promote_directory(staging, out_dir)
        return receipt
    finally:
        if staging.exists():
            shutil.rmtree(staging, ignore_errors=True)


__all__ = [
    "FUNCTIONAL_PATCH_SPEC_SCHEMA",
    "FUNCTIONAL_PATCH_SPEC_FILENAME",
    "GGUF_PATCH_RECEIPT_SCHEMA",
    "HF_QUANT_PATCH_RECEIPT_SCHEMA",
    "QUANT_PATCH_CLAIM_SCOPE",
    "GGML_TYPE_INFO",
    "GGML_NAME_TO_TYPE",
    "SUPPORTED_GGUF_DEQUANT_TYPES",
    "SUPPORTED_GGUF_PROMOTE_MODES",
    "build_functional_patch_spec",
    "validate_functional_patch_spec",
    "extract_functional_patch_spec",
    "ggml_tensor_nbytes",
    "dequantize_ggml_2d",
    "quantize_ggml_2d",
    "read_gguf_layout",
    "write_gguf_file",
    "apply_functional_patch_to_gguf",
    "apply_functional_patch_to_safetensors",
]
