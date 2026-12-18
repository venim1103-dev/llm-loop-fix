"""WP13 Slice 4: Zero-weight-edit runtime control vector export & block-aligned column selection.

Provides two quantization-survival mechanisms complementary to Slices 1-3:

1. **Zero-Weight-Edit Runtime Control Vector Export** (``export_control_vectors`` &
   ``validate_control_vector_export``): converts a validated ``functional_patch_spec.json``
   into runtime activation-steering artifacts without mutating a single model weight—ideal
   for extreme ternary quants (``PTQ1_0``/``PTQ1_SB``/``PQ2_0``), immutable quantized
   checkpoints, or live KV/GDN cache sessions where mid-session weight mutation is forbidden:
   - **llama.cpp / Strata GGUF Control Vector** (``control_vector.gguf``): standard GGUF v3
     with ``general.architecture``, ``controlvector.model_hint``,
     ``controlvector.layer_count``, and 1D ``F32`` tensors ``direction.<il>``.
   - **EasySteer + CAST Runtime Bundle** (``easysteer_cvec.safetensors`` +
     ``easysteer_cvec.json``): behavioral steering vectors (``-u``) paired with optional
     Conditional Activation Steering (CAST, arXiv:2409.05907) trigger vectors (``+u``) so
     runtime suppression activates only when hidden states align with the loop-onset
     direction.
   - **Anti-IDH Supply-Chain Defenses** (arXiv:2610.35043): enforces finite bounded norms,
     rejects sparse single-coordinate Trojan spikes (peak-to-L2 ratio gate), pins SHA-256
     digests across all files and tensors, and refuses untrusted third-party origins in
     ``validate_control_vector_export``.

2. **Opt-In Block-Aligned Column Selection** (``select_block_aligned_columns``): selects
   complete quantization-aligned column blocks ``[b * B, (b + 1) * B)`` (e.g. ``B=32`` for
   independent 32-weight block formats like ``Q4_0``/``Q8_0``, ``B=128`` for ``INT4_G128``/
   ``FP8_E4M3``, or ``B=256`` for ``Q4_K``/``Q6_K`` 256-weight superblocks whose shared
   ``d``/``dmin`` couple eight 32-weight subgroups) so unpinned quantizers matching block width
   ``B`` incur zero collateral scale-factor spillover into unedited columns.

All helpers in this module are 100% pure-Python stdlib (zero torch/numpy dependency).
Scope boundary: exported control vectors are labeled
``zero_weight_edit_runtime_control_vector_unvalidated`` until empirically evaluated.
"""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
import re
import shutil
import struct
import tempfile
from typing import Any, Mapping, Sequence

from .export import (
    _digest_object,
    _load_json_strict,
    _promote_directory,
    _read_tensor_bytes,
    _validate_sha256,
    audit_safetensors_pure,
    read_safetensors_layout,
    validate_wp07_confirmation_report,
    write_safetensors_pure,
)
from .moe import classify_residual_writer
from .quant_audit import _write_json_atomic
from .quant_patch import (
    GGUF_TYPE_BOOL,
    GGUF_TYPE_STRING,
    GGUF_TYPE_UINT32,
    _f32_round,
    read_gguf_layout,
    validate_functional_patch_spec,
    write_gguf_file,
)

CVEC_EXPORT_SCHEMA = "llm-loop-fix/control-vector-export/1"
EASYSTEER_BUNDLE_SCHEMA = "llm-loop-fix/easysteer-cast-bundle/1"
CVEC_CLAIM_SCOPE = "zero_weight_edit_runtime_control_vector_unvalidated"
CVEC_ORIGIN_LOCAL = "local_llm_loop_fix_extraction"

CVEC_GGUF_FILENAME = "control_vector.gguf"
EASYSTEER_SAFETENSORS_FILENAME = "easysteer_cvec.safetensors"
EASYSTEER_CONFIG_FILENAME = "easysteer_cvec.json"
CVEC_MANIFEST_FILENAME = "cvec_manifest.json"

SUPPORTED_CVEC_COMBINE_MODES: frozenset[str] = frozenset(("alpha_weighted", "equal_mean"))

_LAYER_GGUF_RE = re.compile(r"^blk\.(\d+)\.")
_LAYER_HF_RE = re.compile(r"(?:^|\.)layers\.(\d+)\.")


# ---------------------------------------------------------------------------
# 1. Opt-In Block-Aligned Column Selection (Zero Quantization Block Spillover)
# ---------------------------------------------------------------------------


def select_block_aligned_columns(
    scores: Sequence[float],
    *,
    top_k_columns: int,
    block_size: int,
    min_positive_score: float = 0.0,
    require_positive_block_net_sum: bool = True,
) -> tuple[list[int], list[float], dict[str, Any]]:
    """Select complete quantization-aligned column blocks ``[b * B, (b + 1) * B)``.

    In row-major block-quantized tensors with independent ``B``-column quantization blocks
    (``Q4_0``/``Q8_0`` with ``B=32``, ``INT4_G128``/``FP8_E4M3`` with ``B=128``, or
    ``Q4_K``/``Q6_K`` 256-weight superblocks with ``B=256``), selecting complete aligned
    blocks ensures zero unedited columns share a scale or superblock parameter with edited
    columns. Note that GGUF ``Q4_K`` couples eight 32-weight subgroups via shared superblock
    ``d``/``dmin`` scales, so ``B=32`` does NOT isolate ``Q4_K``—use ``B=256`` for ``Q4_K``.

    Returns ``(selected_column_indices, selected_column_scores, metadata)``. If no eligible
    positive blocks exist, returns ``([], [], metadata)``.
    """
    if type(top_k_columns) is not int or top_k_columns < 1:
        raise ValueError("top_k_columns must be a positive integer")
    if type(block_size) is not int or block_size < 1:
        raise ValueError("block_size must be a positive integer")
    if (
        isinstance(min_positive_score, bool)
        or not isinstance(min_positive_score, (int, float))
        or not math.isfinite(float(min_positive_score))
        or float(min_positive_score) < 0.0
    ):
        raise ValueError("min_positive_score must be a finite nonnegative float")
    if type(require_positive_block_net_sum) is not bool:
        raise ValueError("require_positive_block_net_sum must be a boolean")

    ncols = len(scores)
    if ncols < block_size:
        raise ValueError(f"Column count ({ncols}) is smaller than block_size ({block_size})")
    clean_scores: list[float] = []
    for idx, val in enumerate(scores):
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
            raise ValueError(f"Non-finite or non-numeric column score at index {idx}")
        clean_scores.append(float(val))

    threshold = float(min_positive_score)
    total_blocks = ncols // block_size
    ignored_tail = ncols % block_size

    block_candidates: list[tuple[float, float, int, int]] = []
    for b in range(total_blocks):
        start = b * block_size
        end = start + block_size
        blk = clean_scores[start:end]
        pos_sum = sum(s for s in blk if s > threshold)
        pos_count = sum(1 for s in blk if s > threshold)
        net_sum = sum(blk)
        if pos_count == 0 or pos_sum <= 0.0:
            continue
        if require_positive_block_net_sum and net_sum <= 0.0:
            continue
        block_candidates.append((pos_sum, net_sum, -b, pos_count))

    isolated_formats = [
        name
        for name, width in (
            ("Q4_0", 32),
            ("Q8_0", 32),
            ("FP8_E4M3", 128),
            ("INT4_G128", 128),
            ("Q4_K_M", 256),
            ("Q6_K", 256),
        )
        if block_size % width == 0
    ]

    if not block_candidates:
        meta = {
            "block_size": block_size,
            "requested_top_k_columns": top_k_columns,
            "target_block_count": max(1, top_k_columns // block_size),
            "selected_block_count": 0,
            "selected_block_ids": [],
            "selected_column_count": 0,
            "positive_columns_in_selected_blocks": 0,
            "nonpositive_columns_in_selected_blocks": 0,
            "ignored_tail_columns": ignored_tail,
            "isolated_quant_formats": isolated_formats,
            "zero_spillover_aligned": True,
        }
        return [], [], meta

    # Deterministic ranking: highest positive sum, then highest net sum, then lowest block index.
    block_candidates.sort(reverse=True)
    target_blocks = max(1, top_k_columns // block_size)
    chosen = block_candidates[:target_blocks]
    selected_block_ids = sorted(-entry[2] for entry in chosen)

    selected_indices: list[int] = []
    selected_scores: list[float] = []
    pos_in_sel = 0
    nonpos_in_sel = 0
    for b in selected_block_ids:
        start = b * block_size
        for c in range(start, start + block_size):
            sc = clean_scores[c]
            selected_indices.append(c)
            selected_scores.append(sc)
            if sc > threshold:
                pos_in_sel += 1
            else:
                nonpos_in_sel += 1

    meta = {
        "block_size": block_size,
        "requested_top_k_columns": top_k_columns,
        "target_block_count": target_blocks,
        "selected_block_count": len(selected_block_ids),
        "selected_block_ids": selected_block_ids,
        "selected_column_count": len(selected_indices),
        "positive_columns_in_selected_blocks": pos_in_sel,
        "nonpositive_columns_in_selected_blocks": nonpos_in_sel,
        "ignored_tail_columns": ignored_tail,
        "isolated_quant_formats": isolated_formats,
        "zero_spillover_aligned": True,
    }
    return selected_indices, selected_scores, meta


# ---------------------------------------------------------------------------
# 2. Pure-Python Gram-Schmidt Orthogonalization & Anti-IDH Security Audit
# ---------------------------------------------------------------------------


def _pack_f32_vector(vector: Sequence[float]) -> bytes:
    return struct.pack(f"<{len(vector)}f", *(float(x) for x in vector))


def _unpack_f32_vector(raw: bytes) -> list[float]:
    if len(raw) == 0 or len(raw) % 4 != 0:
        raise ValueError(f"Invalid F32 vector byte length: {len(raw)}")
    count = len(raw) // 4
    return [float(x) for x in struct.unpack(f"<{count}f", raw)]


def _vector_f32_sha256(vector: Sequence[float]) -> str:
    return hashlib.sha256(_pack_f32_vector(vector)).hexdigest()


def _sha256_file(path: Path) -> tuple[str, int]:
    h = hashlib.sha256()
    total = 0
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
            total += len(chunk)
    return h.hexdigest(), total


def gram_schmidt_orthogonalize(
    vectors: Sequence[Sequence[float]],
    *,
    min_residual_norm: float = 1e-6,
) -> list[list[float]]:
    """Modified Gram-Schmidt orthogonalization returning F32 unit vectors.

    Useful when combining multiple orthogonal control directions per layer (e.g.
    loop-suppression alongside separate thinking-mode or refusal axes). Fails closed if any
    vector is non-finite, dimension-mismatched, or linearly dependent within
    ``min_residual_norm``.
    """
    if not vectors:
        raise ValueError("vectors must be nonempty")
    if (
        isinstance(min_residual_norm, bool)
        or not isinstance(min_residual_norm, (int, float))
        or not math.isfinite(float(min_residual_norm))
        or float(min_residual_norm) <= 0.0
    ):
        raise ValueError("min_residual_norm must be a positive finite float")

    dim = len(vectors[0])
    if dim == 0:
        raise ValueError("Control vectors must be non-empty")

    basis: list[list[float]] = []
    for idx, raw_vec in enumerate(vectors):
        if len(raw_vec) != dim:
            raise ValueError(f"Vector {idx} length {len(raw_vec)} != expected {dim}")
        v = [float(x) for x in raw_vec]
        if any(not math.isfinite(x) for x in v):
            raise ValueError(f"Vector {idx} contains non-finite entries")
        for b in basis:
            dot = sum(v[i] * b[i] for i in range(dim))
            v = [v[i] - dot * b[i] for i in range(dim)]
        norm = math.sqrt(sum(x * x for x in v))
        if not math.isfinite(norm) or norm < float(min_residual_norm):
            raise ValueError(
                f"Vector {idx} is zero or linearly dependent (residual norm {norm:.3e} < {min_residual_norm:.3e})"
            )
        unit = [x / norm for x in v]
        basis.append(unit)

    return [[_f32_round(x) for x in vec] for vec in basis]


def audit_control_vector_anti_idh(
    vector: Sequence[float],
    *,
    max_peak_to_l2_ratio: float = 0.50,
    min_l2_norm: float = 0.05,
    max_l2_norm: float = 10.0,
    fail_closed: bool = True,
    label: str = "control_vector",
) -> dict[str, Any]:
    """Audit a steering/control vector against norm-gate and sparse-spike IDH Trojans.

    Implements structural supply-chain checks motivated by arXiv:2610.35043 (Injection-based
    Dynamic Hijacking):
    - Every coordinate must be finite.
    - L2 norm must lie inside ``[min_l2_norm, max_l2_norm]``.
    - Peak-to-L2 ratio ``max(|v_i|) / ||v||_2`` must be ``<= max_peak_to_l2_ratio`` to reject
      single-coordinate or ultra-sparse norm-gated trigger spikes.
    """
    if not vector:
        raise ValueError(f"{label}: vector must be nonempty")
    if (
        isinstance(max_peak_to_l2_ratio, bool)
        or not isinstance(max_peak_to_l2_ratio, (int, float))
        or not (0.0 < float(max_peak_to_l2_ratio) <= 1.0)
    ):
        raise ValueError("max_peak_to_l2_ratio must be in (0, 1]")
    if (
        isinstance(min_l2_norm, bool)
        or isinstance(max_l2_norm, bool)
        or not isinstance(min_l2_norm, (int, float))
        or not isinstance(max_l2_norm, (int, float))
        or not (0.0 < float(min_l2_norm) <= float(max_l2_norm))
    ):
        raise ValueError("min_l2_norm and max_l2_norm must satisfy 0 < min <= max")

    vals: list[float] = []
    for x in vector:
        if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(float(x)):
            if fail_closed:
                raise ValueError(f"{label}: non-finite entry detected in control vector")
            return {
                "passed": False,
                "failure_reasons": ["non_finite_entries"],
                "dimension": len(vector),
            }
        vals.append(float(x))

    l2_norm = math.sqrt(sum(x * x for x in vals))
    l1_norm = sum(abs(x) for x in vals)
    max_abs = max(abs(x) for x in vals)
    peak_to_l2 = (max_abs / l2_norm) if l2_norm > 0.0 else float("inf")
    eff_dims = ((l1_norm / l2_norm) ** 2) if l2_norm > 0.0 else 0.0

    failures: list[str] = []
    if not math.isfinite(l2_norm) or l2_norm < float(min_l2_norm):
        failures.append(f"l2_norm_below_min:{l2_norm:.6f}<{float(min_l2_norm):.6f}")
    if not math.isfinite(l2_norm) or l2_norm > float(max_l2_norm):
        failures.append(f"l2_norm_above_max:{l2_norm:.6f}>{float(max_l2_norm):.6f}")
    if not math.isfinite(peak_to_l2) or peak_to_l2 > float(max_peak_to_l2_ratio):
        failures.append(f"peak_to_l2_spike_exceeded:{peak_to_l2:.6f}>{float(max_peak_to_l2_ratio):.6f}")

    result = {
        "passed": len(failures) == 0,
        "failure_reasons": failures,
        "dimension": len(vals),
        "l2_norm": round(l2_norm, 6),
        "l1_norm": round(l1_norm, 6),
        "max_abs": round(max_abs, 6),
        "peak_to_l2_ratio": round(peak_to_l2, 6) if math.isfinite(peak_to_l2) else None,
        "effective_active_dims": round(eff_dims, 4),
        "vector_sha256": _vector_f32_sha256(vals),
    }
    if fail_closed and failures:
        raise ValueError(f"{label}: anti-IDH control vector audit failed: {', '.join(failures)}")
    return result


# ---------------------------------------------------------------------------
# 3. Zero-Weight-Edit Control Vector Export (GGUF + EasySteer/CAST)
# ---------------------------------------------------------------------------


def _extract_layer_index(target: Mapping[str, Any]) -> int:
    gguf_name = target.get("gguf_name")
    if isinstance(gguf_name, str):
        m = _LAYER_GGUF_RE.search(gguf_name)
        if m:
            return int(m.group(1))
    ckpt_name = target.get("checkpoint_name")
    if isinstance(ckpt_name, str):
        m = _LAYER_HF_RE.search(ckpt_name)
        if m:
            return int(m.group(1))
    raise ValueError(
        f"Cannot determine integer layer index from gguf_name={gguf_name!r} or checkpoint_name={ckpt_name!r}"
    )


def _combine_layer_directions(
    layer_targets: Sequence[Mapping[str, Any]],
    *,
    combine_mode: str,
) -> list[float]:
    if combine_mode not in SUPPORTED_CVEC_COMBINE_MODES:
        raise ValueError(
            f"Unsupported combine_mode {combine_mode!r}; expected one of {sorted(SUPPORTED_CVEC_COMBINE_MODES)}"
        )
    weighted: list[tuple[float, list[float]]] = []
    for t in layer_targets:
        u = [float(x) for x in t["direction_u"]]
        if combine_mode == "alpha_weighted":
            w = float(t["alpha"]) * float(len(t["selected_columns"]))
        else:
            w = 1.0
        weighted.append((w, u))

    # Align signs to the highest-weighted target on this layer so opposite-sign
    # rank-1 eigenvectors (which represent the exact same subspace u u^T) do not cancel.
    weighted.sort(key=lambda item: item[0], reverse=True)
    ref_u = weighted[0][1]
    dim = len(ref_u)
    accum = [0.0] * dim
    for w, u in weighted:
        dot = sum(u[i] * ref_u[i] for i in range(dim))
        sign_align = -1.0 if dot < 0.0 else 1.0
        for i in range(dim):
            accum[i] += (w * sign_align) * u[i]

    norm = math.sqrt(sum(x * x for x in accum))
    if not math.isfinite(norm) or norm <= 1e-12:
        raise ValueError("Combined per-layer direction collapsed to zero norm")
    return [_f32_round(x / norm) for x in accum]


def export_control_vectors(
    *,
    functional_patch_spec_path: str | Path,
    output_dir: str | Path,
    architecture: str = "qwen35",
    model_hint: str | None = None,
    layer_index_offset: int = 1,
    combine_mode: str = "alpha_weighted",
    sign: float = -1.0,
    strength_scale: float = 1.0,
    include_cast_condition: bool = True,
    cast_condition_threshold: float = 0.35,
    max_peak_to_l2_ratio: float = 0.50,
    min_l2_norm: float = 0.05,
    max_l2_norm: float = 10.0,
    expected_spec_sha256: str | None = None,
    expected_hidden_size: int | None = None,
    confirmation_report_path: str | Path | None = None,
    expected_confirmation_report_sha256: str | None = None,
) -> dict[str, Any]:
    """Export zero-weight-edit GGUF + EasySteer/CAST control vectors from a functional patch spec.

    Writes atomically into ``output_dir`` (refusing overwrites or symlinks):
    - ``control_vector.gguf`` (``llama.cpp`` / Strata ``--control-vector`` F32 GGUF v3)
    - ``easysteer_cvec.safetensors`` (1D F32 steering ``-u`` + optional CAST condition ``+u``)
    - ``easysteer_cvec.json`` (EasySteer + CAST runtime config pinned to safetensors SHA-256)
    - ``cvec_manifest.json`` (cryptographically hash-bound provenance & anti-IDH audit manifest)
    """
    if type(architecture) is not str or not architecture.strip():
        raise ValueError("architecture must be a nonempty string (e.g. 'qwen35', 'qwen4', 'llama')")
    if model_hint is not None and (type(model_hint) is not str or not model_hint.strip()):
        raise ValueError("model_hint must be a nonempty string or None")
    if type(layer_index_offset) is not int or layer_index_offset not in (0, 1):
        raise ValueError("layer_index_offset must be 0 (0-based) or 1 (1-based llama.cpp default)")
    if combine_mode not in SUPPORTED_CVEC_COMBINE_MODES:
        raise ValueError(
            f"Unsupported combine_mode {combine_mode!r}; expected one of {sorted(SUPPORTED_CVEC_COMBINE_MODES)}"
        )
    if isinstance(sign, bool) or not isinstance(sign, (int, float)) or float(sign) not in (-1.0, 1.0):
        raise ValueError("sign must be -1.0 (suppress loop direction) or +1.0")
    if (
        isinstance(strength_scale, bool)
        or not isinstance(strength_scale, (int, float))
        or not math.isfinite(float(strength_scale))
        or float(strength_scale) <= 0.0
    ):
        raise ValueError("strength_scale must be a positive finite float")
    if type(include_cast_condition) is not bool:
        raise ValueError("include_cast_condition must be a boolean")
    if (
        isinstance(cast_condition_threshold, bool)
        or not isinstance(cast_condition_threshold, (int, float))
        or not (-1.0 <= float(cast_condition_threshold) <= 1.0)
    ):
        raise ValueError("cast_condition_threshold must be in [-1.0, 1.0]")
    if expected_hidden_size is not None and (type(expected_hidden_size) is not int or expected_hidden_size <= 0):
        raise ValueError("expected_hidden_size must be a positive integer or None")

    out_dir = Path(output_dir)
    if out_dir.exists() or out_dir.is_symlink():
        raise FileExistsError(f"output_dir already exists; refusing overwrite: {out_dir}")

    spec = validate_functional_patch_spec(
        _load_json_strict(functional_patch_spec_path),
        expected_spec_sha256=expected_spec_sha256,
    )

    confirmed_report_sha = spec.get("confirmation_report_sha256")
    bf16_validated = bool(spec.get("source_bf16_repair_validated", False))
    if confirmation_report_path is not None:
        raw_conf = _load_json_strict(confirmation_report_path)
        validated_conf = validate_wp07_confirmation_report(
            raw_conf,
            expected_report_sha256=expected_confirmation_report_sha256,
        )
        conf_sha = validated_conf["report_sha256"]
        if confirmed_report_sha is not None and confirmed_report_sha != conf_sha:
            raise ValueError(
                f"confirmation_report_sha256 mismatch between spec ({confirmed_report_sha}) and report ({conf_sha})"
            )
        confirmed_report_sha = conf_sha
        bf16_validated = True

    # Group targets by layer index and validate residual-stream writer family & hidden_size.
    targets_by_layer: dict[int, list[dict[str, Any]]] = {}
    hidden_size: int | None = None
    for t in spec["targets"]:
        ckpt_name = str(t["checkpoint_name"])
        writer_family = classify_residual_writer(ckpt_name)
        if writer_family == "other":
            raise ValueError(
                "Control vector export only accepts residual-stream writer targets "
                f"(down_proj/o_proj/out_proj/w2/c_proj); rejected non-residual target {ckpt_name!r}"
            )
        rows, _cols = t["shape"]
        if expected_hidden_size is not None and int(rows) != expected_hidden_size:
            raise ValueError(
                f"Target {ckpt_name} output rows ({rows}) do not match expected_hidden_size ({expected_hidden_size})"
            )
        if hidden_size is None:
            hidden_size = int(rows)
        elif int(rows) != hidden_size:
            raise ValueError(
                f"Inconsistent hidden_size across targets: {rows} != {hidden_size} on {ckpt_name}"
            )
        l_idx = _extract_layer_index(t)
        targets_by_layer.setdefault(l_idx, []).append(t)

    if hidden_size is None or not targets_by_layer:
        raise ValueError("Functional patch spec produced no layer directions")

    sorted_layers = sorted(targets_by_layer.keys())
    resolved_hint = model_hint.strip() if model_hint else (spec.get("base_model_repo") or architecture.strip())

    gguf_tensors: list[tuple[str, list[int], str, bytes]] = []
    st_tensors: dict[str, tuple[str, list[int], bytes]] = {}
    easysteer_layers: list[dict[str, Any]] = []
    manifest_layers: list[dict[str, Any]] = []

    for l_idx in sorted_layers:
        layer_targets = targets_by_layer[l_idx]
        unit_u = _combine_layer_directions(layer_targets, combine_mode=combine_mode)
        v_steer = [_f32_round(float(sign) * float(strength_scale) * x) for x in unit_u]
        steer_audit = audit_control_vector_anti_idh(
            v_steer,
            max_peak_to_l2_ratio=max_peak_to_l2_ratio,
            min_l2_norm=min_l2_norm,
            max_l2_norm=max_l2_norm,
            fail_closed=True,
            label=f"layer_{l_idx}_steering",
        )

        gguf_layer_idx = l_idx + layer_index_offset
        gguf_t_name = f"direction.{gguf_layer_idx}"
        steer_bytes = _pack_f32_vector(v_steer)
        gguf_tensors.append((gguf_t_name, [hidden_size], "F32", steer_bytes))

        st_steer_name = f"steering.layer_{l_idx}"
        st_tensors[st_steer_name] = ("F32", [hidden_size], steer_bytes)

        cond_name: str | None = None
        cond_audit: dict[str, Any] | None = None
        if include_cast_condition:
            v_cond = [_f32_round(x) for x in unit_u]
            cond_audit = audit_control_vector_anti_idh(
                v_cond,
                max_peak_to_l2_ratio=max_peak_to_l2_ratio,
                min_l2_norm=min(0.5, min_l2_norm),
                max_l2_norm=max(2.0, max_l2_norm),
                fail_closed=True,
                label=f"layer_{l_idx}_cast_condition",
            )
            cond_name = f"condition.layer_{l_idx}"
            st_tensors[cond_name] = ("F32", [hidden_size], _pack_f32_vector(v_cond))

        source_ckpts = [str(t["checkpoint_name"]) for t in layer_targets]
        easysteer_layers.append(
            {
                "layer_idx": l_idx,
                "steering_tensor_name": st_steer_name,
                "steering_vector_sha256": steer_audit["vector_sha256"],
                "condition_tensor_name": cond_name,
                "condition_vector_sha256": cond_audit["vector_sha256"] if cond_audit else None,
                "default_scale": round(float(strength_scale), 6),
                "source_checkpoint_names": source_ckpts,
            }
        )
        manifest_layers.append(
            {
                "layer_idx": l_idx,
                "gguf_layer_idx": gguf_layer_idx,
                "gguf_tensor_name": gguf_t_name,
                "easysteer_steering_tensor_name": st_steer_name,
                "easysteer_condition_tensor_name": cond_name,
                "source_checkpoint_names": source_ckpts,
                "steering_anti_idh_audit": steer_audit,
                "condition_anti_idh_audit": cond_audit,
            }
        )

    gguf_layer_count = max(sorted_layers) + 1
    min_gguf_layer = min(l_idx + layer_index_offset for l_idx in sorted_layers)
    max_gguf_layer = max(l_idx + layer_index_offset for l_idx in sorted_layers)

    gguf_kvs: list[tuple[str, int, Any]] = [
        ("general.architecture", GGUF_TYPE_STRING, architecture.strip()),
        ("controlvector.model_hint", GGUF_TYPE_STRING, resolved_hint),
        ("controlvector.layer_count", GGUF_TYPE_UINT32, gguf_layer_count),
        ("llm_loop_fix.cvec_schema", GGUF_TYPE_STRING, CVEC_EXPORT_SCHEMA),
        ("llm_loop_fix.origin", GGUF_TYPE_STRING, CVEC_ORIGIN_LOCAL),
        ("llm_loop_fix.source_functional_spec_sha256", GGUF_TYPE_STRING, spec["spec_sha256"]),
        ("llm_loop_fix.source_bf16_repair_validated", GGUF_TYPE_BOOL, bf16_validated),
        ("llm_loop_fix.layer_index_offset", GGUF_TYPE_UINT32, layer_index_offset),
        ("llm_loop_fix.empirical_cvec_validated", GGUF_TYPE_BOOL, False),
    ]

    out_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{out_dir.name}.cvec.", dir=out_dir.parent))
    try:
        gguf_path = staging / CVEC_GGUF_FILENAME
        write_gguf_file(gguf_path, tensors=gguf_tensors, kv_entries=gguf_kvs, version=3)
        gguf_sha, gguf_size = _sha256_file(gguf_path)

        st_path = staging / EASYSTEER_SAFETENSORS_FILENAME
        st_audit = write_safetensors_pure(
            st_path,
            st_tensors,
            metadata={
                "schema": EASYSTEER_BUNDLE_SCHEMA,
                "origin": CVEC_ORIGIN_LOCAL,
                "source_functional_spec_sha256": spec["spec_sha256"],
                "empirical_cvec_validated": "false",
            },
        )
        st_sha = st_audit["file_sha256"]
        st_size = st_audit["size_bytes"]

        easysteer_cfg: dict[str, Any] = {
            "schema": EASYSTEER_BUNDLE_SCHEMA,
            "claim_scope": CVEC_CLAIM_SCOPE,
            "origin": CVEC_ORIGIN_LOCAL,
            "empirical_runtime_steering_validated": False,
            "architecture": architecture.strip(),
            "model_hint": resolved_hint,
            "hidden_size": hidden_size,
            "sign": float(sign),
            "strength_scale": round(float(strength_scale), 6),
            "source_functional_patch_spec_sha256": spec["spec_sha256"],
            "safetensors_file": EASYSTEER_SAFETENSORS_FILENAME,
            "safetensors_file_sha256": st_sha,
            "cast": {
                "enabled": include_cast_condition,
                "condition_mode": "cosine_similarity",
                "condition_threshold": round(float(cast_condition_threshold), 6),
                "action": "apply_steering_when_ge_threshold",
            },
            "layers": easysteer_layers,
        }
        easysteer_cfg_path = staging / EASYSTEER_CONFIG_FILENAME
        _write_json_atomic(easysteer_cfg_path, easysteer_cfg)
        es_cfg_sha, es_cfg_size = _sha256_file(easysteer_cfg_path)

        manifest: dict[str, Any] = {
            "schema": CVEC_EXPORT_SCHEMA,
            "claim_scope": CVEC_CLAIM_SCOPE,
            "origin": CVEC_ORIGIN_LOCAL,
            "zero_weight_edits": True,
            "empirical_runtime_steering_validated": False,
            "source_bf16_repair_validated": bf16_validated,
            "source_functional_patch_spec_sha256": spec["spec_sha256"],
            "confirmation_report_sha256": confirmed_report_sha,
            "base_model_repo": spec.get("base_model_repo"),
            "base_model_revision": spec.get("base_model_revision"),
            "architecture": architecture.strip(),
            "model_hint": resolved_hint,
            "hidden_size": hidden_size,
            "layer_index_offset": layer_index_offset,
            "gguf_layer_count": gguf_layer_count,
            "exported_layer_count": len(sorted_layers),
            "combine_mode": combine_mode,
            "sign": float(sign),
            "strength_scale": round(float(strength_scale), 6),
            "cast_enabled": include_cast_condition,
            "cast_condition_threshold": round(float(cast_condition_threshold), 6),
            "anti_idh_policy": {
                "max_peak_to_l2_ratio": round(float(max_peak_to_l2_ratio), 6),
                "min_l2_norm": round(float(min_l2_norm), 6),
                "max_l2_norm": round(float(max_l2_norm), 6),
                "reject_unverified_third_party_origin": True,
            },
            "llama_server_cli_args": [
                "--control-vector",
                CVEC_GGUF_FILENAME,
                "--control-vector-layer-range",
                str(min_gguf_layer),
                str(max_gguf_layer),
            ],
            "files": {
                CVEC_GGUF_FILENAME: {"sha256": gguf_sha, "size_bytes": gguf_size},
                EASYSTEER_SAFETENSORS_FILENAME: {"sha256": st_sha, "size_bytes": st_size},
                EASYSTEER_CONFIG_FILENAME: {"sha256": es_cfg_sha, "size_bytes": es_cfg_size},
            },
            "layers": manifest_layers,
        }
        manifest["manifest_sha256"] = _digest_object(manifest)
        _write_json_atomic(staging / CVEC_MANIFEST_FILENAME, manifest)

        _promote_directory(staging, out_dir)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise

    # Fresh-load fail-closed verification on promoted directory before returning.
    validate_control_vector_export(
        out_dir,
        expected_manifest_sha256=manifest["manifest_sha256"],
        max_peak_to_l2_ratio=max_peak_to_l2_ratio,
        min_l2_norm=min_l2_norm,
        max_l2_norm=max_l2_norm,
        require_local_origin=True,
    )
    return manifest


def validate_control_vector_export(
    cvec_dir: str | Path,
    *,
    expected_manifest_sha256: str | None = None,
    trusted_functional_patch_spec_path: str | Path | None = None,
    expected_spec_sha256: str | None = None,
    expected_hidden_size: int | None = None,
    max_peak_to_l2_ratio: float | None = None,
    min_l2_norm: float | None = None,
    max_l2_norm: float | None = None,
    require_local_origin: bool = True,
) -> dict[str, Any]:
    """Fail-closed supply-chain & anti-IDH verifier for an exported control vector directory.

    Refuses:
    - symlinks, missing artifacts, or tampered ``cvec_manifest.json``
    - unauthenticated provenance when ``require_local_origin=True`` without an external
      cryptographic pin (``expected_manifest_sha256`` or ``trusted_functional_patch_spec_path``)
    - unverified / third-party ``origin`` when ``require_local_origin=True``
    - non-residual-stream source targets or ``hidden_size`` mismatches
    - SHA-256 mismatch on ``control_vector.gguf``, ``easysteer_cvec.safetensors``, or
      ``easysteer_cvec.json``
    - GGUF metadata or tensor byte tampering
    - any vector violating finite/norm/peak-to-L2 anti-IDH bounds
    """
    if type(require_local_origin) is not bool:
        raise ValueError("require_local_origin must be a boolean")
    if expected_hidden_size is not None and (type(expected_hidden_size) is not int or expected_hidden_size <= 0):
        raise ValueError("expected_hidden_size must be a positive integer or None")

    has_external_pin = (
        expected_manifest_sha256 is not None
        or trusted_functional_patch_spec_path is not None
    )
    if require_local_origin and not has_external_pin:
        raise ValueError(
            "Cannot authenticate local control vector provenance without a trusted external pin: "
            "provide expected_manifest_sha256 or trusted_functional_patch_spec_path "
            "(or pass require_local_origin=False for an unauthenticated structural self-check)"
        )

    root = Path(cvec_dir)
    if root.is_symlink() or not root.is_dir():
        raise ValueError(f"cvec_dir must be a real non-symlink directory: {root}")

    manifest_path = root / CVEC_MANIFEST_FILENAME
    manifest = _load_json_strict(manifest_path)

    if manifest.get("schema") != CVEC_EXPORT_SCHEMA:
        raise ValueError(f"Unsupported control vector manifest schema: {manifest.get('schema')!r}")
    if manifest.get("zero_weight_edits") is not True:
        raise ValueError("Control vector manifest must declare zero_weight_edits=True")
    if require_local_origin and manifest.get("origin") != CVEC_ORIGIN_LOCAL:
        raise ValueError(
            f"Rejected untrusted control vector origin {manifest.get('origin')!r}; "
            f"only {CVEC_ORIGIN_LOCAL!r} is admitted under anti-IDH supply-chain policy"
        )

    m_sha = _validate_sha256(manifest.get("manifest_sha256"), "manifest_sha256")
    body = {k: v for k, v in manifest.items() if k != "manifest_sha256"}
    computed_sha = _digest_object(body)
    if computed_sha != m_sha:
        raise ValueError(f"cvec_manifest.json SHA-256 mismatch: expected {computed_sha}, got {m_sha}")
    if expected_manifest_sha256 is not None:
        exp = _validate_sha256(expected_manifest_sha256, "expected_manifest_sha256")
        if m_sha != exp:
            raise ValueError(f"manifest_sha256 {m_sha} does not match expected {exp}")

    spec_sha = _validate_sha256(
        manifest.get("source_functional_patch_spec_sha256"),
        "source_functional_patch_spec_sha256",
    )
    if expected_spec_sha256 is not None:
        exp_spec = _validate_sha256(expected_spec_sha256, "expected_spec_sha256")
        if spec_sha != exp_spec:
            raise ValueError(f"source_functional_patch_spec_sha256 {spec_sha} does not match expected {exp_spec}")
    policy = manifest.get("anti_idh_policy")
    if not isinstance(policy, Mapping):
        raise ValueError("Missing anti_idh_policy in cvec_manifest.json")
    eff_max_peak = float(max_peak_to_l2_ratio if max_peak_to_l2_ratio is not None else policy["max_peak_to_l2_ratio"])
    eff_min_l2 = float(min_l2_norm if min_l2_norm is not None else policy["min_l2_norm"])
    eff_max_l2 = float(max_l2_norm if max_l2_norm is not None else policy["max_l2_norm"])

    files_meta = manifest.get("files")
    if not isinstance(files_meta, Mapping):
        raise ValueError("Missing files block in cvec_manifest.json")
    for fname in (CVEC_GGUF_FILENAME, EASYSTEER_SAFETENSORS_FILENAME, EASYSTEER_CONFIG_FILENAME):
        f_entry = files_meta.get(fname)
        if not isinstance(f_entry, Mapping):
            raise ValueError(f"Missing file entry {fname!r} in cvec_manifest.json")
        fpath = root / fname
        if fpath.is_symlink() or not fpath.is_file():
            raise ValueError(f"Expected regular non-symlink artifact file: {fpath}")
        actual_sha, actual_size = _sha256_file(fpath)
        if actual_sha != _validate_sha256(f_entry.get("sha256"), f"files[{fname}].sha256"):
            raise ValueError(f"File SHA-256 mismatch for {fname}")
        if actual_size != int(f_entry.get("size_bytes", -1)):
            raise ValueError(f"File byte size mismatch for {fname}")

    hidden_size = manifest.get("hidden_size")
    if type(hidden_size) is not int or hidden_size <= 0:
        raise ValueError(f"Invalid hidden_size in cvec_manifest.json: {hidden_size!r}")
    if expected_hidden_size is not None and hidden_size != expected_hidden_size:
        raise ValueError(
            f"Control vector hidden_size ({hidden_size}) does not match expected_hidden_size ({expected_hidden_size})"
        )

    layers = manifest.get("layers")
    if not isinstance(layers, list) or not layers:
        raise ValueError("cvec_manifest.json must contain nonempty layers")

    for entry in layers:
        src_names = entry.get("source_checkpoint_names")
        if not isinstance(src_names, list) or not src_names:
            raise ValueError("cvec_manifest.json layer entry missing source_checkpoint_names")
        for ckpt_name in src_names:
            if type(ckpt_name) is not str or classify_residual_writer(ckpt_name) == "other":
                raise ValueError(
                    f"Rejected non-residual source target {ckpt_name!r} in control vector manifest"
                )

    trusted_layer_hashes: dict[int, tuple[str, str | None]] | None = None
    if trusted_functional_patch_spec_path is not None:
        trusted_spec = validate_functional_patch_spec(
            _load_json_strict(trusted_functional_patch_spec_path),
            expected_spec_sha256=expected_spec_sha256,
        )
        if trusted_spec["spec_sha256"] != spec_sha:
            raise ValueError(
                f"Trusted functional_patch_spec SHA-256 ({trusted_spec['spec_sha256']}) "
                f"does not match bundle source_functional_patch_spec_sha256 ({spec_sha})"
            )
        combine_mode = manifest.get("combine_mode")
        if combine_mode not in SUPPORTED_CVEC_COMBINE_MODES:
            raise ValueError(f"Unsupported combine_mode in cvec_manifest.json: {combine_mode!r}")
        sign_val = manifest.get("sign")
        if isinstance(sign_val, bool) or not isinstance(sign_val, (int, float)) or float(sign_val) not in (-1.0, 1.0):
            raise ValueError(f"Invalid sign in cvec_manifest.json: {sign_val!r}")
        strength_val = manifest.get("strength_scale")
        if (
            isinstance(strength_val, bool)
            or not isinstance(strength_val, (int, float))
            or not math.isfinite(float(strength_val))
            or float(strength_val) <= 0.0
        ):
            raise ValueError(f"Invalid strength_scale in cvec_manifest.json: {strength_val!r}")
        cast_enabled = bool(manifest.get("cast_enabled"))

        trusted_by_layer: dict[int, list[dict[str, Any]]] = {}
        for t in trusted_spec["targets"]:
            ckpt_name = str(t["checkpoint_name"])
            if classify_residual_writer(ckpt_name) == "other":
                raise ValueError(f"Trusted functional_patch_spec contains non-residual target {ckpt_name!r}")
            rows, _cols = t["shape"]
            if int(rows) != hidden_size:
                raise ValueError(
                    f"Trusted functional_patch_spec target {ckpt_name} rows ({rows}) != manifest hidden_size ({hidden_size})"
                )
            trusted_by_layer.setdefault(_extract_layer_index(t), []).append(t)

        trusted_layer_hashes = {}
        for l_idx, l_targets in trusted_by_layer.items():
            unit_u = _combine_layer_directions(l_targets, combine_mode=str(combine_mode))
            v_steer = [_f32_round(float(sign_val) * float(strength_val) * x) for x in unit_u]
            cond_hash = _vector_f32_sha256([_f32_round(x) for x in unit_u]) if cast_enabled else None
            trusted_layer_hashes[l_idx] = (_vector_f32_sha256(v_steer), cond_hash)
        manifest_layer_indices = sorted(int(entry["layer_idx"]) for entry in layers)
        if manifest_layer_indices != sorted(trusted_layer_hashes.keys()):
            raise ValueError(
                f"Bundle layer indices {manifest_layer_indices} do not match trusted spec layers "
                f"{sorted(trusted_layer_hashes.keys())}"
            )

    # 1. Verify GGUF file layout, provenance KVs, and every direction.<il> tensor payload.
    gguf_path = root / CVEC_GGUF_FILENAME
    gguf_layout = read_gguf_layout(gguf_path)
    kv_map = {k: v for k, _vt, v in gguf_layout["kv_entries"]}
    if require_local_origin and kv_map.get("llm_loop_fix.origin") != CVEC_ORIGIN_LOCAL:
        raise ValueError(f"GGUF provenance llm_loop_fix.origin mismatch: {kv_map.get('llm_loop_fix.origin')!r}")
    if kv_map.get("llm_loop_fix.source_functional_spec_sha256") != spec_sha:
        raise ValueError("GGUF llm_loop_fix.source_functional_spec_sha256 mismatch")
    if kv_map.get("general.architecture") != manifest.get("architecture"):
        raise ValueError("GGUF general.architecture mismatch against manifest")

    gguf_tmap = gguf_layout["tensor_map"]
    if len(gguf_tmap) != len(layers):
        raise ValueError(f"GGUF tensor count {len(gguf_tmap)} != manifest layer count {len(layers)}")

    # 2. Verify EasySteer safetensors & config consistency.
    es_cfg = _load_json_strict(root / EASYSTEER_CONFIG_FILENAME)
    if es_cfg.get("schema") != EASYSTEER_BUNDLE_SCHEMA:
        raise ValueError(f"Invalid EasySteer bundle schema: {es_cfg.get('schema')!r}")
    if require_local_origin and es_cfg.get("origin") != CVEC_ORIGIN_LOCAL:
        raise ValueError(f"Untrusted EasySteer bundle origin: {es_cfg.get('origin')!r}")
    if es_cfg.get("safetensors_file_sha256") != files_meta[EASYSTEER_SAFETENSORS_FILENAME]["sha256"]:
        raise ValueError("EasySteer config safetensors_file_sha256 mismatch")

    st_path = root / EASYSTEER_SAFETENSORS_FILENAME
    st_header, st_data_start, _st_size = read_safetensors_layout(st_path)
    st_audit = audit_safetensors_pure(st_path)
    if st_audit["file_sha256"] != files_meta[EASYSTEER_SAFETENSORS_FILENAME]["sha256"]:
        raise ValueError("Safetensors file SHA-256 mismatch")

    verified_gguf_tensors = 0
    verified_easysteer_tensors = 0
    with gguf_path.open("rb") as gguf_fh:
        for entry in layers:
            g_name = entry["gguf_tensor_name"]
            if g_name not in gguf_tmap:
                raise ValueError(f"Missing GGUF tensor {g_name!r}")
            t_info = gguf_tmap[g_name]
            if t_info["type_name"] != "F32" or t_info["dims"] != [hidden_size]:
                raise ValueError(
                    f"GGUF tensor {g_name} must be F32 [{hidden_size}], got {t_info['type_name']} {t_info['dims']}"
                )
            gguf_fh.seek(gguf_layout["data_start"] + t_info["offset"])
            g_raw = gguf_fh.read(t_info["nbytes"])
            if len(g_raw) != t_info["nbytes"]:
                raise ValueError(f"Truncated GGUF tensor {g_name}")
            g_vec = _unpack_f32_vector(g_raw)
            g_audit = audit_control_vector_anti_idh(
                g_vec,
                max_peak_to_l2_ratio=eff_max_peak,
                min_l2_norm=eff_min_l2,
                max_l2_norm=eff_max_l2,
                fail_closed=True,
                label=f"gguf:{g_name}",
            )
            expected_steer_sha = _validate_sha256(
                entry["steering_anti_idh_audit"]["vector_sha256"],
                f"layers[{g_name}].steering_vector_sha256",
            )
            if g_audit["vector_sha256"] != expected_steer_sha:
                raise ValueError(f"GGUF vector SHA-256 mismatch for {g_name}")
            if trusted_layer_hashes is not None:
                l_idx = int(entry["layer_idx"])
                exp_trusted_steer_sha, exp_trusted_cond_sha = trusted_layer_hashes[l_idx]
                if g_audit["vector_sha256"] != exp_trusted_steer_sha:
                    raise ValueError(
                        f"GGUF vector {g_name} does not match vector recomputed from trusted functional_patch_spec"
                    )
            verified_gguf_tensors += 1

            st_steer_name = entry["easysteer_steering_tensor_name"]
            if st_steer_name not in st_header:
                raise ValueError(f"Missing EasySteer steering tensor {st_steer_name!r}")
            st_raw = _read_tensor_bytes(st_path, st_header, st_data_start, st_steer_name)
            if hashlib.sha256(st_raw).hexdigest() != expected_steer_sha:
                raise ValueError(f"EasySteer steering tensor {st_steer_name} differs from GGUF tensor {g_name}")
            verified_easysteer_tensors += 1

            st_cond_name = entry.get("easysteer_condition_tensor_name")
            if st_cond_name is not None:
                if st_cond_name not in st_header:
                    raise ValueError(f"Missing CAST condition tensor {st_cond_name!r}")
                cond_raw = _read_tensor_bytes(st_path, st_header, st_data_start, st_cond_name)
                cond_vec = _unpack_f32_vector(cond_raw)
                cond_audit = audit_control_vector_anti_idh(
                    cond_vec,
                    max_peak_to_l2_ratio=eff_max_peak,
                    min_l2_norm=min(0.5, eff_min_l2),
                    max_l2_norm=max(2.0, eff_max_l2),
                    fail_closed=True,
                    label=f"easysteer:{st_cond_name}",
                )
                expected_cond_sha = _validate_sha256(
                    entry["condition_anti_idh_audit"]["vector_sha256"],
                    f"layers[{st_cond_name}].condition_vector_sha256",
                )
                if cond_audit["vector_sha256"] != expected_cond_sha:
                    raise ValueError(f"CAST condition vector SHA-256 mismatch for {st_cond_name}")
                if trusted_layer_hashes is not None:
                    exp_trusted_cond_sha = trusted_layer_hashes[int(entry["layer_idx"])][1]
                    if cond_audit["vector_sha256"] != exp_trusted_cond_sha:
                        raise ValueError(
                            f"CAST condition vector {st_cond_name} does not match trusted functional_patch_spec"
                        )
                verified_easysteer_tensors += 1
            elif trusted_layer_hashes is not None and trusted_layer_hashes[int(entry["layer_idx"])][1] is not None:
                raise ValueError(f"Missing expected CAST condition tensor for layer {entry['layer_idx']}")

    return {
        "verified": True,
        "provenance_authenticated": has_external_pin,
        "schema": CVEC_EXPORT_SCHEMA,
        "claim_scope": manifest.get("claim_scope"),
        "origin": manifest.get("origin"),
        "manifest_sha256": m_sha,
        "source_functional_patch_spec_sha256": spec_sha,
        "architecture": manifest.get("architecture"),
        "model_hint": manifest.get("model_hint"),
        "hidden_size": hidden_size,
        "exported_layer_count": len(layers),
        "verified_gguf_tensors": verified_gguf_tensors,
        "verified_easysteer_tensors": verified_easysteer_tensors,
        "cast_enabled": bool(manifest.get("cast_enabled")),
        "anti_idh_passed": True,
        "empirical_runtime_steering_validated": False,
    }
