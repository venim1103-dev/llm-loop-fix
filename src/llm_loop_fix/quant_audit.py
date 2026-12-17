"""WP13 Slice 1: Pure-Python quantization-survival auditor and pinning recipe generator.

Measures how surgical BF16/F16/F32 weight-space edits survive post-hoc block quantization
across GGUF, HuggingFace INT4/FP8, and ternary formats before spending GPU hours on full
quantization trials, and emits ready-to-use precision-pinning recipes:

- Exact HF -> GGUF tensor name mapping for Qwen2/3/3.5/3.6/3.8/4 dense, VLM, GDN, and MoE.
- Deterministic row-major block-quantization simulators (`Q8_0`, `FP8_E4M3`, `Q6_K`,
  `Q4_K_M`, `INT4_G128`, `IQ3_XXS`, `PTQ1_0`) with pure-Python stdlib fallback and
  optional NumPy vectorized acceleration producing identical numerical results.
- Per-tensor survival metrics: directional push retention, delta cosine similarity,
  realized SQNR (dB), off-support intra-block collateral drift ratio, and exact VRAM
  pinning overhead (+bytes / +MiB for Q8_0 and BF16 pinning).
- Fail-closed recipe generation (`llm-loop-fix/quantization-recipe/1`) with copy-paste
  `llama-quantize --tensor-type` flags and vLLM/llm-compressor/AWQ/GPTQ `ignore` lists.

Scope boundary: this module provides an *offline analytical/simulated quantization-survival
audit* (`claim_scope = "offline_quantization_survival_audit_not_empirical_g2"`). It does
NOT substitute for empirical Gate G2 holdout evaluation of a quantized checkpoint.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shlex
import stat
import struct
import tempfile
from typing import Any, Mapping, Sequence

from .export import (
    TRIAL_CHECKPOINT_SCHEMA,
    VALIDATED_EXPORT_SCHEMA,
    VALIDATED_PATCH_SCHEMA,
    _DTYPE_ELEMENT_BYTES,
    _EDITABLE_DTYPES,
    _apply_columns_raw,
    _digest_object,
    _load_json_strict,
    _read_tensor_bytes,
    _validate_sha256,
    audit_safetensors_pure,
    read_safetensors_layout,
    validate_validated_export_manifest,
    validate_validated_patch_manifest,
)

QUANTIZATION_RECIPE_SCHEMA = "llm-loop-fix/quantization-recipe/1"
QUANTIZATION_AUDIT_CLAIM_SCOPE = "offline_quantization_survival_audit_not_empirical_g2"
QUANTIZATION_RECIPE_FILENAME = "quantization_recipe.json"


@dataclass(frozen=True)
class QuantFormatSpec:
    """Deterministic block-quantization specification for survival modeling."""

    name: str
    bits_per_weight: float
    block_size: int
    family: str  # "gguf" | "hf" | "ternary"
    description: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "bits_per_weight": self.bits_per_weight,
            "block_size": self.block_size,
            "family": self.family,
            "description": self.description,
        }


QUANT_FORMAT_SPECS: dict[str, QuantFormatSpec] = {
    "Q8_0": QuantFormatSpec(
        name="Q8_0",
        bits_per_weight=8.5,
        block_size=32,
        family="gguf",
        description="GGUF symmetric 8-bit block-32 (34 B / 32 weights)",
    ),
    "FP8_E4M3": QuantFormatSpec(
        name="FP8_E4M3",
        bits_per_weight=8.0,
        block_size=128,
        family="hf",
        description="OCP FP8 E4M3FN block-128 scaled float8 (vLLM / llm-compressor)",
    ),
    "Q6_K": QuantFormatSpec(
        name="Q6_K",
        bits_per_weight=6.5625,
        block_size=16,
        family="gguf",
        description="GGUF 6-bit K-quant sub-block-16 (~6.56 bpw)",
    ),
    "Q4_K_M": QuantFormatSpec(
        name="Q4_K_M",
        bits_per_weight=4.5,
        block_size=256,
        family="gguf",
        description="GGUF 4-bit K-quant 256-weight superblock (8 x 32-weight subgroups sharing FP16 d/dmin, ~4.50 bpw)",
    ),
    "INT4_G128": QuantFormatSpec(
        name="INT4_G128",
        bits_per_weight=4.25,
        block_size=128,
        family="hf",
        description="HF AWQ/GPTQ/Marlin asymmetric 4-bit group-128 (~4.25 bpw)",
    ),
    "IQ3_XXS": QuantFormatSpec(
        name="IQ3_XXS",
        bits_per_weight=3.25,
        block_size=32,
        family="gguf",
        description="GGUF 3-bit block-32 low-bit scalar/importance quant (~3.25 bpw)",
    ),
    "PTQ1_0": QuantFormatSpec(
        name="PTQ1_0",
        bits_per_weight=1.75,
        block_size=128,
        family="ternary",
        description="Ternary {-1, 0, +1} AbsMean group-128 (28 B / 128 weights, ~1.75 bpw)",
    ),
}

DEFAULT_QUANT_FORMATS: tuple[str, ...] = (
    "Q8_0",
    "FP8_E4M3",
    "Q6_K",
    "Q4_K_M",
    "INT4_G128",
    "IQ3_XXS",
    "PTQ1_0",
)

SUPPORTED_VERDICTS: frozenset[str] = frozenset(
    (
        "safe_unpinned",
        "pin_q8_0_recommended",
        "pin_q8_0_mandatory",
        "pin_bf16_recommended",
        "use_runtime_cvec_for_ternary",
    )
)

# Precompute the exact 127 non-negative finite OCP FP8 E4M3FN representable values in ascending order.
# Bias = 7; exp=0 => subnormal (mant / 8) * 2^-6; exp in 1..14 => (1 + mant/8) * 2^(exp-7);
# exp=15, mant in 0..6 => (1 + mant/8) * 2^8 (max = 1.75 * 256 = 448.0; mant=7 is NaN).
def _build_fp8_e4m3fn_positive_grid() -> tuple[float, ...]:
    vals: list[float] = []
    for exp in range(16):
        max_mant = 7 if exp == 15 else 8
        for mant in range(max_mant):
            if exp == 0:
                v = (mant / 8.0) * (2.0**-6)
            else:
                v = (1.0 + mant / 8.0) * (2.0 ** (exp - 7))
            vals.append(float(v))
    return tuple(sorted(set(vals)))


_FP8_E4M3FN_POS_GRID: tuple[float, ...] = _build_fp8_e4m3fn_positive_grid()
_FP8_E4M3FN_MAX: float = _FP8_E4M3FN_POS_GRID[-1]  # 448.0


def _try_import_numpy() -> Any | None:
    try:
        import numpy as np  # type: ignore[import-not-found]
    except ImportError:
        return None
    return np


_LAYER_PREFIX_RE = re.compile(
    r"^(?:(?:model\.)?(?:language_model\.)?(?:model\.)?)?layers\.(\d+)\.(.+)$"
)
_EXPERT_LEAF_RE = re.compile(r"^mlp\.experts\.(\d+)\.(down_proj|gate_proj|up_proj)(?:\.weight)?$")


def hf_tensor_to_gguf_name(checkpoint_name: str) -> dict[str, Any]:
    """Map a HuggingFace safetensors weight key to its llama.cpp GGUF tensor name and regex.

    Supports dense, VLM (`model.language_model.layers.*`), Gated DeltaNet
    (`linear_attn.out_proj`), and MoE (`mlp.shared_expert.down_proj`,
    `mlp.experts.<E>.down_proj`) checkpoints across Qwen2/3/3.5/3.6/3.8/4.
    """
    if type(checkpoint_name) is not str or not checkpoint_name.strip():
        raise ValueError("checkpoint_name must be a nonempty string")

    hf_module = checkpoint_name[:-7] if checkpoint_name.endswith(".weight") else checkpoint_name
    gguf_name: str | None = None
    unfused_gguf_name: str | None = None
    layer_index: int | None = None
    family: str = "other"

    if checkpoint_name in ("lm_head.weight", "lm_head"):
        gguf_name = "output.weight"
        family = "lm_head"
    elif checkpoint_name in (
        "model.embed_tokens.weight",
        "model.language_model.embed_tokens.weight",
        "language_model.model.embed_tokens.weight",
        "embed_tokens.weight",
    ):
        gguf_name = "token_embd.weight"
        family = "embedding"
    else:
        m = _LAYER_PREFIX_RE.match(checkpoint_name)
        if m is not None:
            layer_index = int(m.group(1))
            rest = m.group(2)
            leaf_map: dict[str, tuple[str, str]] = {
                "mlp.down_proj.weight": ("ffn_down.weight", "dense_mlp"),
                "mlp.gate_proj.weight": ("ffn_gate.weight", "dense_mlp"),
                "mlp.up_proj.weight": ("ffn_up.weight", "dense_mlp"),
                "mlp.shared_expert.down_proj.weight": ("ffn_down_shexp.weight", "shared_mlp"),
                "mlp.shared_expert.gate_proj.weight": ("ffn_gate_shexp.weight", "shared_mlp"),
                "mlp.shared_expert.up_proj.weight": ("ffn_up_shexp.weight", "shared_mlp"),
                "mlp.shared_experts.down_proj.weight": ("ffn_down_shexp.weight", "shared_mlp"),
                "mlp.shared_experts.gate_proj.weight": ("ffn_gate_shexp.weight", "shared_mlp"),
                "mlp.shared_experts.up_proj.weight": ("ffn_up_shexp.weight", "shared_mlp"),
                "self_attn.o_proj.weight": ("attn_output.weight", "attn"),
                "self_attn.q_proj.weight": ("attn_q.weight", "attn"),
                "self_attn.k_proj.weight": ("attn_k.weight", "attn"),
                "self_attn.v_proj.weight": ("attn_v.weight", "attn"),
                "linear_attn.out_proj.weight": ("ssm_out.weight", "gdn_attn"),
                "linear_attn.in_proj_qkv.weight": ("ssm_in.weight", "gdn_attn"),
                "mlp.experts.down_proj.weight": ("ffn_down_exps.weight", "routed_moe"),
                "mlp.experts.down_proj": ("ffn_down_exps.weight", "routed_moe"),
                "mlp.experts.gate_proj.weight": ("ffn_gate_exps.weight", "routed_moe"),
                "mlp.experts.up_proj.weight": ("ffn_up_exps.weight", "routed_moe"),
            }
            if rest in leaf_map:
                suffix, family = leaf_map[rest]
                gguf_name = f"blk.{layer_index}.{suffix}"
            else:
                exp_m = _EXPERT_LEAF_RE.match(rest)
                if exp_m is not None:
                    exp_id = int(exp_m.group(1))
                    proj = exp_m.group(2)
                    gguf_stem = {
                        "down_proj": "ffn_down",
                        "gate_proj": "ffn_gate",
                        "up_proj": "ffn_up",
                    }[proj]
                    gguf_name = f"blk.{layer_index}.{gguf_stem}_exps.weight"
                    unfused_gguf_name = f"blk.{layer_index}.{gguf_stem}.{exp_id}.weight"
                    family = "routed_moe"

    gguf_regex = f"^{re.escape(gguf_name)}$" if gguf_name is not None else None
    return {
        "checkpoint_name": checkpoint_name,
        "hf_module_name": hf_module,
        "layer_index": layer_index,
        "family": family,
        "gguf_name": gguf_name,
        "unfused_gguf_name": unfused_gguf_name,
        "gguf_regex": gguf_regex,
        "mapped": gguf_name is not None,
    }


def _decode_raw_tensor_f32_py(raw: bytes, dtype: str, rows: int, cols: int) -> list[list[float]]:
    count = rows * cols
    expected = count * _DTYPE_ELEMENT_BYTES[dtype]
    if len(raw) != expected:
        raise ValueError(f"Raw tensor byte length {len(raw)} does not match {dtype} shape [{rows}, {cols}]")
    if dtype == "F32":
        flat = list(struct.unpack(f"<{count}f", raw))
    elif dtype == "F16":
        flat = list(struct.unpack(f"<{count}e", raw))
    elif dtype == "BF16":
        u16 = struct.unpack(f"<{count}H", raw)
        # Pack u16 into upper 16 bits of little-endian IEEE-754 float32
        f32_bytes = struct.pack(f"<{count}I", *(v << 16 for v in u16))
        flat = list(struct.unpack(f"<{count}f", f32_bytes))
    else:
        raise ValueError(f"Unsupported tensor dtype for quantization audit: {dtype}")
    return [flat[r * cols : (r + 1) * cols] for r in range(rows)]


def _decode_raw_tensor_f32_np(raw: bytes, dtype: str, rows: int, cols: int, np: Any) -> Any:
    count = rows * cols
    expected = count * _DTYPE_ELEMENT_BYTES[dtype]
    if len(raw) != expected:
        raise ValueError(f"Raw tensor byte length {len(raw)} does not match {dtype} shape [{rows}, {cols}]")
    if dtype == "F32":
        arr = np.frombuffer(raw, dtype="<f4").astype(np.float32, copy=True)
    elif dtype == "F16":
        arr = np.frombuffer(raw, dtype="<f2").astype(np.float32)
    elif dtype == "BF16":
        u32 = np.frombuffer(raw, dtype="<u2").astype(np.uint32) << np.uint32(16)
        arr = u32.view(np.float32)
    else:
        raise ValueError(f"Unsupported tensor dtype for quantization audit: {dtype}")
    return arr.reshape((rows, cols))


def _quantize_fp8_nearest_scalar(abs_val: float) -> float:
    grid = _FP8_E4M3FN_POS_GRID
    if abs_val <= 0.0:
        return 0.0
    if abs_val >= _FP8_E4M3FN_MAX:
        return _FP8_E4M3FN_MAX
    lo = 0
    hi = len(grid) - 1
    while lo < hi:
        mid = (lo + hi) // 2
        if grid[mid] < abs_val:
            lo = mid + 1
        else:
            hi = mid
    if lo == 0:
        return grid[0]
    lower = grid[lo - 1]
    upper = grid[lo]
    if (abs_val - lower) <= (upper - abs_val):
        return lower
    return upper


def _round_half_away_or_even(x: float) -> int:
    # Use Python/NumPy round-to-even for deterministic parity between pure-Python and NumPy.
    return int(round(x))


def _f16_round_py(x: float) -> float:
    clamped = max(-65504.0, min(65504.0, float(x)))
    return float(struct.unpack("<e", struct.pack("<e", clamped))[0])


def _simulate_quantize_q4_k_superblock_py(block: Sequence[float]) -> list[float]:
    """Simulate GGML Q4_K 256-weight superblock (eight 32-weight subgroups sharing FP16 d/dmin)."""
    n = len(block)
    if n == 0:
        return []
    subgroups = [block[start : min(start + 32, n)] for start in range(0, n, 32)]
    raw_scales: list[float] = []
    raw_mins: list[float] = []
    for sub in subgroups:
        sub_min = min(sub)
        sub_max = max(sub)
        sub_floor = min(0.0, sub_min)
        raw_mins.append(-sub_floor)
        raw_scales.append((sub_max - sub_floor) / 15.0)

    max_scale = max(raw_scales)
    max_min = max(raw_mins)
    d = _f16_round_py(max_scale / 63.0) if max_scale > 0.0 else 0.0
    dmin = _f16_round_py(max_min / 63.0) if max_min > 0.0 else 0.0

    out: list[float] = []
    for sub, rs, rm in zip(subgroups, raw_scales, raw_mins):
        sc = max(0, min(63, _round_half_away_or_even(rs / d))) if d > 0.0 else 0
        mn = max(0, min(63, _round_half_away_or_even(rm / dmin))) if dmin > 0.0 else 0
        d_eff = d * sc
        min_eff = dmin * mn
        if d_eff > 0.0:
            for x in sub:
                q = max(0, min(15, _round_half_away_or_even((x + min_eff) / d_eff)))
                out.append(d_eff * q - min_eff)
        else:
            out.extend([-min_eff] * len(sub))
    return out


def _simulate_quantize_block_py(block: Sequence[float], fmt_name: str) -> list[float]:
    n = len(block)
    if n == 0:
        return []
    if fmt_name == "Q8_0":
        amax = max(abs(x) for x in block)
        if amax == 0.0:
            return [0.0] * n
        scale = amax / 127.0
        inv = 127.0 / amax
        return [max(-127, min(127, _round_half_away_or_even(x * inv))) * scale for x in block]
    if fmt_name == "Q6_K":
        amax = max(abs(x) for x in block)
        if amax == 0.0:
            return [0.0] * n
        scale = amax / 31.0
        inv = 31.0 / amax
        return [max(-31, min(31, _round_half_away_or_even(x * inv))) * scale for x in block]
    if fmt_name == "Q4_K_M":
        return _simulate_quantize_q4_k_superblock_py(block)
    if fmt_name == "INT4_G128":
        mn = min(block)
        mx = max(block)
        span = mx - mn
        if span == 0.0:
            return [float(mn)] * n
        scale = span / 15.0
        inv = 15.0 / span
        return [mn + max(0, min(15, _round_half_away_or_even((x - mn) * inv))) * scale for x in block]
    if fmt_name == "IQ3_XXS":
        amax = max(abs(x) for x in block)
        if amax == 0.0:
            return [0.0] * n
        scale = amax / 3.0
        inv = 3.0 / amax
        return [max(-3, min(3, _round_half_away_or_even(x * inv))) * scale for x in block]
    if fmt_name == "FP8_E4M3":
        amax = max(abs(x) for x in block)
        if amax == 0.0:
            return [0.0] * n
        scale = amax / _FP8_E4M3FN_MAX
        inv = _FP8_E4M3FN_MAX / amax
        out: list[float] = []
        for x in block:
            q_abs = _quantize_fp8_nearest_scalar(abs(x) * inv)
            out.append((-q_abs if x < 0.0 else q_abs) * scale)
        return out
    if fmt_name == "PTQ1_0":
        mean_abs = sum(abs(x) for x in block) / n
        if mean_abs == 0.0:
            return [0.0] * n
        return [max(-1, min(1, _round_half_away_or_even(x / mean_abs))) * mean_abs for x in block]
    raise ValueError(f"Unsupported quantization format: {fmt_name}")


def _simulate_quantize_matrix_py(matrix: Sequence[Sequence[float]], fmt_name: str) -> list[list[float]]:
    spec = QUANT_FORMAT_SPECS.get(fmt_name)
    if spec is None:
        raise ValueError(f"Unsupported quantization format: {fmt_name}")
    bs = spec.block_size
    out: list[list[float]] = []
    for row in matrix:
        cols = len(row)
        q_row: list[float] = []
        for start in range(0, cols, bs):
            q_row.extend(_simulate_quantize_block_py(row[start : start + bs], fmt_name))
        out.append(q_row)
    return out


def _simulate_quantize_blocks_np(blocks: Any, fmt_name: str, np: Any) -> Any:
    """Vectorized quantization over shape (rows, num_blocks, block_width) float64/float32 array."""
    x = blocks.astype(np.float64, copy=False)
    if fmt_name == "Q8_0":
        amax = np.max(np.abs(x), axis=-1, keepdims=True)
        safe_amax = np.where(amax == 0.0, 1.0, amax)
        scale = amax / 127.0
        q = np.clip(np.rint(x * (127.0 / safe_amax)), -127.0, 127.0)
        return np.where(amax == 0.0, 0.0, q * scale)
    if fmt_name == "Q6_K":
        amax = np.max(np.abs(x), axis=-1, keepdims=True)
        safe_amax = np.where(amax == 0.0, 1.0, amax)
        scale = amax / 31.0
        q = np.clip(np.rint(x * (31.0 / safe_amax)), -31.0, 31.0)
        return np.where(amax == 0.0, 0.0, q * scale)
    if fmt_name == "Q4_K_M":
        width = x.shape[-1]
        slices = [x[..., start : min(start + 32, width)] for start in range(0, width, 32)]
        raw_scales = []
        raw_mins = []
        for sub in slices:
            sub_min = np.min(sub, axis=-1)
            sub_max = np.max(sub, axis=-1)
            sub_floor = np.minimum(0.0, sub_min)
            raw_mins.append(-sub_floor)
            raw_scales.append((sub_max - sub_floor) / 15.0)
        max_scale = np.max(np.stack(raw_scales, axis=-1), axis=-1)
        max_min = np.max(np.stack(raw_mins, axis=-1), axis=-1)
        d = np.where(
            max_scale > 0.0,
            np.clip(max_scale / 63.0, -65504.0, 65504.0).astype(np.float16).astype(np.float64),
            0.0,
        )
        dmin = np.where(
            max_min > 0.0,
            np.clip(max_min / 63.0, -65504.0, 65504.0).astype(np.float16).astype(np.float64),
            0.0,
        )
        safe_d = np.where(d > 0.0, d, 1.0)
        safe_dmin = np.where(dmin > 0.0, dmin, 1.0)
        out_parts = []
        for sub, rs, rm in zip(slices, raw_scales, raw_mins):
            sc = np.where(d > 0.0, np.clip(np.rint(rs / safe_d), 0.0, 63.0), 0.0)
            mn = np.where(dmin > 0.0, np.clip(np.rint(rm / safe_dmin), 0.0, 63.0), 0.0)
            d_eff = (d * sc)[..., None]
            min_eff = (dmin * mn)[..., None]
            safe_deff = np.where(d_eff > 0.0, d_eff, 1.0)
            q = np.where(d_eff > 0.0, np.clip(np.rint((sub + min_eff) / safe_deff), 0.0, 15.0), 0.0)
            out_parts.append(d_eff * q - min_eff)
        return np.concatenate(out_parts, axis=-1)
    if fmt_name == "INT4_G128":
        mn = np.min(x, axis=-1, keepdims=True)
        mx = np.max(x, axis=-1, keepdims=True)
        span = mx - mn
        safe_span = np.where(span == 0.0, 1.0, span)
        scale = span / 15.0
        q = np.clip(np.rint((x - mn) * (15.0 / safe_span)), 0.0, 15.0)
        return np.where(span == 0.0, mn, mn + q * scale)
    if fmt_name == "IQ3_XXS":
        amax = np.max(np.abs(x), axis=-1, keepdims=True)
        safe_amax = np.where(amax == 0.0, 1.0, amax)
        scale = amax / 3.0
        q = np.clip(np.rint(x * (3.0 / safe_amax)), -3.0, 3.0)
        return np.where(amax == 0.0, 0.0, q * scale)
    if fmt_name == "FP8_E4M3":
        grid = np.asarray(_FP8_E4M3FN_POS_GRID, dtype=np.float64)
        amax = np.max(np.abs(x), axis=-1, keepdims=True)
        safe_amax = np.where(amax == 0.0, 1.0, amax)
        scale = amax / _FP8_E4M3FN_MAX
        scaled_abs = np.clip(np.abs(x) * (_FP8_E4M3FN_MAX / safe_amax), 0.0, _FP8_E4M3FN_MAX)
        idx_hi = np.clip(np.searchsorted(grid, scaled_abs, side="left"), 0, len(grid) - 1)
        idx_lo = np.maximum(idx_hi - 1, 0)
        v_lo = grid[idx_lo]
        v_hi = grid[idx_hi]
        chosen = np.where((scaled_abs - v_lo) <= (v_hi - scaled_abs), v_lo, v_hi)
        signed = np.where(x < 0.0, -chosen, chosen)
        return np.where(amax == 0.0, 0.0, signed * scale)
    if fmt_name == "PTQ1_0":
        mean_abs = np.mean(np.abs(x), axis=-1, keepdims=True)
        safe_mean = np.where(mean_abs == 0.0, 1.0, mean_abs)
        q = np.clip(np.rint(x / safe_mean), -1.0, 1.0)
        return np.where(mean_abs == 0.0, 0.0, q * mean_abs)
    raise ValueError(f"Unsupported quantization format: {fmt_name}")


def _simulate_quantize_matrix_np(arr: Any, fmt_name: str, np: Any) -> Any:
    spec = QUANT_FORMAT_SPECS.get(fmt_name)
    if spec is None:
        raise ValueError(f"Unsupported quantization format: {fmt_name}")
    bs = spec.block_size
    rows, cols = arr.shape
    full_cols = (cols // bs) * bs
    out = np.empty((rows, cols), dtype=np.float64)
    if full_cols > 0:
        blocks = arr[:, :full_cols].reshape(rows, full_cols // bs, bs)
        out[:, :full_cols] = _simulate_quantize_blocks_np(blocks, fmt_name, np).reshape(rows, full_cols)
    if full_cols < cols:
        tail = arr[:, full_cols:].reshape(rows, 1, cols - full_cols)
        out[:, full_cols:] = _simulate_quantize_blocks_np(tail, fmt_name, np).reshape(rows, cols - full_cols)
    return out


def simulate_quantize_matrix(
    matrix: Any,
    fmt_name: str,
    *,
    use_numpy: bool | None = None,
) -> Any:
    """Quantize-and-dequantize a 2D weight matrix under ``fmt_name``.

    Accepts either a Python nested sequence ``list[list[float]]`` or a 2D NumPy array.
    Returns the matching container type (list-of-lists in pure-Python mode, float64
    NumPy array in NumPy mode).
    """
    if fmt_name not in QUANT_FORMAT_SPECS:
        raise ValueError(f"Unsupported quantization format: {fmt_name}")
    np_mod = _try_import_numpy() if (use_numpy is None or use_numpy) else None
    if use_numpy is True and np_mod is None:
        raise ImportError("use_numpy=True requested but numpy is not installed")
    if np_mod is not None and (use_numpy is True or isinstance(matrix, np_mod.ndarray)):
        arr = np_mod.asarray(matrix, dtype=np_mod.float64)
        if arr.ndim != 2:
            raise ValueError(f"Expected 2D matrix, got shape {arr.shape}")
        return _simulate_quantize_matrix_np(arr, fmt_name, np_mod)
    rows_py = [list(r) for r in matrix]
    return _simulate_quantize_matrix_py(rows_py, fmt_name)


def _infer_direction_u_py(
    delta_rows: Sequence[Sequence[float]],
    selected_columns: Sequence[int],
) -> list[float]:
    """Infer unit left singular vector u of ΔW[:, selected_columns] via deterministic power iteration."""
    rows = len(delta_rows)
    if rows == 0 or not selected_columns:
        return [0.0] * rows
    best_col = selected_columns[0]
    best_norm_sq = -1.0
    for c in selected_columns:
        n2 = sum(delta_rows[r][c] * delta_rows[r][c] for r in range(rows))
        if n2 > best_norm_sq:
            best_norm_sq = n2
            best_col = c
    if best_norm_sq <= 0.0:
        return [0.0] * rows
    inv0 = 1.0 / math.sqrt(best_norm_sq)
    u = [delta_rows[r][best_col] * inv0 for r in range(rows)]
    u0 = list(u)
    # Two deterministic power-iteration refinements on ΔW_sel @ ΔW_sel^T
    for _ in range(2):
        # proj[k] = u^T dW[:, c]
        proj = [sum(u[r] * delta_rows[r][c] for r in range(rows)) for c in selected_columns]
        v = [0.0] * rows
        for k, c in enumerate(selected_columns):
            pk = proj[k]
            if pk != 0.0:
                for r in range(rows):
                    v[r] += delta_rows[r][c] * pk
        vn2 = sum(x * x for x in v)
        if vn2 <= 0.0:
            break
        inv = 1.0 / math.sqrt(vn2)
        u = [x * inv for x in v]
    # Keep deterministic sign aligned with initial dominant column
    if sum(a * b for a, b in zip(u, u0)) < 0.0:
        u = [-x for x in u]
    return u


def _infer_direction_u_np(delta_arr: Any, selected_columns: Sequence[int], np: Any) -> Any:
    rows = delta_arr.shape[0]
    if rows == 0 or not selected_columns:
        return np.zeros(rows, dtype=np.float64)
    sub = delta_arr[:, list(selected_columns)]
    col_norms = np.sum(sub * sub, axis=0)
    best_idx = int(np.argmax(col_norms))
    best_norm_sq = float(col_norms[best_idx])
    if best_norm_sq <= 0.0:
        return np.zeros(rows, dtype=np.float64)
    u = sub[:, best_idx] / math.sqrt(best_norm_sq)
    u0 = u.copy()
    for _ in range(2):
        proj = sub.T @ u
        v = sub @ proj
        vn = float(np.linalg.norm(v))
        if vn <= 0.0:
            break
        u = v / vn
    if float(np.dot(u, u0)) < 0.0:
        u = -u
    return u


def _format_storage_bytes(rows: int, cols: int, spec: QuantFormatSpec) -> int:
    if spec.name == "Q8_0":
        # Exact GGML Q8_0: 34 bytes per 32-weight block (2B f16 scale + 32B int8) per row
        blocks_per_row = (cols + 31) // 32
        return rows * blocks_per_row * 34
    return int(math.ceil((rows * cols * spec.bits_per_weight) / 8.0))


def _evaluate_survival_metrics_py(
    w_base: Sequence[Sequence[float]],
    w_edit: Sequence[Sequence[float]],
    selected_columns: Sequence[int],
    formats: Sequence[str],
    direction_u: Sequence[float] | None,
) -> dict[str, dict[str, Any]]:
    rows = len(w_base)
    cols = len(w_base[0]) if rows else 0
    sel_set = set(selected_columns)
    unsel_cols = [c for c in range(cols) if c not in sel_set]

    delta = [[w_edit[r][c] - w_base[r][c] for c in range(cols)] for r in range(rows)]
    delta_norm_sq = sum(delta[r][c] * delta[r][c] for r in range(rows) for c in range(cols))
    delta_norm = math.sqrt(delta_norm_sq)
    sel_delta_norm_sq = sum(delta[r][c] * delta[r][c] for r in range(rows) for c in selected_columns)
    sel_delta_norm = math.sqrt(sel_delta_norm_sq)

    if direction_u is not None:
        if len(direction_u) != rows:
            raise ValueError(f"direction_u length {len(direction_u)} does not match rows {rows}")
        u_norm = math.sqrt(sum(float(x) * float(x) for x in direction_u))
        if u_norm <= 0.0:
            raise ValueError("direction_u must be non-zero")
        u = [float(x) / u_norm for x in direction_u]
    else:
        u = _infer_direction_u_py(delta, selected_columns)

    bf16_proj = [sum(u[r] * delta[r][c] for r in range(rows)) for c in selected_columns]
    bf16_proj_sq = sum(p * p for p in bf16_proj)

    q8_bytes = _format_storage_bytes(rows, cols, QUANT_FORMAT_SPECS["Q8_0"])
    bf16_bytes = rows * cols * 2

    results: dict[str, dict[str, Any]] = {}
    for fmt_name in formats:
        spec = QUANT_FORMAT_SPECS[fmt_name]
        wb_q = _simulate_quantize_matrix_py(w_base, fmt_name)
        we_q = _simulate_quantize_matrix_py(w_edit, fmt_name)

        dot_all = 0.0
        q_norm_sq = 0.0
        err_norm_sq = 0.0
        dot_sel = 0.0
        q_sel_norm_sq = 0.0
        unsel_drift_sq = 0.0
        unsel_changed = 0

        for r in range(rows):
            d_row = delta[r]
            wb_row = wb_q[r]
            we_row = we_q[r]
            for c in range(cols):
                dq = we_row[c] - wb_row[c]
                db = d_row[c]
                dot_all += db * dq
                q_norm_sq += dq * dq
                diff = dq - db
                err_norm_sq += diff * diff
                if c in sel_set:
                    dot_sel += db * dq
                    q_sel_norm_sq += dq * dq
                else:
                    if dq != 0.0:
                        unsel_changed += 1
                        unsel_drift_sq += dq * dq

        q_norm = math.sqrt(q_norm_sq)
        q_sel_norm = math.sqrt(q_sel_norm_sq)
        delta_cos = (dot_all / (delta_norm * q_norm)) if (delta_norm > 0.0 and q_norm > 0.0) else 0.0
        sel_cos = (dot_sel / (sel_delta_norm * q_sel_norm)) if (sel_delta_norm > 0.0 and q_sel_norm > 0.0) else 0.0

        if delta_norm_sq <= 0.0:
            sqnr_db = -99.0
        elif err_norm_sq <= 1e-30:
            sqnr_db = 99.0
        else:
            sqnr_db = max(-99.0, min(99.0, 10.0 * math.log10(delta_norm_sq / err_norm_sq)))

        if bf16_proj_sq > 0.0:
            q_proj = [sum(u[r] * (we_q[r][c] - wb_q[r][c]) for r in range(rows)) for c in selected_columns]
            dir_retention = sum(pb * pq for pb, pq in zip(bf16_proj, q_proj)) / bf16_proj_sq
        else:
            dir_retention = 0.0

        off_support_ratio = (math.sqrt(unsel_drift_sq) / delta_norm) if (delta_norm > 0.0 and unsel_cols) else 0.0
        fmt_bytes = _format_storage_bytes(rows, cols, spec)

        results[fmt_name] = {
            "format": fmt_name,
            "bits_per_weight": spec.bits_per_weight,
            "block_size": spec.block_size,
            "family": spec.family,
            "directional_push_retention": round(float(dir_retention), 6),
            "delta_cosine_similarity": round(float(delta_cos), 6),
            "selected_columns_cosine_similarity": round(float(sel_cos), 6),
            "sqnr_db": round(float(sqnr_db), 4),
            "realized_delta_frobenius_norm": round(float(q_norm), 6),
            "bf16_delta_frobenius_norm": round(float(delta_norm), 6),
            "off_support_collateral_drift_ratio": round(float(off_support_ratio), 6),
            "off_support_changed_entries": int(unsel_changed),
            "format_storage_bytes": int(fmt_bytes),
            "pin_q8_0_overhead_bytes": int(max(0, q8_bytes - fmt_bytes)),
            "pin_bf16_overhead_bytes": int(max(0, bf16_bytes - fmt_bytes)),
        }
    return results


def _evaluate_survival_metrics_np(
    w_base: Any,
    w_edit: Any,
    selected_columns: Sequence[int],
    formats: Sequence[str],
    direction_u: Sequence[float] | None,
    np: Any,
) -> dict[str, dict[str, Any]]:
    wb = np.asarray(w_base, dtype=np.float64)
    we = np.asarray(w_edit, dtype=np.float64)
    rows, cols = wb.shape
    sel_idx = np.asarray(list(selected_columns), dtype=np.int64)
    unsel_mask = np.ones(cols, dtype=bool)
    unsel_mask[sel_idx] = False
    has_unsel = bool(np.any(unsel_mask))

    delta = we - wb
    delta_norm_sq = float(np.sum(delta * delta))
    delta_norm = math.sqrt(delta_norm_sq)
    delta_sel = delta[:, sel_idx]
    sel_delta_norm = float(np.linalg.norm(delta_sel))

    if direction_u is not None:
        if len(direction_u) != rows:
            raise ValueError(f"direction_u length {len(direction_u)} does not match rows {rows}")
        u_arr = np.asarray(direction_u, dtype=np.float64)
        u_norm = float(np.linalg.norm(u_arr))
        if u_norm <= 0.0:
            raise ValueError("direction_u must be non-zero")
        u = u_arr / u_norm
    else:
        u = _infer_direction_u_np(delta, selected_columns, np)

    bf16_proj = u @ delta_sel
    bf16_proj_sq = float(np.sum(bf16_proj * bf16_proj))

    q8_bytes = _format_storage_bytes(rows, cols, QUANT_FORMAT_SPECS["Q8_0"])
    bf16_bytes = rows * cols * 2

    results: dict[str, dict[str, Any]] = {}
    for fmt_name in formats:
        spec = QUANT_FORMAT_SPECS[fmt_name]
        wb_q = _simulate_quantize_matrix_np(wb, fmt_name, np)
        we_q = _simulate_quantize_matrix_np(we, fmt_name, np)
        dq = we_q - wb_q

        q_norm_sq = float(np.sum(dq * dq))
        q_norm = math.sqrt(q_norm_sq)
        dot_all = float(np.sum(delta * dq))
        err = dq - delta
        err_norm_sq = float(np.sum(err * err))

        dq_sel = dq[:, sel_idx]
        q_sel_norm = float(np.linalg.norm(dq_sel))
        dot_sel = float(np.sum(delta_sel * dq_sel))

        delta_cos = (dot_all / (delta_norm * q_norm)) if (delta_norm > 0.0 and q_norm > 0.0) else 0.0
        sel_cos = (dot_sel / (sel_delta_norm * q_sel_norm)) if (sel_delta_norm > 0.0 and q_sel_norm > 0.0) else 0.0

        if delta_norm_sq <= 0.0:
            sqnr_db = -99.0
        elif err_norm_sq <= 1e-30:
            sqnr_db = 99.0
        else:
            sqnr_db = max(-99.0, min(99.0, 10.0 * math.log10(delta_norm_sq / err_norm_sq)))

        if bf16_proj_sq > 0.0:
            q_proj = u @ dq_sel
            dir_retention = float(np.sum(bf16_proj * q_proj)) / bf16_proj_sq
        else:
            dir_retention = 0.0

        if has_unsel:
            dq_unsel = dq[:, unsel_mask]
            unsel_changed = int(np.count_nonzero(dq_unsel))
            unsel_drift = float(np.linalg.norm(dq_unsel))
            off_support_ratio = (unsel_drift / delta_norm) if delta_norm > 0.0 else 0.0
        else:
            unsel_changed = 0
            off_support_ratio = 0.0

        fmt_bytes = _format_storage_bytes(rows, cols, spec)
        results[fmt_name] = {
            "format": fmt_name,
            "bits_per_weight": spec.bits_per_weight,
            "block_size": spec.block_size,
            "family": spec.family,
            "directional_push_retention": round(float(dir_retention), 6),
            "delta_cosine_similarity": round(float(delta_cos), 6),
            "selected_columns_cosine_similarity": round(float(sel_cos), 6),
            "sqnr_db": round(float(sqnr_db), 4),
            "realized_delta_frobenius_norm": round(float(q_norm), 6),
            "bf16_delta_frobenius_norm": round(float(delta_norm), 6),
            "off_support_collateral_drift_ratio": round(float(off_support_ratio), 6),
            "off_support_changed_entries": int(unsel_changed),
            "format_storage_bytes": int(fmt_bytes),
            "pin_q8_0_overhead_bytes": int(max(0, q8_bytes - fmt_bytes)),
            "pin_bf16_overhead_bytes": int(max(0, bf16_bytes - fmt_bytes)),
        }
    return results


def audit_tensor_quantization_survival(
    *,
    checkpoint_name: str,
    w_base: Any,
    w_edit: Any,
    selected_columns: Sequence[int],
    dtype: str = "BF16",
    shard: str | None = None,
    direction_u: Sequence[float] | None = None,
    formats: Sequence[str] = DEFAULT_QUANT_FORMATS,
    use_numpy: bool | None = None,
) -> dict[str, Any]:
    """Audit quantization survival for one edited 2D weight matrix across target formats."""
    fmt_list = tuple(formats)
    if not fmt_list:
        raise ValueError("formats must be a nonempty sequence")
    for fmt_name in fmt_list:
        if fmt_name not in QUANT_FORMAT_SPECS:
            raise ValueError(f"Unsupported quantization format: {fmt_name}")

    np_mod = _try_import_numpy() if (use_numpy is None or use_numpy) else None
    if use_numpy is True and np_mod is None:
        raise ImportError("use_numpy=True requested but numpy is not installed")

    if np_mod is not None and (use_numpy is True or use_numpy is None):
        wb_arr = np_mod.asarray(w_base, dtype=np_mod.float64)
        we_arr = np_mod.asarray(w_edit, dtype=np_mod.float64)
        if wb_arr.ndim != 2 or we_arr.shape != wb_arr.shape:
            raise ValueError("w_base and w_edit must be 2D matrices of identical shape")
        rows, cols = int(wb_arr.shape[0]), int(wb_arr.shape[1])
        sorted_cols = sorted(set(int(c) for c in selected_columns))
        if not sorted_cols or any(not (0 <= c < cols) for c in sorted_cols):
            raise ValueError(f"Invalid selected_columns for {checkpoint_name}")
        per_format = _evaluate_survival_metrics_np(wb_arr, we_arr, sorted_cols, fmt_list, direction_u, np_mod)
    else:
        wb_py = [list(r) for r in w_base]
        we_py = [list(r) for r in w_edit]
        rows = len(wb_py)
        cols = len(wb_py[0]) if rows else 0
        if rows == 0 or cols == 0 or len(we_py) != rows or any(len(r) != cols for r in wb_py) or any(len(r) != cols for r in we_py):
            raise ValueError("w_base and w_edit must be non-empty 2D matrices of identical shape")
        sorted_cols = sorted(set(int(c) for c in selected_columns))
        if not sorted_cols or any(not (0 <= c < cols) for c in sorted_cols):
            raise ValueError(f"Invalid selected_columns for {checkpoint_name}")
        per_format = _evaluate_survival_metrics_py(wb_py, we_py, sorted_cols, fmt_list, direction_u)

    mapping = hf_tensor_to_gguf_name(checkpoint_name)
    return {
        "checkpoint_name": checkpoint_name,
        "shard": shard,
        "dtype": dtype,
        "shape": [rows, cols],
        "num_parameters": rows * cols,
        "selected_column_count": len(sorted_cols),
        "selected_columns": sorted_cols,
        "mapping": mapping,
        "formats": per_format,
    }


def _classify_format_verdict(
    spec: QuantFormatSpec,
    *,
    min_dir_retention: float,
    min_delta_cosine: float,
    min_sqnr_db: float,
    max_off_support_drift: float,
) -> tuple[str, str]:
    if spec.family == "ternary":
        if min_sqnr_db < 10.0 or min_delta_cosine < 0.85 or min_dir_retention < 0.90:
            return (
                "use_runtime_cvec_for_ternary",
                (
                    f"Ternary {spec.name} degrades post-hoc weight edits "
                    f"(min SQNR {min_sqnr_db:.1f} dB, min cosine {min_delta_cosine:.3f}, "
                    f"min directional retention {min_dir_retention:.3f}); use runtime control-vector "
                    "steering (or QAT) rather than unpinned ternary weight quantization."
                ),
            )
        return ("safe_unpinned", f"Simulated {spec.name} retains edited delta within safe bounds.")

    if spec.name in ("Q8_0", "FP8_E4M3"):
        if (
            min_delta_cosine >= 0.95
            and min_sqnr_db >= 12.0
            and min_dir_retention >= 0.95
            and max_off_support_drift <= 0.05
        ):
            return (
                "safe_unpinned",
                (
                    f"{spec.name} preserves surgical edits cleanly "
                    f"(min cosine {min_delta_cosine:.3f}, min SQNR {min_sqnr_db:.1f} dB, "
                    f"max off-support drift {max_off_support_drift:.3f})."
                ),
            )
        return (
            "pin_bf16_recommended",
            (
                f"{spec.name} shows measurable edit rounding on at least one tensor "
                f"(min cosine {min_delta_cosine:.3f}, min SQNR {min_sqnr_db:.1f} dB); "
                "pin edited tensors to BF16/F16."
            ),
        )

    # Sub-8-bit GGUF / HF quant formats (Q6_K, Q4_K_M, INT4_G128, IQ3_XXS)
    if (
        min_delta_cosine < 0.80
        or min_sqnr_db < 6.0
        or min_dir_retention < 0.85
        or max_off_support_drift > 0.15
    ):
        return (
            "pin_q8_0_mandatory",
            (
                f"Unpinned {spec.name} severely degrades the surgical edit "
                f"(min cosine {min_delta_cosine:.3f}, min SQNR {min_sqnr_db:.1f} dB, "
                f"max off-support drift {max_off_support_drift:.3f}); pin edited tensors to Q8_0."
            ),
        )
    if (
        min_delta_cosine < 0.95
        or min_sqnr_db < 12.0
        or min_dir_retention < 0.95
        or max_off_support_drift > 0.05
    ):
        return (
            "pin_q8_0_recommended",
            (
                f"Unpinned {spec.name} introduces noticeable edit noise or block spillover "
                f"(min cosine {min_delta_cosine:.3f}, min SQNR {min_sqnr_db:.1f} dB, "
                f"max off-support drift {max_off_support_drift:.3f}); pinning edited tensors to Q8_0 is recommended."
            ),
        )
    return (
        "safe_unpinned",
        f"Simulated {spec.name} preserves the edited delta within thresholds (still verify empirically via Gate G2).",
    )


def build_quantization_recipe_from_tensor_audits(
    tensor_audits: Sequence[dict[str, Any]],
    *,
    formats: Sequence[str] = DEFAULT_QUANT_FORMATS,
    candidate_id: str | None = None,
    alpha: float | None = None,
    source_schema: str | None = None,
    source_manifest_sha256: str | None = None,
    base_model_repo: str | None = None,
    base_model_revision: str | None = None,
) -> dict[str, Any]:
    """Assemble a canonical, cryptographically hashed ``quantization_recipe.json`` payload."""
    if not tensor_audits:
        raise ValueError("tensor_audits must be nonempty")
    fmt_list = tuple(formats)
    for fmt_name in fmt_list:
        if fmt_name not in QUANT_FORMAT_SPECS:
            raise ValueError(f"Unsupported quantization format: {fmt_name}")

    gguf_regexes: list[str] = []
    seen_regexes: set[str] = set()
    unmapped_tensors: list[str] = []
    hf_ignore_modules: list[str] = []
    seen_hf_modules: set[str] = set()

    total_edited_params = 0
    for ta in tensor_audits:
        total_edited_params += int(ta["num_parameters"])
        mapping = ta["mapping"]
        hf_mod = mapping["hf_module_name"]
        if hf_mod not in seen_hf_modules:
            seen_hf_modules.add(hf_mod)
            hf_ignore_modules.append(hf_mod)
        if mapping["mapped"] and mapping["gguf_regex"]:
            rx = mapping["gguf_regex"]
            if rx not in seen_regexes:
                seen_regexes.add(rx)
                gguf_regexes.append(rx)
        else:
            unmapped_tensors.append(ta["checkpoint_name"])

    hf_ignore_modules.sort()
    unmapped_tensors.sort()

    llama_args_q8_0: list[str] = []
    llama_args_bf16: list[str] = []
    for rx in gguf_regexes:
        llama_args_q8_0.extend(["--tensor-type", f"{rx}=q8_0"])
        llama_args_bf16.extend(["--tensor-type", f"{rx}=bf16"])

    shell_flags_q8_0 = " ".join(shlex.quote(arg) for arg in llama_args_q8_0)
    shell_flags_bf16 = " ".join(shlex.quote(arg) for arg in llama_args_bf16)

    format_summaries: dict[str, dict[str, Any]] = {}
    for fmt_name in fmt_list:
        spec = QUANT_FORMAT_SPECS[fmt_name]
        f_entries = [ta["formats"][fmt_name] for ta in tensor_audits]
        min_dir = min(e["directional_push_retention"] for e in f_entries)
        min_cos = min(e["delta_cosine_similarity"] for e in f_entries)
        min_sel_cos = min(e["selected_columns_cosine_similarity"] for e in f_entries)
        min_sqnr = min(e["sqnr_db"] for e in f_entries)
        max_drift = max(e["off_support_collateral_drift_ratio"] for e in f_entries)
        total_off_changed = sum(int(e["off_support_changed_entries"]) for e in f_entries)
        total_q8_overhead = sum(int(e["pin_q8_0_overhead_bytes"]) for e in f_entries)
        total_bf16_overhead = sum(int(e["pin_bf16_overhead_bytes"]) for e in f_entries)

        verdict, rationale = _classify_format_verdict(
            spec,
            min_dir_retention=min_dir,
            min_delta_cosine=min_cos,
            min_sqnr_db=min_sqnr,
            max_off_support_drift=max_drift,
        )
        format_summaries[fmt_name] = {
            "format": fmt_name,
            "bits_per_weight": spec.bits_per_weight,
            "block_size": spec.block_size,
            "family": spec.family,
            "verdict": verdict,
            "rationale": rationale,
            "min_directional_push_retention": round(float(min_dir), 6),
            "min_delta_cosine_similarity": round(float(min_cos), 6),
            "min_selected_columns_cosine_similarity": round(float(min_sel_cos), 6),
            "min_sqnr_db": round(float(min_sqnr), 4),
            "max_off_support_collateral_drift_ratio": round(float(max_drift), 6),
            "total_off_support_changed_entries": int(total_off_changed),
            "total_pin_q8_0_overhead_bytes": int(total_q8_overhead),
            "total_pin_q8_0_overhead_mib": round(total_q8_overhead / (1024.0 * 1024.0), 4),
            "total_pin_bf16_overhead_bytes": int(total_bf16_overhead),
            "total_pin_bf16_overhead_mib": round(total_bf16_overhead / (1024.0 * 1024.0), 4),
        }

    recipe: dict[str, Any] = {
        "schema": QUANTIZATION_RECIPE_SCHEMA,
        "claim_scope": QUANTIZATION_AUDIT_CLAIM_SCOPE,
        "empirical_quant_gate_g2_passed": False,
        "candidate_id": candidate_id,
        "alpha": float(alpha) if alpha is not None else None,
        "source_schema": source_schema,
        "source_manifest_sha256": source_manifest_sha256,
        "base_model_repo": base_model_repo,
        "base_model_revision": base_model_revision,
        "edited_tensor_count": len(tensor_audits),
        "total_edited_matrix_parameters": int(total_edited_params),
        "recommended_pin_precision": "q8_0",
        "gguf_pin_tensor_regexes": gguf_regexes,
        "unmapped_gguf_tensors": unmapped_tensors,
        "llama_quantize_tensor_type_args_q8_0": llama_args_q8_0,
        "llama_quantize_tensor_type_args_bf16": llama_args_bf16,
        "llama_quantize_shell_flags_q8_0": shell_flags_q8_0,
        "llama_quantize_shell_flags_bf16": shell_flags_bf16,
        "vllm_llmcompressor_ignore": hf_ignore_modules,
        "awq_gptq_modules_to_not_convert": list(hf_ignore_modules),
        "format_summaries": format_summaries,
        "tensors": list(tensor_audits),
    }
    recipe["recipe_sha256"] = _digest_object(recipe)
    return recipe


def validate_quantization_recipe(
    recipe: Mapping[str, Any],
    *,
    expected_recipe_sha256: str | None = None,
) -> dict[str, Any]:
    """Validate structural and SHA-256 integrity of a WP13 quantization recipe."""
    if not isinstance(recipe, Mapping):
        raise ValueError("Quantization recipe must be a JSON object")
    if recipe.get("schema") != QUANTIZATION_RECIPE_SCHEMA:
        raise ValueError(f"Unsupported quantization recipe schema: {recipe.get('schema')!r}")
    if recipe.get("claim_scope") != QUANTIZATION_AUDIT_CLAIM_SCOPE:
        raise ValueError(f"Unexpected quantization recipe claim_scope: {recipe.get('claim_scope')!r}")
    if recipe.get("empirical_quant_gate_g2_passed") is not False:
        raise ValueError("Offline quantization audit recipe must keep empirical_quant_gate_g2_passed=False")

    digest = _validate_sha256(recipe.get("recipe_sha256"), "recipe_sha256")
    body = {k: v for k, v in recipe.items() if k != "recipe_sha256"}
    computed = _digest_object(body)
    if computed != digest:
        raise ValueError(f"recipe_sha256 integrity mismatch: expected {computed}, got {digest}")
    if expected_recipe_sha256 is not None:
        exp = _validate_sha256(expected_recipe_sha256, "expected_recipe_sha256")
        if digest != exp:
            raise ValueError(f"recipe_sha256 {digest} does not match expected {exp}")

    tensors = recipe.get("tensors")
    if not isinstance(tensors, list) or not tensors:
        raise ValueError("Quantization recipe must include nonempty tensors list")
    if recipe.get("edited_tensor_count") != len(tensors):
        raise ValueError("edited_tensor_count does not match len(tensors)")

    summaries = recipe.get("format_summaries")
    if not isinstance(summaries, Mapping) or not summaries:
        raise ValueError("Quantization recipe must include nonempty format_summaries")
    for fmt_name, summary in summaries.items():
        if fmt_name not in QUANT_FORMAT_SPECS:
            raise ValueError(f"Unknown format in format_summaries: {fmt_name}")
        if not isinstance(summary, Mapping) or summary.get("verdict") not in SUPPORTED_VERDICTS:
            raise ValueError(f"Invalid verdict in format_summaries[{fmt_name!r}]")

    return dict(recipe)


def _write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def _audit_raw_pair(
    *,
    checkpoint_name: str,
    shard: str,
    dtype: str,
    rows: int,
    cols: int,
    selected_columns: Sequence[int],
    base_raw: bytes,
    edit_raw: bytes,
    formats: Sequence[str],
    use_numpy: bool | None,
) -> dict[str, Any]:
    np_mod = _try_import_numpy() if (use_numpy is None or use_numpy) else None
    if use_numpy is True and np_mod is None:
        raise ImportError("use_numpy=True requested but numpy is not installed")
    if np_mod is not None and (use_numpy is True or use_numpy is None):
        wb = _decode_raw_tensor_f32_np(base_raw, dtype, rows, cols, np_mod)
        we = _decode_raw_tensor_f32_np(edit_raw, dtype, rows, cols, np_mod)
        return audit_tensor_quantization_survival(
            checkpoint_name=checkpoint_name,
            w_base=wb,
            w_edit=we,
            selected_columns=selected_columns,
            dtype=dtype,
            shard=shard,
            formats=formats,
            use_numpy=True,
        )
    wb_py = _decode_raw_tensor_f32_py(base_raw, dtype, rows, cols)
    we_py = _decode_raw_tensor_f32_py(edit_raw, dtype, rows, cols)
    return audit_tensor_quantization_survival(
        checkpoint_name=checkpoint_name,
        w_base=wb_py,
        w_edit=we_py,
        selected_columns=selected_columns,
        dtype=dtype,
        shard=shard,
        formats=formats,
        use_numpy=False,
    )


def audit_checkpoint_quantization_survival(
    *,
    base_model_dir: str | Path,
    edited_model_dir: str | Path | None = None,
    patch_dir: str | Path | None = None,
    manifest_path: str | Path | None = None,
    formats: Sequence[str] = DEFAULT_QUANT_FORMATS,
    output_json: str | Path | None = None,
    use_numpy: bool | None = None,
) -> dict[str, Any]:
    """Audit quantization survival directly from on-disk safetensors checkpoints or a WP09 patch.

    Provide ``base_model_dir`` plus EITHER:
    - ``edited_model_dir`` (containing ``trial_manifest.json`` or ``validated_export_manifest.json``,
      or an explicit ``manifest_path``), OR
    - ``patch_dir`` (a WP09 compact patch directory containing ``validated_patch_manifest.json``
      and ``patch_slices.safetensors`` — reconstructs only the edited matrices in memory).
    """
    if (edited_model_dir is None) == (patch_dir is None):
        raise ValueError("Provide exactly one of edited_model_dir or patch_dir")

    base_dir = Path(base_model_dir)
    if base_dir.is_symlink() or not base_dir.is_dir():
        raise ValueError(f"base_model_dir must be a real non-symlink directory: {base_dir}")

    tensor_audits: list[dict[str, Any]] = []
    candidate_id: str | None = None
    alpha: float | None = None
    source_schema: str | None = None
    source_manifest_sha256: str | None = None
    base_model_repo: str | None = None
    base_model_revision: str | None = None

    if patch_dir is not None:
        p_dir = Path(patch_dir)
        if p_dir.is_symlink() or not p_dir.is_dir():
            raise ValueError(f"patch_dir must be a real non-symlink directory: {p_dir}")
        p_manifest_path = Path(manifest_path) if manifest_path is not None else (p_dir / "validated_patch_manifest.json")
        p_manifest = _load_json_strict(p_manifest_path)
        validate_validated_patch_manifest(p_manifest)

        slices_path = p_dir / p_manifest["slices_filename"]
        slices_audit = audit_safetensors_pure(slices_path)
        if slices_audit["file_sha256"] != p_manifest["slices_file_sha256"]:
            raise ValueError("Patch slices file SHA-256 mismatch")
        s_header, s_data_start, _ = read_safetensors_layout(slices_path)

        candidate_id = p_manifest["candidate_id"]
        alpha = float(p_manifest["alpha"])
        source_schema = VALIDATED_PATCH_SCHEMA
        source_manifest_sha256 = p_manifest["manifest_sha256"]
        base_model_repo = p_manifest.get("base_model_repo")
        base_model_revision = p_manifest.get("base_model_revision")

        base_layouts: dict[str, tuple[dict[str, Any], int]] = {}
        for t_entry in p_manifest["tensors"]:
            shard_name = t_entry["shard"]
            ckpt_name = t_entry["checkpoint_name"]
            dtype = t_entry["dtype"]
            if dtype not in _EDITABLE_DTYPES:
                raise ValueError(f"Unsupported dtype {dtype!r} for {ckpt_name}")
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

            key_prefix = f"{shard_name}::{ckpt_name}"
            val_key = f"{key_prefix}::values"
            col_key = f"{key_prefix}::columns"
            if col_key not in s_header or val_key not in s_header:
                raise ValueError(f"Patch slices missing keys for {key_prefix}")
            col_raw = _read_tensor_bytes(slices_path, s_header, s_data_start, col_key)
            decoded_cols = list(struct.unpack(f"<{len(col_raw) // 8}q", col_raw))
            if decoded_cols != sel_cols:
                raise ValueError(f"Patch columns mismatch manifest for {ckpt_name}")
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
                raise ValueError(f"Reconstructed edited tensor SHA-256 mismatch for {ckpt_name}")

            tensor_audits.append(
                _audit_raw_pair(
                    checkpoint_name=ckpt_name,
                    shard=shard_name,
                    dtype=dtype,
                    rows=rows,
                    cols=cols,
                    selected_columns=sel_cols,
                    base_raw=base_raw,
                    edit_raw=edit_raw,
                    formats=formats,
                    use_numpy=use_numpy,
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
            raise FileNotFoundError(
                f"No validated_export_manifest.json or trial_manifest.json found in {e_dir}; pass manifest_path"
            )
        manifest = _load_json_strict(m_path)
        schema = manifest.get("schema")
        if schema == VALIDATED_EXPORT_SCHEMA:
            validate_validated_export_manifest(manifest)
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

        edited_entries = manifest.get("edited_tensors")
        if not isinstance(edited_entries, list) or not edited_entries:
            raise ValueError("Checkpoint manifest has no edited_tensors entries")

        base_layouts = {}
        edit_layouts: dict[str, tuple[dict[str, Any], int]] = {}
        for entry in edited_entries:
            shard_name = entry["shard"]
            ckpt_name = entry["checkpoint_name"]
            sel_cols = entry["selected_columns"]
            b_shard = base_dir / shard_name
            e_shard = e_dir / shard_name
            if not b_shard.is_file() or b_shard.is_symlink():
                raise FileNotFoundError(f"Base shard missing or symlinked: {b_shard}")
            if not e_shard.is_file() or e_shard.is_symlink():
                raise FileNotFoundError(f"Edited shard missing or symlinked: {e_shard}")
            if shard_name not in base_layouts:
                b_header, b_data_start, _ = read_safetensors_layout(b_shard)
                base_layouts[shard_name] = (b_header, b_data_start)
            if shard_name not in edit_layouts:
                e_header, e_data_start, _ = read_safetensors_layout(e_shard)
                edit_layouts[shard_name] = (e_header, e_data_start)
            b_header, b_data_start = base_layouts[shard_name]
            e_header, e_data_start = edit_layouts[shard_name]
            if ckpt_name not in b_header or ckpt_name not in e_header:
                raise ValueError(f"Tensor {ckpt_name} missing from shard {shard_name}")
            b_meta = b_header[ckpt_name]
            e_meta = e_header[ckpt_name]
            dtype = b_meta["dtype"]
            if dtype not in _EDITABLE_DTYPES or e_meta["dtype"] != dtype:
                raise ValueError(f"Unsupported or mismatched dtype for {ckpt_name}: {dtype}")
            if b_meta["shape"] != e_meta["shape"] or len(b_meta["shape"]) != 2:
                raise ValueError(f"Invalid or mismatched 2D shape for {ckpt_name}")
            rows, cols = b_meta["shape"]
            base_raw = _read_tensor_bytes(b_shard, b_header, b_data_start, ckpt_name)
            edit_raw = _read_tensor_bytes(e_shard, e_header, e_data_start, ckpt_name)
            if entry.get("base_sha256") and hashlib.sha256(base_raw).hexdigest() != entry["base_sha256"]:
                raise ValueError(f"Base tensor SHA-256 mismatch for {ckpt_name}")
            if entry.get("edited_sha256") and hashlib.sha256(edit_raw).hexdigest() != entry["edited_sha256"]:
                raise ValueError(f"Edited tensor SHA-256 mismatch for {ckpt_name}")

            tensor_audits.append(
                _audit_raw_pair(
                    checkpoint_name=ckpt_name,
                    shard=shard_name,
                    dtype=dtype,
                    rows=rows,
                    cols=cols,
                    selected_columns=sel_cols,
                    base_raw=base_raw,
                    edit_raw=edit_raw,
                    formats=formats,
                    use_numpy=use_numpy,
                )
            )

    recipe = build_quantization_recipe_from_tensor_audits(
        tensor_audits,
        formats=formats,
        candidate_id=candidate_id,
        alpha=alpha,
        source_schema=source_schema,
        source_manifest_sha256=source_manifest_sha256,
        base_model_repo=base_model_repo,
        base_model_revision=base_model_revision,
    )
    validate_quantization_recipe(recipe)

    if output_json is not None:
        out_path = Path(output_json)
        if out_path.is_symlink():
            raise ValueError(f"Refusing to write through symlink: {out_path}")
        if out_path.exists() and not stat.S_ISREG(out_path.stat().st_mode):
            raise ValueError(f"output_json must be a regular file path: {out_path}")
        _write_json_atomic(out_path, recipe)

    return recipe


__all__ = [
    "QUANTIZATION_RECIPE_SCHEMA",
    "QUANTIZATION_AUDIT_CLAIM_SCOPE",
    "QUANTIZATION_RECIPE_FILENAME",
    "QuantFormatSpec",
    "QUANT_FORMAT_SPECS",
    "DEFAULT_QUANT_FORMATS",
    "SUPPORTED_VERDICTS",
    "hf_tensor_to_gguf_name",
    "simulate_quantize_matrix",
    "audit_tensor_quantization_survival",
    "build_quantization_recipe_from_tensor_audits",
    "validate_quantization_recipe",
    "audit_checkpoint_quantization_survival",
]
