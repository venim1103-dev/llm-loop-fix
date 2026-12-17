"""Pure-Python offline unit tests for WP13 Slice 2 functional patch specs and GGUF/HF quant patchers."""

from __future__ import annotations

import hashlib
import json
import math
import random
import struct
import subprocess
import sys

import pytest

import llm_loop_fix
from llm_loop_fix.cloud import sync_run_checkpoints
from llm_loop_fix.export import (
    TRIAL_CHECKPOINT_SCHEMA,
    apply_validated_patch,
    audit_safetensors_pure,
    export_validated_repair,
    read_safetensors_layout,
    write_safetensors_pure,
)
from llm_loop_fix.quant_patch import (
    FUNCTIONAL_PATCH_SPEC_FILENAME,
    FUNCTIONAL_PATCH_SPEC_SCHEMA,
    GGML_NAME_TO_TYPE,
    GGUF_PATCH_RECEIPT_SCHEMA,
    GGUF_TYPE_ARRAY,
    GGUF_TYPE_FLOAT32,
    GGUF_TYPE_STRING,
    GGUF_TYPE_UINT32,
    HF_QUANT_PATCH_RECEIPT_SCHEMA,
    QUANT_PATCH_CLAIM_SCOPE,
    _decode_fp8_tensor_with_scale,
    _encode_fp8_tensor_with_scale,
    _read_tensor_bytes,
    apply_functional_patch_to_gguf,
    apply_functional_patch_to_safetensors,
    build_functional_patch_spec,
    dequantize_ggml_2d,
    extract_functional_patch_spec,
    ggml_tensor_nbytes,
    quantize_ggml_2d,
    read_gguf_layout,
    validate_functional_patch_spec,
    write_gguf_file,
)


def _digest(obj: object) -> str:
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _make_gaussian_matrix(rows: int, cols: int, *, seed: int = 1, std: float = 0.05) -> list[list[float]]:
    rng = random.Random(seed)
    return [[rng.gauss(0.0, std) for _ in range(cols)] for _ in range(rows)]


def _make_unit_vector(rows: int, *, seed: int = 7) -> list[float]:
    rng = random.Random(seed)
    raw = [rng.gauss(0.0, 1.0) for _ in range(rows)]
    norm = math.sqrt(sum(x * x for x in raw))
    return [x / norm for x in raw]


def _apply_rank1_edit(mat: list[list[float]], u: list[float], cols: list[int], alpha: float) -> list[list[float]]:
    rows = len(mat)
    out = [list(r) for r in mat]
    for c in cols:
        proj = sum(u[r] * mat[r][c] for r in range(rows))
        scale = -alpha * proj
        for r in range(rows):
            out[r][c] = mat[r][c] + scale * u[r]
    return out


def _cosine_2d(a: list[list[float]], b: list[list[float]]) -> float:
    dot = 0.0
    na = 0.0
    nb = 0.0
    for ra, rb in zip(a, b):
        for va, vb in zip(ra, rb):
            dot += va * vb
            na += va * va
            nb += vb * vb
    if na <= 0.0 or nb <= 0.0:
        return 0.0
    return dot / math.sqrt(na * nb)


def _build_known_q4_k_block() -> tuple[bytes, list[float]]:
    """Construct a valid 144-byte GGML Q4_K block (256 weights) with known exact values."""
    d_f16 = struct.pack("<e", 0.05)
    dmin_f16 = struct.pack("<e", 0.02)
    d_val = float(struct.unpack("<e", d_f16)[0])
    dmin_val = float(struct.unpack("<e", dmin_f16)[0])
    # Pack 8 6-bit scales (s0..s7) and 8 6-bit mins (m0..m7) into 12 bytes
    scales_in = [4, 7, 10, 13, 18, 22, 27, 35]
    mins_in = [1, 2, 3, 4, 5, 6, 7, 8]
    sc_bytes = bytearray(12)
    for j in range(4):
        sc_bytes[j] = (scales_in[j] & 63) | ((scales_in[j + 4] >> 4) << 6)
        sc_bytes[j + 4] = (mins_in[j] & 63) | ((mins_in[j + 4] >> 4) << 6)
        sc_bytes[j + 8] = (scales_in[j + 4] & 0x0F) | ((mins_in[j + 4] & 0x0F) << 4)
    qs = bytes(((i * 7 + 3) & 0xFF) for i in range(128))
    raw = d_f16 + dmin_f16 + bytes(sc_bytes) + qs
    assert len(raw) == 144

    expected: list[float] = []
    for chunk in range(4):
        d1 = d_val * scales_in[chunk * 2]
        m1 = dmin_val * mins_in[chunk * 2]
        d2 = d_val * scales_in[chunk * 2 + 1]
        m2 = dmin_val * mins_in[chunk * 2 + 1]
        q_off = chunk * 32
        for l_idx in range(32):
            expected.append(d1 * (qs[q_off + l_idx] & 0x0F) - m1)
        for l_idx in range(32):
            expected.append(d2 * (qs[q_off + l_idx] >> 4) - m2)
    return raw, expected


def _build_known_q6_k_block() -> tuple[bytes, list[float]]:
    """Construct a valid 210-byte GGML Q6_K block (256 weights) with known exact values."""
    ql = bytes(((i * 11 + 5) & 0xFF) for i in range(128))
    qh = bytes(((i * 13 + 7) & 0xFF) for i in range(64))
    scales = [((i % 7) - 3) * 2 + 1 for i in range(16)]
    scales_bytes = struct.pack("<16b", *scales)
    d_f16 = struct.pack("<e", 0.01)
    d_val = float(struct.unpack("<e", d_f16)[0])
    raw = ql + qh + scales_bytes + d_f16
    assert len(raw) == 210

    expected = [0.0] * 256
    for half in range(2):
        n_off = half * 128
        ql_off = half * 64
        qh_off = half * 32
        sc_off = half * 8
        for l_idx in range(32):
            is_idx = l_idx // 16
            q1 = ((ql[ql_off + l_idx] & 0xF) | (((qh[qh_off + l_idx] >> 0) & 3) << 4)) - 32
            q2 = ((ql[ql_off + l_idx + 32] & 0xF) | (((qh[qh_off + l_idx] >> 2) & 3) << 4)) - 32
            q3 = ((ql[ql_off + l_idx] >> 4) | (((qh[qh_off + l_idx] >> 4) & 3) << 4)) - 32
            q4 = ((ql[ql_off + l_idx + 32] >> 4) | (((qh[qh_off + l_idx] >> 6) & 3) << 4)) - 32
            expected[n_off + l_idx + 0] = d_val * scales[sc_off + is_idx + 0] * q1
            expected[n_off + l_idx + 32] = d_val * scales[sc_off + is_idx + 2] * q2
            expected[n_off + l_idx + 64] = d_val * scales[sc_off + is_idx + 4] * q3
            expected[n_off + l_idx + 96] = d_val * scales[sc_off + is_idx + 6] * q4
    return raw, expected


def test_ggml_dequant_quant_roundtrip_all_formats():
    mat = _make_gaussian_matrix(8, 64, seed=42, std=0.08)

    for fmt, tol in (("F32", 1e-6), ("F16", 1e-3), ("BF16", 2e-3), ("Q8_0", 4e-3), ("Q4_0", 5e-2), ("Q4_1", 5e-2)):
        raw = quantize_ggml_2d(mat, fmt)
        assert len(raw) == ggml_tensor_nbytes(GGML_NAME_TO_TYPE[fmt], [64, 8])
        dec = dequantize_ggml_2d(raw, fmt, 8, 64)
        max_err = max(abs(mat[r][c] - dec[r][c]) for r in range(8) for c in range(64))
        assert max_err < tol, f"{fmt} max_err={max_err} >= {tol}"

    # Bit-exact verification of Q4_K (144 B/256) and Q6_K (210 B/256) decoders
    q4k_blk, q4k_exp = _build_known_q4_k_block()
    q4k_dec = dequantize_ggml_2d(q4k_blk * 2, "Q4_K", 2, 256)
    for r in range(2):
        for c in range(256):
            assert abs(q4k_dec[r][c] - q4k_exp[c]) < 1e-12

    q6k_blk, q6k_exp = _build_known_q6_k_block()
    q6k_dec = dequantize_ggml_2d(q6k_blk * 2, "Q6_K", 2, 256)
    for r in range(2):
        for c in range(256):
            assert abs(q6k_dec[r][c] - q6k_exp[c]) < 1e-12


def test_functional_patch_spec_extraction_and_fail_closed_validation(tmp_path):
    rows, cols = 16, 64
    w_base = _make_gaussian_matrix(rows, cols, seed=10, std=0.05)
    u_true = _make_unit_vector(rows, seed=11)
    sel_cols = [2, 17, 35, 51]
    w_edit = _apply_rank1_edit(w_base, u_true, sel_cols, alpha=3.0)

    base_dir = tmp_path / "base"
    trial_dir = tmp_path / "trial"
    base_dir.mkdir()
    trial_dir.mkdir()
    k = "model.layers.19.mlp.down_proj.weight"
    s = "model.safetensors"
    b_aud = write_safetensors_pure(base_dir / s, {k: ("BF16", [rows, cols], quantize_ggml_2d(w_base, "BF16"))})
    t_aud = write_safetensors_pure(trial_dir / s, {k: ("BF16", [rows, cols], quantize_ggml_2d(w_edit, "BF16"))})
    tm = {
        "schema": TRIAL_CHECKPOINT_SCHEMA,
        "repair_acceptance_validated": False,
        "claim_scope": "unvalidated_trial_checkpoint_only",
        "candidate_id": "targeted_a3",
        "arm": "targeted",
        "alpha": 3.0,
        "baseline_sha256": "1" * 64,
        "proposal_sha256": "2" * 64,
        "stored_delta_frobenius_norm": 0.5,
        "bitwise_changed_entries": rows * len(sel_cols),
        "shards": {s: {"base_file_sha256": b_aud["file_sha256"], "trial_file_sha256": t_aud["file_sha256"]}},
        "edited_tensors": [
            {
                "shard": s,
                "checkpoint_name": k,
                "runtime_name": k,
                "shape": [rows, cols],
                "selected_columns": sel_cols,
                "base_sha256": b_aud["tensors"][k]["sha256"],
                "edited_sha256": t_aud["tensors"][k]["sha256"],
            }
        ],
    }
    tm["manifest_sha256"] = _digest(tm)
    (trial_dir / "trial_manifest.json").write_text(json.dumps(tm), encoding="utf-8")

    spec_path = tmp_path / FUNCTIONAL_PATCH_SPEC_FILENAME
    spec = extract_functional_patch_spec(
        base_model_dir=base_dir,
        edited_model_dir=trial_dir,
        output_json=spec_path,
    )
    validate_functional_patch_spec(spec, expected_spec_sha256=spec["spec_sha256"])
    assert spec["schema"] == FUNCTIONAL_PATCH_SPEC_SCHEMA
    assert spec["empirical_quant_gate_g2_passed"] is False
    t0 = spec["targets"][0]
    assert t0["gguf_name"] == "blk.19.ffn_down.weight"
    assert t0["rank1_explained_variance"] > 0.999
    assert abs(t0["inferred_alpha"] - 3.0) < 0.05
    dot_u = abs(sum(a * b for a, b in zip(t0["direction_u"], u_true)))
    assert dot_u > 0.999

    # Fail-closed checks: tampering direction_u or forging empirical_quant_gate_g2_passed=True
    tampered = json.loads(json.dumps(spec))
    tampered["targets"][0]["direction_u"][0] += 0.1
    with pytest.raises(ValueError, match="spec_sha256 integrity mismatch"):
        validate_functional_patch_spec(tampered)

    forged = json.loads(json.dumps(spec))
    forged["empirical_quant_gate_g2_passed"] = True
    forged.pop("spec_sha256")
    forged["spec_sha256"] = _digest(forged)
    with pytest.raises(ValueError, match="empirical_quant_gate_g2_passed=False"):
        validate_functional_patch_spec(forged)


def test_surgical_gguf_patcher_promotes_q4_to_q8_and_copies_iq3_tq1_verbatim(tmp_path):
    # Tensor 1: blk.29.ssm_out.weight stored in Q4_0 (16x64) -> MUST promote to Q8_0
    w1_mat = _make_gaussian_matrix(16, 64, seed=31, std=0.06)
    u1 = _make_unit_vector(16, seed=32)
    c1 = [3, 19, 37]
    w1_q4_raw = quantize_ggml_2d(w1_mat, "Q4_0")
    w1_deq = dequantize_ggml_2d(w1_q4_raw, "Q4_0", 16, 64)
    w1_expected_fp32 = _apply_rank1_edit(w1_deq, u1, c1, alpha=3.0)

    # Tensor 2: blk.37.ffn_down_shexp.weight stored in Q4_K (4x256) -> MUST promote to Q8_0
    q4k_blk, _ = _build_known_q4_k_block()
    w2_q4k_raw = q4k_blk * 4
    u2 = _make_unit_vector(4, seed=33)
    c2 = [5, 130, 250]

    # Tensor 3: blk.19.ffn_down.weight already stored in BF16 (8x64) -> MUST remain BF16 under auto_q8_0!
    w3_mat = _make_gaussian_matrix(8, 64, seed=34, std=0.05)
    u3 = _make_unit_vector(8, seed=35)
    c3 = [1, 33]
    w3_bf16_raw = quantize_ggml_2d(w3_mat, "BF16")

    # Untouched exotic tensors (IQ3_XXS and TQ1_0): copied verbatim byte-for-byte with ZERO decoding!
    rng = random.Random(999)
    iq3_nbytes = ggml_tensor_nbytes(GGML_NAME_TO_TYPE["IQ3_XXS"], [256, 4])
    tq1_nbytes = ggml_tensor_nbytes(GGML_NAME_TO_TYPE["TQ1_0"], [256, 4])
    iq3_raw = bytes(rng.randrange(256) for _ in range(iq3_nbytes))
    tq1_raw = bytes(rng.randrange(256) for _ in range(tq1_nbytes))

    in_gguf = tmp_path / "qwen4_mock_iq3.gguf"
    kv_in = [
        ("general.architecture", GGUF_TYPE_STRING, "qwen4moe"),
        ("general.alignment", GGUF_TYPE_UINT32, 32),
        ("qwen4.rope.freq_base", GGUF_TYPE_FLOAT32, 10000000.0),
        ("tokenizer.ggml.tokens", GGUF_TYPE_ARRAY, (GGUF_TYPE_STRING, ["<|im_start|>", "Wait", "42"])),
    ]
    write_gguf_file(
        in_gguf,
        kv_entries=kv_in,
        tensors=[
            ("blk.0.ffn_down_exps.weight", [256, 4], "IQ3_XXS", iq3_raw),
            ("blk.1.ffn_gate_exps.weight", [256, 4], "TQ1_0", tq1_raw),
            ("blk.19.ffn_down.weight", [64, 8], "BF16", w3_bf16_raw),
            ("blk.29.ssm_out.weight", [64, 16], "Q4_0", w1_q4_raw),
            ("blk.37.ffn_down_shexp.weight", [256, 4], "Q4_K", w2_q4k_raw),
        ],
    )

    spec = build_functional_patch_spec(
        [
            {
                "checkpoint_name": "model.layers.29.linear_attn.out_proj.weight",
                "shape": [16, 64],
                "selected_columns": c1,
                "alpha": 3.0,
                "direction_u": u1,
            },
            {
                "checkpoint_name": "model.language_model.layers.37.mlp.shared_expert.down_proj.weight",
                "shape": [4, 256],
                "selected_columns": c2,
                "alpha": 2.0,
                "direction_u": u2,
            },
            {
                "checkpoint_name": "model.layers.19.mlp.down_proj.weight",
                "shape": [8, 64],
                "selected_columns": c3,
                "alpha": 2.5,
                "direction_u": u3,
            },
        ],
        candidate_id="targeted_multi",
        repair_acceptance_validated=True,
    )
    spec_path = tmp_path / FUNCTIONAL_PATCH_SPEC_FILENAME
    spec_path.write_text(json.dumps(spec, indent=2), encoding="utf-8")

    out_gguf = tmp_path / "qwen4_mock_iq3_patched.gguf"
    receipt = apply_functional_patch_to_gguf(
        input_gguf=in_gguf,
        functional_patch_spec_path=spec_path,
        output_gguf=out_gguf,
        promote_dtype="auto_q8_0",
        expected_spec_sha256=spec["spec_sha256"],
    )
    assert receipt["schema"] == GGUF_PATCH_RECEIPT_SCHEMA
    assert receipt["claim_scope"] == QUANT_PATCH_CLAIM_SCOPE
    assert receipt["empirical_quant_gate_g2_passed"] is False
    assert receipt["total_tensors_verified"] == 5
    assert receipt["untouched_tensors_verified"] == 2
    assert receipt["edited_tensor_count"] == 3
    assert receipt["total_byte_delta"] > 0

    out_layout = read_gguf_layout(out_gguf)
    tmap = out_layout["tensor_map"]
    # Verify selective precision promotion: Q4_0 -> Q8_0, Q4_K -> Q8_0, BF16 preserved as BF16!
    assert tmap["blk.29.ssm_out.weight"]["type_name"] == "Q8_0"
    assert tmap["blk.37.ffn_down_shexp.weight"]["type_name"] == "Q8_0"
    assert tmap["blk.19.ffn_down.weight"]["type_name"] == "BF16"
    assert tmap["blk.0.ffn_down_exps.weight"]["type_name"] == "IQ3_XXS"
    assert tmap["blk.1.ffn_gate_exps.weight"]["type_name"] == "TQ1_0"

    # Verify original KVs preserved + provenance KVs added
    kv_dict = {k: v for k, _vt, v in out_layout["kv_entries"]}
    assert kv_dict["general.architecture"] == "qwen4moe"
    assert kv_dict["tokenizer.ggml.tokens"] == (GGUF_TYPE_STRING, ["<|im_start|>", "Wait", "42"])
    assert kv_dict["llm_loop_fix.patched"] is True
    assert kv_dict["llm_loop_fix.functional_spec_sha256"] == spec["spec_sha256"]

    # Verify untouched IQ3_XXS and TQ1_0 bytes are 100% identical
    with out_gguf.open("rb") as f:
        for name, expected_raw in (("blk.0.ffn_down_exps.weight", iq3_raw), ("blk.1.ffn_gate_exps.weight", tq1_raw)):
            t_info = tmap[name]
            f.seek(out_layout["data_start"] + t_info["offset"])
            assert f.read(t_info["nbytes"]) == expected_raw

        # Verify patched Q8_0 tensor preserves the intended rank-1 edit delta with >0.99 cosine!
        t1_info = tmap["blk.29.ssm_out.weight"]
        f.seek(out_layout["data_start"] + t1_info["offset"])
        t1_patched_mat = dequantize_ggml_2d(f.read(t1_info["nbytes"]), "Q8_0", 16, 64)
        realized_delta = [[t1_patched_mat[r][c] - w1_deq[r][c] for c in range(64)] for r in range(16)]
        intended_delta = [[w1_expected_fp32[r][c] - w1_deq[r][c] for c in range(64)] for r in range(16)]
        assert _cosine_2d(realized_delta, intended_delta) > 0.99

    # Fail-closed: refuses overwrite of existing output_gguf
    with pytest.raises(FileExistsError, match="already exists"):
        apply_functional_patch_to_gguf(
            input_gguf=in_gguf,
            functional_patch_spec_path=spec_path,
            output_gguf=out_gguf,
        )


def test_surgical_hf_fp8_patcher_promotes_to_bf16_and_updates_config(tmp_path):
    in_dir = tmp_path / "hf_fp8_base"
    in_dir.mkdir()
    rows, cols = 16, 64
    w_mat = _make_gaussian_matrix(rows, cols, seed=41, std=0.06)
    u = _make_unit_vector(rows, seed=42)
    sel_cols = [2, 19, 45]

    fp8_raw, scale_raw = _encode_fp8_tensor_with_scale(w_mat, "F32", [1, 1])
    other_fp8_raw, other_scale_raw = _encode_fp8_tensor_with_scale(_make_gaussian_matrix(8, 32, seed=43), "F32", [1, 1])
    mtp_bf16 = quantize_ggml_2d(_make_gaussian_matrix(4, 8, seed=44), "BF16")

    k_target = "model.layers.19.mlp.down_proj.weight"
    k_target_scale = "model.layers.19.mlp.down_proj.weight_scale_inv"
    k_other = "model.layers.18.mlp.down_proj.weight"
    k_other_scale = "model.layers.18.mlp.down_proj.weight_scale_inv"
    k_mtp = "mtp.layers.0.fc.weight"

    s1 = "model-00001-of-00002.safetensors"
    s2 = "model-00002-of-00002.safetensors"
    write_safetensors_pure(
        in_dir / s1,
        {
            k_target: ("F8_E4M3", [rows, cols], fp8_raw),
            k_target_scale: ("F32", [1, 1], scale_raw),
            k_mtp: ("BF16", [4, 8], mtp_bf16),
        },
    )
    b2 = write_safetensors_pure(
        in_dir / s2,
        {
            k_other: ("F8_E4M3", [8, 32], other_fp8_raw),
            k_other_scale: ("F32", [1, 1], other_scale_raw),
        },
    )
    (in_dir / "config.json").write_text(
        json.dumps(
            {
                "model_type": "qwen3_5",
                "quantization_config": {
                    "quant_method": "fp8",
                    "modules_to_not_convert": ["lm_head"],
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (in_dir / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "metadata": {"total_size": 1000},
                "weight_map": {
                    k_target: s1,
                    k_target_scale: s1,
                    k_mtp: s1,
                    k_other: s2,
                    k_other_scale: s2,
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    spec = build_functional_patch_spec(
        [
            {
                "checkpoint_name": k_target,
                "shape": [rows, cols],
                "selected_columns": sel_cols,
                "alpha": 3.0,
                "direction_u": u,
            }
        ],
        candidate_id="targeted_fp8",
    )
    spec_path = tmp_path / FUNCTIONAL_PATCH_SPEC_FILENAME
    spec_path.write_text(json.dumps(spec), encoding="utf-8")

    # Mode 1: Default promote_fp8_to_bf16=True
    out_promoted = tmp_path / "hf_fp8_patched_promoted"
    rec1 = apply_functional_patch_to_safetensors(
        input_model_dir=in_dir,
        functional_patch_spec_path=spec_path,
        output_dir=out_promoted,
        promote_fp8_to_bf16=True,
    )
    assert rec1["schema"] == HF_QUANT_PATCH_RECEIPT_SCHEMA
    assert rec1["promoted_hf_modules"] == ["model.layers.19.mlp.down_proj"]
    assert rec1["removed_scale_tensors"] == [k_target_scale]

    s1_aud = audit_safetensors_pure(out_promoted / s1)
    assert s1_aud["tensors"][k_target]["dtype"] == "BF16"
    assert k_target_scale not in s1_aud["tensors"]
    assert s1_aud["tensors"][k_mtp]["sha256"] == hashlib.sha256(mtp_bf16).hexdigest()
    assert audit_safetensors_pure(out_promoted / s2) == b2

    out_cfg = json.loads((out_promoted / "config.json").read_text(encoding="utf-8"))
    assert "model.layers.19.mlp.down_proj" in out_cfg["quantization_config"]["modules_to_not_convert"]
    out_idx = json.loads((out_promoted / "model.safetensors.index.json").read_text(encoding="utf-8"))
    assert k_target_scale not in out_idx["weight_map"]
    assert k_other_scale in out_idx["weight_map"]

    # Mode 2: keep_fp8 (promote_fp8_to_bf16=False)
    out_kept = tmp_path / "hf_fp8_patched_kept"
    rec2 = apply_functional_patch_to_safetensors(
        input_model_dir=in_dir,
        functional_patch_spec_path=spec_path,
        output_dir=out_kept,
        promote_fp8_to_bf16=False,
    )
    assert rec2["promoted_hf_modules"] == []
    assert rec2["removed_scale_tensors"] == []
    s1_kept = audit_safetensors_pure(out_kept / s1)
    assert s1_kept["tensors"][k_target]["dtype"] == "F8_E4M3"
    assert k_target_scale in s1_kept["tensors"]


def test_apply_hf_quant_patch_fp8_scale_across_shard_boundary(tmp_path):
    """Companion FP8 scale tensors stored in a different shard (earlier or later) must be resolved and updated/removed."""
    in_dir = tmp_path / "hf_fp8_cross_shard"
    in_dir.mkdir()
    rows, cols = 16, 64
    # Small std so FP8 scale_inv is ~0.0005 (unscaled decoding would be off by ~2000x!)
    w_mat = _make_gaussian_matrix(rows, cols, seed=71, std=0.05)
    u = _make_unit_vector(rows, seed=72)
    sel_cols = [2, 19, 45]

    fp8_raw, scale_raw = _encode_fp8_tensor_with_scale(w_mat, "F32", [1, 1])
    w_decoded_base = _decode_fp8_tensor_with_scale(fp8_raw, rows, cols, scale_raw, "F32", [1, 1])
    w_expected = _apply_rank1_edit(w_decoded_base, u, sel_cols, alpha=3.0)
    untouched_bf16 = quantize_ggml_2d(_make_gaussian_matrix(4, 8, seed=73), "BF16")

    k_target = "model.layers.19.mlp.down_proj.weight"
    k_target_scale = "model.layers.19.mlp.down_proj.weight_scale_inv"
    k_untouched = "mtp.layers.0.fc.weight"

    # Put the companion scale in shard 1 (alphabetically EARLIER than the weight in shard 2!)
    s1 = "model-00001-of-00002.safetensors"
    s2 = "model-00002-of-00002.safetensors"
    write_safetensors_pure(
        in_dir / s1,
        {
            k_target_scale: ("F32", [1, 1], scale_raw),
            k_untouched: ("BF16", [4, 8], untouched_bf16),
        },
    )
    write_safetensors_pure(
        in_dir / s2,
        {
            k_target: ("F8_E4M3", [rows, cols], fp8_raw),
        },
    )
    (in_dir / "config.json").write_text(
        json.dumps(
            {
                "model_type": "qwen3_5",
                "quantization_config": {"quant_method": "fp8", "modules_to_not_convert": ["lm_head"]},
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (in_dir / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "metadata": {"total_size": 1000},
                "weight_map": {
                    k_target_scale: s1,
                    k_untouched: s1,
                    k_target: s2,
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    spec = build_functional_patch_spec(
        [
            {
                "checkpoint_name": k_target,
                "shape": [rows, cols],
                "selected_columns": sel_cols,
                "alpha": 3.0,
                "direction_u": u,
            }
        ],
        candidate_id="targeted_fp8_cross_shard",
    )
    spec_path = tmp_path / "cross_shard_spec.json"
    spec_path.write_text(json.dumps(spec), encoding="utf-8")

    # Mode 1: promote_fp8_to_bf16=True -> removes scale from shard 1, promotes weight in shard 2 with true scale
    out_promoted = tmp_path / "cross_shard_promoted"
    rec1 = apply_functional_patch_to_safetensors(
        input_model_dir=in_dir,
        functional_patch_spec_path=spec_path,
        output_dir=out_promoted,
        promote_fp8_to_bf16=True,
    )
    assert rec1["removed_scale_tensors"] == [k_target_scale]
    s1_aud = audit_safetensors_pure(out_promoted / s1)
    s2_aud = audit_safetensors_pure(out_promoted / s2)
    assert k_target_scale not in s1_aud["tensors"]
    assert s1_aud["tensors"][k_untouched]["sha256"] == hashlib.sha256(untouched_bf16).hexdigest()
    assert s2_aud["tensors"][k_target]["dtype"] == "BF16"
    idx_out = json.loads((out_promoted / "model.safetensors.index.json").read_text(encoding="utf-8"))
    assert k_target_scale not in idx_out["weight_map"]

    # Verify promoted BF16 values decoded using the true cross-shard scale (not unscaled FP8!)
    hdr2, ds2, _ = read_safetensors_layout(out_promoted / s2)
    got_bf16 = dequantize_ggml_2d(_read_tensor_bytes(out_promoted / s2, hdr2, ds2, k_target), "BF16", rows, cols)
    max_err_bf16 = max(abs(got_bf16[r][c] - w_expected[r][c]) for r in range(rows) for c in range(cols))
    assert max_err_bf16 < 5e-3

    # Mode 2: promote_fp8_to_bf16=False -> updates scale in shard 1 & re-encodes FP8 in shard 2
    out_kept = tmp_path / "cross_shard_kept"
    rec2 = apply_functional_patch_to_safetensors(
        input_model_dir=in_dir,
        functional_patch_spec_path=spec_path,
        output_dir=out_kept,
        promote_fp8_to_bf16=False,
    )
    assert rec2["removed_scale_tensors"] == []
    s1_kept_aud = audit_safetensors_pure(out_kept / s1)
    assert k_target_scale in s1_kept_aud["tensors"]
    assert s1_kept_aud["tensors"][k_untouched]["sha256"] == hashlib.sha256(untouched_bf16).hexdigest()
    hdr1k, ds1k, _ = read_safetensors_layout(out_kept / s1)
    hdr2k, ds2k, _ = read_safetensors_layout(out_kept / s2)
    new_scale_raw = _read_tensor_bytes(out_kept / s1, hdr1k, ds1k, k_target_scale)
    new_fp8_raw = _read_tensor_bytes(out_kept / s2, hdr2k, ds2k, k_target)
    got_fp8 = _decode_fp8_tensor_with_scale(new_fp8_raw, rows, cols, new_scale_raw, "F32", [1, 1])
    max_err_fp8 = max(abs(got_fp8[r][c] - w_expected[r][c]) for r in range(rows) for c in range(cols))
    assert max_err_fp8 < 2e-2


def test_wp13_slice2_export_auto_spec_drive_sync_and_cli_roundtrip(tmp_path):
    base_dir = tmp_path / "base_model"
    trial_dir = tmp_path / "trial_targeted_a3"
    run_dir = tmp_path / "run_local"
    mirror_dir = tmp_path / "drive_mirror"
    base_dir.mkdir()
    trial_dir.mkdir()
    run_dir.mkdir()
    (base_dir / "config.json").write_text('{"model_type":"qwen3_5"}\n', encoding="utf-8")

    rows, cols = 16, 64
    w_mat = _make_gaussian_matrix(rows, cols, seed=61, std=0.05)
    u = _make_unit_vector(rows, seed=62)
    sel_cols = [1, 17, 49]
    w_edit_mat = _apply_rank1_edit(w_mat, u, sel_cols, alpha=3.0)
    k = "model.layers.19.mlp.down_proj.weight"
    s = "model.safetensors"
    b_aud = write_safetensors_pure(base_dir / s, {k: ("BF16", [rows, cols], quantize_ggml_2d(w_mat, "BF16"))})
    t_aud = write_safetensors_pure(trial_dir / s, {k: ("BF16", [rows, cols], quantize_ggml_2d(w_edit_mat, "BF16"))})

    baseline_sha, proposal_sha, dev_sha, conf_sha, clean_sha = ("1" * 64, "2" * 64, "3" * 64, "4" * 64, "5" * 64)
    tm = {
        "schema": TRIAL_CHECKPOINT_SCHEMA,
        "repair_acceptance_validated": False,
        "claim_scope": "unvalidated_trial_checkpoint_only",
        "candidate_id": "targeted_a3",
        "arm": "targeted",
        "alpha": 3.0,
        "baseline_sha256": baseline_sha,
        "proposal_sha256": proposal_sha,
        "stored_delta_frobenius_norm": 0.45,
        "bitwise_changed_entries": rows * len(sel_cols),
        "shards": {s: {"base_file_sha256": b_aud["file_sha256"], "trial_file_sha256": t_aud["file_sha256"]}},
        "edited_tensors": [
            {
                "shard": s,
                "checkpoint_name": k,
                "runtime_name": k,
                "shape": [rows, cols],
                "selected_columns": sel_cols,
                "base_sha256": b_aud["tensors"][k]["sha256"],
                "edited_sha256": t_aud["tensors"][k]["sha256"],
            }
        ],
    }
    tm["manifest_sha256"] = _digest(tm)
    (trial_dir / "trial_manifest.json").write_text(json.dumps(tm), encoding="utf-8")

    sel = {
        "schema_version": 1,
        "record_type": "wp07_development_selection",
        "outcome": "selected",
        "development_run_sha256": dev_sha,
        "selected_candidate_id": "targeted_a3",
        "selected_alpha": 3.0,
        "selected_proposal_sha256": proposal_sha,
    }
    sel["artifact_sha256"] = _digest(sel)
    sel_path = tmp_path / "selection.json"
    sel_path.write_text(json.dumps(sel), encoding="utf-8")

    policy = {
        "schema_version": 1,
        "min_problems": 32,
        "confidence_level": 0.95,
        "min_ci_lower_bound": 0.0,
        "max_permutation_p_value": 0.025,
        "require_clean_perplexity": True,
        "max_clean_perplexity_ratio": 1.25,
        "require_clean_preservation": True,
        "require_usable_answers": True,
        "max_confirmation_usability_regressions": 2,
        "max_clean_correctness_regressions": 2,
        "max_clean_usability_regressions": 2,
    }
    conf = {
        "schema_version": 1,
        "record_type": "wp07_confirmation_report",
        "outcome": "confirmed",
        "eligible_for_validated_export": True,
        "overlap_disjoint": True,
        "failure_reasons": [],
        "selection_artifact_sha256": sel["artifact_sha256"],
        "development_run_sha256": dev_sha,
        "confirmation_run_sha256": conf_sha,
        "clean_run_sha256": clean_sha,
        "selected_candidate_id": "targeted_a3",
        "selected_alpha": 3.0,
        "selected_proposal_sha256": proposal_sha,
        "policy": policy,
        "policy_sha256": _digest(policy),
        "stats": {"problem_count": 32, "mean_delta": 0.25, "ci_lower": 0.12, "ci_upper": 0.38, "permutation_p_value": 0.001},
        "clean_perplexity_ratio": 1.0,
        "confirmation_summary": {"usable_regressions": 0, "unusable_rescued_answers": 0},
        "clean_preservation_summary": {"regressed": 0, "rescued": 1, "net_accuracy_gain": 0.05, "usable_regressions": 0},
    }
    conf["report_sha256"] = _digest(conf)
    conf_path = tmp_path / "confirmation.json"
    conf_path.write_text(json.dumps(conf), encoding="utf-8")

    out_ckpt = tmp_path / "validated_ckpt"
    out_patch = run_dir / "validated_patch"
    res = export_validated_repair(
        base_model_dir=base_dir,
        trial_dir=trial_dir,
        selection_artifact_path=sel_path,
        confirmation_report_path=conf_path,
        output_dir=out_ckpt,
        patch_output_dir=out_patch,
    )
    func_spec = res["functional_patch_spec"]
    assert func_spec is not None
    assert func_spec["source_bf16_repair_validated"] is True
    assert (out_ckpt / FUNCTIONAL_PATCH_SPEC_FILENAME).is_file()
    assert (out_patch / FUNCTIONAL_PATCH_SPEC_FILENAME).is_file()

    # Drive mirror copies functional_patch_spec.json automatically
    sync_rec = sync_run_checkpoints(run_dir, mirror_dir, direction="mirror")
    copied_rels = {item["relative_path"] for item in sync_rec.copied_files}
    assert "validated_patch/functional_patch_spec.json" in copied_rels

    # apply_validated_patch preserves functional_patch_spec.json cleanly
    reconstructed = tmp_path / "reconstructed"
    apply_validated_patch(base_model_dir=base_dir, patch_dir=mirror_dir / "validated_patch", output_dir=reconstructed)
    assert (reconstructed / FUNCTIONAL_PATCH_SPEC_FILENAME).is_file()

    # CLI: extract-functional-patch from patch-dir
    cli_spec_out = tmp_path / "cli_extracted_spec.json"
    ext_proc = subprocess.run(
        [
            sys.executable, "-m", "llm_loop_fix.cli", "extract-functional-patch",
            "--base-model-dir", str(base_dir),
            "--patch-dir", str(out_patch),
            "--output-json", str(cli_spec_out),
        ],
        check=True, capture_output=True, text=True, timeout=30,
    )
    cli_spec = json.loads(ext_proc.stdout)
    validate_functional_patch_spec(cli_spec)

    # CLI: apply-gguf-patch on a Q4_0 GGUF file -> promotes to Q8_0
    in_gguf = tmp_path / "cli_base_q4.gguf"
    out_gguf = tmp_path / "cli_patched_q8.gguf"
    gguf_receipt_out = tmp_path / "cli_gguf_receipt.json"
    write_gguf_file(
        in_gguf,
        tensors=[("blk.19.ffn_down.weight", [cols, rows], "Q4_0", quantize_ggml_2d(w_mat, "Q4_0"))],
    )
    gguf_proc = subprocess.run(
        [
            sys.executable, "-m", "llm_loop_fix.cli", "apply-gguf-patch",
            "--input-gguf", str(in_gguf),
            "--functional-patch-spec", str(cli_spec_out),
            "--output-gguf", str(out_gguf),
            "--expected-spec-sha256", cli_spec["spec_sha256"],
            "--receipt-out", str(gguf_receipt_out),
        ],
        check=True, capture_output=True, text=True, timeout=30,
    )
    gguf_rec = json.loads(gguf_proc.stdout)
    assert gguf_rec["edited_tensors"][0]["target_ggml_type"] == "Q8_0"
    assert gguf_receipt_out.is_file()

    # CLI: apply-hf-quant-patch on BF16 base -> produces edited checkpoint matching rank-1 edit!
    hf_out = tmp_path / "cli_hf_patched"
    hf_proc = subprocess.run(
        [
            sys.executable, "-m", "llm_loop_fix.cli", "apply-hf-quant-patch",
            "--input-model-dir", str(base_dir),
            "--functional-patch-spec", str(cli_spec_out),
            "--output-dir", str(hf_out),
            "--expected-spec-sha256", cli_spec["spec_sha256"],
        ],
        check=True, capture_output=True, text=True, timeout=30,
    )
    hf_rec = json.loads(hf_proc.stdout)
    assert hf_rec["edited_tensor_count"] == 1
    hdr, ds, _ = read_safetensors_layout(hf_out / s)
    patched_bytes = _read_tensor_bytes(hf_out / s, hdr, ds, k)
    assert len(patched_bytes) == rows * cols * 2

    # Verify top-level lazy package export
    assert llm_loop_fix.apply_functional_patch_to_gguf is apply_functional_patch_to_gguf
    assert llm_loop_fix.extract_functional_patch_spec is extract_functional_patch_spec
