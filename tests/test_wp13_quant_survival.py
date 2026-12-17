"""Pure-Python offline unit tests for WP13 Slice 1 quantization-survival audit and pinning recipes."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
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
    write_safetensors_pure,
)
from llm_loop_fix.quant_audit import (
    DEFAULT_QUANT_FORMATS,
    QUANT_FORMAT_SPECS,
    QUANTIZATION_AUDIT_CLAIM_SCOPE,
    QUANTIZATION_RECIPE_FILENAME,
    QUANTIZATION_RECIPE_SCHEMA,
    _format_storage_bytes,
    audit_checkpoint_quantization_survival,
    audit_tensor_quantization_survival,
    build_quantization_recipe_from_tensor_audits,
    hf_tensor_to_gguf_name,
    simulate_quantize_matrix,
    validate_quantization_recipe,
)


def _digest(obj: object) -> str:
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _make_gaussian_matrix(rows: int, cols: int, *, seed: int = 42, std: float = 0.04) -> list[list[float]]:
    rng = random.Random(seed)
    return [[rng.gauss(0.0, std) for _ in range(cols)] for _ in range(rows)]


def _apply_rank1_edit(
    w_base: list[list[float]],
    u: list[float],
    selected_cols: list[int],
    alpha: float,
) -> list[list[float]]:
    rows = len(w_base)
    cols = len(w_base[0])
    out = [list(r) for r in w_base]
    sel = set(selected_cols)
    for c in range(cols):
        if c not in sel:
            continue
        proj = sum(u[r] * w_base[r][c] for r in range(rows))
        scale = -alpha * proj
        for r in range(rows):
            out[r][c] = w_base[r][c] + scale * u[r]
    return out


def _f32_matrix_to_bf16_bytes(mat: list[list[float]]) -> bytes:
    out = bytearray()
    for row in mat:
        for val in row:
            bits = struct.unpack("<I", struct.pack("<f", float(val)))[0]
            # Round-to-nearest-even float32 -> bf16
            lsb = (bits >> 16) & 1
            rounded = (bits + 0x7FFF + lsb) >> 16
            out.extend(struct.pack("<H", rounded & 0xFFFF))
    return bytes(out)


def test_hf_tensor_to_gguf_name_mappings():
    cases = [
        (
            "model.layers.19.mlp.down_proj.weight",
            "blk.19.ffn_down.weight",
            "model.layers.19.mlp.down_proj",
            "dense_mlp",
        ),
        (
            "model.language_model.layers.37.mlp.shared_expert.down_proj.weight",
            "blk.37.ffn_down_shexp.weight",
            "model.language_model.layers.37.mlp.shared_expert.down_proj",
            "shared_mlp",
        ),
        (
            "model.layers.11.self_attn.o_proj.weight",
            "blk.11.attn_output.weight",
            "model.layers.11.self_attn.o_proj",
            "attn",
        ),
        (
            "model.layers.29.linear_attn.out_proj.weight",
            "blk.29.ssm_out.weight",
            "model.layers.29.linear_attn.out_proj",
            "gdn_attn",
        ),
        (
            "lm_head.weight",
            "output.weight",
            "lm_head",
            "lm_head",
        ),
    ]
    for ckpt_name, expected_gguf, expected_mod, expected_fam in cases:
        m = hf_tensor_to_gguf_name(ckpt_name)
        assert m["mapped"] is True
        assert m["gguf_name"] == expected_gguf
        assert m["hf_module_name"] == expected_mod
        assert m["family"] == expected_fam
        assert m["gguf_regex"] is not None
        assert m["gguf_regex"].startswith("^") and m["gguf_regex"].endswith("$")

    exp_m = hf_tensor_to_gguf_name("model.layers.3.mlp.experts.42.down_proj.weight")
    assert exp_m["mapped"] is True
    assert exp_m["gguf_name"] == "blk.3.ffn_down_exps.weight"
    assert exp_m["unfused_gguf_name"] == "blk.3.ffn_down.42.weight"
    assert exp_m["family"] == "routed_moe"

    unknown = hf_tensor_to_gguf_name("custom.unmapped.proj.weight")
    assert unknown["mapped"] is False
    assert unknown["gguf_name"] is None
    assert unknown["gguf_regex"] is None
    assert unknown["hf_module_name"] == "custom.unmapped.proj"


def test_quantization_survival_cliff_low_alpha_and_sparse_block_spillover():
    rows, cols = 32, 128
    w_base = _make_gaussian_matrix(rows, cols, seed=7, std=0.05)
    rng = random.Random(123)
    raw_u = [rng.gauss(0.0, 1.0) for _ in range(rows)]
    u_norm = math.sqrt(sum(x * x for x in raw_u))
    u = [x / u_norm for x in raw_u]

    # Case A: Emansec-style low-alpha full-width rank-1 projection (alpha = 0.25 across all columns)
    all_cols = list(range(cols))
    w_edit_low = _apply_rank1_edit(w_base, u, all_cols, alpha=0.25)
    audit_low = audit_tensor_quantization_survival(
        checkpoint_name="model.layers.29.linear_attn.out_proj.weight",
        w_base=w_base,
        w_edit=w_edit_low,
        selected_columns=all_cols,
        direction_u=u,
        use_numpy=False,
    )
    q8 = audit_low["formats"]["Q8_0"]
    q4 = audit_low["formats"]["Q4_K_M"]
    iq3 = audit_low["formats"]["IQ3_XXS"]
    ptq1 = audit_low["formats"]["PTQ1_0"]

    assert q8["delta_cosine_similarity"] > 0.90
    assert q8["sqnr_db"] > 8.0
    assert abs(q8["directional_push_retention"] - 1.0) < 0.05
    # Low-bit quant formats collapse relative to Q8_0 (the quantization survival cliff!)
    assert q4["sqnr_db"] < q8["sqnr_db"] - 10.0
    assert iq3["sqnr_db"] < q4["sqnr_db"]
    assert q4["delta_cosine_similarity"] < 0.70
    assert ptq1["delta_cosine_similarity"] < 0.50

    recipe_low = build_quantization_recipe_from_tensor_audits([audit_low])
    validate_quantization_recipe(recipe_low)
    assert recipe_low["format_summaries"]["Q4_K_M"]["verdict"] == "pin_q8_0_mandatory"
    assert recipe_low["format_summaries"]["IQ3_XXS"]["verdict"] == "pin_q8_0_mandatory"
    assert recipe_low["format_summaries"]["PTQ1_0"]["verdict"] == "use_runtime_cvec_for_ternary"
    assert "--tensor-type" in recipe_low["llama_quantize_tensor_type_args_q8_0"]
    assert "^blk\\.29\\.ssm_out\\.weight$=q8_0" in recipe_low["llama_quantize_tensor_type_args_q8_0"]

    # Case B: llm-loop-fix sparse top-K edit (4 columns inside shared 32-col blocks, alpha = 3.0)
    sparse_cols = [3, 19, 67, 101]
    w_edit_sparse = _apply_rank1_edit(w_base, u, sparse_cols, alpha=3.0)
    audit_sparse = audit_tensor_quantization_survival(
        checkpoint_name="model.layers.19.mlp.down_proj.weight",
        w_base=w_base,
        w_edit=w_edit_sparse,
        selected_columns=sparse_cols,
        use_numpy=False,  # also exercises automatic direction u inference!
    )
    sp_q8 = audit_sparse["formats"]["Q8_0"]
    sp_q4 = audit_sparse["formats"]["Q4_K_M"]
    sp_int4 = audit_sparse["formats"]["INT4_G128"]
    # High-alpha sparse edit alters block max/min, causing collateral drift in untouched neighbor columns!
    assert sp_q4["off_support_changed_entries"] > 0
    assert sp_q4["off_support_collateral_drift_ratio"] > 0.0
    assert sp_int4["off_support_changed_entries"] > 0
    assert sp_q8["sqnr_db"] > sp_q4["sqnr_db"] + 15.0
    assert sp_q8["off_support_collateral_drift_ratio"] < sp_q4["off_support_collateral_drift_ratio"]

    # Verify analytical VRAM pinning math for Qwen4-sized 4 x (2048 x 4096) ssm_out.weight matrices (~+16 MiB over Q4_K_M)
    q8_bytes_one = _format_storage_bytes(2048, 4096, QUANT_FORMAT_SPECS["Q8_0"])
    q4_bytes_one = _format_storage_bytes(2048, 4096, QUANT_FORMAT_SPECS["Q4_K_M"])
    four_overhead_mib = 4 * (q8_bytes_one - q4_bytes_one) / (1024.0 * 1024.0)
    assert 15.5 <= four_overhead_mib <= 16.5


def test_q4_k_superblock_256_shared_scale_spillover_and_isolation():
    assert QUANT_FORMAT_SPECS["Q4_K_M"].block_size == 256
    rows, cols = 16, 512  # Two complete 256-weight Q4_K superblocks
    w_base = _make_gaussian_matrix(rows, cols, seed=31, std=0.05)
    rng = random.Random(32)
    raw_u = [rng.gauss(0.0, 1.0) for _ in range(rows)]
    u_norm = math.sqrt(sum(x * x for x in raw_u))
    u = [x / u_norm for x in raw_u]

    # Editing a single 32-col subgroup [64..95] inside superblock 0 [0..255]:
    # Q8_0 (independent 32-weight blocks) has zero collateral drift,
    # whereas Q4_K_M shares FP16 d/dmin across all 8 subgroups of superblock 0 -> collateral drift!
    sub_cols = list(range(64, 96))
    w_edit_sub = _apply_rank1_edit(w_base, u, sub_cols, alpha=3.0)
    aud_sub = audit_tensor_quantization_survival(
        checkpoint_name="model.layers.19.mlp.down_proj.weight",
        w_base=w_base,
        w_edit=w_edit_sub,
        selected_columns=sub_cols,
        formats=("Q8_0", "Q4_K_M"),
        direction_u=u,
        use_numpy=False,
    )
    assert aud_sub["formats"]["Q8_0"]["off_support_changed_entries"] == 0
    assert aud_sub["formats"]["Q4_K_M"]["off_support_changed_entries"] > 0
    assert aud_sub["formats"]["Q4_K_M"]["off_support_collateral_drift_ratio"] > 0.0

    # Editing a complete 256-col superblock [256..511] leaves superblock 0 [0..255] bitwise untouched!
    sb_cols = list(range(256, 512))
    w_edit_sb = _apply_rank1_edit(w_base, u, sb_cols, alpha=3.0)
    aud_sb = audit_tensor_quantization_survival(
        checkpoint_name="model.layers.19.mlp.down_proj.weight",
        w_base=w_base,
        w_edit=w_edit_sb,
        selected_columns=sb_cols,
        formats=("Q4_K_M",),
        direction_u=u,
        use_numpy=False,
    )
    assert aud_sb["formats"]["Q4_K_M"]["off_support_changed_entries"] == 0
    assert aud_sb["formats"]["Q4_K_M"]["off_support_collateral_drift_ratio"] == 0.0

    # Verify exact Python vs NumPy parity across a full superblock + partial tail (cols=300).
    np = pytest.importorskip("numpy")
    w_300 = _make_gaussian_matrix(8, 300, seed=33, std=0.06)
    q_py = simulate_quantize_matrix(w_300, "Q4_K_M", use_numpy=False)
    q_np = simulate_quantize_matrix(np.asarray(w_300), "Q4_K_M", use_numpy=True)
    for r in range(8):
        for c in range(300):
            assert abs(q_py[r][c] - float(q_np[r, c])) < 1e-10


def test_pure_python_and_numpy_exact_parity():
    np = pytest.importorskip("numpy")
    rows, cols = 16, 50  # intentionally non-multiple of 16/32/128 to exercise tail-block parity
    w_base = _make_gaussian_matrix(rows, cols, seed=99, std=0.06)
    rng = random.Random(55)
    raw_u = [rng.gauss(0.0, 1.0) for _ in range(rows)]
    u_norm = math.sqrt(sum(x * x for x in raw_u))
    u = [x / u_norm for x in raw_u]
    sel_cols = [0, 5, 17, 33, 49]
    w_edit = _apply_rank1_edit(w_base, u, sel_cols, alpha=2.5)

    for fmt_name in DEFAULT_QUANT_FORMATS:
        q_py = simulate_quantize_matrix(w_base, fmt_name, use_numpy=False)
        q_np = simulate_quantize_matrix(np.asarray(w_base), fmt_name, use_numpy=True)
        for r in range(rows):
            for c in range(cols):
                assert abs(q_py[r][c] - float(q_np[r, c])) < 1e-10, f"Mismatch in {fmt_name} at ({r},{c})"

    aud_py = audit_tensor_quantization_survival(
        checkpoint_name="model.layers.5.mlp.down_proj.weight",
        w_base=w_base,
        w_edit=w_edit,
        selected_columns=sel_cols,
        use_numpy=False,
    )
    aud_np = audit_tensor_quantization_survival(
        checkpoint_name="model.layers.5.mlp.down_proj.weight",
        w_base=np.asarray(w_base),
        w_edit=np.asarray(w_edit),
        selected_columns=sel_cols,
        use_numpy=True,
    )
    assert aud_py["mapping"] == aud_np["mapping"]
    assert aud_py["selected_columns"] == aud_np["selected_columns"]
    for fmt_name in DEFAULT_QUANT_FORMATS:
        fp = aud_py["formats"][fmt_name]
        fn = aud_np["formats"][fmt_name]
        assert fp["off_support_changed_entries"] == fn["off_support_changed_entries"]
        assert fp["pin_q8_0_overhead_bytes"] == fn["pin_q8_0_overhead_bytes"]
        for metric_key in (
            "directional_push_retention",
            "delta_cosine_similarity",
            "selected_columns_cosine_similarity",
            "sqnr_db",
            "realized_delta_frobenius_norm",
            "bf16_delta_frobenius_norm",
            "off_support_collateral_drift_ratio",
        ):
            assert abs(fp[metric_key] - fn[metric_key]) <= 1e-5, f"{fmt_name}.{metric_key}: {fp[metric_key]} vs {fn[metric_key]}"


def test_recipe_validation_rejects_tampering_and_forged_g2_claim():
    w_base = _make_gaussian_matrix(8, 32, seed=11, std=0.05)
    u = [1.0 / math.sqrt(8.0)] * 8
    w_edit = _apply_rank1_edit(w_base, u, [2, 10], alpha=2.0)
    aud = audit_tensor_quantization_survival(
        checkpoint_name="model.layers.19.mlp.down_proj.weight",
        w_base=w_base,
        w_edit=w_edit,
        selected_columns=[2, 10],
        use_numpy=False,
    )
    recipe = build_quantization_recipe_from_tensor_audits([aud])
    validate_quantization_recipe(recipe, expected_recipe_sha256=recipe["recipe_sha256"])

    # 1. Tampered field without updating digest
    tampered = json.loads(json.dumps(recipe))
    tampered["recommended_pin_precision"] = "q4_k_m"
    with pytest.raises(ValueError, match="recipe_sha256 integrity mismatch"):
        validate_quantization_recipe(tampered)

    # 2. Forged empirical_quant_gate_g2_passed=True with recomputed digest
    forged_g2 = json.loads(json.dumps(recipe))
    forged_g2["empirical_quant_gate_g2_passed"] = True
    forged_g2.pop("recipe_sha256")
    forged_g2["recipe_sha256"] = _digest(forged_g2)
    with pytest.raises(ValueError, match="empirical_quant_gate_g2_passed=False"):
        validate_quantization_recipe(forged_g2)

    # 3. Invalid verdict with recomputed digest
    bad_verdict = json.loads(json.dumps(recipe))
    bad_verdict["format_summaries"]["Q4_K_M"]["verdict"] = "yolo_ship_it"
    bad_verdict.pop("recipe_sha256")
    bad_verdict["recipe_sha256"] = _digest(bad_verdict)
    with pytest.raises(ValueError, match="Invalid verdict"):
        validate_quantization_recipe(bad_verdict)


def _build_wp13_export_fixture(tmp_path: Path):
    base_dir = tmp_path / "base_model"
    trial_dir = tmp_path / "trial_targeted_a3"
    base_dir.mkdir()
    trial_dir.mkdir()
    (base_dir / "config.json").write_text('{"model_type":"qwen4_moe"}\n', encoding="utf-8")

    # Tensor 1: GDN ssm_out.weight (16x64 BF16, sparse columns)
    w1_mat = _make_gaussian_matrix(16, 64, seed=21, std=0.05)
    u1 = [1.0 / math.sqrt(16.0)] * 16
    w1_cols = [3, 19, 37]
    w1_edit_mat = _apply_rank1_edit(w1_mat, u1, w1_cols, alpha=3.0)
    w1_base = _f32_matrix_to_bf16_bytes(w1_mat)
    w1_edit = _f32_matrix_to_bf16_bytes(w1_edit_mat)

    # Tensor 2: MoE shared_expert.down_proj.weight (16x64 BF16, VLM prefix)
    w2_mat = _make_gaussian_matrix(16, 64, seed=22, std=0.05)
    u2 = [(1.0 if i % 2 == 0 else -1.0) / math.sqrt(16.0) for i in range(16)]
    w2_cols = [1, 33]
    w2_edit_mat = _apply_rank1_edit(w2_mat, u2, w2_cols, alpha=2.5)
    w2_base = _f32_matrix_to_bf16_bytes(w2_mat)
    w2_edit = _f32_matrix_to_bf16_bytes(w2_edit_mat)

    untouched = _f32_matrix_to_bf16_bytes(_make_gaussian_matrix(4, 8, seed=23, std=0.05))
    s1 = "model-00001-of-00002.safetensors"
    s2 = "model-00002-of-00002.safetensors"

    k1 = "model.layers.29.linear_attn.out_proj.weight"
    k2 = "model.language_model.layers.37.mlp.shared_expert.down_proj.weight"

    b1 = write_safetensors_pure(base_dir / s1, {k1: ("BF16", [16, 64], w1_base), "mtp.head.weight": ("BF16", [4, 8], untouched)})
    b2 = write_safetensors_pure(base_dir / s2, {k2: ("BF16", [16, 64], w2_base)})
    t1 = write_safetensors_pure(trial_dir / s1, {k1: ("BF16", [16, 64], w1_edit), "mtp.head.weight": ("BF16", [4, 8], untouched)})
    t2 = write_safetensors_pure(trial_dir / s2, {k2: ("BF16", [16, 64], w2_edit)})

    baseline_sha = "a" * 64
    proposal_sha = "b" * 64
    dev_sha = "c" * 64
    conf_sha = "d" * 64
    clean_sha = "e" * 64

    tm = {
        "schema": TRIAL_CHECKPOINT_SCHEMA,
        "repair_acceptance_validated": False,
        "claim_scope": "unvalidated_trial_checkpoint_only",
        "candidate_id": "targeted_a3",
        "arm": "targeted",
        "alpha": 3.0,
        "baseline_sha256": baseline_sha,
        "proposal_sha256": proposal_sha,
        "stored_delta_frobenius_norm": 0.42,
        "bitwise_changed_entries": 16 * (len(w1_cols) + len(w2_cols)),
        "shards": {
            s1: {"base_file_sha256": b1["file_sha256"], "trial_file_sha256": t1["file_sha256"]},
            s2: {"base_file_sha256": b2["file_sha256"], "trial_file_sha256": t2["file_sha256"]},
        },
        "edited_tensors": [
            {
                "shard": s1,
                "checkpoint_name": k1,
                "runtime_name": k1,
                "shape": [16, 64],
                "selected_columns": w1_cols,
                "base_sha256": b1["tensors"][k1]["sha256"],
                "edited_sha256": t1["tensors"][k1]["sha256"],
            },
            {
                "shard": s2,
                "checkpoint_name": k2,
                "runtime_name": k2,
                "shape": [16, 64],
                "selected_columns": w2_cols,
                "base_sha256": b2["tensors"][k2]["sha256"],
                "edited_sha256": t2["tensors"][k2]["sha256"],
            },
        ],
    }
    tm["manifest_sha256"] = _digest(tm)
    (trial_dir / "trial_manifest.json").write_text(json.dumps(tm, indent=2), encoding="utf-8")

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
    sel_path = tmp_path / "selection_artifact.json"
    sel_path.write_text(json.dumps(sel, indent=2), encoding="utf-8")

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
        "stats": {
            "problem_count": 32,
            "mean_delta": 0.25,
            "ci_lower": 0.12,
            "ci_upper": 0.38,
            "permutation_p_value": 0.001,
        },
        "clean_perplexity_ratio": 1.01,
        "confirmation_summary": {"usable_regressions": 0, "unusable_rescued_answers": 0},
        "clean_preservation_summary": {"regressed": 0, "rescued": 1, "net_accuracy_gain": 0.05, "usable_regressions": 0},
    }
    conf["report_sha256"] = _digest(conf)
    conf_path = tmp_path / "confirmation_report.json"
    conf_path.write_text(json.dumps(conf, indent=2), encoding="utf-8")

    return {
        "base_dir": base_dir,
        "trial_dir": trial_dir,
        "sel_path": sel_path,
        "conf_path": conf_path,
        "conf": conf,
        "shards": (s1, s2),
        "trial_audits": {s1: t1, s2: t2},
    }


def test_export_validated_emits_quantization_recipe_and_drive_syncs_it(tmp_path):
    fx = _build_wp13_export_fixture(tmp_path)
    run_dir = tmp_path / "run_local"
    mirror_dir = tmp_path / "drive_mirror"
    run_dir.mkdir()
    out_ckpt = tmp_path / "validated_checkpoint"
    out_patch = run_dir / "validated_patch"

    res = export_validated_repair(
        base_model_dir=fx["base_dir"],
        trial_dir=fx["trial_dir"],
        selection_artifact_path=fx["sel_path"],
        confirmation_report_path=fx["conf_path"],
        output_dir=out_ckpt,
        patch_output_dir=out_patch,
        base_model_repo="Qwen/Qwen4-35B-A3B",
        base_model_revision="0" * 40,
    )
    recipe = res["quantization_recipe"]
    assert recipe is not None
    assert recipe["schema"] == QUANTIZATION_RECIPE_SCHEMA
    assert recipe["claim_scope"] == QUANTIZATION_AUDIT_CLAIM_SCOPE
    assert recipe["empirical_quant_gate_g2_passed"] is False
    assert recipe["edited_tensor_count"] == 2
    assert "^blk\\.29\\.ssm_out\\.weight$" in recipe["gguf_pin_tensor_regexes"]
    assert "^blk\\.37\\.ffn_down_shexp\\.weight$" in recipe["gguf_pin_tensor_regexes"]
    assert "model.layers.29.linear_attn.out_proj" in recipe["vllm_llmcompressor_ignore"]
    assert "model.language_model.layers.37.mlp.shared_expert.down_proj" in recipe["vllm_llmcompressor_ignore"]
    validate_quantization_recipe(recipe)

    # Both output_dir and patch_output_dir contain identical validated quantization_recipe.json
    ckpt_recipe_path = out_ckpt / QUANTIZATION_RECIPE_FILENAME
    patch_recipe_path = out_patch / QUANTIZATION_RECIPE_FILENAME
    assert ckpt_recipe_path.is_file()
    assert patch_recipe_path.is_file()
    ckpt_recipe = json.loads(ckpt_recipe_path.read_text(encoding="utf-8"))
    patch_recipe = json.loads(patch_recipe_path.read_text(encoding="utf-8"))
    assert ckpt_recipe["recipe_sha256"] == recipe["recipe_sha256"]
    assert patch_recipe["recipe_sha256"] == recipe["recipe_sha256"]

    # Drive mirror copies quantization_recipe.json cleanly alongside patch manifest & slices
    sync_rec = sync_run_checkpoints(run_dir, mirror_dir, direction="mirror")
    copied_rels = {item["relative_path"] for item in sync_rec.copied_files}
    assert "validated_patch/quantization_recipe.json" in copied_rels
    assert "validated_patch/validated_patch_manifest.json" in copied_rels
    assert "validated_patch/patch_slices.safetensors" in copied_rels

    # apply_validated_patch preserves quantization_recipe.json and reconstructs shards bit-exact
    reconstructed = tmp_path / "reconstructed"
    apply_validated_patch(
        base_model_dir=fx["base_dir"],
        patch_dir=mirror_dir / "validated_patch",
        output_dir=reconstructed,
    )
    assert (reconstructed / QUANTIZATION_RECIPE_FILENAME).is_file()
    rec_recipe = json.loads((reconstructed / QUANTIZATION_RECIPE_FILENAME).read_text(encoding="utf-8"))
    assert rec_recipe["recipe_sha256"] == recipe["recipe_sha256"]
    for s_name in fx["shards"]:
        assert audit_safetensors_pure(reconstructed / s_name) == fx["trial_audits"][s_name]


def test_cli_audit_quant_survival_from_edited_dir_and_patch_dir(tmp_path):
    fx = _build_wp13_export_fixture(tmp_path)
    out_patch = tmp_path / "validated_patch"
    export_validated_repair(
        base_model_dir=fx["base_dir"],
        trial_dir=fx["trial_dir"],
        selection_artifact_path=fx["sel_path"],
        confirmation_report_path=fx["conf_path"],
        patch_output_dir=out_patch,
    )

    out_from_trial = tmp_path / "recipe_from_trial.json"
    out_from_patch = tmp_path / "recipe_from_patch.json"

    cmd_trial = [
        sys.executable,
        "-m",
        "llm_loop_fix.cli",
        "audit-quant-survival",
        "--base-model-dir",
        str(fx["base_dir"]),
        "--edited-model-dir",
        str(fx["trial_dir"]),
        "--output-json",
        str(out_from_trial),
    ]
    proc_trial = subprocess.run(cmd_trial, check=True, capture_output=True, text=True, timeout=30)
    r_trial = json.loads(proc_trial.stdout)
    validate_quantization_recipe(r_trial)
    assert out_from_trial.is_file()

    cmd_patch = [
        sys.executable,
        "-m",
        "llm_loop_fix.cli",
        "audit-quant-survival",
        "--base-model-dir",
        str(fx["base_dir"]),
        "--patch-dir",
        str(out_patch),
        "--formats",
        "Q8_0,Q4_K_M,IQ3_XXS,PTQ1_0",
        "--output-json",
        str(out_from_patch),
    ]
    proc_patch = subprocess.run(cmd_patch, check=True, capture_output=True, text=True, timeout=30)
    r_patch = json.loads(proc_patch.stdout)
    validate_quantization_recipe(r_patch)
    assert out_from_patch.is_file()

    # Exact parity on shared formats between full trial dir audit and compact WP09 patch audit!
    for fmt_name in ("Q8_0", "Q4_K_M", "IQ3_XXS", "PTQ1_0"):
        assert r_patch["format_summaries"][fmt_name] == r_trial["format_summaries"][fmt_name]

    # Verify lazy top-level package export works cleanly
    assert llm_loop_fix.audit_checkpoint_quantization_survival is audit_checkpoint_quantization_survival
    assert llm_loop_fix.hf_tensor_to_gguf_name is hf_tensor_to_gguf_name
