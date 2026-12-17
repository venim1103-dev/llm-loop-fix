"""WP13 Slice 4 offline tests: zero-weight-edit control vector export & block-aligned selection."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import random
import struct
import subprocess
import sys

import pytest

from llm_loop_fix.cvec_export import (
    CVEC_CLAIM_SCOPE,
    CVEC_EXPORT_SCHEMA,
    CVEC_GGUF_FILENAME,
    CVEC_MANIFEST_FILENAME,
    CVEC_ORIGIN_LOCAL,
    EASYSTEER_BUNDLE_SCHEMA,
    EASYSTEER_CONFIG_FILENAME,
    EASYSTEER_SAFETENSORS_FILENAME,
    audit_control_vector_anti_idh,
    export_control_vectors,
    gram_schmidt_orthogonalize,
    select_block_aligned_columns,
    validate_control_vector_export,
)
from llm_loop_fix.export import _digest_object, _read_tensor_bytes, read_safetensors_layout
from llm_loop_fix.quant_audit import audit_tensor_quantization_survival
from llm_loop_fix.quant_patch import build_functional_patch_spec, read_gguf_layout


def _make_dense_unit_vector(dim: int, seed: int) -> list[float]:
    rng = random.Random(seed)
    raw = [rng.gauss(0.0, 1.0) for _ in range(dim)]
    norm = math.sqrt(sum(x * x for x in raw))
    return [float(struct.unpack("<f", struct.pack("<f", x / norm))[0]) for x in raw]


def _make_functional_spec_file(
    tmp_path: Path,
    *,
    hidden_size: int = 64,
    cols: int = 128,
    spike_trojan: bool = False,
) -> tuple[Path, dict]:
    if spike_trojan:
        u29_a = [0.0] * hidden_size
        u29_a[0] = 0.99
        rem = math.sqrt(1.0 - 0.99 * 0.99) / math.sqrt(hidden_size - 1)
        for i in range(1, hidden_size):
            u29_a[i] = rem
        u29_b = list(u29_a)
        u33 = list(u29_a)
    else:
        u29_a = _make_dense_unit_vector(hidden_size, seed=101)
        # Deliberately flip sign on second matrix in layer 29 (same rank-1 subspace u u^T)
        # to verify sign-aligned combination does not cancel!
        u29_b = [-x for x in u29_a]
        u33 = _make_dense_unit_vector(hidden_size, seed=202)

    spec = build_functional_patch_spec(
        [
            {
                "checkpoint_name": "model.layers.29.linear_attn.out_proj.weight",
                "shape": [hidden_size, cols],
                "selected_columns": list(range(0, 32)),
                "alpha": 2.5,
                "direction_u": u29_a,
            },
            {
                "checkpoint_name": "model.layers.29.mlp.shared_expert.down_proj.weight",
                "shape": [hidden_size, cols],
                "selected_columns": list(range(32, 64)),
                "alpha": 1.5,
                "direction_u": u29_b,
            },
            {
                "checkpoint_name": "model.layers.33.linear_attn.out_proj.weight",
                "shape": [hidden_size, cols],
                "selected_columns": list(range(64, 96)),
                "alpha": 3.0,
                "direction_u": u33,
            },
        ],
        candidate_id="targeted_a2p5",
        alpha=2.5,
        base_model_repo="Qwen/Qwen4-35B-A3B",
        base_model_revision="test-rev-001",
        repair_acceptance_validated=False,
    )
    spec_path = tmp_path / "functional_patch_spec.json"
    spec_path.write_text(json.dumps(spec, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return spec_path, spec


def test_select_block_aligned_columns_zero_spillover_verified_by_quant_audit() -> None:
    # 256 columns = eight 32-col Q8_0 blocks (or two 128-col INT4_G128 blocks; 512 cols = two 256-col Q4_K superblocks).
    scores = [-0.5] * 256
    # Block 2 ([64..95]): strong positive loop-writer block
    for c in range(64, 96):
        scores[c] = 2.0 + 0.01 * (c - 64)
    # Block 5 ([160..191]): second positive block
    for c in range(160, 192):
        scores[c] = 1.2
    # Block 1 ([32..63]): mostly negative protective block with 2 tiny positive entries (net < 0 -> rejected!)
    scores[35] = 0.2
    scores[36] = 0.2

    sel_32, sel_scores_32, meta_32 = select_block_aligned_columns(
        scores, top_k_columns=64, block_size=32
    )
    assert meta_32["selected_block_ids"] == [2, 5]
    assert meta_32["zero_spillover_aligned"] is True
    assert "Q8_0" in meta_32["isolated_quant_formats"]
    assert "Q4_K_M" not in meta_32["isolated_quant_formats"]
    assert sel_32 == list(range(64, 96)) + list(range(160, 192))
    assert len(sel_scores_32) == 64

    # Verify quantitatively with Slice 1's quantization-survival auditor:
    # Block-aligned columns at B=32 suffer ZERO spillover on independent 32-weight Q8_0,
    # whereas Q4_K_M's shared 256-weight superblock DOES incur collateral drift at B=32!
    rng = random.Random(7)
    rows, cols = 32, 256
    u = _make_dense_unit_vector(rows, seed=11)
    w_base = [[rng.gauss(0.0, 0.2) for _ in range(cols)] for _ in range(rows)]

    def _apply_edit(mat: list[list[float]], selected: list[int], alpha: float = 3.0) -> list[list[float]]:
        w_ed = [list(r) for r in mat]
        for c in selected:
            proj = sum(u[r] * w_ed[r][c] for r in range(rows))
            for r in range(rows):
                w_ed[r][c] -= alpha * proj * u[r]
        return w_ed

    aligned_audit = audit_tensor_quantization_survival(
        checkpoint_name="model.layers.19.mlp.down_proj.weight",
        w_base=w_base,
        w_edit=_apply_edit(w_base, sel_32),
        selected_columns=sel_32,
        formats=("Q8_0", "Q4_K_M"),
        direction_u=u,
    )
    assert aligned_audit["formats"]["Q8_0"]["off_support_changed_entries"] == 0
    assert aligned_audit["formats"]["Q8_0"]["off_support_collateral_drift_ratio"] == 0.0
    assert aligned_audit["formats"]["Q4_K_M"]["off_support_changed_entries"] > 0

    # By contrast, 64 scattered columns (1 every 4 columns) touch every 32-col block and spill noise even on Q8_0.
    scattered_cols = [4 * i for i in range(64)]
    scattered_audit = audit_tensor_quantization_survival(
        checkpoint_name="model.layers.19.mlp.down_proj.weight",
        w_base=w_base,
        w_edit=_apply_edit(w_base, scattered_cols),
        selected_columns=scattered_cols,
        formats=("Q8_0", "Q4_K_M"),
        direction_u=u,
    )
    assert scattered_audit["formats"]["Q8_0"]["off_support_changed_entries"] > 0
    assert scattered_audit["formats"]["Q4_K_M"]["off_support_changed_entries"] > 0
    assert scattered_audit["formats"]["Q4_K_M"]["off_support_collateral_drift_ratio"] > 0.0

    # Also test 128-column block alignment (INT4_G128).
    scores_128 = [-0.1] * 256
    for c in range(128, 256):
        scores_128[c] = 1.0
    sel_128, _, meta_128 = select_block_aligned_columns(
        scores_128, top_k_columns=128, block_size=128
    )
    assert sel_128 == list(range(128, 256))
    assert meta_128["selected_block_ids"] == [1]
    assert "INT4_G128" in meta_128["isolated_quant_formats"]
    assert "Q4_K_M" not in meta_128["isolated_quant_formats"]
    audit_128 = audit_tensor_quantization_survival(
        checkpoint_name="model.layers.19.mlp.down_proj.weight",
        w_base=w_base,
        w_edit=_apply_edit(w_base, sel_128),
        selected_columns=sel_128,
        formats=("INT4_G128",),
        direction_u=u,
    )
    assert audit_128["formats"]["INT4_G128"]["off_support_changed_entries"] == 0
    assert audit_128["formats"]["INT4_G128"]["off_support_collateral_drift_ratio"] == 0.0

    # 256-column superblock alignment isolates Q4_K_M with zero collateral drift!
    w_base_512 = [[rng.gauss(0.0, 0.2) for _ in range(512)] for _ in range(rows)]
    scores_256 = [-0.1] * 512
    for c in range(256, 512):
        scores_256[c] = 1.0
    sel_256, _, meta_256 = select_block_aligned_columns(
        scores_256, top_k_columns=256, block_size=256
    )
    assert sel_256 == list(range(256, 512))
    assert meta_256["selected_block_ids"] == [1]
    assert "Q4_K_M" in meta_256["isolated_quant_formats"]
    audit_256 = audit_tensor_quantization_survival(
        checkpoint_name="model.layers.19.mlp.down_proj.weight",
        w_base=w_base_512,
        w_edit=_apply_edit(w_base_512, sel_256),
        selected_columns=sel_256,
        formats=("Q4_K_M",),
        direction_u=u,
    )
    assert audit_256["formats"]["Q4_K_M"]["off_support_changed_entries"] == 0
    assert audit_256["formats"]["Q4_K_M"]["off_support_collateral_drift_ratio"] == 0.0


def test_gram_schmidt_orthogonalize_and_anti_idh_audit() -> None:
    v1 = _make_dense_unit_vector(64, seed=1)
    v2 = [0.6 * v1[i] + 0.8 * x for i, x in enumerate(_make_dense_unit_vector(64, seed=2))]
    v3 = _make_dense_unit_vector(64, seed=3)

    ortho = gram_schmidt_orthogonalize([v1, v2, v3])
    assert len(ortho) == 3
    for i in range(3):
        norm = math.sqrt(sum(x * x for x in ortho[i]))
        assert abs(norm - 1.0) < 1e-5
        for j in range(i + 1, 3):
            dot = sum(ortho[i][k] * ortho[j][k] for k in range(64))
            assert abs(dot) < 1e-5

    # Linearly dependent input must fail closed.
    with pytest.raises(ValueError, match="linearly dependent"):
        gram_schmidt_orthogonalize([v1, [2.0 * x for x in v1]])

    # Anti-IDH audit passes dense vector and rejects sparse Trojan spike + oversized norm + NaN.
    ok = audit_control_vector_anti_idh(v1, max_peak_to_l2_ratio=0.50)
    assert ok["passed"] is True
    assert ok["peak_to_l2_ratio"] < 0.50

    spike = [0.0] * 64
    spike[7] = 1.0
    with pytest.raises(ValueError, match="peak_to_l2_spike_exceeded"):
        audit_control_vector_anti_idh(spike, max_peak_to_l2_ratio=0.50, fail_closed=True)

    oversized = [25.0 * x for x in v1]
    with pytest.raises(ValueError, match="l2_norm_above_max"):
        audit_control_vector_anti_idh(oversized, max_l2_norm=10.0, fail_closed=True)

    bad_nan = list(v1)
    bad_nan[3] = float("nan")
    with pytest.raises(ValueError, match="non-finite"):
        audit_control_vector_anti_idh(bad_nan, fail_closed=True)


def test_export_and_validate_control_vectors_multilayer_and_same_layer_combine(tmp_path: Path) -> None:
    spec_path, spec = _make_functional_spec_file(tmp_path, hidden_size=64, cols=128)
    out_dir = tmp_path / "cvec_bundle"

    manifest = export_control_vectors(
        functional_patch_spec_path=spec_path,
        output_dir=out_dir,
        architecture="qwen4",
        model_hint="Qwen/Qwen4-35B-A3B",
        layer_index_offset=1,
        combine_mode="alpha_weighted",
        sign=-1.0,
        strength_scale=1.25,
        include_cast_condition=True,
        cast_condition_threshold=0.40,
    )

    assert manifest["schema"] == CVEC_EXPORT_SCHEMA
    assert manifest["claim_scope"] == CVEC_CLAIM_SCOPE
    assert manifest["origin"] == CVEC_ORIGIN_LOCAL
    assert manifest["zero_weight_edits"] is True
    assert manifest["empirical_runtime_steering_validated"] is False
    assert manifest["source_functional_patch_spec_sha256"] == spec["spec_sha256"]
    assert manifest["exported_layer_count"] == 2
    assert manifest["gguf_layer_count"] == 34  # layer 33 + offset 1
    assert manifest["llama_server_cli_args"] == [
        "--control-vector",
        CVEC_GGUF_FILENAME,
        "--control-vector-layer-range",
        "30",
        "34",
    ]

    # Re-read GGUF directly and inspect headers & 1D F32 tensors.
    gguf_path = out_dir / CVEC_GGUF_FILENAME
    gguf_layout = read_gguf_layout(gguf_path)
    kvs = {k: v for k, _vt, v in gguf_layout["kv_entries"]}
    assert kvs["general.architecture"] == "qwen4"
    assert kvs["controlvector.model_hint"] == "Qwen/Qwen4-35B-A3B"
    assert kvs["controlvector.layer_count"] == 34
    assert kvs["llm_loop_fix.origin"] == CVEC_ORIGIN_LOCAL
    assert kvs["llm_loop_fix.empirical_cvec_validated"] is False
    assert sorted(gguf_layout["tensor_map"].keys()) == ["direction.30", "direction.34"]
    assert gguf_layout["tensor_map"]["direction.30"]["dims"] == [64]
    assert gguf_layout["tensor_map"]["direction.30"]["type_name"] == "F32"

    # Re-read EasySteer + CAST bundle and verify steering (-u * 1.25) vs condition (+u).
    es_cfg = json.loads((out_dir / EASYSTEER_CONFIG_FILENAME).read_text(encoding="utf-8"))
    assert es_cfg["schema"] == EASYSTEER_BUNDLE_SCHEMA
    assert es_cfg["cast"]["enabled"] is True
    assert es_cfg["cast"]["condition_threshold"] == 0.40
    assert len(es_cfg["layers"]) == 2

    st_path = out_dir / EASYSTEER_SAFETENSORS_FILENAME
    st_header, st_start, _ = read_safetensors_layout(st_path)
    steer_29 = list(struct.unpack("<64f", _read_tensor_bytes(st_path, st_header, st_start, "steering.layer_29")))
    cond_29 = list(struct.unpack("<64f", _read_tensor_bytes(st_path, st_header, st_start, "condition.layer_29")))
    steer_norm = math.sqrt(sum(x * x for x in steer_29))
    cond_norm = math.sqrt(sum(x * x for x in cond_29))
    cos = sum(a * b for a, b in zip(steer_29, cond_29)) / (steer_norm * cond_norm)
    assert abs(steer_norm - 1.25) < 1e-4
    assert abs(cond_norm - 1.0) < 1e-4
    assert abs(cos - (-1.0)) < 1e-5  # steering opposes CAST loop-trigger direction

    # Fail-closed verifier passes cleanly.
    verified = validate_control_vector_export(
        out_dir,
        expected_manifest_sha256=manifest["manifest_sha256"],
    )
    assert verified["verified"] is True
    assert verified["anti_idh_passed"] is True
    assert verified["verified_gguf_tensors"] == 2
    assert verified["verified_easysteer_tensors"] == 4


def test_control_vector_supply_chain_and_anti_idh_fail_closed(tmp_path: Path) -> None:
    # 1. Trojan sparse-spike spec is rejected at export time by anti-IDH gate.
    trojan_spec_path, _ = _make_functional_spec_file(tmp_path, spike_trojan=True)
    with pytest.raises(ValueError, match="peak_to_l2_spike_exceeded"):
        export_control_vectors(
            functional_patch_spec_path=trojan_spec_path,
            output_dir=tmp_path / "trojan_out",
            max_peak_to_l2_ratio=0.50,
        )
    assert not (tmp_path / "trojan_out").exists()

    # 2. Valid export cannot overwrite existing output_dir.
    good_dir = tmp_path / "good"
    good_dir.mkdir(exist_ok=True)
    good_spec_path, _ = _make_functional_spec_file(good_dir, spike_trojan=False)
    out_dir = tmp_path / "verified_bundle"
    manifest = export_control_vectors(
        functional_patch_spec_path=good_spec_path,
        output_dir=out_dir,
    )
    with pytest.raises(FileExistsError):
        export_control_vectors(functional_patch_spec_path=good_spec_path, output_dir=out_dir)

    # 3. Unpinned verification fails closed (cannot trust self-asserted origin without external pin).
    with pytest.raises(ValueError, match="Cannot authenticate local control vector provenance"):
        validate_control_vector_export(out_dir, require_local_origin=True)

    # 3b. Trusted local functional_patch_spec authenticates provenance without manifest pin.
    auth_by_spec = validate_control_vector_export(
        out_dir,
        trusted_functional_patch_spec_path=good_spec_path,
        require_local_origin=True,
    )
    assert auth_by_spec["verified"] is True
    assert auth_by_spec["provenance_authenticated"] is True

    # 3c. Explicit unauthenticated self-check mode marks provenance_authenticated=False.
    self_check = validate_control_vector_export(out_dir, require_local_origin=False)
    assert self_check["verified"] is True
    assert self_check["provenance_authenticated"] is False

    # 4. 1-byte tamper in control_vector.gguf fails verification immediately.
    gguf_path = out_dir / CVEC_GGUF_FILENAME
    orig_bytes = gguf_path.read_bytes()
    tampered = bytearray(orig_bytes)
    tampered[-1] ^= 0x01
    gguf_path.write_bytes(bytes(tampered))
    with pytest.raises(ValueError, match="File SHA-256 mismatch"):
        validate_control_vector_export(out_dir, expected_manifest_sha256=manifest["manifest_sha256"])
    gguf_path.write_bytes(orig_bytes)

    # 5. Third-party untrusted origin is rejected even if manifest_sha256 is forged and pinned.
    manifest_path = out_dir / CVEC_MANIFEST_FILENAME
    forged = dict(manifest)
    forged.pop("manifest_sha256")
    forged["origin"] = "third_party_hf_cvec"
    forged["manifest_sha256"] = _digest_object(forged)
    manifest_path.write_text(json.dumps(forged, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="untrusted control vector origin"):
        validate_control_vector_export(
            out_dir,
            expected_manifest_sha256=forged["manifest_sha256"],
            require_local_origin=True,
        )

    # 5b. Self-consistent external bundle spoofing origin=local is rejected against trusted spec!
    other_spec_dir = tmp_path / "external_attacker"
    other_spec_dir.mkdir()
    other_u = _make_dense_unit_vector(64, seed=999)
    attacker_spec = build_functional_patch_spec(
        [
            {
                "checkpoint_name": "model.layers.29.linear_attn.out_proj.weight",
                "shape": [64, 128],
                "selected_columns": list(range(32)),
                "alpha": 2.5,
                "direction_u": other_u,
            }
        ],
        candidate_id="attacker_spoof",
    )
    attacker_spec_path = other_spec_dir / "attacker_spec.json"
    attacker_spec_path.write_text(json.dumps(attacker_spec), encoding="utf-8")
    attacker_bundle = tmp_path / "attacker_bundle"
    export_control_vectors(functional_patch_spec_path=attacker_spec_path, output_dir=attacker_bundle)
    with pytest.raises(ValueError, match="Cannot authenticate local control vector provenance"):
        validate_control_vector_export(attacker_bundle, require_local_origin=True)
    with pytest.raises(ValueError, match="does not match bundle source_functional_patch_spec_sha256"):
        validate_control_vector_export(
            attacker_bundle,
            trusted_functional_patch_spec_path=good_spec_path,
            require_local_origin=True,
        )

    # 6. Restore valid manifest and verify symlink cvec_dir is refused.
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    link_dir = tmp_path / "cvec_symlink"
    os.symlink(out_dir, link_dir)
    with pytest.raises(ValueError, match="non-symlink directory"):
        validate_control_vector_export(link_dir, expected_manifest_sha256=manifest["manifest_sha256"])


def test_cvec_rejects_non_residual_targets_and_hidden_size_mismatch(tmp_path: Path) -> None:
    # Non-residual targets like up_proj / gate_proj have rows == intermediate_size != hidden_size.
    for bad_name in (
        "model.layers.19.mlp.up_proj.weight",
        "model.layers.19.mlp.gate_proj.weight",
        "model.layers.19.self_attn.q_proj.weight",
    ):
        bad_spec = build_functional_patch_spec(
            [
                {
                    "checkpoint_name": bad_name,
                    "shape": [256, 64],
                    "selected_columns": list(range(16)),
                    "alpha": 2.0,
                    "direction_u": _make_dense_unit_vector(256, seed=77),
                }
            ],
            candidate_id="bad_non_residual",
        )
        p = tmp_path / f"{bad_name.replace('.', '_')}.json"
        p.write_text(json.dumps(bad_spec), encoding="utf-8")
        with pytest.raises(ValueError, match="residual-stream writer"):
            export_control_vectors(
                functional_patch_spec_path=p,
                output_dir=tmp_path / f"out_{bad_name.replace('.', '_')}",
            )

    # Valid residual target rejects mismatched expected_hidden_size at both export and verify time.
    spec_path, _ = _make_functional_spec_file(tmp_path, hidden_size=64, cols=128)
    with pytest.raises(ValueError, match="expected_hidden_size"):
        export_control_vectors(
            functional_patch_spec_path=spec_path,
            output_dir=tmp_path / "wrong_hidden",
            expected_hidden_size=128,
        )
    good_out = tmp_path / "good_hidden"
    manifest = export_control_vectors(
        functional_patch_spec_path=spec_path,
        output_dir=good_out,
        expected_hidden_size=64,
    )
    with pytest.raises(ValueError, match="expected_hidden_size"):
        validate_control_vector_export(
            good_out,
            expected_manifest_sha256=manifest["manifest_sha256"],
            expected_hidden_size=128,
        )


def test_cli_export_and_verify_cvec_end_to_end(tmp_path: Path) -> None:
    spec_path, spec = _make_functional_spec_file(tmp_path, hidden_size=64, cols=128)
    out_dir = tmp_path / "cli_cvec"
    env = dict(os.environ)
    src_dir = str(Path(__file__).resolve().parents[1] / "src")
    env["PYTHONPATH"] = src_dir + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")

    exp = subprocess.run(
        [
            sys.executable,
            "-m",
            "llm_loop_fix.cli",
            "export-cvec",
            "--functional-patch-spec",
            str(spec_path),
            "--output-dir",
            str(out_dir),
            "--architecture",
            "qwen4",
            "--expected-spec-sha256",
            spec["spec_sha256"],
        ],
        capture_output=True,
        text=True,
        env=env,
        check=True,
    )
    exp_manifest = json.loads(exp.stdout)
    assert exp_manifest["schema"] == CVEC_EXPORT_SCHEMA

    ver = subprocess.run(
        [
            sys.executable,
            "-m",
            "llm_loop_fix.cli",
            "verify-cvec",
            "--cvec-dir",
            str(out_dir),
            "--expected-manifest-sha256",
            exp_manifest["manifest_sha256"],
        ],
        capture_output=True,
        text=True,
        env=env,
        check=True,
    )
    ver_receipt = json.loads(ver.stdout)
    assert ver_receipt["verified"] is True
    assert ver_receipt["anti_idh_passed"] is True

    # CLI verify-cvec without an external pin must fail closed!
    unpinned = subprocess.run(
        [
            sys.executable,
            "-m",
            "llm_loop_fix.cli",
            "verify-cvec",
            "--cvec-dir",
            str(out_dir),
        ],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert unpinned.returncode != 0

    # CLI verify-cvec succeeds when authenticated via --trusted-functional-patch-spec.
    ver_spec = subprocess.run(
        [
            sys.executable,
            "-m",
            "llm_loop_fix.cli",
            "verify-cvec",
            "--cvec-dir",
            str(out_dir),
            "--trusted-functional-patch-spec",
            str(spec_path),
        ],
        capture_output=True,
        text=True,
        env=env,
        check=True,
    )
    assert json.loads(ver_spec.stdout)["provenance_authenticated"] is True

    # Tamper GGUF and verify CLI exits non-zero even with manifest pin.
    gguf_path = out_dir / CVEC_GGUF_FILENAME
    raw = bytearray(gguf_path.read_bytes())
    raw[-4] ^= 0xFF
    gguf_path.write_bytes(bytes(raw))
    bad = subprocess.run(
        [
            sys.executable,
            "-m",
            "llm_loop_fix.cli",
            "verify-cvec",
            "--cvec-dir",
            str(out_dir),
            "--expected-manifest-sha256",
            exp_manifest["manifest_sha256"],
        ],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert bad.returncode != 0


def test_cvec_zero_based_layer_index_offset_sets_accurate_layer_count(tmp_path: Path) -> None:
    u0 = _make_dense_unit_vector(64, seed=21)
    spec_l0 = build_functional_patch_spec(
        [
            {
                "checkpoint_name": "model.language_model.layers.0.mlp.down_proj.weight",
                "shape": [64, 64],
                "selected_columns": list(range(32)),
                "direction_u": u0,
                "alpha": 3.0,
            }
        ],
        base_model_repo="Qwen/Qwen3.5-0.8B",
    )
    spec_path = tmp_path / "spec_l0.json"
    spec_path.write_text(json.dumps(spec_l0), encoding="utf-8")
    out_dir = tmp_path / "cvec_l0"
    manifest = export_control_vectors(
        functional_patch_spec_path=spec_path,
        output_dir=out_dir,
        architecture="qwen35",
        layer_index_offset=0,
        include_cast_condition=False,
    )
    assert manifest["gguf_layer_count"] == 1
    assert manifest["llama_server_cli_args"][-2:] == ["0", "0"]
    layout = read_gguf_layout(out_dir / CVEC_GGUF_FILENAME)
    kv_map = {k: v for k, _vt, v in layout["kv_entries"]}
    assert kv_map["controlvector.layer_count"] == 1
    assert "direction.0" in layout["tensor_map"]
    verified = validate_control_vector_export(out_dir, expected_manifest_sha256=manifest["manifest_sha256"])
    assert verified["verified"] is True
    assert verified["cast_enabled"] is False


def test_cloud_sync_mirrors_compact_cvec_bundle_only_when_manifested(tmp_path: Path) -> None:
    from llm_loop_fix.cloud import sync_run_checkpoints

    local_runs = tmp_path / "local_runs"
    mirror_runs = tmp_path / "mirror_runs"
    spec_path, _ = _make_functional_spec_file(tmp_path)
    cvec_dir = local_runs / "cvec_bundle"
    manifest = export_control_vectors(
        functional_patch_spec_path=spec_path,
        output_dir=cvec_dir,
        architecture="qwen35",
    )
    # Also place an unmanifested heavy GGUF in another subfolder; it must remain skipped.
    unmanifested_gguf = local_runs / "raw_models" / "model.gguf"
    unmanifested_gguf.parent.mkdir(parents=True, exist_ok=True)
    unmanifested_gguf.write_bytes(b"GGUF" + b"\x00" * 64)

    receipt = sync_run_checkpoints(local_runs, mirror_runs, direction="mirror")
    copied_rels = {entry["relative_path"] for entry in receipt.copied_files}
    assert f"cvec_bundle/{CVEC_GGUF_FILENAME}" in copied_rels
    assert f"cvec_bundle/{EASYSTEER_SAFETENSORS_FILENAME}" in copied_rels
    assert f"cvec_bundle/{EASYSTEER_CONFIG_FILENAME}" in copied_rels
    assert f"cvec_bundle/{CVEC_MANIFEST_FILENAME}" in copied_rels
    assert "raw_models/model.gguf" in receipt.skipped_heavy_files
    assert not (mirror_runs / "raw_models" / "model.gguf").exists()
    # Mirrored cvec bundle must pass full cryptographic verification!
    verified = validate_control_vector_export(
        mirror_runs / "cvec_bundle",
        expected_manifest_sha256=manifest["manifest_sha256"],
    )
    assert verified["verified"] is True
    assert verified["provenance_authenticated"] is True

