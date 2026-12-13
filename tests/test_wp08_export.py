"""Pure-Python unit tests for WP08 validated checkpoint export and WP09 compact exact-patch distribution."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import struct
import subprocess
import sys

import pytest

from llm_loop_fix.cloud import sync_run_checkpoints
from llm_loop_fix.export import (
    TRIAL_CHECKPOINT_SCHEMA,
    VALIDATED_EXPORT_SCHEMA,
    VALIDATED_PATCH_SCHEMA,
    apply_validated_patch,
    audit_safetensors_pure,
    export_validated_repair,
    validate_validated_export_manifest,
    validate_validated_patch_manifest,
    validate_wp07_confirmation_report,
    write_safetensors_pure,
)


def _digest(obj: object) -> str:
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _make_bf16_matrix_bytes(rows: int, cols: int, seed: int = 0) -> bytes:
    out = bytearray()
    for r in range(rows):
        for c in range(cols):
            # Deterministic finite BF16 bit pattern in [0x3f80 .. 0x4100]
            val = 0x3F80 + ((r * 31 + c * 17 + seed * 7) % 120)
            out.extend(struct.pack("<H", val))
    return bytes(out)


def _mutate_bf16_columns(raw: bytes, rows: int, cols: int, selected_cols: list[int], delta_bits: int = 3) -> bytes:
    buf = bytearray(raw)
    for r in range(rows):
        for c in selected_cols:
            off = (r * cols + c) * 2
            val = struct.unpack_from("<H", buf, off)[0]
            struct.pack_into("<H", buf, off, val + delta_bits)
    return bytes(buf)


def _build_confirmed_fixture(tmp_path: Path):
    """Build a complete multi-shard BF16 base + trial + selection + confirmed WP07 report fixture."""
    base_dir = tmp_path / "base_model"
    trial_dir = tmp_path / "trial_targeted_a3"
    base_dir.mkdir()
    trial_dir.mkdir()

    # Non-weight metadata files in base checkpoint
    (base_dir / "config.json").write_text('{"model_type":"qwen3_5"}\n', encoding="utf-8")
    (base_dir / "tokenizer_config.json").write_text('{"tokenizer_class":"Qwen2Tokenizer"}\n', encoding="utf-8")

    # Shard 1: one edited down_proj (8x16 BF16) + untouched norm + untouched MTP auxiliary tensor
    w1_base = _make_bf16_matrix_bytes(8, 16, seed=1)
    w1_cols = [1, 5, 11]
    w1_edit = _mutate_bf16_columns(w1_base, 8, 16, w1_cols, delta_bits=5)
    norm_bytes = _make_bf16_matrix_bytes(1, 8, seed=2)
    mtp_bytes = _make_bf16_matrix_bytes(4, 8, seed=3)

    # Shard 2: one edited o_proj (6x12 BF16) + untouched extra tensor
    w2_base = _make_bf16_matrix_bytes(6, 12, seed=4)
    w2_cols = [0, 7]
    w2_edit = _mutate_bf16_columns(w2_base, 6, 12, w2_cols, delta_bits=9)
    extra_bytes = _make_bf16_matrix_bytes(4, 4, seed=5)

    # Shard 3: completely untouched shard (multi-shard preservation check)
    untouched_bytes = _make_bf16_matrix_bytes(4, 6, seed=6)

    s1_name = "model-00001-of-00003.safetensors"
    s2_name = "model-00002-of-00003.safetensors"
    s3_name = "model-00003-of-00003.safetensors"

    b1 = write_safetensors_pure(
        base_dir / s1_name,
        {
            "model.layers.19.mlp.down_proj.weight": ("BF16", [8, 16], w1_base),
            "model.norm.weight": ("BF16", [8], norm_bytes),
            "mtp.layers.0.fc.weight": ("BF16", [4, 8], mtp_bytes),
        },
    )
    b2 = write_safetensors_pure(
        base_dir / s2_name,
        {
            "model.layers.11.self_attn.o_proj.weight": ("BF16", [6, 12], w2_base),
            "lm_head.weight": ("BF16", [4, 4], extra_bytes),
        },
    )
    b3 = write_safetensors_pure(
        base_dir / s3_name,
        {
            "mtp.head.weight": ("BF16", [4, 6], untouched_bytes),
        },
    )

    t1 = write_safetensors_pure(
        trial_dir / s1_name,
        {
            "model.layers.19.mlp.down_proj.weight": ("BF16", [8, 16], w1_edit),
            "model.norm.weight": ("BF16", [8], norm_bytes),
            "mtp.layers.0.fc.weight": ("BF16", [4, 8], mtp_bytes),
        },
    )
    t2 = write_safetensors_pure(
        trial_dir / s2_name,
        {
            "model.layers.11.self_attn.o_proj.weight": ("BF16", [6, 12], w2_edit),
            "lm_head.weight": ("BF16", [4, 4], extra_bytes),
        },
    )
    t3 = write_safetensors_pure(
        trial_dir / s3_name,
        {
            "mtp.head.weight": ("BF16", [4, 6], untouched_bytes),
        },
    )

    baseline_sha = "1" * 64
    proposal_sha = "2" * 64
    dev_run_sha = "3" * 64
    conf_run_sha = "4" * 64
    clean_run_sha = "5" * 64

    trial_manifest = {
        "schema": TRIAL_CHECKPOINT_SCHEMA,
        "repair_acceptance_validated": False,
        "claim_scope": "unvalidated_trial_checkpoint_only",
        "candidate_id": "targeted_a3",
        "arm": "targeted",
        "alpha": 3.0,
        "baseline_sha256": baseline_sha,
        "proposal_sha256": proposal_sha,
        "stored_delta_frobenius_norm": 1.0236,
        "bitwise_changed_entries": 8 * len(w1_cols) + 6 * len(w2_cols),
        "shards": {
            s1_name: {"base_file_sha256": b1["file_sha256"], "trial_file_sha256": t1["file_sha256"]},
            s2_name: {"base_file_sha256": b2["file_sha256"], "trial_file_sha256": t2["file_sha256"]},
            s3_name: {"base_file_sha256": b3["file_sha256"], "trial_file_sha256": t3["file_sha256"]},
        },
        "edited_tensors": [
            {
                "shard": s1_name,
                "checkpoint_name": "model.layers.19.mlp.down_proj.weight",
                "runtime_name": "model.layers.19.mlp.down_proj.weight",
                "shape": [8, 16],
                "selected_columns": w1_cols,
                "base_sha256": b1["tensors"]["model.layers.19.mlp.down_proj.weight"]["sha256"],
                "edited_sha256": t1["tensors"]["model.layers.19.mlp.down_proj.weight"]["sha256"],
            },
            {
                "shard": s2_name,
                "checkpoint_name": "model.layers.11.self_attn.o_proj.weight",
                "runtime_name": "model.layers.11.self_attn.o_proj.weight",
                "shape": [6, 12],
                "selected_columns": w2_cols,
                "base_sha256": b2["tensors"]["model.layers.11.self_attn.o_proj.weight"]["sha256"],
                "edited_sha256": t2["tensors"]["model.layers.11.self_attn.o_proj.weight"]["sha256"],
            },
        ],
    }
    trial_manifest["manifest_sha256"] = _digest(trial_manifest)
    (trial_dir / "trial_manifest.json").write_text(json.dumps(trial_manifest, indent=2), encoding="utf-8")

    selection = {
        "schema_version": 1,
        "record_type": "wp07_development_selection",
        "outcome": "selected",
        "development_run_sha256": dev_run_sha,
        "selected_candidate_id": "targeted_a3",
        "selected_alpha": 3.0,
        "selected_proposal_sha256": proposal_sha,
    }
    selection["artifact_sha256"] = _digest(selection)
    sel_path = tmp_path / "selection_artifact.json"
    sel_path.write_text(json.dumps(selection, indent=2), encoding="utf-8")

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
        "max_confirmation_usability_regressions": 6,
        "max_clean_correctness_regressions": 4,
        "max_clean_usability_regressions": 6,
        "max_clean_net_usability_drop": 2,
        "min_clean_net_accuracy_gain": 0.0,
    }
    conf = {
        "schema_version": 1,
        "record_type": "wp07_confirmation_report",
        "outcome": "confirmed",
        "eligible_for_validated_export": True,
        "overlap_disjoint": True,
        "failure_reasons": [],
        "selection_artifact_sha256": selection["artifact_sha256"],
        "development_run_sha256": dev_run_sha,
        "confirmation_run_sha256": conf_run_sha,
        "clean_run_sha256": clean_run_sha,
        "selected_candidate_id": "targeted_a3",
        "selected_alpha": 3.0,
        "selected_proposal_sha256": proposal_sha,
        "policy": policy,
        "policy_sha256": _digest(policy),
        "stats": {
            "problem_count": 32,
            "mean_delta": 0.25,
            "ci_lower": 0.1289,
            "ci_upper": 0.3711,
            "permutation_p_value": 0.000244,
        },
        "clean_perplexity_ratio": 0.9957,
        "confirmation_summary": {
            "usable_regressions": 3,
            "unusable_rescued_answers": 0,
        },
        "clean_preservation_summary": {
            "regressed": 2,
            "rescued": 4,
            "net_accuracy_gain": 0.0625,
            "usable_regressions": 1,
            "usable_rescues": 0,
        },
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
        "selection": selection,
        "trial_manifest": trial_manifest,
        "shards": (s1_name, s2_name, s3_name),
        "base_audits": {s1_name: b1, s2_name: b2, s3_name: b3},
        "trial_audits": {s1_name: t1, s2_name: t2, s3_name: t3},
    }


def test_wp08_and_wp09_export_and_bit_exact_patch_apply_roundtrip(tmp_path):
    fx = _build_confirmed_fixture(tmp_path)
    out_ckpt = tmp_path / "validated_checkpoint"
    out_patch = tmp_path / "validated_patch"

    res = export_validated_repair(
        base_model_dir=fx["base_dir"],
        trial_dir=fx["trial_dir"],
        selection_artifact_path=fx["sel_path"],
        confirmation_report_path=fx["conf_path"],
        output_dir=out_ckpt,
        patch_output_dir=out_patch,
        expected_confirmation_report_sha256=fx["conf"]["report_sha256"],
    )

    exp_manifest = res["export_manifest"]
    patch_manifest = res["patch_manifest"]
    assert exp_manifest["schema"] == VALIDATED_EXPORT_SCHEMA
    assert exp_manifest["repair_acceptance_validated"] is True
    assert exp_manifest["total_tensors_verified"] == 6
    assert exp_manifest["untouched_tensors_verified"] == 4
    validate_validated_export_manifest(exp_manifest)

    assert patch_manifest["schema"] == VALIDATED_PATCH_SCHEMA
    assert patch_manifest["repair_acceptance_validated"] is True
    # 8*3*2 + 6*2*2 = 48 + 24 = 72 bytes of compact BF16 slices
    assert patch_manifest["payload_bytes"] == 72
    validate_validated_patch_manifest(patch_manifest)

    # Full validated checkpoint preserves config, tokenizer, untouched MTP tensors, and exact shard SHAs.
    assert (out_ckpt / "config.json").read_text(encoding="utf-8") == '{"model_type":"qwen3_5"}\n'
    assert (out_ckpt / "tokenizer_config.json").is_file()
    for s_name in fx["shards"]:
        assert audit_safetensors_pure(out_ckpt / s_name)["file_sha256"] == fx["trial_audits"][s_name]["file_sha256"]

    # Reconstruct full checkpoint purely from immutable base + compact WP09 patch and verify bit-exact parity!
    reconstructed = tmp_path / "reconstructed_checkpoint"
    apply_rec = apply_validated_patch(
        base_model_dir=fx["base_dir"],
        patch_dir=out_patch,
        output_dir=reconstructed,
    )
    assert apply_rec["repair_acceptance_validated"] is True
    assert apply_rec["confirmation_report_sha256"] == fx["conf"]["report_sha256"]
    for s_name in fx["shards"]:
        rec_audit = audit_safetensors_pure(reconstructed / s_name)
        exp_audit = audit_safetensors_pure(out_ckpt / s_name)
        assert rec_audit == exp_audit
        # Base remained untouched
        assert audit_safetensors_pure(fx["base_dir"] / s_name) == fx["base_audits"][s_name]


def test_wp08_refuses_unconfirmed_tampered_and_forged_reports(tmp_path):
    fx = _build_confirmed_fixture(tmp_path)

    # 1. Outcome != confirmed
    bad_no_patch = dict(fx["conf"])
    bad_no_patch["outcome"] = "no_patch"
    bad_no_patch["eligible_for_validated_export"] = False
    bad_no_patch.pop("report_sha256")
    bad_no_patch["report_sha256"] = _digest(bad_no_patch)
    with pytest.raises(ValueError, match="not 'confirmed'"):
        validate_wp07_confirmation_report(bad_no_patch)

    # 2. Tampered report_sha256
    tampered = dict(fx["conf"])
    tampered["clean_perplexity_ratio"] = 0.5
    with pytest.raises(ValueError, match="report_sha256 integrity mismatch"):
        validate_wp07_confirmation_report(tampered)

    # 3. Forged outcome=confirmed with ci_lower <= 0 (recomputed hash)
    forged_ci = json.loads(json.dumps(fx["conf"]))
    forged_ci["stats"]["ci_lower"] = -0.01
    forged_ci.pop("report_sha256")
    forged_ci["report_sha256"] = _digest(forged_ci)
    with pytest.raises(ValueError, match="ci_lower"):
        validate_wp07_confirmation_report(forged_ci)

    # 4. Forged outcome=confirmed with excessive clean regressions
    forged_clean = json.loads(json.dumps(fx["conf"]))
    forged_clean["clean_preservation_summary"]["regressed"] = 99
    forged_clean.pop("report_sha256")
    forged_clean["report_sha256"] = _digest(forged_clean)
    with pytest.raises(ValueError, match="clean correctness regressions"):
        validate_wp07_confirmation_report(forged_clean)

    # 5. Forged overlap_disjoint=False
    forged_overlap = json.loads(json.dumps(fx["conf"]))
    forged_overlap["overlap_disjoint"] = False
    forged_overlap.pop("report_sha256")
    forged_overlap["report_sha256"] = _digest(forged_overlap)
    with pytest.raises(ValueError, match="overlap_disjoint"):
        validate_wp07_confirmation_report(forged_overlap)


def test_wp08_refuses_tampered_unselected_column_and_untouched_mtp_tensor(tmp_path):
    fx = _build_confirmed_fixture(tmp_path)
    s1_name = fx["shards"][0]

    # Tamper unselected column 0 in shard 1 and update trial_manifest to try to sneak it past!
    w1_base = _make_bf16_matrix_bytes(8, 16, seed=1)
    w1_bad = _mutate_bf16_columns(w1_base, 8, 16, [0, 1, 5, 11], delta_bits=5)
    norm_bytes = _make_bf16_matrix_bytes(1, 8, seed=2)
    mtp_bytes = _make_bf16_matrix_bytes(4, 8, seed=3)
    t1_bad = write_safetensors_pure(
        fx["trial_dir"] / s1_name,
        {
            "model.layers.19.mlp.down_proj.weight": ("BF16", [8, 16], w1_bad),
            "model.norm.weight": ("BF16", [8], norm_bytes),
            "mtp.layers.0.fc.weight": ("BF16", [4, 8], mtp_bytes),
        },
    )
    tm = json.loads((fx["trial_dir"] / "trial_manifest.json").read_text(encoding="utf-8"))
    tm["shards"][s1_name]["trial_file_sha256"] = t1_bad["file_sha256"]
    tm["edited_tensors"][0]["edited_sha256"] = t1_bad["tensors"]["model.layers.19.mlp.down_proj.weight"]["sha256"]
    tm.pop("manifest_sha256")
    tm["manifest_sha256"] = _digest(tm)
    (fx["trial_dir"] / "trial_manifest.json").write_text(json.dumps(tm), encoding="utf-8")

    with pytest.raises(ValueError, match="Unselected column bytes differ"):
        export_validated_repair(
            base_model_dir=fx["base_dir"],
            trial_dir=fx["trial_dir"],
            selection_artifact_path=fx["sel_path"],
            confirmation_report_path=fx["conf_path"],
            patch_output_dir=tmp_path / "should_fail_unselected",
        )
    assert not (tmp_path / "should_fail_unselected").exists()

    # Now restore valid w1_edit but tamper untouched MTP tensor
    w1_edit = _mutate_bf16_columns(w1_base, 8, 16, [1, 5, 11], delta_bits=5)
    mtp_bad = _mutate_bf16_columns(mtp_bytes, 4, 8, [0], delta_bits=1)
    t1_mtp_bad = write_safetensors_pure(
        fx["trial_dir"] / s1_name,
        {
            "model.layers.19.mlp.down_proj.weight": ("BF16", [8, 16], w1_edit),
            "model.norm.weight": ("BF16", [8], norm_bytes),
            "mtp.layers.0.fc.weight": ("BF16", [4, 8], mtp_bad),
        },
    )
    tm["shards"][s1_name]["trial_file_sha256"] = t1_mtp_bad["file_sha256"]
    tm["edited_tensors"][0]["edited_sha256"] = t1_mtp_bad["tensors"]["model.layers.19.mlp.down_proj.weight"]["sha256"]
    tm.pop("manifest_sha256")
    tm["manifest_sha256"] = _digest(tm)
    (fx["trial_dir"] / "trial_manifest.json").write_text(json.dumps(tm), encoding="utf-8")

    with pytest.raises(ValueError, match="Untouched tensor drifted"):
        export_validated_repair(
            base_model_dir=fx["base_dir"],
            trial_dir=fx["trial_dir"],
            selection_artifact_path=fx["sel_path"],
            confirmation_report_path=fx["conf_path"],
            patch_output_dir=tmp_path / "should_fail_mtp",
        )
    assert not (tmp_path / "should_fail_mtp").exists()


def test_wp09_apply_refuses_wrong_base_already_applied_and_overwrite(tmp_path):
    fx = _build_confirmed_fixture(tmp_path)
    out_patch = tmp_path / "validated_patch"
    export_validated_repair(
        base_model_dir=fx["base_dir"],
        trial_dir=fx["trial_dir"],
        selection_artifact_path=fx["sel_path"],
        confirmation_report_path=fx["conf_path"],
        patch_output_dir=out_patch,
    )

    # Refuses already-applied checkpoint (trial_dir has expected_output_file_sha256)
    with pytest.raises(ValueError, match="Patch already applied"):
        apply_validated_patch(
            base_model_dir=fx["trial_dir"],
            patch_dir=out_patch,
            output_dir=tmp_path / "repeat_out",
        )
    assert not (tmp_path / "repeat_out").exists()

    # Refuses wrong base checkpoint
    wrong_base = tmp_path / "wrong_base"
    wrong_base.mkdir()
    for s_name in fx["shards"]:
        write_safetensors_pure(wrong_base / s_name, {"dummy": ("BF16", [2, 2], _make_bf16_matrix_bytes(2, 2, seed=99))})
    with pytest.raises(ValueError, match="Wrong base checkpoint"):
        apply_validated_patch(
            base_model_dir=wrong_base,
            patch_dir=out_patch,
            output_dir=tmp_path / "wrong_out",
        )

    # Refuses overwrite of existing destination
    existing = tmp_path / "existing_dir"
    existing.mkdir()
    with pytest.raises(FileExistsError, match="already exists"):
        apply_validated_patch(
            base_model_dir=fx["base_dir"],
            patch_dir=out_patch,
            output_dir=existing,
        )


def test_wp08_wp09_cli_roundtrip_and_drive_sync_allowlist(tmp_path):
    fx = _build_confirmed_fixture(tmp_path)
    run_dir = tmp_path / "run_local"
    mirror_dir = tmp_path / "drive_mirror"
    run_dir.mkdir()
    # Put a heavy shard in run_dir that MUST stay excluded from Drive mirror
    (run_dir / "heavy_trial.safetensors").write_bytes(b"fake-heavy-shard")

    patch_dir = run_dir / "validated_patch"
    reconstructed_dir = tmp_path / "cli_reconstructed"

    exp_cmd = [
        sys.executable,
        "-m",
        "llm_loop_fix.cli",
        "export-validated",
        "--base-model-dir",
        str(fx["base_dir"]),
        "--trial-dir",
        str(fx["trial_dir"]),
        "--selection-artifact",
        str(fx["sel_path"]),
        "--confirmation-report",
        str(fx["conf_path"]),
        "--expected-confirmation-report-sha256",
        fx["conf"]["report_sha256"],
        "--patch-output-dir",
        str(patch_dir),
    ]
    exp_proc = subprocess.run(exp_cmd, check=True, capture_output=True, text=True, timeout=30)
    exp_out = json.loads(exp_proc.stdout)
    assert exp_out["patch_manifest"]["repair_acceptance_validated"] is True

    # Mirror run_dir -> drive_mirror: compact WP09 patch_slices.safetensors MUST sync, heavy shard MUST skip!
    sync_rec = sync_run_checkpoints(run_dir, mirror_dir, direction="mirror")
    copied_rels = {item["relative_path"] for item in sync_rec.copied_files}
    assert "validated_patch/validated_patch_manifest.json" in copied_rels
    assert "validated_patch/patch_slices.safetensors" in copied_rels
    assert "heavy_trial.safetensors" in sync_rec.skipped_heavy_files

    # Apply the mirrored patch via CLI and verify exact shard SHA-256 reconstruction!
    app_cmd = [
        sys.executable,
        "-m",
        "llm_loop_fix.cli",
        "apply-validated-patch",
        "--base-model-dir",
        str(fx["base_dir"]),
        "--patch-dir",
        str(mirror_dir / "validated_patch"),
        "--output-dir",
        str(reconstructed_dir),
    ]
    app_proc = subprocess.run(app_cmd, check=True, capture_output=True, text=True, timeout=30)
    app_out = json.loads(app_proc.stdout)
    assert app_out["repair_acceptance_validated"] is True
    for s_name in fx["shards"]:
        assert app_out["shards"][s_name]["output_file_sha256"] == fx["trial_audits"][s_name]["file_sha256"]
