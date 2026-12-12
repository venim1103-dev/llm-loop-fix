"""Pure-Python unit tests for WP01 staging, paired HTML/Markdown dashboard, Drive HTML sync, and Colab notebook integrity."""

from __future__ import annotations

import ast
from dataclasses import replace
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from unittest import mock

import pytest

from llm_loop_fix import (
    WP01_BASE_SAFETENSORS_FILENAME,
    build_paired_comparison_report,
    cli,
    stage_wp01_checkpoints,
    sync_run_checkpoints,
)
from llm_loop_fix.detector import RepetitionSpec, observe_generation_health
from llm_loop_fix.evaluation import extract_math_answer
from llm_loop_fix.prepare import prepare_gsm8k_pilot
from llm_loop_fix.records import (
    EvaluationRunIdentity,
    GenerationRecord,
    QualityObservation,
    SampleKey,
    record_to_json,
)

_REPO_ROOT = Path(__file__).resolve().parents[1]
_NOTEBOOK_PATH = _REPO_ROOT / "notebooks" / "colab_l4_a100_runner.ipynb"
_RUNNER_SCRIPT = _REPO_ROOT / "scripts" / "run_native_gpu.sh"


def _dummy_renderer(prompt: str) -> tuple[tuple[int, ...], bool]:
    digest = hashlib.sha256(prompt.encode("utf-8")).digest()
    return tuple(100 + b for b in digest[:8]), True


def _write_fake_base_checkpoint(
    base_dir: Path,
    shard_bytes: bytes,
    filename: str = WP01_BASE_SAFETENSORS_FILENAME,
) -> str:
    base_dir.mkdir(parents=True, exist_ok=True)
    (base_dir / filename).write_bytes(shard_bytes)
    (base_dir / "config.json").write_text(json.dumps({"model_type": "qwen3_5"}), encoding="utf-8")
    (base_dir / "tokenizer_config.json").write_text(json.dumps({"eos_token": "<|im_end|>"}), encoding="utf-8")
    (base_dir / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"model.layers.0.mlp.down_proj.weight": filename}}),
        encoding="utf-8",
    )
    return hashlib.sha256(shard_bytes).hexdigest()


def test_stage_wp01_checkpoints_happy_path_idempotency_and_fail_closed(tmp_path: Path):
    base_bytes = b"SYNTHETIC_QWEN35_BASE_SHARD_BYTES_V1"
    edit_bytes = b"SYNTHETIC_WP01_SPARSE_EDIT_NPZ_BYTES"
    manifest_bytes = json.dumps({"schema_version": 1, "changed_tensors": 2}).encode("utf-8")
    replay_bytes = b"SYNTHETIC_QWEN35_WP01_REPLAY_SHARD_BYTES_V1"

    base_sha = hashlib.sha256(base_bytes).hexdigest()
    edit_sha = hashlib.sha256(edit_bytes).hexdigest()
    manifest_sha = hashlib.sha256(manifest_bytes).hexdigest()
    replay_sha = hashlib.sha256(replay_bytes).hexdigest()

    base_dir = tmp_path / "base"
    replay_dir = tmp_path / "replay"
    artifacts_dir = tmp_path / "artifacts"
    receipt_out = tmp_path / "wp01_stage_receipt.json"

    calls = {"base": 0, "source": 0, "replay": 0}

    def _fake_fetch_base(repo: str, rev: str, dest: Path) -> None:
        calls["base"] += 1
        assert repo == "Qwen/Qwen3.5-0.8B"
        assert len(rev) == 40
        _write_fake_base_checkpoint(dest, base_bytes)

    def _fake_fetch_source(repo: str, rev: str, subpath: str, dest: Path) -> None:
        calls["source"] += 1
        assert repo == "RikiyaT/lm_understand-logs"
        assert len(rev) == 40
        dest.parent.mkdir(parents=True, exist_ok=True)
        if subpath.endswith("edit.npz"):
            dest.write_bytes(edit_bytes)
        elif subpath.endswith("manifest.json"):
            dest.write_bytes(manifest_bytes)
        else:
            raise AssertionError(f"Unexpected subpath: {subpath}")

    def _fake_replay(
        base_safetensors: Path,
        edit_npz: Path,
        manifest_json: Path,
        output_safetensors: Path,
        *,
        expected_base_sha256: str,
        expected_edit_sha256: str,
        expected_manifest_sha256: str,
    ) -> dict[str, object]:
        calls["replay"] += 1
        assert base_safetensors.is_file()
        assert edit_npz.is_file()
        assert manifest_json.is_file()
        assert expected_base_sha256 == base_sha
        assert expected_edit_sha256 == edit_sha
        assert expected_manifest_sha256 == manifest_sha
        output_safetensors.parent.mkdir(parents=True, exist_ok=True)
        output_safetensors.write_bytes(replay_bytes)
        return {
            "tensor_count": 488,
            "unchanged_tensors": 486,
            "changed_entries_total": 130188,
            "output_file_sha256": replay_sha,
        }

    receipt = stage_wp01_checkpoints(
        base_dir=base_dir,
        replay_dir=replay_dir,
        artifacts_dir=artifacts_dir,
        receipt_path=receipt_out,
        expected_base_sha256=base_sha,
        expected_edit_sha256=edit_sha,
        expected_manifest_sha256=manifest_sha,
        expected_replay_sha256=replay_sha,
        fetch_base_fn=_fake_fetch_base,
        fetch_source_file_fn=_fake_fetch_source,
        replay_fn=_fake_replay,
    )
    assert calls == {"base": 1, "source": 2, "replay": 1}
    assert receipt.base_reused is False
    assert receipt.replay_reused is False
    assert receipt.base_safetensors_sha256 == base_sha
    assert receipt.replay_safetensors_sha256 == replay_sha
    assert receipt.tensor_count == 488
    assert receipt.changed_tensors == 2
    assert receipt.unchanged_tensors == 486
    assert receipt.changed_entries_total == 130188
    assert receipt.claim_scope == "published_tensor_artifact_parity_only"
    assert receipt.repair_acceptance_validated is False
    assert "config.json" in receipt.copied_metadata_files
    assert "tokenizer_config.json" in receipt.copied_metadata_files
    assert (replay_dir / "config.json").is_file()
    assert (replay_dir / WP01_BASE_SAFETENSORS_FILENAME).is_file()
    assert receipt_out.is_file()
    saved = json.loads(receipt_out.read_text(encoding="utf-8"))
    assert saved["receipt_sha256"] == receipt.sha256

    # Second run must reuse verified base + replay with zero fetches and zero replay calls.
    reused = stage_wp01_checkpoints(
        base_dir=base_dir,
        replay_dir=replay_dir,
        artifacts_dir=artifacts_dir,
        expected_base_sha256=base_sha,
        expected_edit_sha256=edit_sha,
        expected_manifest_sha256=manifest_sha,
        expected_replay_sha256=replay_sha,
        fetch_base_fn=lambda *_a: (_ for _ in ()).throw(AssertionError("should not refetch base")),
        fetch_source_file_fn=lambda *_a: (_ for _ in ()).throw(AssertionError("should not refetch source")),
        replay_fn=lambda **_kw: (_ for _ in ()).throw(AssertionError("should not rerun replay")),
    )
    assert reused.base_reused is True
    assert reused.replay_reused is True
    assert reused.replay_safetensors_sha256 == replay_sha

    # Base-only mode skips replay completely.
    base_only = stage_wp01_checkpoints(
        base_dir=base_dir,
        stage_replay=False,
        expected_base_sha256=base_sha,
    )
    assert base_only.base_reused is True
    assert base_only.replay_dir is None
    assert base_only.replay_safetensors_sha256 is None

    # Fail closed on same directory, wrong hashes, and symlinks.
    with pytest.raises(ValueError, match="separate from immutable base_dir"):
        stage_wp01_checkpoints(
            base_dir=base_dir,
            replay_dir=base_dir,
            expected_base_sha256=base_sha,
            expected_edit_sha256=edit_sha,
            expected_manifest_sha256=manifest_sha,
            expected_replay_sha256=replay_sha,
        )

    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        stage_wp01_checkpoints(
            base_dir=base_dir,
            stage_replay=False,
            expected_base_sha256="0" * 64,
        )

    symlink_base = tmp_path / "base_symlink"
    symlink_base.symlink_to(base_dir)
    with pytest.raises(ValueError, match="symlink"):
        stage_wp01_checkpoints(
            base_dir=symlink_base,
            stage_replay=False,
            expected_base_sha256=base_sha,
        )

    bad_replay_dir = tmp_path / "bad_replay"
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        stage_wp01_checkpoints(
            base_dir=base_dir,
            replay_dir=bad_replay_dir,
            artifacts_dir=artifacts_dir,
            expected_base_sha256=base_sha,
            expected_edit_sha256=edit_sha,
            expected_manifest_sha256=manifest_sha,
            expected_replay_sha256="f" * 64,
            replay_fn=_fake_replay,
        )


def test_stage_wp01_cli_base_only_validation_and_offline_guard(tmp_path: Path):
    # Missing --replay-dir without --base-only fails cleanly via argparse error.
    with mock.patch.object(sys, "argv", ["llm-loop-fix", "stage-wp01", "--base-dir", str(tmp_path / "b")]):
        with pytest.raises(SystemExit) as exc_info:
            cli.main()
        assert exc_info.value.code != 0

    # Offline guard refuses download when local checkpoint is absent.
    with (
        mock.patch.dict(os.environ, {"HF_HUB_OFFLINE": "1"}),
        mock.patch.object(
            sys,
            "argv",
            ["llm-loop-fix", "stage-wp01", "--base-dir", str(tmp_path / "missing_base"), "--base-only"],
        ),
    ):
        with pytest.raises(SystemExit) as exc_info:
            cli.main()
        assert exc_info.value.code != 0


def test_stage_wp01_real_bf16_safetensors_replay_integration(tmp_path: Path):
    """Runs real replay_sparse_edit when numpy + safetensors + torch are installed (CI)."""
    if (
        importlib.util.find_spec("numpy") is None
        or importlib.util.find_spec("safetensors") is None
        or importlib.util.find_spec("torch") is None
    ):
        pytest.skip("numpy/safetensors/torch not installed in bare stdlib sandbox")

    import numpy as np
    from safetensors.torch import save_file
    import torch

    base_dir = tmp_path / "real_base"
    replay_dir = tmp_path / "real_replay"
    artifacts_dir = tmp_path / "real_artifacts"
    base_dir.mkdir(parents=True)
    artifacts_dir.mkdir(parents=True)

    t0 = torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.bfloat16)
    t0_edited = torch.tensor([[1.5, 2.0], [3.0, 4.5]], dtype=torch.bfloat16)
    t1 = torch.tensor([[0.5, -0.5]], dtype=torch.bfloat16)
    shard_path = base_dir / WP01_BASE_SAFETENSORS_FILENAME
    save_file(
        {
            "model.layers.0.mlp.down_proj.weight": t0,
            "mtp.layers.0.norm.weight": t1,
        },
        str(shard_path),
    )
    (base_dir / "config.json").write_text(json.dumps({"model_type": "qwen3_5"}), encoding="utf-8")
    base_sha = hashlib.sha256(shard_path.read_bytes()).hexdigest()

    orig_bits = np.frombuffer(bytes(t0.untyped_storage()), dtype="<u2")
    edit_bits = np.frombuffer(bytes(t0_edited.untyped_storage()), dtype="<u2")
    t0_base_sha = hashlib.sha256(orig_bits.tobytes()).hexdigest()
    t0_edit_sha = hashlib.sha256(edit_bits.tobytes()).hexdigest()

    edit_npz = artifacts_dir / "edit.npz"
    np.savez(
        edit_npz,
        t0_idx=np.array([0, 3], dtype=np.int64),
        t0_val=np.array([edit_bits[0], edit_bits[3]], dtype="<u2"),
    )
    manifest_json = artifacts_dir / "manifest.json"
    manifest_json.write_text(
        json.dumps(
            {
                "changed_tensors": 1,
                "changed_entries_total": 2,
                "tensors": [
                    {
                        "name": "model.layers.0.mlp.down_proj.weight",
                        "dtype": "bfloat16",
                        "form": "sparse",
                        "shape": [2, 2],
                        "changed_entries": 2,
                        "changed_rows": 2,
                        "changed_columns": 2,
                        "base_sha256": t0_base_sha,
                        "edited_sha256": t0_edit_sha,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    edit_sha = hashlib.sha256(edit_npz.read_bytes()).hexdigest()
    manifest_sha = hashlib.sha256(manifest_json.read_bytes()).hexdigest()

    receipt = stage_wp01_checkpoints(
        base_dir=base_dir,
        replay_dir=replay_dir,
        artifacts_dir=artifacts_dir,
        expected_base_sha256=base_sha,
        expected_edit_sha256=edit_sha,
        expected_manifest_sha256=manifest_sha,
        expected_replay_sha256=None,
    )
    assert receipt.tensor_count == 2
    assert receipt.changed_tensors == 1
    assert receipt.unchanged_tensors == 1
    assert receipt.changed_entries_total == 2
    assert (replay_dir / WP01_BASE_SAFETENSORS_FILENAME).is_file()
    assert (replay_dir / "config.json").is_file()


def _make_graded_record(
    run: EvaluationRunIdentity,
    *,
    item_id: str,
    reference_answer: str,
    prompt_ids: tuple[int, ...],
    thinking_open: bool,
    candidate_id: str,
    gen_ids: tuple[int, ...],
    text: str,
    finish_reason: str,
) -> GenerationRecord:
    raw = GenerationRecord(
        experiment_id=run.sha256,
        candidate_id=candidate_id,
        profile_id=run.profile.sha256,
        key=SampleKey(item_id, 0, run.profile.sampling_seed),
        prompt_tokens=len(prompt_ids),
        generated_token_ids=gen_ids,
        generated_text=text,
        finish_reason=finish_reason,
        thinking_open_from_prompt=thinking_open,
        prompt_token_ids=prompt_ids,
        backend_finish_reason=finish_reason,
        backend_stop_reason=run.profile.eos_token_ids[0] if finish_reason == "stop" else None,
    )
    health = observe_generation_health(
        raw,
        thinking_required=run.profile.thinking,
        repetition_spec=RepetitionSpec(),
        profile=run.profile,
    )
    ext = extract_math_answer(raw.generated_text)
    correct = ext.answer == reference_answer if ext.answer is not None else False
    quality = QualityObservation(
        run.profile.extraction_version,
        f"{run.profile.grader}@{run.profile.grader_version}",
        ext.answer,
        "usable" if ext.answer is not None else "empty",
        correct,
        "graded",
    )
    return replace(raw, quality=quality, health=health)


def test_paired_comparison_dashboard_xss_safety_offline_integrity_and_drive_html_sync(tmp_path: Path):
    xss_payload = '</script><script>alert("xss")</script><img src=x onerror=alert(1)>'
    gsm_rows = [
        {"question": f"Problem 0 {xss_payload} What is 2 + 2?", "answer": "Sum.\n#### 4"},
        {"question": "Problem 1: What is 3 + 5?", "answer": "Sum.\n#### 8"},
    ]
    gsm_jsonl = tmp_path / "gsm8k_test.jsonl"
    gsm_jsonl.write_text("\n".join(json.dumps(r) for r in gsm_rows) + "\n", encoding="utf-8")

    pilot_dir = tmp_path / "pilot"
    prep = prepare_gsm8k_pilot(
        gsm_jsonl,
        pilot_dir,
        item_count=2,
        samples_per_item=2,
        seed=0,
        render_prompt_fn=_dummy_renderer,
        git_commit="b" * 40,
    )
    run = EvaluationRunIdentity.from_json(Path(prep.artifact.run_path).read_text(encoding="utf-8"))
    contexts_raw = json.loads(Path(prep.artifact.prompts_path).read_text(encoding="utf-8"))
    contexts = {
        item_id: (tuple(entry[0]), bool(entry[1]))
        for item_id, entry in contexts_raw.items()
    }

    base_records: list[GenerationRecord] = []
    cand_records: list[GenerationRecord] = []
    pair_idx = 0
    for item in run.dataset.items:
        p_ids, t_open = contexts[item.item_id]
        eos = run.profile.eos_token_ids[0]
        for s_idx in range(run.profile.samples_per_item):
            if pair_idx == 0:
                # Rescued + loop resolved + cap hit resolved + XSS payload inside generated text
                b_rec = _make_graded_record(
                    run,
                    item_id=item.item_id,
                    reference_answer=item.reference_answer or "",
                    prompt_ids=p_ids,
                    thinking_open=t_open,
                    candidate_id="base",
                    gen_ids=(10, 11, 12) * 4,
                    text=f"looping forever {xss_payload} without closing",
                    finish_reason="length",
                )
                c_rec = _make_graded_record(
                    run,
                    item_id=item.item_id,
                    reference_answer=item.reference_answer or "",
                    prompt_ids=p_ids,
                    thinking_open=t_open,
                    candidate_id="wp01_replay",
                    gen_ids=(20, 21, eos),
                    text=f"clean answer {xss_payload} </think>\\boxed{{{item.reference_answer}}}",
                    finish_reason="stop",
                )
            elif pair_idx == 1:
                # Regressed
                b_rec = _make_graded_record(
                    run,
                    item_id=item.item_id,
                    reference_answer=item.reference_answer or "",
                    prompt_ids=p_ids,
                    thinking_open=t_open,
                    candidate_id="base",
                    gen_ids=(20, 21, eos),
                    text=f"ok </think>\\boxed{{{item.reference_answer}}}",
                    finish_reason="stop",
                )
                c_rec = _make_graded_record(
                    run,
                    item_id=item.item_id,
                    reference_answer=item.reference_answer or "",
                    prompt_ids=p_ids,
                    thinking_open=t_open,
                    candidate_id="wp01_replay",
                    gen_ids=(20, 21, 22, eos),
                    text="wrong </think>\\boxed{999}",
                    finish_reason="stop",
                )
            elif pair_idx == 2:
                # Both correct
                b_rec = _make_graded_record(
                    run,
                    item_id=item.item_id,
                    reference_answer=item.reference_answer or "",
                    prompt_ids=p_ids,
                    thinking_open=t_open,
                    candidate_id="base",
                    gen_ids=(30, 31, eos),
                    text=f"good </think>\\boxed{{{item.reference_answer}}}",
                    finish_reason="stop",
                )
                c_rec = _make_graded_record(
                    run,
                    item_id=item.item_id,
                    reference_answer=item.reference_answer or "",
                    prompt_ids=p_ids,
                    thinking_open=t_open,
                    candidate_id="wp01_replay",
                    gen_ids=(30, 31, eos),
                    text=f"good </think>\\boxed{{{item.reference_answer}}}",
                    finish_reason="stop",
                )
            else:
                # Both wrong
                b_rec = _make_graded_record(
                    run,
                    item_id=item.item_id,
                    reference_answer=item.reference_answer or "",
                    prompt_ids=p_ids,
                    thinking_open=t_open,
                    candidate_id="base",
                    gen_ids=(40, 41, eos),
                    text="missed </think>\\boxed{777}",
                    finish_reason="stop",
                )
                c_rec = _make_graded_record(
                    run,
                    item_id=item.item_id,
                    reference_answer=item.reference_answer or "",
                    prompt_ids=p_ids,
                    thinking_open=t_open,
                    candidate_id="wp01_replay",
                    gen_ids=(40, 41, eos),
                    text="missed </think>\\boxed{777}",
                    finish_reason="stop",
                )
            base_records.append(replace(b_rec, key=SampleKey(item.item_id, s_idx, run.profile.sampling_seed)))
            cand_records.append(replace(c_rec, key=SampleKey(item.item_id, s_idx, run.profile.sampling_seed)))
            pair_idx += 1

    base_jsonl = pilot_dir / "base.graded.jsonl"
    cand_jsonl = pilot_dir / "wp01_replay.graded.jsonl"
    base_jsonl.write_text("\n".join(record_to_json(r) for r in base_records) + "\n", encoding="utf-8")
    cand_jsonl.write_text("\n".join(record_to_json(r) for r in cand_records) + "\n", encoding="utf-8")

    # Optional causal-control + clean-perplexity + pilot-summary sidecars
    causal_json = pilot_dir / "causal_controls_report.json"
    causal_json.write_text(
        json.dumps(
            {
                "record_type": "causal_control_report",
                "specificity_status": "targeted_beats_controls",
                "arms": [
                    {
                        "candidate_id": "targeted_a1.0",
                        "arm": "targeted",
                        "alpha": 1.0,
                        "accuracy": 0.75,
                        "net_accuracy_gain": 0.25,
                        "cap_hit_rate": 0.0,
                        "repetition_rate": 0.0,
                        "frobenius_norm_rel_error": 0.0,
                        "clean_perplexity_ratio": 1.01,
                    },
                    {
                        "candidate_id": "random_dir_a1.0",
                        "arm": "random_direction",
                        "alpha": 1.0,
                        "accuracy": 0.50,
                        "net_accuracy_gain": 0.0,
                        "cap_hit_rate": 0.25,
                        "repetition_rate": 0.25,
                        "frobenius_norm_rel_error": 0.002,
                        "clean_perplexity_ratio": 1.02,
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    base_ppl = pilot_dir / "base.perplexity.json"
    cand_ppl = pilot_dir / "wp01_replay.perplexity.json"
    base_ppl.write_text(json.dumps({"clean_perplexity": 8.20}), encoding="utf-8")
    cand_ppl.write_text(json.dumps({"clean_perplexity": 8.35}), encoding="utf-8")
    pilot_summary = pilot_dir / "pilot_summary.json"
    pilot_summary.write_text(json.dumps({"status": "pilot_complete", "track": "source_reproduction"}), encoding="utf-8")

    html_out = pilot_dir / "pilot_comparison_report.html"
    md_out = pilot_dir / "pilot_comparison_report.md"
    json_out = pilot_dir / "pilot_comparison_report.receipt.json"

    receipt = build_paired_comparison_report(
        run_manifest_path=prep.artifact.run_path,
        expected_run_sha256=prep.artifact.run_sha256,
        baseline_generations_path=base_jsonl,
        baseline_candidate_id="base",
        candidate_generations_path=cand_jsonl,
        candidate_id="wp01_replay",
        output_html_path=html_out,
        output_md_path=md_out,
        output_json_path=json_out,
        expected_prompt_contexts_path=prep.artifact.prompts_path,
        expected_prompt_contexts_sha256=prep.artifact.prompts_sha256,
        causal_report_path=causal_json,
        pilot_summary_path=pilot_summary,
        baseline_perplexity_path=base_ppl,
        candidate_perplexity_path=cand_ppl,
        title="WP02a Pilot Test Dashboard",
    )

    assert receipt.paired_samples == 4
    assert receipt.rescued == 1
    assert receipt.regressed == 1
    assert receipt.loops_resolved == 1
    assert receipt.new_loops == 0
    assert receipt.baseline_accuracy == pytest.approx(0.5)
    assert receipt.candidate_accuracy == pytest.approx(0.5)
    assert receipt.net_accuracy_gain == pytest.approx(0.0)
    assert html_out.is_file()
    assert md_out.is_file()
    assert json_out.is_file()

    html_text = html_out.read_text(encoding="utf-8")
    md_text = md_out.read_text(encoding="utf-8")

    # Zero external CDN / network URLs anywhere in offline HTML.
    assert "http://" not in html_text
    assert "https://" not in html_text

    # Strict XSS and script-tag breakout safety.
    assert '<script>alert("xss")</script>' not in html_text
    assert "<img src=x onerror=alert(1)>" not in html_text
    assert "WP02a Pilot Test Dashboard" in html_text
    assert "<svg" in html_text
    assert "tabular-nums" in html_text
    assert "targeted_a1.0" in html_text
    assert "1.018" in html_text or "8.35" in html_text  # clean perplexity surfaced
    assert "repair_acceptance_validated" in html_text or "unvalidated" in html_text.lower()
    assert "WP02a Pilot Test Dashboard" in md_text
    assert "Rescued" in md_text

    # CLI render-report roundtrip
    cli_html = tmp_path / "cli_report.html"
    cli_md = tmp_path / "cli_report.md"
    argv = [
        "llm-loop-fix",
        "render-report",
        "--run-manifest",
        prep.artifact.run_path,
        "--expected-run-sha256",
        prep.artifact.run_sha256,
        "--expected-prompt-contexts",
        prep.artifact.prompts_path,
        "--expected-prompt-contexts-sha256",
        prep.artifact.prompts_sha256,
        "--baseline-generations",
        str(base_jsonl),
        "--baseline-candidate-id",
        "base",
        "--candidate-generations",
        str(cand_jsonl),
        "--candidate-id",
        "wp01_replay",
        "--output-html",
        str(cli_html),
        "--output-md",
        str(cli_md),
    ]
    with mock.patch.object(sys, "argv", argv):
        cli.main()
    assert cli_html.is_file()
    assert cli_md.is_file()

    # Drive checkpoint sync mirrors .html and .md dashboards while excluding .safetensors.
    (pilot_dir / "huge_weights.safetensors").write_bytes(b"FAKE_WEIGHTS")
    mirror_dir = tmp_path / "drive_mirror"
    sync_receipt = sync_run_checkpoints(pilot_dir, mirror_dir, direction="mirror")
    assert (mirror_dir / "pilot_comparison_report.html").is_file()
    assert (mirror_dir / "pilot_comparison_report.md").is_file()
    assert not (mirror_dir / "huge_weights.safetensors").exists()
    assert "huge_weights.safetensors" in sync_receipt.skipped_heavy_files


def test_colab_notebook_nbformat_ast_hygiene_and_cli_flag_parity():
    assert _NOTEBOOK_PATH.is_file(), f"Missing Colab notebook: {_NOTEBOOK_PATH}"
    nb = json.loads(_NOTEBOOK_PATH.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert isinstance(nb["nbformat_minor"], int) and nb["nbformat_minor"] >= 0
    assert nb["metadata"].get("accelerator") == "GPU"
    assert nb["metadata"].get("colab", {}).get("gpuType") == "G4"

    cells = nb["cells"]
    assert len(cells) >= 6
    code_cells = [c for c in cells if c["cell_type"] == "code"]
    md_cells = [c for c in cells if c["cell_type"] == "markdown"]
    assert len(md_cells) >= 1
    assert len(code_cells) >= 6

    all_source = ""
    invoked_cli_subcommands: set[str] = set()
    for idx, cell in enumerate(code_cells):
        src = "".join(cell["source"])
        all_source += "\n" + src
        # Every code cell must be valid pure Python syntax (zero broken cells).
        ast.parse(src, filename=f"{_NOTEBOOK_PATH.name}#cell_{idx}")
        # Collect every `llm-loop-fix <subcommand>` referenced in subprocess argv lists.
        for match in re.finditer(r'"llm-loop-fix",\s*"([a-z0-9-]+)"', src):
            invoked_cli_subcommands.add(match.group(1))

    # No hardcoded API tokens or credentials in notebook.
    for secret_prefix in ("hf_", "ghp_", "github_pat_", "AIza", "sk-"):
        assert secret_prefix not in all_source, f"Found unexpected secret prefix {secret_prefix!r} in notebook"

    # Every invoked CLI subcommand must exist in cli.py.
    cli_src = (_REPO_ROOT / "src" / "llm_loop_fix" / "cli.py").read_text(encoding="utf-8")
    assert {"doctor-env", "sync-checkpoints", "stage-wp01"}.issubset(invoked_cli_subcommands)
    for subcmd in invoked_cli_subcommands:
        assert f'"{subcmd}"' in cli_src, f"Notebook references unknown CLI subcommand: {subcmd}"

    # Verify upstream repo URL, pinned [evaluation] extra, --no-deps editable install, and live stdout/stderr streaming in Colab notebook.
    assert "https://github.com/venim1103/llm-loop-fix.git" in all_source
    assert "venim1103-dev" not in all_source
    assert "[evaluation]" in all_source
    assert "--no-deps" in all_source
    assert "math-verify==0.9.0" in all_source
    assert "_run_streaming" in all_source
    assert "stderr=subprocess.STDOUT" in all_source
    assert "subprocess.run(" not in all_source
    assert "DIAG_COUNT = 32" in all_source
    assert "TOP_K_MATRICES" in all_source
    assert "TOP_K_COLUMNS = 64" in all_source
    assert '"TOP_K_COLUMNS": str(TOP_K_COLUMNS)' in all_source
    assert "TARGET_FAMILY" in all_source
    assert 'MATRIX_SCORE = "all_pos_sum"' in all_source
    assert 'COLUMN_SCORE = "loop_excess"' in all_source
    assert 'CONTRASTIVE_MODE = "pooled"' in all_source
    assert "ONSET_WINDOW" in all_source
    assert "EXCLUDE_CAP_HIT_CLEAN = False" in all_source
    assert 'ALPHAS = "3.0,4.0"' in all_source
    assert 'CONTROLS_SCOPE = "skip"' in all_source
    assert 'CLEAN_PROFILE = "v2_greedy_nothink"' in all_source
    assert "MAX_DEV_USABILITY_REGRESSIONS = 1" in all_source
    assert "MAX_CONF_USABILITY_REGRESSIONS = 6" in all_source
    assert "MAX_CLEAN_CORRECTNESS_REGRESSIONS = 4" in all_source
    assert "MAX_CLEAN_USABILITY_REGRESSIONS = 6" in all_source
    assert 'MAX_CLEAN_NET_USABILITY_DROP = "2"' in all_source
    assert '"MAX_CLEAN_NET_USABILITY_DROP": str(MAX_CLEAN_NET_USABILITY_DROP)' in all_source
    assert 'MIN_CLEAN_NET_ACCURACY_GAIN = "0.0"' in all_source
    assert "GPU_MEM_UTIL = 0.88" in all_source
    assert "CHUNK_SIZE = 32" in all_source
    assert "EXCLUDE_RUN_MANIFESTS" in all_source
    assert '"calibrate-clean"' in all_source
    assert "clean_calibration_report.html" in all_source

    # Verify runner script syntax, telemetry completion resume guard, runtime-label, Round-2/3/4b/6 wiring, calibrate-clean, and confirm wiring.
    assert _RUNNER_SCRIPT.is_file()
    runner_text = _RUNNER_SCRIPT.read_text(encoding="utf-8")
    assert "stage-wp01" in runner_text
    assert "render-report" in runner_text
    assert "pilot_comparison_report.html" in runner_text
    assert "discovery_comparison_report.html" in runner_text
    assert "clean_calibration_report.html" in runner_text
    assert "clean_calibration_summary.json" in runner_text
    assert "stage_calibrate_clean" in runner_text
    assert "calibrate-clean)" in runner_text
    assert "telemetry_is_completed" in runner_text
    assert "--runtime-label" in runner_text
    assert "--target-family" in runner_text
    assert "--matrix-score" in runner_text
    assert "--column-score" in runner_text
    assert "--contrastive-mode" in runner_text
    assert "--onset-window" in runner_text
    assert "--exclude-cap-hit-clean" in runner_text
    assert "--controls-scope" in runner_text
    assert "--clean-profile" in runner_text
    assert "--max-dev-usability-regressions" in runner_text
    assert "--max-usability-regressions" in runner_text
    assert "--max-confirmation-usability-regressions" in runner_text
    assert "--max-clean-correctness-regressions" in runner_text
    assert "--max-clean-usability-regressions" in runner_text
    assert "--min-clean-net-accuracy-gain" in runner_text
    assert "--exclude-run-manifest" in runner_text
    assert "telem_dirs" in runner_text
    assert "confirm-repair" in runner_text
    bash_check = subprocess.run(["bash", "-n", str(_RUNNER_SCRIPT)], capture_output=True, text=True, check=False)
    assert bash_check.returncode == 0, bash_check.stderr

    wp07_script = _REPO_ROOT / "scripts" / "run_wp07_discovery.sh"
    wp07_text = wp07_script.read_text(encoding="utf-8")
    assert "telemetry_is_completed" in wp07_text
    assert "--target-family" in wp07_text
    assert "--matrix-score" in wp07_text
    assert "--column-score" in wp07_text
    assert "--contrastive-mode" in wp07_text
    assert "--onset-window" in wp07_text
    assert "--exclude-cap-hit-clean" in wp07_text
    assert "--controls-scope" in wp07_text
    assert "--exclude-run-manifest" in wp07_text
    wp07_check = subprocess.run(["bash", "-n", str(wp07_script)], capture_output=True, text=True, check=False)
    assert wp07_check.returncode == 0, wp07_check.stderr


def test_vllm_text_only_kwargs_and_doctor_qwen35_transformers_warning(tmp_path: Path):
    from llm_loop_fix.cloud import diagnose_environment
    from llm_loop_fix.runner import _is_multimodal_checkpoint, _vllm_text_only_kwargs

    vlm_dir = tmp_path / "qwen35_vlm"
    vlm_dir.mkdir()
    (vlm_dir / "config.json").write_text(
        json.dumps({"model_type": "qwen3_5", "architectures": ["Qwen3_5ForConditionalGeneration"], "vision_config": {}}),
        encoding="utf-8",
    )
    (vlm_dir / "tokenizer_config.json").write_text(json.dumps({"eos_token": "<|im_end|>"}), encoding="utf-8")

    text_dir = tmp_path / "text_only"
    text_dir.mkdir()
    (text_dir / "config.json").write_text(
        json.dumps({"model_type": "qwen2", "architectures": ["Qwen2ForCausalLM"]}),
        encoding="utf-8",
    )

    class _FakeLLMWithMM:
        def __init__(self, model: str, limit_mm_per_prompt=None):
            self.model = model
            self.limit_mm_per_prompt = limit_mm_per_prompt

    class _FakeLLMNoMM:
        def __init__(self, model: str):
            self.model = model

    assert _is_multimodal_checkpoint(vlm_dir) is True
    assert _is_multimodal_checkpoint(text_dir) is False
    assert _vllm_text_only_kwargs(vlm_dir, _FakeLLMWithMM) == {"limit_mm_per_prompt": {"image": 0, "video": 0}}
    assert _vllm_text_only_kwargs(text_dir, _FakeLLMWithMM) == {}
    assert _vllm_text_only_kwargs(vlm_dir, _FakeLLMNoMM) == {}

    # Doctor warns when base_model declares qwen3_5 but transformers < 5.0
    from safetensors.numpy import save_file
    import numpy as np

    save_file({"model.language_model.layers.0.mlp.down_proj.weight": np.zeros((2, 2), dtype=np.float32)}, str(vlm_dir / "model.safetensors"))
    rep = diagnose_environment(
        required_mode="any",
        output_dir=tmp_path,
        base_model_dir=vlm_dir,
        env_probe_fn=lambda: {
            "python": "3.13.0",
            "torch": "2.6.0",
            "transformers": "4.57.0",
            "safetensors": "0.5.0",
            "vllm": "0.8.0",
            "math_verify": "0.9.0",
            "cuda_available": True,
            "device_name": "NVIDIA L4",
            "cuda_capability": [8, 9],
            "bf16_hardware_supported": True,
            "vram_free_bytes": 20 * 1024**3,
            "vram_total_bytes": 24 * 1024**3,
            "in_colab": True,
        },
        disk_free_fn=lambda _p: 50 * 1024**3,
    )
    assert any("transformers==4.57.0 is <5.0" in w for w in rep.warnings)

    # Doctor fails strict-bf16 and t4-exploratory when vllm/torch ABI mismatch is present
    mismatch_probe = lambda: {  # noqa: E731
        "python": "3.13.16",
        "torch": "2.10.0",
        "transformers": "5.22.2",
        "safetensors": "0.8.0",
        "vllm": "0.34.0",
        "math_verify": "0.9.0",
        "cuda_available": True,
        "device_name": "NVIDIA L4",
        "cuda_capability": [8, 9],
        "bf16_hardware_supported": True,
        "vram_free_bytes": 20 * 1024**3,
        "vram_total_bytes": 24 * 1024**3,
        "in_colab": True,
        "vllm_torch_mismatch": "vllm==0.34.0 requires torch==2.14.0, but torch==2.10.0 is installed",
    }
    strict_rep = diagnose_environment(
        required_mode="strict-bf16",
        output_dir=tmp_path,
        env_probe_fn=mismatch_probe,
        disk_free_fn=lambda _p: 50 * 1024**3,
    )
    assert strict_rep.mode_satisfied is False
    assert strict_rep.strict_bf16_parity_supported is False
    assert any("ABI mismatch" in w for w in strict_rep.warnings)
    t4_rep = diagnose_environment(
        required_mode="t4-exploratory",
        output_dir=tmp_path,
        env_probe_fn=mismatch_probe,
        disk_free_fn=lambda _p: 50 * 1024**3,
    )
    assert t4_rep.mode_satisfied is False


def test_stage_wp01_refuses_unpinned_replay_reuse(tmp_path: Path):
    base_bytes = b"SYNTHETIC_BASE_SHARD"
    edit_bytes = b"SYNTHETIC_EDIT_NPZ"
    manifest_bytes = json.dumps({"schema_version": 1, "changed_tensors": 2}).encode("utf-8")
    base_dir = tmp_path / "base"
    replay_dir = tmp_path / "replay"
    artifacts_dir = tmp_path / "artifacts"
    base_sha = _write_fake_base_checkpoint(base_dir, base_bytes)
    artifacts_dir.mkdir(parents=True)
    (artifacts_dir / "edit.npz").write_bytes(edit_bytes)
    (artifacts_dir / "manifest.json").write_bytes(manifest_bytes)
    replay_dir.mkdir(parents=True)
    (replay_dir / WP01_BASE_SAFETENSORS_FILENAME).write_bytes(b"UNVERIFIED_REPLAY")

    with pytest.raises(ValueError, match="expected_replay_sha256"):
        stage_wp01_checkpoints(
            base_dir=base_dir,
            replay_dir=replay_dir,
            artifacts_dir=artifacts_dir,
            expected_base_sha256=base_sha,
            expected_edit_sha256=hashlib.sha256(edit_bytes).hexdigest(),
            expected_manifest_sha256=hashlib.sha256(manifest_bytes).hexdigest(),
            expected_replay_sha256=None,
        )


def test_runner_graded_cache_invalidates_on_tail_spec_change(tmp_path: Path):
    """Both runner scripts must regrade cached records when WHITESPACE_TOKEN_IDS or TAIL_MIN_RUN_TOKENS change."""
    gsm8k_jsonl = tmp_path / "gsm8k_test.jsonl"
    gsm8k_jsonl.write_text(
        json.dumps({"question": "What is 2 + 2?", "answer": "2 + 2 = 4.\n#### 4"}) + "\n",
        encoding="utf-8",
    )
    bundle_dir = tmp_path / "bundle"
    prep = prepare_gsm8k_pilot(
        gsm8k_jsonl,
        bundle_dir,
        item_count=1,
        samples_per_item=1,
        track="validated_repair",
        render_prompt_fn=_dummy_renderer,
    )
    run_id = EvaluationRunIdentity.from_json(
        Path(prep.artifact.run_path).read_text(encoding="utf-8"),
        expected_sha256=prep.artifact.run_sha256,
        max_bytes=64 * 1048576,
    )
    prompts_map = json.loads(Path(prep.artifact.prompts_path).read_text(encoding="utf-8"))
    item = run_id.dataset.items[0]
    p_ids, open_think = tuple(prompts_map[item.item_id][0]), prompts_map[item.item_id][1]
    raw_rec = GenerationRecord(
        experiment_id=run_id.sha256,
        candidate_id="base",
        profile_id=run_id.profile.sha256,
        key=SampleKey(item.item_id, 0, run_id.profile.sampling_seed),
        prompt_tokens=len(p_ids),
        generated_token_ids=(10, 11, run_id.profile.eos_token_ids[0]),
        generated_text="4</think>\\boxed{4}",
        finish_reason="stop",
        thinking_open_from_prompt=open_think,
        prompt_token_ids=p_ids,
        backend_finish_reason="stop",
        backend_stop_reason=run_id.profile.eos_token_ids[0],
    )
    raw_jsonl = tmp_path / "base.jsonl"
    raw_jsonl.write_text(record_to_json(raw_rec) + "\n", encoding="utf-8")
    graded_jsonl = tmp_path / "base.graded.jsonl"
    summary_json = tmp_path / "base.graded.summary.json"

    def _run_grade(ws_ids: str | None = None, min_run: int = 16) -> None:
        argv = [
            "llm-loop-fix",
            "grade-records",
            "--run-manifest",
            prep.artifact.run_path,
            "--expected-run-sha256",
            prep.artifact.run_sha256,
            "--expected-prompt-contexts",
            prep.artifact.prompts_path,
            "--expected-prompt-contexts-sha256",
            prep.artifact.prompts_sha256,
            "--candidate-id",
            "base",
            "--generations",
            str(raw_jsonl),
            "--output-jsonl",
            str(graded_jsonl),
            "--summary-out",
            str(summary_json),
            "--envelope",
            "profile",
            "--allow-gsm8k-projection-bridge",
            "--reobserve-health",
        ]
        if ws_ids is not None:
            argv.extend(["--whitespace-token-ids", ws_ids, "--tail-min-run-tokens", str(min_run)])
        with mock.patch.object(sys, "argv", argv):
            cli.main()

    def _extract_graded_cache_fn(script_path: Path) -> str:
        text = script_path.read_text(encoding="utf-8")
        match = re.search(r"(graded_cache_matches\(\) \{.*?\n\})", text, flags=re.DOTALL)
        assert match is not None, f"graded_cache_matches missing from {script_path}"
        return match.group(1)

    def _check_cache(script_path: Path, ws_ids: str, min_run: int = 16) -> int:
        fn_body = _extract_graded_cache_fn(script_path)
        harness = (
            "set -euo pipefail\n"
            f"REPO_ROOT={json.dumps(str(_REPO_ROOT))}\n"
            f"PYTHON_BIN={json.dumps(sys.executable)}\n"
            f"CPU_PYTHON={json.dumps(sys.executable)}\n"
            f"WHITESPACE_TOKEN_IDS={json.dumps(ws_ids)}\n"
            f"TAIL_MIN_RUN_TOKENS={json.dumps(str(min_run))}\n"
            f"{fn_body}\n"
            f"graded_cache_matches {json.dumps(prep.artifact.run_path)} {json.dumps(prep.artifact.run_sha256)} "
            f"base {json.dumps(str(graded_jsonl))} {json.dumps(str(summary_json))}\n"
        )
        res = subprocess.run(["bash", "-c", harness], capture_output=True, text=True, check=False)
        return res.returncode

    wp07_script = _REPO_ROOT / "scripts" / "run_wp07_discovery.sh"
    scripts = (_RUNNER_SCRIPT, wp07_script)

    # 1. Grade without WHITESPACE_TOKEN_IDS -> matches "", rejects enabled IDs
    _run_grade(ws_ids=None)
    for script in scripts:
        assert _check_cache(script, ws_ids="") == 0
        assert _check_cache(script, ws_ids="99") != 0

    # 2. Regrade with WHITESPACE_TOKEN_IDS="99" -> matches "99", rejects "", "99,100", or different min_run
    _run_grade(ws_ids="99", min_run=16)
    for script in scripts:
        assert _check_cache(script, ws_ids="99", min_run=16) == 0
        assert _check_cache(script, ws_ids="", min_run=16) != 0
        assert _check_cache(script, ws_ids="99,100", min_run=16) != 0
        assert _check_cache(script, ws_ids="99", min_run=8) != 0

    # 3. Corrupted/truncated graded JSONL fails output_jsonl_sha256 check
    graded_jsonl.write_text('{"corrupt":true}\n', encoding="utf-8")
    for script in scripts:
        assert _check_cache(script, ws_ids="99", min_run=16) != 0


def test_runner_telemetry_is_completed_binds_identity_and_raw_records(tmp_path: Path):
    """Both runner scripts must bind telemetry completion to run_sha256, candidate_id, and raw JSONL records."""
    import re
    import subprocess

    from llm_loop_fix.records import GenerationRecord, SampleKey, record_to_json

    run_a = "a" * 64
    run_b = "b" * 64
    prof_a = "p" * 64
    telem_path = tmp_path / "base.telemetry.json"
    raw_path = tmp_path / "base.jsonl"

    rec_a = record_to_json(
        GenerationRecord(
            experiment_id=run_a,
            candidate_id="base",
            profile_id=prof_a,
            key=SampleKey("item-0", 0, 0),
            prompt_tokens=3,
            generated_token_ids=(10, 11, 2),
            generated_text="4",
            finish_reason="stop",
            prompt_token_ids=(1, 2, 3),
        )
    )
    rec_b = record_to_json(
        GenerationRecord(
            experiment_id=run_b,
            candidate_id="base",
            profile_id=prof_a,
            key=SampleKey("item-0", 0, 0),
            prompt_tokens=3,
            generated_token_ids=(10, 11, 2),
            generated_text="4",
            finish_reason="stop",
            prompt_token_ids=(1, 2, 3),
        )
    )

    def _write_telem(
        *,
        status: str = "completed",
        run_sha: str = run_a,
        candidate_id: str = "base",
        total_records: int = 1,
    ) -> None:
        telem_path.write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "record_type": "resumable_generation_telemetry",
                    "status": status,
                    "run_sha256": run_sha,
                    "candidate_id": candidate_id,
                    "total_items": 1,
                    "completed_items": 1 if status == "completed" else 0,
                    "remaining_items": 0 if status == "completed" else 1,
                    "total_records": total_records,
                }
            )
            + "\n",
            encoding="utf-8",
        )

    def _run_check(script_path: Path, expected_run_sha: str = run_a, expected_cand: str = "base") -> int:
        text = script_path.read_text(encoding="utf-8")
        match = re.search(r"(telemetry_is_completed\(\) \{.*?\n\})", text, flags=re.DOTALL)
        assert match is not None, f"telemetry_is_completed missing from {script_path}"
        harness = (
            "set -euo pipefail\n"
            f"PYTHON_BIN={json.dumps(sys.executable)}\n"
            f"CPU_PYTHON={json.dumps(sys.executable)}\n"
            f"{match.group(1)}\n"
            f"telemetry_is_completed {json.dumps(str(telem_path))} {json.dumps(expected_run_sha)} "
            f"{json.dumps(expected_cand)} {json.dumps(str(raw_path))}\n"
        )
        return subprocess.run(["bash", "-c", harness], capture_output=True, text=True, check=False).returncode

    scripts = (_RUNNER_SCRIPT, _REPO_ROOT / "scripts" / "run_wp07_discovery.sh")

    # 1. Exact matching completed telemetry + matching raw JSONL passes
    _write_telem()
    raw_path.write_text(rec_a + "\n", encoding="utf-8")
    for script in scripts:
        assert _run_check(script) == 0

    # 2. Completed telemetry with mismatched run_sha256 or candidate_id is rejected
    for script in scripts:
        assert _run_check(script, expected_run_sha=run_b) != 0
        assert _run_check(script, expected_cand="targeted_a1") != 0

    # 3. Matching completed telemetry paired with stale raw JSONL from another run is rejected
    raw_path.write_text(rec_b + "\n", encoding="utf-8")
    for script in scripts:
        assert _run_check(script) != 0

    # 4. Matching completed telemetry paired with truncated/malformed raw JSONL is rejected
    raw_path.write_text(rec_a + '\n{"broken', encoding="utf-8")
    for script in scripts:
        assert _run_check(script) != 0


def test_runner_confirmation_report_matches_binds_selection_and_runs(tmp_path: Path):
    """Both runner scripts must reject stale confirmation_report.json when selection or run hashes differ."""
    import re
    import subprocess

    dev_sha = "1" * 64
    conf_sha = "2" * 64
    clean_sha = "3" * 64
    sel_sha = "4" * 64
    stale_sha = "5" * 64

    sel_path = tmp_path / "selection_artifact.json"
    conf_path = tmp_path / "confirmation_report.json"

    def _write_sel(*, outcome: str = "selected", artifact_sha: str = sel_sha, cand: str | None = "targeted_a1") -> None:
        sel_path.write_text(
            json.dumps({
                "schema_version": 1,
                "record_type": "wp07_development_selection",
                "outcome": outcome,
                "artifact_sha256": artifact_sha,
                "development_run_sha256": dev_sha,
                "selected_candidate_id": cand,
            })
            + "\n",
            encoding="utf-8",
        )

    def _write_conf(
        *,
        selection_sha: str = sel_sha,
        cand: str = "targeted_a1",
        c_dev_sha: str = dev_sha,
        c_conf_sha: str = conf_sha,
        c_clean_sha: str = clean_sha,
    ) -> None:
        conf_path.write_text(
            json.dumps({
                "schema_version": 1,
                "record_type": "wp07_confirmation_report",
                "selection_artifact_sha256": selection_sha,
                "selected_candidate_id": cand,
                "development_run_sha256": c_dev_sha,
                "confirmation_run_sha256": c_conf_sha,
                "clean_run_sha256": c_clean_sha,
                "outcome": "confirmed",
            })
            + "\n",
            encoding="utf-8",
        )

    def _run_check(script_path: Path) -> int:
        text = script_path.read_text(encoding="utf-8")
        match = re.search(r"(confirmation_report_matches\(\) \{.*?\n\})", text, flags=re.DOTALL)
        assert match is not None, f"confirmation_report_matches missing from {script_path}"
        harness = (
            "set -euo pipefail\n"
            f"PYTHON_BIN={json.dumps(sys.executable)}\n"
            f"CPU_PYTHON={json.dumps(sys.executable)}\n"
            f"{match.group(1)}\n"
            f"confirmation_report_matches {json.dumps(str(conf_path))} {json.dumps(str(sel_path))} "
            f"{json.dumps(dev_sha)} {json.dumps(conf_sha)} {json.dumps(clean_sha)}\n"
        )
        return subprocess.run(["bash", "-c", harness], capture_output=True, text=True, check=False).returncode

    scripts = (_RUNNER_SCRIPT, _REPO_ROOT / "scripts" / "run_wp07_discovery.sh")

    # 1. Exact matching selection + confirmation report passes
    _write_sel()
    _write_conf()
    for script in scripts:
        assert _run_check(script) == 0

    # 2. Current selection is no_patch -> stale confirmation report is rejected
    _write_sel(outcome="no_patch", cand=None)
    for script in scripts:
        assert _run_check(script) != 0

    # 3. Current selection is selected with a new artifact_sha256 -> stale confirmation report is rejected
    _write_sel(outcome="selected", artifact_sha=sel_sha, cand="targeted_a1")
    _write_conf(selection_sha=stale_sha)
    for script in scripts:
        assert _run_check(script) != 0

    # 4. Mismatched confirmation_run_sha256 or clean_run_sha256 is rejected
    _write_conf(c_conf_sha="9" * 64)
    for script in scripts:
        assert _run_check(script) != 0
    _write_conf(c_clean_sha="8" * 64)
    for script in scripts:
        assert _run_check(script) != 0


def test_runner_pilot_manifest_matches_reuses_frozen_manifest(tmp_path: Path):
    """pilot_manifest_matches reuses a verified frozen pilot manifest across commits and rejects config/hash drift."""
    gsm8k_jsonl = tmp_path / "gsm8k_test.jsonl"
    gsm8k_jsonl.write_text(
        "\n".join(
            json.dumps({"question": f"What is {i} + {i}?", "answer": f"Sum.\n#### {2 * i}"})
            for i in range(1, 5)
        )
        + "\n",
        encoding="utf-8",
    )
    pilot_dir = tmp_path / "pilot"
    prepare_gsm8k_pilot(
        gsm8k_jsonl,
        pilot_dir,
        item_count=2,
        samples_per_item=2,
        seed=0,
        backend="vllm",
        backend_version="0.34.0",
        dtype="bfloat16",
        max_new_tokens=32768,
        max_model_len=34816,
        track="source_reproduction",
        git_commit="a" * 40,
        render_prompt_fn=_dummy_renderer,
    )

    text = _RUNNER_SCRIPT.read_text(encoding="utf-8")
    match = re.search(r"(pilot_manifest_matches\(\) \{.*?\n\})", text, flags=re.DOTALL)
    assert match is not None, "pilot_manifest_matches missing from run_native_gpu.sh"

    def _check(*, item_count: int = 2, dtype: str = "bfloat16", backend_ver: str = "0.34.0") -> int:
        harness = (
            "set -euo pipefail\n"
            f"REPO_ROOT={json.dumps(str(_REPO_ROOT))}\n"
            f"PYTHON_BIN={json.dumps(sys.executable)}\n"
            f"ITEM_COUNT={item_count}\n"
            "SAMPLES_PER_ITEM=2\n"
            "SEED=0\n"
            "EFFECTIVE_BACKEND=vllm\n"
            f"EFFECTIVE_BACKEND_VERSION={json.dumps(backend_ver)}\n"
            f"EFFECTIVE_DTYPE={json.dumps(dtype)}\n"
            "EFFECTIVE_MAX_NEW=32768\n"
            "EFFECTIVE_MAX_LEN=34816\n"
            "EFFECTIVE_PILOT_TRACK=source_reproduction\n"
            f"{match.group(1)}\n"
            f"pilot_manifest_matches {json.dumps(str(pilot_dir))}\n"
        )
        return subprocess.run(["bash", "-c", harness], capture_output=True, text=True, check=False).returncode

    assert _check() == 0
    assert _check(item_count=4) != 0
    assert _check(dtype="float16") != 0
    assert _check(backend_ver="0.35.0") != 0

    # Tampering prompts.json invalidates manifest reuse
    (pilot_dir / "prompts.json").write_text("{}", encoding="utf-8")
    assert _check() != 0
