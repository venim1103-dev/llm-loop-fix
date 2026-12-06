"""Tests for container-free Colab/CUDA/CPU doctor, Drive checkpoint sync, transformers backend, and tiny-model CPU E2E."""

from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import sys
import pytest

from llm_loop_fix import cli
from llm_loop_fix.cloud import (
    diagnose_environment,
    format_doctor_report,
    sync_run_checkpoints,
)
from llm_loop_fix.detector import RepetitionSpec, observe_generation_health
from llm_loop_fix.discovery import (
    assemble_development_candidates,
    compare_causal_controls,
    prune_trial_checkpoint,
    summarize_wp07_discovery,
    write_wp07_budget_contract,
)
from llm_loop_fix.pilot import export_mit_gsm8k_jsonl
from llm_loop_fix.prepare import prepare_clean_corpus, prepare_gsm8k_train_splits
from llm_loop_fix.records import (
    EvaluationProfile,
    EvaluationRunIdentity,
    GenerationRecord,
    QualityObservation,
    SampleKey,
    record_to_json,
    record_transformers_generations,
)
from llm_loop_fix.runner import _BoundTransformersCompletion, _BoundVllmOutput, run_resumable_generation
from llm_loop_fix.selection import DevelopmentSelectionPolicy, select_development_candidate


def _dummy_renderer(prompt: str) -> tuple[tuple[int, ...], bool]:
    return (3, 4, 5, 6 + (len(prompt) % 7)), True


def _write_fake_gsm8k_train(path: Path, count: int = 40) -> Path:
    lines = [
        json.dumps(
            {
                "question": f"CPU test math problem #{i}: what is {i} + 2?",
                "answer": f"Compute {i} + 2 = {i + 2}.\n#### {i + 2}",
            }
        )
        for i in range(count)
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_diagnose_environment_tiers_bf16_t4_and_cpu_and_cli(tmp_path: Path, monkeypatch, capsys):
    # 1. Native BF16 (Colab L4 sm_89 + vLLM + math-verify)
    def l4_probe():
        return {
            "python": "3.11.9",
            "torch": "2.6.0",
            "transformers": "5.0.0",
            "safetensors": "0.5.0",
            "vllm": "0.20.1",
            "math_verify": "0.9.0",
            "in_colab": True,
            "cuda_available": True,
            "device_name": "NVIDIA L4",
            "cuda_capability": [8, 9],
            "bf16_hardware_supported": True,
            "vram_free_bytes": 22 * (1024 ** 3),
            "vram_total_bytes": 24 * (1024 ** 3),
        }

    drive_dir = tmp_path / "drive_mirror"
    drive_dir.mkdir()
    l4_rep = diagnose_environment(
        required_mode="strict-bf16",
        output_dir=tmp_path,
        drive_dir=drive_dir,
        env_probe_fn=l4_probe,
        disk_free_fn=lambda _: 40 * (1024 ** 3),
    )
    assert l4_rep.readiness_tier == "native_bf16_ready"
    assert l4_rep.strict_bf16_parity_supported is True
    assert l4_rep.mode_satisfied is True
    assert l4_rep.drive_mounted is True
    assert "STRICT BF16 vLLM READY" in format_doctor_report(l4_rep)

    # 2. Free Colab T4 (sm_75 -> lacks hardware BF16)
    def t4_probe():
        return {
            "python": "3.11.9",
            "torch": "2.6.0",
            "transformers": "5.0.0",
            "safetensors": "0.5.0",
            "vllm": "0.20.1",
            "math_verify": "0.9.0",
            "in_colab": True,
            "cuda_available": True,
            "device_name": "Tesla T4",
            "cuda_capability": [7, 5],
            "bf16_hardware_supported": False,
            "vram_free_bytes": 14 * (1024 ** 3),
            "vram_total_bytes": 15 * (1024 ** 3),
        }

    t4_strict = diagnose_environment(
        required_mode="strict-bf16",
        output_dir=tmp_path,
        env_probe_fn=t4_probe,
        disk_free_fn=lambda _: 40 * (1024 ** 3),
    )
    assert t4_strict.readiness_tier == "t4_exploratory_only"
    assert t4_strict.strict_bf16_parity_supported is False
    assert t4_strict.mode_satisfied is False
    assert any("sm_75" in w for w in t4_strict.warnings)

    t4_exp = diagnose_environment(
        required_mode="t4-exploratory",
        output_dir=tmp_path,
        env_probe_fn=t4_probe,
        disk_free_fn=lambda _: 40 * (1024 ** 3),
    )
    assert t4_exp.mode_satisfied is True

    # 3. Pure CPU host
    def cpu_probe():
        return {
            "python": "3.11.9",
            "torch": "2.6.0",
            "transformers": "5.0.0",
            "safetensors": "0.5.0",
            "vllm": None,
            "math_verify": "0.9.0",
            "in_colab": False,
            "cuda_available": False,
            "device_name": None,
            "cuda_capability": None,
            "bf16_hardware_supported": False,
            "vram_free_bytes": None,
            "vram_total_bytes": None,
        }
    cpu_rep = diagnose_environment(
        required_mode="cpu-wiring",
        output_dir=tmp_path,
        env_probe_fn=cpu_probe,
        disk_free_fn=lambda _: 20 * (1024 ** 3),
    )
    assert cpu_rep.readiness_tier == "cpu_wiring_only"
    assert cpu_rep.mode_satisfied is True
    assert cpu_rep.strict_bf16_parity_supported is False

    # Low disk fails mode_satisfied
    low_disk = diagnose_environment(
        required_mode="cpu-wiring",
        output_dir=tmp_path,
        min_free_gib=10.0,
        env_probe_fn=cpu_probe,
        disk_free_fn=lambda _: 2 * (1024 ** 3),
    )
    assert low_disk.disk_ok is False
    assert low_disk.mode_satisfied is False

    # CLI doctor-env roundtrip
    out_json = tmp_path / "doctor.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "llm-loop-fix",
            "doctor-env",
            "--required-mode",
            "any",
            "--output-dir",
            str(tmp_path),
            "--min-free-gib",
            "0",
            "--output-json",
            str(out_json),
            "--json",
        ],
    )
    cli.main()
    parsed = json.loads(capsys.readouterr().out)
    assert parsed["record_type"] == "environment_doctor_receipt"
    assert out_json.is_file()


def test_sync_run_checkpoints_hydrate_mirror_heavy_exclusion_and_symlink_refusal(
    tmp_path: Path, monkeypatch, capsys
):
    local_dir = tmp_path / "local_run"
    mirror_dir = tmp_path / "drive_mirror"
    (local_dir / "dev").mkdir(parents=True)
    (local_dir / "trial_grid" / "trials" / "targeted_a1").mkdir(parents=True)

    (local_dir / "wp07_discovery_summary.md").write_text("# Summary\n", encoding="utf-8")
    (local_dir / "dev" / "base.graded.jsonl").write_text('{"ok":true}\n', encoding="utf-8")
    (local_dir / "trial_grid" / "trials" / "targeted_a1" / "trial_manifest.json").write_text(
        '{"candidate_id":"targeted_a1"}\n', encoding="utf-8"
    )
    # Heavy shard must NEVER be uploaded to Google Drive mirror
    (local_dir / "trial_grid" / "trials" / "targeted_a1" / "model.safetensors").write_bytes(b"SHARD" * 100)

    mirror_rec = sync_run_checkpoints(local_dir, mirror_dir, direction="mirror")
    assert len(mirror_rec.copied_files) == 3
    assert "trial_grid/trials/targeted_a1/model.safetensors" in mirror_rec.skipped_heavy_files
    assert not (mirror_dir / "trial_grid" / "trials" / "targeted_a1" / "model.safetensors").exists()
    assert (mirror_dir / "trial_grid" / "trials" / "targeted_a1" / "trial_manifest.json").is_file()

    # Second mirror is idempotent (zero re-copies)
    mirror_again = sync_run_checkpoints(local_dir, mirror_dir, direction="mirror")
    assert mirror_again.copied_files == ()
    assert len(mirror_again.unchanged_files) == 3

    # Hydrate into fresh local directory (simulating Colab reconnect)
    fresh_local = tmp_path / "fresh_colab_local"
    hyd_rec = sync_run_checkpoints(fresh_local, mirror_dir, direction="hydrate")
    assert len(hyd_rec.copied_files) == 3
    assert (fresh_local / "dev" / "base.graded.jsonl").read_text(encoding="utf-8") == '{"ok":true}\n'

    # Refuses symlinked file in source
    secret = tmp_path / "secret.json"
    secret.write_text('{"secret":1}\n', encoding="utf-8")
    (local_dir / "link.json").symlink_to(secret)
    with pytest.raises(ValueError, match="symlink"):
        sync_run_checkpoints(local_dir, mirror_dir, direction="mirror")
    (local_dir / "link.json").unlink()

    # CLI sync-checkpoints roundtrip
    receipt_out = tmp_path / "sync_receipt.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "llm-loop-fix",
            "sync-checkpoints",
            "--local-dir",
            str(local_dir),
            "--mirror-dir",
            str(mirror_dir),
            "--direction",
            "mirror",
            "--receipt-out",
            str(receipt_out),
        ],
    )
    cli.main()
    cli_res = json.loads(capsys.readouterr().out)
    assert cli_res["record_type"] == "checkpoint_sync_receipt"
    assert receipt_out.is_file()

    # Refuses nested local/mirror directories
    with pytest.raises(ValueError, match="non-nested"):
        sync_run_checkpoints(local_dir, local_dir / "nested_mirror", direction="mirror")
    with pytest.raises(ValueError, match="non-nested"):
        sync_run_checkpoints(mirror_dir / "nested_local", mirror_dir, direction="hydrate")

    # Refuses symlinked intermediate destination parent directory
    real_outside = tmp_path / "outside_dir"
    real_outside.mkdir()
    sym_dest_root = tmp_path / "sym_dest_root"
    sym_dest_root.mkdir()
    (sym_dest_root / "dev").symlink_to(real_outside)
    with pytest.raises(ValueError, match="symlinked destination directory"):
        sync_run_checkpoints(local_dir, sym_dest_root, direction="mirror")

    # Hydrate preserves newer/larger local resumable .jsonl unless allow_jsonl_shrink=True
    (fresh_local / "dev" / "base.graded.jsonl").write_text(
        '{"ok":true}\n{"ok":true,"chunk":2}\n', encoding="utf-8"
    )
    hyd_protect = sync_run_checkpoints(fresh_local, mirror_dir, direction="hydrate")
    assert "dev/base.graded.jsonl" in hyd_protect.unchanged_files
    assert "chunk" in (fresh_local / "dev" / "base.graded.jsonl").read_text(encoding="utf-8")
    hyd_force = sync_run_checkpoints(
        fresh_local, mirror_dir, direction="hydrate", allow_jsonl_shrink=True
    )
    assert any(c["relative_path"] == "dev/base.graded.jsonl" for c in hyd_force.copied_files)
    assert (fresh_local / "dev" / "base.graded.jsonl").read_text(encoding="utf-8") == '{"ok":true}\n'

    # Oversized destination file is safely overwritten rather than failing size check
    tiny_src = tmp_path / "tiny_src"
    tiny_dst = tmp_path / "tiny_dst"
    tiny_src.mkdir()
    tiny_dst.mkdir()
    (tiny_src / "state.json").write_text('{"v":2}\n', encoding="utf-8")
    (tiny_dst / "state.json").write_bytes(b"X" * 4096)
    res_over = sync_run_checkpoints(tiny_src, tiny_dst, direction="mirror", max_file_bytes=2048)
    assert any(c["relative_path"] == "state.json" for c in res_over.copied_files)
    assert (tiny_dst / "state.json").read_text(encoding="utf-8") == '{"v":2}\n'


def test_sync_run_checkpoints_hydrate_validates_jsonl_extension_and_cli_override(
    tmp_path: Path, monkeypatch, capsys
):
    from llm_loop_fix.records import GenerationRecord, SampleKey, record_to_json

    def _make_record(
        *,
        experiment_id: str,
        candidate_id: str,
        profile_id: str,
        item_id: str,
        sample_index: int = 0,
    ) -> str:
        rec = GenerationRecord(
            experiment_id=experiment_id,
            candidate_id=candidate_id,
            profile_id=profile_id,
            key=SampleKey(item_id, sample_index, 0),
            prompt_tokens=3,
            generated_token_ids=(10, 11, 2),
            generated_text="4",
            finish_reason="stop",
            prompt_token_ids=(1, 2, 3),
        )
        return record_to_json(rec)

    mirror_dir = tmp_path / "mirror"
    local_dir = tmp_path / "local"
    (mirror_dir / "dev").mkdir(parents=True)
    (local_dir / "dev").mkdir(parents=True)

    run_a = "a" * 64
    run_b = "b" * 64
    prof_a = "p" * 64
    r1 = _make_record(experiment_id=run_a, candidate_id="base", profile_id=prof_a, item_id="item-0")
    r2 = _make_record(experiment_id=run_a, candidate_id="base", profile_id=prof_a, item_id="item-1")
    mirror_jsonl = mirror_dir / "dev" / "base.jsonl"
    local_jsonl = local_dir / "dev" / "base.jsonl"
    mirror_jsonl.write_text(r1 + "\n", encoding="utf-8")

    # 1. Valid strict prefix-extension with identical run/candidate/profile & unique SampleKey is preserved
    local_jsonl.write_text(r1 + "\n" + r2 + "\n", encoding="utf-8")
    rec_keep = sync_run_checkpoints(local_dir, mirror_dir, direction="hydrate")
    assert "dev/base.jsonl" in rec_keep.unchanged_files
    assert local_jsonl.read_text(encoding="utf-8") == r1 + "\n" + r2 + "\n"

    # 2. Larger local .jsonl with a malformed/truncated tail is overwritten by the valid mirror copy
    local_jsonl.write_text(r1 + '\n{"record_type":"generation","broken', encoding="utf-8")
    rec_tail = sync_run_checkpoints(local_dir, mirror_dir, direction="hydrate")
    assert any(c["relative_path"] == "dev/base.jsonl" for c in rec_tail.copied_files)
    assert local_jsonl.read_text(encoding="utf-8") == r1 + "\n"

    # 3. Larger local .jsonl from a DIFFERENT run is overwritten by the valid mirror copy
    other_r1 = _make_record(experiment_id=run_b, candidate_id="base", profile_id=prof_a, item_id="item-0")
    other_r2 = _make_record(experiment_id=run_b, candidate_id="base", profile_id=prof_a, item_id="item-1")
    local_jsonl.write_text(other_r1 + "\n" + other_r2 + "\n", encoding="utf-8")
    rec_other_run = sync_run_checkpoints(local_dir, mirror_dir, direction="hydrate")
    assert any(c["relative_path"] == "dev/base.jsonl" for c in rec_other_run.copied_files)
    assert local_jsonl.read_text(encoding="utf-8") == r1 + "\n"

    # 4. Same prefix + appended record from a DIFFERENT candidate is overwritten by the valid mirror copy
    wrong_cand = _make_record(
        experiment_id=run_a, candidate_id="targeted_a1", profile_id=prof_a, item_id="item-1"
    )
    local_jsonl.write_text(r1 + "\n" + wrong_cand + "\n", encoding="utf-8")
    rec_wrong_cand = sync_run_checkpoints(local_dir, mirror_dir, direction="hydrate")
    assert any(c["relative_path"] == "dev/base.jsonl" for c in rec_wrong_cand.copied_files)
    assert local_jsonl.read_text(encoding="utf-8") == r1 + "\n"

    # 5. Same prefix + duplicate SampleKey is overwritten by the valid mirror copy
    local_jsonl.write_text(r1 + "\n" + r1 + "\n", encoding="utf-8")
    rec_dup = sync_run_checkpoints(local_dir, mirror_dir, direction="hydrate")
    assert any(c["relative_path"] == "dev/base.jsonl" for c in rec_dup.copied_files)
    assert local_jsonl.read_text(encoding="utf-8") == r1 + "\n"

    # 5b. Same prefix + syntactically valid JSON row with schema-invalid nested quality/health is overwritten
    bad_quality = json.loads(r2)
    bad_quality["quality"] = []
    local_jsonl.write_text(r1 + "\n" + json.dumps(bad_quality) + "\n", encoding="utf-8")
    rec_bad_quality = sync_run_checkpoints(local_dir, mirror_dir, direction="hydrate")
    assert any(c["relative_path"] == "dev/base.jsonl" for c in rec_bad_quality.copied_files)
    assert local_jsonl.read_text(encoding="utf-8") == r1 + "\n"

    bad_health = json.loads(r2)
    bad_health["health"] = []
    local_jsonl.write_text(r1 + "\n" + json.dumps(bad_health) + "\n", encoding="utf-8")
    rec_bad_health = sync_run_checkpoints(local_dir, mirror_dir, direction="hydrate")
    assert any(c["relative_path"] == "dev/base.jsonl" for c in rec_bad_health.copied_files)
    assert local_jsonl.read_text(encoding="utf-8") == r1 + "\n"

    # 6. Reachable CLI --allow-jsonl-shrink override forces overwrite even of a valid extension
    local_jsonl.write_text(r1 + "\n" + r2 + "\n", encoding="utf-8")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "llm-loop-fix",
            "sync-checkpoints",
            "--local-dir",
            str(local_dir),
            "--mirror-dir",
            str(mirror_dir),
            "--direction",
            "hydrate",
            "--allow-jsonl-shrink",
        ],
    )
    cli.main()
    cli_out = json.loads(capsys.readouterr().out)
    assert any(c["relative_path"] == "dev/base.jsonl" for c in cli_out["copied_files"])
    assert local_jsonl.read_text(encoding="utf-8") == r1 + "\n"


def test_load_local_transformers_model_v5_dtype_and_vlm_fallback(tmp_path: Path, monkeypatch):
    import transformers
    from llm_loop_fix.runner import load_local_transformers_model

    calls: list[tuple[str, dict]] = []

    class _DummyModel:
        def __init__(self) -> None:
            self.moved_to = None
            self.eval_called = False

        def to(self, device: str):
            self.moved_to = device
            return self

        def eval(self):
            self.eval_called = True
            return self

    dummy = _DummyModel()

    def _fail_causal(path: str, **kwargs):
        calls.append(("causal", dict(kwargs)))
        raise ValueError("Unrecognized configuration class Qwen3_5Config")

    def _ok_vlm(path: str, **kwargs):
        calls.append(("vlm", dict(kwargs)))
        return dummy

    monkeypatch.setattr(transformers.AutoModelForCausalLM, "from_pretrained", staticmethod(_fail_causal))
    monkeypatch.setattr(transformers.AutoModelForImageTextToText, "from_pretrained", staticmethod(_ok_vlm))
    loaded = load_local_transformers_model(tmp_path, torch_dtype="auto", device="cpu")
    assert loaded is dummy
    assert dummy.moved_to == "cpu"
    assert dummy.eval_called is True
    assert [name for name, _ in calls] == ["causal", "vlm"]
    assert all("dtype" in kw and "torch_dtype" not in kw for _, kw in calls)


def test_transformers_backend_profile_isolation_and_resumable_generation(tmp_path: Path):
    raw_train = _write_fake_gsm8k_train(tmp_path / "train.jsonl", count=30)
    splits_dir = tmp_path / "splits"
    splits_rec = prepare_gsm8k_train_splits(
        raw_train,
        splits_dir,
        render_prompt_fn=_dummy_renderer,
        diagnostic_count=4,
        development_count=4,
        confirmation_count=16,
        samples_per_item=1,
        backend="transformers",
        backend_version="5.0.0-test",
        dtype="float32",
        max_new_tokens=32,
        max_model_len=128,
        eos_token_ids=(2,),
    )
    dev_art = splits_rec.artifacts["development"]
    dev_run = EvaluationRunIdentity.from_json(
        Path(dev_art.run_path).read_text(encoding="utf-8"),
        expected_sha256=dev_art.run_sha256,
        max_bytes=64 * 1048576,
    )
    raw_ctx = json.loads(Path(dev_art.prompts_path).read_text(encoding="utf-8"))
    contexts = {k: (tuple(v[0]), bool(v[1])) for k, v in raw_ctx.items()}

    # Transformers profile cannot call vllm_sampling_kwargs
    with pytest.raises(ValueError, match="native backend/version"):
        dev_run.profile.vllm_sampling_kwargs(backend_version="5.0.0-test")

    # Strict source_reproduction profile cannot use transformers_sampling_kwargs or record_transformers_generations
    src_profile = EvaluationProfile(
        track="source_reproduction",
        task="gsm8k",
        model_repo="Qwen/Qwen3.5-0.8B",
        model_revision="2fc06364715b967f1860aea9cf38778875588b17",
        tokenizer_repo="Qwen/Qwen3.5-0.8B",
        tokenizer_revision="2fc06364715b967f1860aea9cf38778875588b17",
        chat_template_sha256="a" * 64,
        backend="transformers",
        backend_version="5.0.0-test",
        grader="math-verify",
        grader_version="0.9.0",
        dependency_lock_sha256="b" * 64,
        eos_token_ids=(248046,),
        samples_per_item=2,
    )
    with pytest.raises(ValueError, match="source_reproduction"):
        src_profile.transformers_sampling_kwargs(backend_version="5.0.0-test")
    first_item = dev_run.dataset.items[0]
    dummy_out = _BoundVllmOutput(
        request_id="req-0",
        prompt_token_ids=contexts[first_item.item_id][0],
        outputs=(_BoundTransformersCompletion(0, (10, 248046), "ok", "stop", 248046),),
        finished=True,
    )
    with pytest.raises(ValueError, match="source_reproduction"):
        record_transformers_generations(
            first_item,
            dummy_out,
            src_profile,
            experiment_id="e" * 64,
            candidate_id="base",
            expected_request_id="req-0",
            expected_prompt_token_ids=contexts[first_item.item_id][0],
            thinking_open_from_prompt=True,
            backend_version="5.0.0-test",
        )

    # Resumable generation under backend="transformers" (fail on chunk 2, then resume)
    out_jsonl = tmp_path / "dev_base.jsonl"
    telem_json = tmp_path / "dev_base.telemetry.json"
    calls = {"n": 0}

    def flaky_batch(requests, sampling_kwargs):
        assert sampling_kwargs["max_new_tokens"] == 32
        calls["n"] += 1
        if calls["n"] == 2:
            raise RuntimeError("simulated interrupt")
        return tuple(
            _BoundVllmOutput(
                request_id=req_id,
                prompt_token_ids=p_ids,
                outputs=(
                    _BoundTransformersCompletion(
                        index=0,
                        token_ids=(10, 11, 2),
                        text="</think>\\boxed{5}",
                        finish_reason="stop",
                        stop_reason=2,
                    ),
                ),
                finished=True,
            )
            for _, req_id, p_ids in requests
        )

    with pytest.raises(RuntimeError, match="simulated interrupt"):
        run_resumable_generation(
            dev_run,
            candidate_id="base",
            expected_prompt_contexts=contexts,
            output_jsonl_path=out_jsonl,
            backend_version="5.0.0-test",
            telemetry_path=telem_json,
            chunk_size=2,
            device="cpu",
            generate_batch_fn=flaky_batch,
        )

    summary = run_resumable_generation(
        dev_run,
        candidate_id="base",
        expected_prompt_contexts=contexts,
        output_jsonl_path=out_jsonl,
        backend_version="5.0.0-test",
        telemetry_path=telem_json,
        chunk_size=2,
        device="cpu",
        generate_batch_fn=flaky_batch,
    )
    assert summary.resumed_items == 2
    assert summary.newly_generated_items == 2
    assert summary.total_records == 4


def test_tiny_qwen2_pure_cpu_end_to_end_pipeline(tmp_path: Path):
    """Offline tiny-model CPU wiring verification from prepare through generate, localize, select, prune, and sync.

    NOTE: Uses a tiny random 2-layer Qwen2 model solely to verify end-to-end
    wiring on pure CPU with zero network downloads and zero GPU; this is NOT an
    empirical repair claim.
    """
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    pytest.importorskip("safetensors")
    pytest.importorskip("tokenizers")

    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import AutoModelForCausalLM, PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM

    from llm_loop_fix.replay import audit_safetensors
    from llm_loop_fix.verify import build_trial_candidate_grid, measure_recorded_clean_perplexity

    # 1. Synthesize a tiny local Qwen2 safetensors checkpoint + fast tokenizer on disk
    ckpt_dir = tmp_path / "tiny_qwen2"
    vocab = {"<pad>": 0, "<bos>": 1, "<eos>": 2, "<unk>": 3}
    for i in range(4, 64):
        vocab[f"tok{i}"] = i
    tok_backend = Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>"))
    tok_backend.pre_tokenizer = Whitespace()
    fast_tok = PreTrainedTokenizerFast(
        tokenizer_object=tok_backend,
        bos_token="<bos>",
        eos_token="<eos>",
        pad_token="<pad>",
        unk_token="<unk>",
    )
    fast_tok.save_pretrained(str(ckpt_dir))

    cfg = Qwen2Config(
        vocab_size=64,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        max_position_embeddings=128,
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=0,
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(7)
        tiny_model = Qwen2ForCausalLM(cfg).to(dtype=torch.float32).eval()
        # Separate loop vs clean token embeddings and give MLP down_proj positive alignment
        with torch.no_grad():
            tiny_model.model.embed_tokens.weight[10:13].fill_(1.0)
            tiny_model.model.embed_tokens.weight[14:19].fill_(-1.0)
            for layer in tiny_model.model.layers:
                layer.mlp.gate_proj.weight.fill_(0.25)
                layer.mlp.up_proj.weight.fill_(0.25)
                layer.mlp.down_proj.weight.normal_(mean=0.0, std=0.6)
                layer.mlp.down_proj.weight += 0.15
                layer.mlp.down_proj.weight[:, :8] += 0.35
    tiny_model.save_pretrained(str(ckpt_dir), safe_serialization=True)
    before_base_audit = audit_safetensors(ckpt_dir / "model.safetensors")

    # 2. Export local MIT GSM8K train fixture, freeze disjoint splits + clean corpus under backend='transformers'
    raw_train = _write_fake_gsm8k_train(tmp_path / "raw_train.jsonl", count=40)
    exported_train = tmp_path / "gsm8k_train.jsonl"
    export_rec = tmp_path / "gsm8k_train.export_receipt.json"
    export_mit_gsm8k_jsonl(
        exported_train,
        split="train",
        local_source=raw_train,
        expected_row_count=40,
        receipt_path=export_rec,
    )

    tf_ver = str(transformers.__version__)
    splits_dir = tmp_path / "splits"
    splits_rec = prepare_gsm8k_train_splits(
        exported_train,
        splits_dir,
        render_prompt_fn=_dummy_renderer,
        diagnostic_count=4,
        development_count=4,
        confirmation_count=16,
        samples_per_item=1,
        seed=0,
        backend="transformers",
        backend_version=tf_ver,
        dtype="float32",
        max_new_tokens=12,
        max_model_len=128,
        eos_token_ids=(2,),
    )
    clean_dir = tmp_path / "clean"
    clean_rec = prepare_clean_corpus(
        clean_dir,
        use_builtin_mit_corpus=True,
        render_prompt_fn=_dummy_renderer,
        item_count=4,
        samples_per_item=1,
        backend="transformers",
        backend_version=tf_ver,
        dtype="float32",
        max_new_tokens=12,
        max_model_len=128,
        eos_token_ids=(2,),
        quarantined_run_manifests=(
            splits_dir / "diagnostic" / "run.json",
            splits_dir / "development" / "run.json",
            splits_dir / "confirmation" / "run.json",
        ),
    )

    devc = tmp_path / "devcontainer.json"
    devc.write_text(json.dumps({"image": "nvcr.io/nvidia/vllm@sha256:" + "a" * 64}), encoding="utf-8")
    budget_json = tmp_path / "wp07_budget_contract.json"
    write_wp07_budget_contract(
        train_splits_receipt_path=splits_dir / "splits_receipt.json",
        clean_corpus_receipt_path=clean_dir / "clean_corpus_receipt.json",
        export_receipt_path=export_rec,
        output_path=budget_json,
        alphas=(0.5,),
        top_k_matrices=1,
        top_k_columns=4,
        include_norm_matched_controls=True,
        devcontainer_json=devc,
    )

    # 3. Run REAL pure-CPU HuggingFace transformers generation on development baseline
    dev_art = splits_rec.artifacts["development"]
    dev_run = EvaluationRunIdentity.from_json(
        Path(dev_art.run_path).read_text(encoding="utf-8"),
        expected_sha256=dev_art.run_sha256,
        max_bytes=64 * 1048576,
    )
    dev_ctx = {
        k: (tuple(v[0]), bool(v[1]))
        for k, v in json.loads(Path(dev_art.prompts_path).read_text(encoding="utf-8")).items()
    }
    dev_out_dir = tmp_path / "dev"
    base_gen_summary = run_resumable_generation(
        dev_run,
        candidate_id="base",
        expected_prompt_contexts=dev_ctx,
        output_jsonl_path=dev_out_dir / "base.jsonl",
        backend_version=tf_ver,
        telemetry_path=dev_out_dir / "base.telemetry.json",
        chunk_size=2,
        model_path=ckpt_dir,
        device="cpu",
    )
    assert base_gen_summary.total_records == 4

    # 4. Run REAL pure-CPU clean perplexity on baseline
    clean_art = clean_rec.artifact
    clean_run = EvaluationRunIdentity.from_json(
        Path(clean_art.run_path).read_text(encoding="utf-8"),
        expected_sha256=clean_art.run_sha256,
        max_bytes=64 * 1048576,
    )
    clean_ctx = {
        k: (tuple(v[0]), bool(v[1]))
        for k, v in json.loads(Path(clean_art.prompts_path).read_text(encoding="utf-8")).items()
    }
    ppl_dir = tmp_path / "perplexity"
    ppl_dir.mkdir()
    base_ppl = measure_recorded_clean_perplexity(tiny_model, clean_run, clean_ctx)
    assert base_ppl.clean_perplexity > 0.0
    (ppl_dir / "base.perplexity.json").write_text(base_ppl.to_json() + "\n", encoding="utf-8")

    # 5. Materialize real targeted + norm-matched control trial checkpoints on CPU
    diag_art = splits_rec.artifacts["diagnostic"]
    diag_run = EvaluationRunIdentity.from_json(
        Path(diag_art.run_path).read_text(encoding="utf-8"),
        expected_sha256=diag_art.run_sha256,
        max_bytes=64 * 1048576,
    )
    diag_ctx = {
        k: (tuple(v[0]), bool(v[1]))
        for k, v in json.loads(Path(diag_art.prompts_path).read_text(encoding="utf-8")).items()
    }
    # Construct diagnostic records with real tandem loops (tokens within tiny vocab [0..63])
    rep_spec = RepetitionSpec(min_period=3, max_period=8, min_repeats=3, max_tokens=64)
    diag_records: list[GenerationRecord] = []
    for idx, item in enumerate(diag_run.dataset.items):
        p_ids, open_t = diag_ctx[item.item_id]
        is_loop = idx < 2
        gen_ids = (10, 11, 12) * 4 if is_loop else (14, 15, 16, 17, 18, 2)
        base_rec = GenerationRecord(
            experiment_id=diag_run.sha256,
            candidate_id="base",
            profile_id=diag_run.profile.sha256,
            key=SampleKey(item.item_id, 0, diag_run.profile.sampling_seed),
            prompt_tokens=len(p_ids),
            generated_token_ids=gen_ids,
            generated_text="loop" if is_loop else "</think>\\boxed{1}",
            finish_reason="length" if is_loop else "stop",
            thinking_open_from_prompt=open_t,
            prompt_token_ids=p_ids,
            backend_finish_reason="length" if is_loop else "stop",
            backend_stop_reason=None if is_loop else 2,
        )
        health = observe_generation_health(
            base_rec,
            thinking_required=diag_run.profile.thinking,
            repetition_spec=rep_spec,
            profile=diag_run.profile,
        )
        diag_records.append(replace(base_rec, health=health))

    trial_grid_dir = tmp_path / "trial_grid"
    trial_receipt = build_trial_candidate_grid(
        tiny_model,
        base_checkpoint_dir=ckpt_dir,
        diagnostic_run=diag_run,
        diagnostic_records=tuple(diag_records),
        candidate_id="base",
        expected_prompt_contexts=diag_ctx,
        output_dir=trial_grid_dir,
        alphas=(0.5,),
        top_k_matrices=1,
        top_k_columns=4,
        include_norm_matched_controls=True,
        control_seed=0,
        repetition_spec=rep_spec,
        dev_generations_dir=str(dev_out_dir),
    )
    assert trial_receipt["outcome"] == "materialized"
    assert len(trial_receipt["candidates"]) == 3

    # 6. Evaluate each materialized trial checkpoint on CPU (real generation + perplexity) and attach deterministic grades
    def _attach_grade(raw_jsonl: Path, graded_jsonl: Path, summary_json: Path, *, ok: bool) -> None:
        from llm_loop_fix.records import load_generation_records_jsonl

        recs = load_generation_records_jsonl(raw_jsonl)
        out_lines = []
        for r in recs:
            h = observe_generation_health(r, thinking_required=dev_run.profile.thinking, profile=dev_run.profile)
            q = QualityObservation(
                extractor_id="source-boxed-v1",
                grader_id="math-verify-0.9.0",
                extracted_answer="1" if ok else "999",
                usability="usable",
                correctness=ok,
                grader_status="graded",
            )
            out_lines.append(record_to_json(replace(r, health=h, quality=q)))
        graded_jsonl.write_text("\n".join(out_lines) + "\n", encoding="utf-8")
        summary_json.write_text(json.dumps({"graded": len(recs), "correct": len(recs) if ok else 0}), encoding="utf-8")

    _attach_grade(dev_out_dir / "base.jsonl", dev_out_dir / "base.graded.jsonl", dev_out_dir / "base.graded.summary.json", ok=False)

    pruned_receipts: list[Path] = []
    for cand in trial_receipt["candidates"]:
        cid = cand["candidate_id"]
        ckpt_trial = trial_grid_dir / "trials" / cid
        run_resumable_generation(
            dev_run,
            candidate_id=cid,
            expected_prompt_contexts=dev_ctx,
            output_jsonl_path=dev_out_dir / f"{cid}.jsonl",
            backend_version=tf_ver,
            telemetry_path=dev_out_dir / f"{cid}.telemetry.json",
            chunk_size=2,
            model_path=ckpt_trial,
            device="cpu",
        )
        _attach_grade(
            dev_out_dir / f"{cid}.jsonl",
            dev_out_dir / f"{cid}.graded.jsonl",
            dev_out_dir / f"{cid}.graded.summary.json",
            ok=(cand["arm"] == "targeted"),
        )
        trial_model = AutoModelForCausalLM.from_pretrained(str(ckpt_trial), local_files_only=True, trust_remote_code=False).eval()
        trial_ppl = measure_recorded_clean_perplexity(trial_model, clean_run, clean_ctx)
        (ppl_dir / f"{cid}.perplexity.json").write_text(trial_ppl.to_json() + "\n", encoding="utf-8")

        if cand["arm"] != "targeted":
            prune_trial_checkpoint(
                ckpt_trial,
                required_evidence_paths=(
                    dev_out_dir / f"{cid}.jsonl",
                    dev_out_dir / f"{cid}.telemetry.json",
                    dev_out_dir / f"{cid}.graded.jsonl",
                    dev_out_dir / f"{cid}.graded.summary.json",
                    ppl_dir / f"{cid}.perplexity.json",
                ),
            )
            assert not (ckpt_trial / "model.safetensors").exists()
            assert (ckpt_trial / "trial_manifest.json").is_file()
            pruned_receipts.append(ckpt_trial / "pruned_receipt.json")

    # 7. Run WP07 selection, causal-control report, consolidated summary, and Google Drive mirror/hydrate
    trial_rec_path = trial_grid_dir / "trial_candidates_receipt.json"
    dev_specs = assemble_development_candidates(
        trial_receipt_path=trial_rec_path,
        dev_generations_dir=dev_out_dir,
        output_json_path=dev_out_dir / "development_candidates.json",
        perplexity_dir=ppl_dir,
        require_clean_perplexity=True,
        expected_clean_run_sha256=clean_art.run_sha256,
    )
    assert len(dev_specs) == 1

    from llm_loop_fix.records import load_generation_records_jsonl
    from llm_loop_fix.selection import CandidateSelectionSpec

    base_dev_recs = load_generation_records_jsonl(dev_out_dir / "base.graded.jsonl")
    sel_specs = tuple(
        (
            CandidateSelectionSpec(
                candidate_id=s["candidate_id"],
                alpha=float(s["alpha"]),
                proposal_sha256=s["proposal_sha256"],
                stored_delta_frobenius_norm=float(s["stored_delta_frobenius_norm"]),
                clean_perplexity=float(s["clean_perplexity"]),
            ),
            load_generation_records_jsonl(s["generations_path"]),
        )
        for s in dev_specs
    )
    sel_art = select_development_candidate(
        dev_run,
        base_dev_recs,
        baseline_candidate_id="base",
        candidates=sel_specs,
        policy=DevelopmentSelectionPolicy(
            require_clean_perplexity=True,
            max_clean_perplexity_ratio=10.0,
            allow_unavailable_tail_health=True,
        ),
        expected_prompt_contexts=dev_ctx,
        baseline_clean_perplexity=base_ppl.clean_perplexity,
    )
    sel_json = tmp_path / "selection_artifact.json"
    sel_json.write_text(sel_art.to_json() + "\n", encoding="utf-8")

    causal_json = tmp_path / "causal_controls_report.json"
    causal_md = tmp_path / "causal_controls_report.md"
    causal_rep = compare_causal_controls(
        dev_run_manifest_path=dev_art.run_path,
        expected_dev_run_sha256=dev_art.run_sha256,
        baseline_generations_path=dev_out_dir / "base.graded.jsonl",
        baseline_candidate_id="base",
        trial_receipt_path=trial_rec_path,
        dev_generations_dir=dev_out_dir,
        output_json_path=causal_json,
        output_md_path=causal_md,
        expected_prompt_contexts_path=dev_art.prompts_path,
        expected_prompt_contexts_sha256=dev_art.prompts_sha256,
        perplexity_dir=ppl_dir,
        baseline_perplexity_path=ppl_dir / "base.perplexity.json",
        expected_clean_run_sha256=clean_art.run_sha256,
        selection_artifact_path=sel_json,
    )
    assert causal_rep["overall_verdict"] == "targeted_outperforms_controls"
    assert causal_md.is_file()

    sum_json = tmp_path / "wp07_discovery_summary.json"
    sum_md = tmp_path / "wp07_discovery_summary.md"
    summary = summarize_wp07_discovery(
        budget_contract_path=budget_json,
        trial_receipt_path=trial_rec_path,
        output_json_path=sum_json,
        output_md_path=sum_md,
        causal_report_path=causal_json,
        selection_artifact_path=sel_json,
        telemetry_paths=(dev_out_dir / "base.telemetry.json",),
        pruned_receipt_paths=pruned_receipts,
    )
    assert summary["repair_acceptance_validated"] is False
    assert summary["ngc_image"] is not None
    assert sum_md.is_file()
    assert summary["ngc_image"] in sum_md.read_text(encoding="utf-8")

    # Immutable base checkpoint remained completely untouched
    assert audit_safetensors(ckpt_dir / "model.safetensors")["file_sha256"] == before_base_audit["file_sha256"]

    # Google Drive mirror skips remaining targeted .safetensors shard and copies all compact receipts
    drive_mirror = tmp_path / "drive_mirror"
    sync_rec = sync_run_checkpoints(tmp_path / "trial_grid", drive_mirror, direction="mirror")
    assert any(p.endswith(".safetensors") for p in sync_rec.skipped_heavy_files)
    assert len(sync_rec.copied_files) >= 4


def test_qwen35_conditional_generation_bf16_trial_materialization_and_drive_reconnect_resume(
    tmp_path: Path,
):
    """Verify Qwen3_5ForCausalLM->Qwen3_5ForConditionalGeneration shard mapping, BF16 PPL, and Drive reconnect recovery."""
    import torch
    from transformers import (
        Qwen3_5Config,
        Qwen3_5ForConditionalGeneration,
        Qwen3_5TextConfig,
        Qwen3_5VisionConfig,
    )

    from llm_loop_fix.manifest import audit_safetensors
    from llm_loop_fix.records import (
        DatasetManifest,
        EvaluationItem,
        EvaluationProfile,
        EvaluationRunIdentity,
        GenerationRecord,
        SampleKey,
    )
    from llm_loop_fix.runner import load_local_transformers_model
    from llm_loop_fix.verify import build_trial_candidate_grid, measure_recorded_clean_perplexity

    torch.manual_seed(0)
    text_cfg = Qwen3_5TextConfig(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        linear_conv_kernel_dim=4,
        layer_types=["linear_attention", "full_attention"],
    )
    vision_cfg = Qwen3_5VisionConfig(
        depth=1,
        hidden_size=32,
        intermediate_size=64,
        num_heads=4,
        out_hidden_size=32,
    )
    vlm_model = (
        Qwen3_5ForConditionalGeneration(Qwen3_5Config(text_config=text_cfg, vision_config=vision_cfg))
        .to(torch.bfloat16)
        .eval()
    )
    base_dir = tmp_path / "qwen35_base"
    vlm_model.save_pretrained(base_dir, safe_serialization=True)
    before_audit = audit_safetensors(base_dir / "model.safetensors")
    assert "model.language_model.layers.0.mlp.down_proj.weight" in before_audit["tensors"]

    # Reload via production loader (loads Qwen3_5ForCausalLM with model.layers.* runtime names!)
    reloaded = load_local_transformers_model(base_dir, torch_dtype="auto", device="cpu")
    assert reloaded.config.model_type == "qwen3_5_text"

    profile = EvaluationProfile(
        track="validated_repair",
        task="gsm8k",
        model_repo="local/tiny-qwen35",
        model_revision="1" * 40,
        tokenizer_repo="local/tiny-qwen35",
        tokenizer_revision="1" * 40,
        chat_template_sha256="2" * 64,
        thinking=False,
        add_generation_prompt=True,
        dtype="bfloat16",
        backend="transformers",
        backend_version="5.22.1",
        grader="math-verify",
        grader_version="0.9.0",
        dependency_lock_sha256="b" * 64,
        temperature=0.6,
        top_p=0.95,
        top_k=20,
        presence_penalty=0.0,
        max_new_tokens=64,
        max_model_len=128,
        samples_per_item=1,
        engine_seed=0,
        sampling_seed=0,
        eos_token_ids=(2,),
        stop_sequences=(),
        prompt_template="raw",
        extraction_version="raw",
    )
    diag_items = (
        EvaluationItem(
            item_id="diag-0",
            source="toy:diag",
            source_revision="1" * 40,
            role="diagnostic",
            prompt="What is 1 + 1?",
            reference_answer="2",
            evaluator_id="math-verify",
        ),
        EvaluationItem(
            item_id="diag-1",
            source="toy:diag",
            source_revision="1" * 40,
            role="diagnostic",
            prompt="What is 2 + 2?",
            reference_answer="4",
            evaluator_id="math-verify",
        ),
    )
    diag_run = EvaluationRunIdentity(DatasetManifest(diag_items), profile, "4" * 40)
    prompt_contexts = {
        "diag-0": ((5, 6, 7, 8), False),
        "diag-1": ((9, 10, 11, 12), False),
    }
    diag_records = (
        # Literal periodic repetition on diag-0 (period 3 repeated 4 times)
        GenerationRecord(
            experiment_id=diag_run.sha256,
            candidate_id="base",
            profile_id=profile.sha256,
            key=SampleKey("diag-0", 0, 0),
            prompt_tokens=4,
            generated_token_ids=(20, 21, 22, 30, 31, 32, 30, 31, 32, 30, 31, 32, 30, 31, 32),
            generated_text="loop",
            finish_reason="length",
            thinking_open_from_prompt=False,
            prompt_token_ids=(5, 6, 7, 8),
        ),
        # Clean non-repetitive trajectory on diag-1
        GenerationRecord(
            experiment_id=diag_run.sha256,
            candidate_id="base",
            profile_id=profile.sha256,
            key=SampleKey("diag-1", 0, 0),
            prompt_tokens=4,
            generated_token_ids=(40, 41, 42, 43, 44, 45, 46, 2),
            generated_text="clean",
            finish_reason="stop",
            thinking_open_from_prompt=False,
            prompt_token_ids=(9, 10, 11, 12),
        ),
    )

    trial_grid = tmp_path / "trial_grid"
    receipt = build_trial_candidate_grid(
        reloaded,
        base_checkpoint_dir=base_dir,
        diagnostic_run=diag_run,
        diagnostic_records=diag_records,
        output_dir=trial_grid,
        candidate_id="base",
        expected_prompt_contexts=prompt_contexts,
        alphas=(1.0,),
        top_k_matrices=1,
        top_k_columns=4,
        min_positive_columns=1,
        include_norm_matched_controls=True,
        control_seed=0,
    )
    assert receipt["outcome"] == "materialized"
    assert len(receipt["candidates"]) == 3

    # Verify runtime model.layers.* mapped cleanly to checkpoint model.language_model.layers.*
    targeted_dir = trial_grid / "trials" / "targeted_a1"
    targeted_manifest = json.loads((targeted_dir / "trial_manifest.json").read_text(encoding="utf-8"))
    edited_entry = targeted_manifest["edited_tensors"][0]
    assert edited_entry["runtime_name"].startswith("model.layers.")
    assert edited_entry["checkpoint_name"].startswith("model.language_model.layers.")
    assert edited_entry["dtype"] == "BF16"

    # Base checkpoint remained byte-for-byte untouched
    assert audit_safetensors(base_dir / "model.safetensors")["file_sha256"] == before_audit["file_sha256"]

    # Clean perplexity measurement works on the reloaded BF16 trial checkpoint
    clean_items = (
        EvaluationItem(
            item_id="clean-0",
            source="toy:clean",
            source_revision="1" * 40,
            role="clean_reference",
            prompt="hello world",
            reference_answer=None,
            evaluator_id="none",
        ),
    )
    clean_run = EvaluationRunIdentity(DatasetManifest(clean_items), profile, "4" * 40)
    trial_model = load_local_transformers_model(targeted_dir, torch_dtype="auto", device="cpu")
    ppl_rec = measure_recorded_clean_perplexity(
        trial_model,
        clean_run,
        {"clean-0": ((5, 6, 7, 8, 9, 10), False)},
        model_label="targeted_a1",
    )
    assert ppl_rec.clean_perplexity >= 1.0

    # Simulate Colab disconnect: mirror metadata to Drive (no .safetensors), hydrate to fresh local SSD
    drive_mirror = tmp_path / "drive_mirror"
    sync_run_checkpoints(trial_grid, drive_mirror, direction="mirror")
    fresh_trial_grid = tmp_path / "fresh_colab_trial_grid"
    sync_run_checkpoints(fresh_trial_grid, drive_mirror, direction="hydrate")
    fresh_targeted = fresh_trial_grid / "trials" / "targeted_a1"
    assert (fresh_targeted / "trial_manifest.json").is_file()
    assert not list(fresh_targeted.glob("*.safetensors"))

    # Default rematerialize_missing_shards=False still refuses overwrite
    with pytest.raises(FileExistsError):
        build_trial_candidate_grid(
            reloaded,
            base_checkpoint_dir=base_dir,
            diagnostic_run=diag_run,
            diagnostic_records=diag_records,
            output_dir=fresh_trial_grid,
            candidate_id="base",
            expected_prompt_contexts=prompt_contexts,
            alphas=(1.0,),
            top_k_matrices=1,
            top_k_columns=4,
            min_positive_columns=1,
            include_norm_matched_controls=True,
            control_seed=0,
        )

    # rematerialize_missing_shards=True restores bit-exact shards verified against hydrated trial_manifest.json
    rebuilt = build_trial_candidate_grid(
        reloaded,
        base_checkpoint_dir=base_dir,
        diagnostic_run=diag_run,
        diagnostic_records=diag_records,
        output_dir=fresh_trial_grid,
        candidate_id="base",
        expected_prompt_contexts=prompt_contexts,
        alphas=(1.0,),
        top_k_matrices=1,
        top_k_columns=4,
        min_positive_columns=1,
        include_norm_matched_controls=True,
        control_seed=0,
        rematerialize_missing_shards=True,
    )
    assert rebuilt["outcome"] == "materialized"
    rebuilt_shard_sha = audit_safetensors(fresh_targeted / "model.safetensors")["file_sha256"]
    orig_shard_sha = audit_safetensors(targeted_dir / "model.safetensors")["file_sha256"]
    assert rebuilt_shard_sha == orig_shard_sha

    from llm_loop_fix.probe import _probe_forward_kwargs

    fwd_kw = _probe_forward_kwargs(reloaded)
    assert fwd_kw.get("use_cache") is False
    assert fwd_kw.get("logits_to_keep") == 1
