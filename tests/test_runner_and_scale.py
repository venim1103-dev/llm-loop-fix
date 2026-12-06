"""Offline unit tests for 32K-token BatchLimits/streaming, NGC runner, admission check, and CLI."""

from dataclasses import dataclass, replace
import hashlib
import json
import struct
import sys
import warnings

import pytest

from llm_loop_fix.cli import main as cli_main
from llm_loop_fix.detector import diagnose_generation_batch
from llm_loop_fix.records import (
    BatchLimits,
    DatasetManifest,
    EvaluationItem,
    EvaluationProfile,
    EvaluationRunIdentity,
    GenerationRecord,
    SOURCE_CHAT_TEMPLATE_SHA256,
    SOURCE_GSM8K_REVISION,
    SOURCE_MODEL_REPO,
    SOURCE_MODEL_REVISION,
    SampleKey,
    SourceGsm8kProjection,
    load_generation_records_jsonl,
    record_to_json,
)
from llm_loop_fix.runner import (
    QWEN35_EXPECTED_EOS_TOKEN_IDS,
    QWEN35_EXPECTED_MTP_TENSOR_COUNT,
    admit_ngc_runtime,
    inspect_safetensors_checkpoint,
    run_resumable_generation,
)
from llm_loop_fix.verify import compare_recorded_generations


def _source_gsm8k_profile(*, backend_version: str = "0.20.1+7124b12a.nv26.5.50625635") -> EvaluationProfile:
    return EvaluationProfile(
        track="source_reproduction",
        task="gsm8k",
        model_repo=SOURCE_MODEL_REPO,
        model_revision=SOURCE_MODEL_REVISION,
        tokenizer_repo=SOURCE_MODEL_REPO,
        tokenizer_revision=SOURCE_MODEL_REVISION,
        chat_template_sha256=SOURCE_CHAT_TEMPLATE_SHA256,
        backend="vllm",
        backend_version=backend_version,
        grader="math-verify",
        grader_version="0.9.0",
        dependency_lock_sha256="b" * 64,
        eos_token_ids=QWEN35_EXPECTED_EOS_TOKEN_IDS,
        samples_per_item=2,
    )


def _diagnostic_32k_profile() -> EvaluationProfile:
    return EvaluationProfile(
        track="validated_repair",
        task="gsm8k",
        model_repo=SOURCE_MODEL_REPO,
        model_revision=SOURCE_MODEL_REVISION,
        tokenizer_repo=SOURCE_MODEL_REPO,
        tokenizer_revision=SOURCE_MODEL_REVISION,
        chat_template_sha256=SOURCE_CHAT_TEMPLATE_SHA256,
        backend="vllm",
        backend_version="0.20.1+7124b12a.nv26.5.50625635",
        grader="math-verify",
        grader_version="0.9.0",
        dependency_lock_sha256="b" * 64,
        eos_token_ids=QWEN35_EXPECTED_EOS_TOKEN_IDS,
        samples_per_item=2,
        max_new_tokens=32768,
        max_model_len=34816,
    )


def _write_fake_safetensors(path, tensor_specs: dict[str, tuple[str, list[int]]]) -> None:
    header = {}
    offset = 0
    for name, (dtype, shape) in tensor_specs.items():
        # Minimal 2-byte dummy payload per tensor so header JSON is structurally valid.
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + 2]}
        offset += 2
    encoded = json.dumps(header, sort_keys=True, separators=(",", ":")).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(encoded)) + encoded + (b"\x00" * offset))


@dataclass(frozen=True)
class _FakeCompletion:
    index: int
    text: str
    token_ids: tuple[int, ...]
    finish_reason: str
    stop_reason: int | str | None


@dataclass(frozen=True)
class _FakeRequestOutput:
    request_id: str
    prompt_token_ids: tuple[int, ...]
    outputs: tuple[_FakeCompletion, ...]
    finished: bool = True


def test_batch_limits_for_run_scales_beyond_fixture_caps():
    items = tuple(
        EvaluationItem(
            f"gsm8k-item-{index:02d}",
            "openai/gsm8k:main/test",
            SOURCE_GSM8K_REVISION,
            "benchmark",
            f"Compute {index} + {index}.",
            str(index * 2),
        )
        for index in range(20)
    )
    identity = EvaluationRunIdentity(DatasetManifest(items), _source_gsm8k_profile(), "c" * 40)
    limits = BatchLimits.for_run(identity)
    assert len(identity.expected_keys) == 40
    assert limits.max_samples == 40
    assert limits.max_total_tokens >= 40 * 34816
    assert limits.max_jsonl_bytes > 4194304
    assert limits.max_total_text_bytes > 1048576


def test_profile_limits_admit_32k_token_cohort_and_streaming_jsonl(tmp_path, monkeypatch, capsys):
    items = tuple(
        EvaluationItem(
            f"diag-{index:02d}",
            "openai/gsm8k:main/train",
            SOURCE_GSM8K_REVISION,
            "diagnostic",
            f"Solve problem {index}.",
            str(index),
        )
        for index in range(19)
    )
    profile = _diagnostic_32k_profile()
    identity = EvaluationRunIdentity(DatasetManifest(items), profile, "d" * 40)
    limits = BatchLimits.for_run(identity)

    cap_tokens = (100007,) * 32768
    short_tokens = (11, 12, 248046)
    prompt_ids = tuple(range(10, 20))
    prompt_contexts = {item.item_id: (prompt_ids, True) for item in items}

    records = []
    for index, item in enumerate(items):
        # 19 cap-hitting samples (622,592 tokens, >4 MiB JSONL) + 19 clean samples = 38 samples (>16).
        records.append(GenerationRecord(
            identity.sha256,
            "base",
            profile.sha256,
            SampleKey(item.item_id, 0, profile.sampling_seed),
            len(prompt_ids),
            cap_tokens,
            "loop " * 40,
            "length",
            thinking_open_from_prompt=True,
            prompt_token_ids=prompt_ids,
        ))
        records.append(GenerationRecord(
            identity.sha256,
            "base",
            profile.sha256,
            SampleKey(item.item_id, 1, profile.sampling_seed),
            len(prompt_ids),
            short_tokens,
            f"done</think>\\boxed{{{index}}}",
            "stop",
            thinking_open_from_prompt=True,
            prompt_token_ids=prompt_ids,
            backend_finish_reason="stop",
            backend_stop_reason=248046,
        ))

    jsonl_path = tmp_path / "generations_32k.jsonl"
    jsonl_path.write_text("\n".join(record_to_json(rec) for rec in records) + "\n", encoding="utf-8")
    # Exceeds the legacy 4-MiB strict JSONL ceiling (622,592 tokens serialized to JSON).
    assert jsonl_path.stat().st_size > 4_194_304

    # Strict defaults still fail closed on oversized JSONL files and batches.
    with pytest.raises(ValueError, match="byte budget"):
        load_generation_records_jsonl(jsonl_path)
    with pytest.raises(ValueError, match="aggregate token/text envelope"):
        identity.validate_generations(records, candidate_id="base", expected_prompt_contexts=prompt_contexts)
    with pytest.raises(ValueError, match="aggregate token/text envelope"):
        diagnose_generation_batch(identity, records, candidate_id="base", expected_prompt_contexts=prompt_contexts)

    # Profile-derived streaming envelope accepts the full 38-sample / 622K-token / >4 MiB cohort.
    loaded = load_generation_records_jsonl(jsonl_path, limits=limits)
    assert len(loaded) == 38
    diagnosis = diagnose_generation_batch(
        identity, loaded, candidate_id="base", expected_prompt_contexts=prompt_contexts, limits=limits,
    )
    assert diagnosis.cap_hits == 19
    assert len(diagnosis.sample_keys) == 38
    # Verify incremental SHA-256 matches canonical JSON list digest identically.
    expected_digest = hashlib.sha256(
        json.dumps(
            [json.loads(record_to_json(rec)) for rec in sorted(loaded, key=lambda r: r.key)],
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
        ).encode("ascii")
    ).hexdigest()
    assert diagnosis.evidence_sha256 == expected_digest

    # Verify CLI diagnose-records works with --envelope profile and refuses with strict default.
    run_path = tmp_path / "run.json"
    run_path.write_text(identity.to_json(max_bytes=limits.max_run_manifest_bytes), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", [
        "llm-loop-fix", "diagnose-records",
        "--run-manifest", str(run_path),
        "--expected-run-sha256", identity.sha256,
        "--candidate-id", "base",
        "--generations", str(jsonl_path),
        "--envelope", "profile",
    ])
    cli_main()
    payload = json.loads(capsys.readouterr().out)
    assert payload["diagnosis"]["cap_hits"] == 19
    assert payload["diagnosis"]["evidence_sha256"] == expected_digest


def test_streaming_jsonl_rejects_symlinks_and_malformed_lines(tmp_path):
    target = tmp_path / "real.jsonl"
    target.write_text("\n", encoding="utf-8")
    link = tmp_path / "link.jsonl"
    link.symlink_to(target)
    with pytest.raises(OSError):
        load_generation_records_jsonl(link)
    with pytest.raises(ValueError, match="nonempty"):
        load_generation_records_jsonl(target)


def test_run_identity_large_manifest_roundtrip():
    items = tuple(
        EvaluationItem(
            f"item-{index:04d}",
            "openai/gsm8k:main/test",
            SOURCE_GSM8K_REVISION,
            "benchmark",
            ("Question text " * 120) + str(index),
            str(index),
        )
        for index in range(700)
    )
    identity = EvaluationRunIdentity(DatasetManifest(items), _source_gsm8k_profile(), "e" * 40)
    with pytest.raises(ValueError, match="UTF-8 budget"):
        identity.to_json()
    limits = BatchLimits.for_run(identity)
    serialized = identity.to_json(max_bytes=limits.max_run_manifest_bytes)
    assert len(serialized.encode("utf-8")) > 1048576
    restored = EvaluationRunIdentity.from_json(
        serialized, expected_sha256=identity.sha256, max_bytes=limits.max_run_manifest_bytes,
    )
    assert restored.sha256 == identity.sha256


def test_compare_recorded_generations_gsm8k_projection_bridge_and_scale(tmp_path, monkeypatch, capsys):
    raw_items = tuple(
        EvaluationItem(
            f"gsm8k-main-test-{index:04d}",
            "openai/gsm8k:main/test",
            SOURCE_GSM8K_REVISION,
            "benchmark",
            f"What is {index} + 1?",
            f"Adding gives {index + 1}.\n#### {index + 1}",
        )
        for index in range(10)
    )
    projection = SourceGsm8kProjection(DatasetManifest(raw_items), expected_item_count=10)
    profile = _source_gsm8k_profile()
    identity = EvaluationRunIdentity(projection.projected_manifest, profile, "f" * 40)
    limits = BatchLimits.for_run(identity)
    prompt_ids = (1, 2, 3, 4)

    baseline = []
    candidate = []
    for item in identity.dataset.items:
        ans = int(item.reference_answer)
        for sample_idx in range(2):
            baseline.append(GenerationRecord(
                identity.sha256, "base", profile.sha256, SampleKey(item.item_id, sample_idx, 0),
                len(prompt_ids), (5, 248046),
                f"wrong</think>\\boxed{{{ans + 1}}}" if sample_idx == 0 else f"ok</think>\\boxed{{{ans}}}",
                "stop", thinking_open_from_prompt=True, prompt_token_ids=prompt_ids,
                backend_finish_reason="stop", backend_stop_reason=248046,
            ))
            candidate.append(GenerationRecord(
                identity.sha256, "edit", profile.sha256, SampleKey(item.item_id, sample_idx, 0),
                len(prompt_ids), (5, 248046),
                f"fixed</think>\\boxed{{{ans}}}",
                "stop", thinking_open_from_prompt=True, prompt_token_ids=prompt_ids,
                backend_finish_reason="stop", backend_stop_reason=248046,
            ))

    # 20 samples > 16 strict default -> refused without limits.
    with pytest.raises(ValueError, match="at most 16 samples"):
        compare_recorded_generations(
            identity, baseline, candidate, baseline_candidate_id="base", candidate_id="edit",
        )
    # Without bridge flag, source-mathqa-is-correct items are still refused.
    with pytest.raises(ValueError, match="declared evaluator"):
        compare_recorded_generations(
            identity, baseline, candidate, baseline_candidate_id="base", candidate_id="edit", limits=limits,
        )

    # With profile limits + bridge flag, all 20 samples grade cleanly via pinned math-verify@0.9.0.
    report = compare_recorded_generations(
        identity, baseline, candidate,
        baseline_candidate_id="base", candidate_id="edit",
        limits=limits, allow_gsm8k_projection_bridge=True,
    )
    assert report["gsm8k_projection_bridge_used"] is True
    assert report["mean_accuracy"] == {"baseline": 0.5, "candidate": 1.0}
    assert report["quality"]["transitions"]["rescued"] == 10
    assert report["quality"]["transitions"]["regressed"] == 0

    # CLI round-trip with --envelope profile --allow-gsm8k-projection-bridge.
    run_path = tmp_path / "run.json"
    base_path = tmp_path / "base.jsonl"
    edit_path = tmp_path / "edit.jsonl"
    run_path.write_text(identity.to_json(max_bytes=limits.max_run_manifest_bytes), encoding="utf-8")
    base_path.write_text("\n".join(record_to_json(r) for r in baseline) + "\n", encoding="utf-8")
    edit_path.write_text("\n".join(record_to_json(r) for r in candidate) + "\n", encoding="utf-8")
    monkeypatch.setattr(sys, "argv", [
        "llm-loop-fix", "compare-records",
        "--run-manifest", str(run_path),
        "--expected-run-sha256", identity.sha256,
        "--baseline-generations", str(base_path),
        "--candidate-generations", str(edit_path),
        "--baseline-candidate-id", "base",
        "--candidate-id", "edit",
        "--envelope", "profile",
        "--allow-gsm8k-projection-bridge",
    ])
    cli_main()
    cli_report = json.loads(capsys.readouterr().out)
    assert cli_report["gsm8k_projection_bridge_used"] is True
    assert cli_report["mean_accuracy"] == {"baseline": 0.5, "candidate": 1.0}


def _valid_checkpoint_specs() -> dict[str, tuple[str, list[int]]]:
    specs = {f"mtp.layers.{idx}.weight": ("BF16", [2, 2]) for idx in range(QWEN35_EXPECTED_MTP_TENSOR_COUNT)}
    specs["model.language_model.layers.15.mlp.down_proj.weight"] = ("BF16", [2, 2])
    specs["model.language_model.layers.19.mlp.down_proj.weight"] = ("BF16", [2, 2])
    specs["model.language_model.embed_tokens.weight"] = ("BF16", [4, 2])
    return specs


def test_inspect_safetensors_checkpoint_and_admit_ngc_runtime_passes(tmp_path):
    base_dir = tmp_path / "base_ckpt"
    edit_dir = tmp_path / "edit_ckpt"
    base_dir.mkdir()
    edit_dir.mkdir()
    specs = _valid_checkpoint_specs()
    _write_fake_safetensors(base_dir / "model.safetensors", specs)
    _write_fake_safetensors(edit_dir / "model.safetensors", specs)

    inspected = inspect_safetensors_checkpoint(base_dir)
    assert len(inspected) == 18

    symlink_ckpt = tmp_path / "symlink.safetensors"
    symlink_ckpt.symlink_to(base_dir / "model.safetensors")
    with pytest.raises(ValueError, match="symlink"):
        inspect_safetensors_checkpoint(symlink_ckpt)

    receipt = admit_ngc_runtime(
        base_dir,
        edited_checkpoint_path=edit_dir,
        inspect_tokenizer_fn=lambda _: {
            "chat_template_sha256": SOURCE_CHAT_TEMPLATE_SHA256,
            "thinking_open_from_prompt": True,
            "eos_token_ids": list(QWEN35_EXPECTED_EOS_TOKEN_IDS),
        },
        run_probe_fn=lambda _p, _eos, _max: {
            "prompt_tokens": 12,
            "generated_tokens": 4,
            "finish_reason": "stop",
            "stop_reason": 248046,
            "last_token_id": 248046,
        },
        runtime_env_fn=lambda: {"vllm": "0.20.1+7124b12a.nv26.5.50625635", "cuda_available": True},
    )
    assert receipt.admitted is True
    assert receipt.reasons == ()
    assert receipt.checkpoint_audit["mtp_tensor_count"] == 15
    assert receipt.edited_checkpoint_audit["mtp_tensor_count"] == 15


@pytest.mark.parametrize("defect", [
    "missing_mtp", "fp32_dtype", "edited_keyset_drift",
    "wrong_template_hash", "thinking_not_open", "missing_eos", "unexpected_stop_token",
])
def test_admit_ngc_runtime_fails_closed_on_mismatches(tmp_path, defect):
    base_specs = _valid_checkpoint_specs()
    edit_specs = _valid_checkpoint_specs()
    if defect == "missing_mtp":
        del base_specs["mtp.layers.0.weight"]
    elif defect == "fp32_dtype":
        base_specs["model.language_model.layers.15.mlp.down_proj.weight"] = ("F32", [2, 2])
    elif defect == "edited_keyset_drift":
        del edit_specs["mtp.layers.14.weight"]

    base_file = tmp_path / "base.safetensors"
    edit_file = tmp_path / "edit.safetensors"
    _write_fake_safetensors(base_file, base_specs)
    _write_fake_safetensors(edit_file, edit_specs)

    receipt = admit_ngc_runtime(
        base_file,
        edited_checkpoint_path=edit_file,
        inspect_tokenizer_fn=lambda _: {
            "chat_template_sha256": "0" * 64 if defect == "wrong_template_hash" else SOURCE_CHAT_TEMPLATE_SHA256,
            "thinking_open_from_prompt": False if defect == "thinking_not_open" else True,
            "eos_token_ids": [248044] if defect == "missing_eos" else list(QWEN35_EXPECTED_EOS_TOKEN_IDS),
        },
        run_probe_fn=lambda _p, _eos, _max: {
            "prompt_tokens": 12,
            "generated_tokens": 4,
            "finish_reason": "stop",
            "stop_reason": 999999 if defect == "unexpected_stop_token" else 248046,
            "last_token_id": 999999 if defect == "unexpected_stop_token" else 248046,
        },
        runtime_env_fn=lambda: {"vllm": "test"},
    )
    assert receipt.admitted is False
    assert len(receipt.reasons) >= 1


def test_run_resumable_generation_interrupt_and_resume(tmp_path):
    items = tuple(
        EvaluationItem(
            f"gsm8k-pilot-{index:02d}",
            "openai/gsm8k:main/test",
            SOURCE_GSM8K_REVISION,
            "benchmark",
            f"What is {index} * 2?",
            str(index * 2),
        )
        for index in range(5)
    )
    profile = _source_gsm8k_profile()
    identity = EvaluationRunIdentity(DatasetManifest(items), profile, "a" * 40)
    prompt_contexts = {item.item_id: ((100 + idx, 101 + idx), True) for idx, item in enumerate(items)}
    out_jsonl = tmp_path / "pilot.jsonl"
    telemetry = tmp_path / "telemetry.json"

    calls: list[list[str]] = []

    def flaky_backend(requests, sampling_kwargs):
        assert sampling_kwargs["n"] == 2
        assert sampling_kwargs["stop_token_ids"] == list(QWEN35_EXPECTED_EOS_TOKEN_IDS)
        calls.append([item.item_id for item, _, _ in requests])
        if len(calls) == 2:
            raise RuntimeError("simulated OOM on second chunk")
        outputs = []
        for item, request_id, prompt_ids in requests:
            outputs.append(_FakeRequestOutput(
                request_id=request_id,
                prompt_token_ids=prompt_ids,
                outputs=(
                    _FakeCompletion(0, f"done</think>\\boxed{{{item.reference_answer}}}", (5, 248046), "stop", 248046),
                    _FakeCompletion(1, "looping", (7, 8, 9), "length", None),
                ),
            ))
        return tuple(outputs)

    # First run persists chunk 1 (2 items -> 4 records) then crashes on chunk 2.
    with pytest.raises(RuntimeError, match="simulated OOM"):
        run_resumable_generation(
            identity,
            candidate_id="base",
            expected_prompt_contexts=prompt_contexts,
            output_jsonl_path=out_jsonl,
            backend_version=profile.backend_version,
            telemetry_path=telemetry,
            chunk_size=2,
            generate_batch_fn=flaky_backend,
            peak_vram_fn=lambda: 4096,
            runtime_env_fn=lambda: {"vllm": profile.backend_version},
        )
    telem_mid = json.loads(telemetry.read_text(encoding="utf-8"))
    assert telem_mid["status"] == "in_progress"
    assert telem_mid["completed_items"] == 2
    assert telem_mid["remaining_items"] == 3
    assert telem_mid["total_records"] == 4

    # Second run resumes cleanly from item 2 without regenerating items 0-1.
    resume_calls: list[list[str]] = []

    def healthy_backend(requests, sampling_kwargs):
        resume_calls.append([item.item_id for item, _, _ in requests])
        return tuple(
            _FakeRequestOutput(
                request_id=request_id,
                prompt_token_ids=prompt_ids,
                outputs=(
                    _FakeCompletion(0, f"done</think>\\boxed{{{item.reference_answer}}}", (5, 248046), "stop", 248046),
                    _FakeCompletion(1, f"done</think>\\boxed{{{item.reference_answer}}}", (6, 248046), "stop", 248046),
                ),
            )
            for item, request_id, prompt_ids in requests
        )

    summary = run_resumable_generation(
        identity,
        candidate_id="base",
        expected_prompt_contexts=prompt_contexts,
        output_jsonl_path=out_jsonl,
        backend_version=profile.backend_version,
        telemetry_path=telemetry,
        chunk_size=2,
        generate_batch_fn=healthy_backend,
        peak_vram_fn=lambda: 8192,
        runtime_env_fn=lambda: {"vllm": profile.backend_version},
    )
    assert resume_calls == [["gsm8k-pilot-02", "gsm8k-pilot-03"], ["gsm8k-pilot-04"]]
    assert summary.resumed_items == 2
    assert summary.newly_generated_items == 3
    assert summary.total_records == 10
    assert summary.cap_hits == 2
    assert summary.peak_vram_bytes == 8192

    telem_done = json.loads(telemetry.read_text(encoding="utf-8"))
    assert telem_done["status"] == "completed"
    assert telem_done["completed_items"] == 5 and telem_done["remaining_items"] == 0

    # All 10 persisted records validate cleanly against the frozen run identity.
    loaded = load_generation_records_jsonl(out_jsonl, limits=BatchLimits.for_run(identity))
    validated = identity.validate_generations(
        loaded, candidate_id="base", expected_prompt_contexts=prompt_contexts, limits=BatchLimits.for_run(identity),
    )
    assert len(validated) == 10

    # Third invocation is a clean no-op (never invokes backend).
    def forbidden_backend(*_args, **_kwargs):
        raise AssertionError("completed run must not invoke backend again")

    noop = run_resumable_generation(
        identity,
        candidate_id="base",
        expected_prompt_contexts=prompt_contexts,
        output_jsonl_path=out_jsonl,
        backend_version=profile.backend_version,
        generate_batch_fn=forbidden_backend,
        peak_vram_fn=lambda: 0,
        runtime_env_fn=lambda: {"vllm": profile.backend_version},
    )
    assert noop.resumed_items == 5 and noop.newly_generated_items == 0


@pytest.mark.parametrize("corruption", [
    "partial_item", "wrong_candidate", "prompt_drift", "duplicate_key", "corrupt_trailing_line",
])
def test_run_resumable_generation_refuses_corrupt_checkpoint(tmp_path, corruption):
    item = EvaluationItem("item-0", "openai/gsm8k:main/test", SOURCE_GSM8K_REVISION, "benchmark", "1+1?", "2")
    profile = _source_gsm8k_profile()
    identity = EvaluationRunIdentity(DatasetManifest((item,)), profile, "a" * 40)
    prompt_contexts = {"item-0": ((10, 11), True)}
    out_jsonl = tmp_path / "corrupt.jsonl"

    rec0 = GenerationRecord(
        identity.sha256, "base", profile.sha256, SampleKey("item-0", 0, 0),
        2, (5, 248046), "ok</think>\\boxed{2}", "stop",
        thinking_open_from_prompt=True, prompt_token_ids=(10, 11),
        backend_finish_reason="stop", backend_stop_reason=248046,
    )
    rec1 = replace(rec0, key=SampleKey("item-0", 1, 0))

    if corruption == "partial_item":
        out_jsonl.write_text(record_to_json(rec0) + "\n", encoding="utf-8")
    elif corruption == "wrong_candidate":
        out_jsonl.write_text(
            record_to_json(replace(rec0, candidate_id="other")) + "\n"
            + record_to_json(replace(rec1, candidate_id="other")) + "\n",
            encoding="utf-8",
        )
    elif corruption == "prompt_drift":
        out_jsonl.write_text(
            record_to_json(replace(rec0, prompt_token_ids=(99, 11))) + "\n"
            + record_to_json(replace(rec1, prompt_token_ids=(99, 11))) + "\n",
            encoding="utf-8",
        )
    elif corruption == "duplicate_key":
        out_jsonl.write_text(record_to_json(rec0) + "\n" + record_to_json(rec0) + "\n", encoding="utf-8")
    else:
        out_jsonl.write_text(record_to_json(rec0) + "\n{\"truncated\": true\n", encoding="utf-8")

    with pytest.raises(ValueError):
        run_resumable_generation(
            identity,
            candidate_id="base",
            expected_prompt_contexts=prompt_contexts,
            output_jsonl_path=out_jsonl,
            backend_version=profile.backend_version,
            generate_batch_fn=lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("must fail preflight")),
            peak_vram_fn=lambda: None,
            runtime_env_fn=lambda: {},
        )


def test_legacy_diagnose_emits_deprecation_warning_to_stderr(tmp_path, monkeypatch, capsys):
    prompts_file = tmp_path / "prompts.txt"
    prompts_file.write_text("What is 2 + 2?\n", encoding="utf-8")
    monkeypatch.setattr(sys, "argv", [
        "llm-loop-fix", "diagnose", "--model", "nonexistent-local-model", "--prompts", str(prompts_file),
    ])
    # Block transformers import right after the deprecation notice is emitted.
    monkeypatch.setitem(sys.modules, "transformers", None)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", DeprecationWarning)
        with pytest.raises(ModuleNotFoundError):
            cli_main()
    captured = capsys.readouterr()
    assert any(issubclass(entry.category, DeprecationWarning) for entry in caught)
    assert "DeprecationWarning" in captured.err
    assert "generate-records" in captured.err


def test_admit_runtime_cli_exit_codes(monkeypatch, capsys):
    import llm_loop_fix.cli as cli_mod
    import llm_loop_fix.runner as runner_mod

    def fake_pass(*_args, **_kwargs):
        return runner_mod.RuntimeAdmissionReceipt(
            admitted=True,
            reasons=(),
            checkpoint_audit={"mtp_tensor_count": 15},
            edited_checkpoint_audit=None,
            tokenizer_audit={"thinking_open_from_prompt": True},
            probe_audit={"finish_reason": "stop", "stop_reason": 248046},
            runtime_env={"vllm": "test"},
        )

    monkeypatch.setattr(cli_mod, "admit_ngc_runtime", fake_pass)
    monkeypatch.setattr(sys, "argv", [
        "llm-loop-fix", "admit-runtime", "--checkpoint", "/tmp/base",
    ])
    cli_main()
    out = json.loads(capsys.readouterr().out)
    assert out["admitted"] is True

    def fake_fail(*_args, **_kwargs):
        return replace(fake_pass(), admitted=False, reasons=("missing mtp tensors",))

    monkeypatch.setattr(cli_mod, "admit_ngc_runtime", fake_fail)
    monkeypatch.setattr(sys, "argv", [
        "llm-loop-fix", "admit-runtime", "--checkpoint", "/tmp/base",
    ])
    with pytest.raises(SystemExit) as excinfo:
        cli_main()
    assert excinfo.value.code == 1
    out_fail = json.loads(capsys.readouterr().out)
    assert out_fail["admitted"] is False


def test_generate_records_cli_integration(tmp_path, monkeypatch, capsys):
    import llm_loop_fix.cli as cli_mod
    import llm_loop_fix.runner as runner_mod

    item = EvaluationItem("item-0", "openai/gsm8k:main/test", SOURCE_GSM8K_REVISION, "benchmark", "1+1?", "2")
    profile = _source_gsm8k_profile()
    identity = EvaluationRunIdentity(DatasetManifest((item,)), profile, "a" * 40)
    run_path = tmp_path / "run.json"
    run_path.write_text(identity.to_json(), encoding="utf-8")

    prompt_payload = json.dumps({"item-0": [[10, 11], True]}, sort_keys=True, separators=(",", ":"))
    prompt_path = tmp_path / "prompts.json"
    prompt_path.write_text(prompt_payload, encoding="utf-8")
    prompt_sha = hashlib.sha256(prompt_payload.encode("utf-8")).hexdigest()
    out_jsonl = tmp_path / "out.jsonl"

    captured_kwargs = {}

    def fake_generate(run_identity, **kwargs):
        captured_kwargs["run_sha256"] = run_identity.sha256
        captured_kwargs.update(kwargs)
        return runner_mod.ResumableGenerationSummary(
            run_sha256=run_identity.sha256,
            candidate_id=kwargs["candidate_id"],
            output_jsonl_path=str(kwargs["output_jsonl_path"]),
            telemetry_path=None,
            total_items=1,
            resumed_items=0,
            newly_generated_items=1,
            total_records=2,
            cap_hits=0,
            total_prompt_tokens=4,
            total_generated_tokens=6,
            elapsed_seconds=0.1,
            tokens_per_second=60.0,
            peak_vram_bytes=1024,
        )

    monkeypatch.setattr(cli_mod, "run_resumable_generation", fake_generate)
    monkeypatch.setattr(sys, "argv", [
        "llm-loop-fix", "generate-records",
        "--run-manifest", str(run_path),
        "--expected-run-sha256", identity.sha256,
        "--expected-prompt-contexts", str(prompt_path),
        "--expected-prompt-contexts-sha256", prompt_sha,
        "--model", "/tmp/model",
        "--candidate-id", "base",
        "--output-jsonl", str(out_jsonl),
        "--chunk-size", "4",
        "--backend-version", profile.backend_version,
    ])
    cli_main()
    result = json.loads(capsys.readouterr().out)
    assert result["total_records"] == 2
    assert captured_kwargs["run_sha256"] == identity.sha256
    assert captured_kwargs["chunk_size"] == 4
    assert captured_kwargs["expected_prompt_contexts"] == {"item-0": ((10, 11), True)}
    assert captured_kwargs["model_path"] == "/tmp/model"


def test_profile_limits_admit_multimegabyte_32k_json_escaped_record(tmp_path):
    """A realistic 32,768-token completion with LaTeX/Unicode escapes (>1 MiB JSON line) must succeed."""
    item = EvaluationItem(
        "gsm8k_test_0",
        "openai/gsm8k:main/test",
        SOURCE_GSM8K_REVISION,
        "benchmark",
        "What is 2 + 2?",
        "4",
        evaluator_id="source-mathqa-is-correct",
    )
    profile = _source_gsm8k_profile()
    identity = EvaluationRunIdentity(DatasetManifest((item,)), profile, "e" * 40)
    limits = BatchLimits.for_run(identity)
    assert limits.max_line_bytes >= 34816 * 192

    # 32,768 tokens with realistic LaTeX/Unicode math (JSON-escaped > 1.2 MiB with 32k token IDs).
    verbose_text = ("\\frac{2×2}{1} → 4\n" * 32000) + "</think>\\boxed{4}"
    token_ids = (248000,) * 32768
    prompt_contexts = {item.item_id: ((10, 11, 12), True)}

    class _FakeCompletion:
        def __init__(self, idx: int):
            self.index = idx
            self.text = verbose_text
            self.token_ids = token_ids
            self.finish_reason = "length"
            self.stop_reason = None

    class _FakeOutput:
        def __init__(self, request_id: str, prompt_token_ids: tuple[int, ...]):
            self.request_id = request_id
            self.prompt_token_ids = prompt_token_ids
            self.outputs = (_FakeCompletion(0), _FakeCompletion(1))
            self.finished = True

    vram_samples = iter([8192, 16384, 4096, 0])
    out_jsonl = tmp_path / "wp01_replay.jsonl"
    summary = run_resumable_generation(
        identity,
        candidate_id="wp01_replay",
        expected_prompt_contexts=prompt_contexts,
        output_jsonl_path=out_jsonl,
        backend_version=profile.backend_version,
        limits=limits,
        generate_batch_fn=lambda reqs, _kw: tuple(_FakeOutput(rid, pids) for _, rid, pids in reqs),
        runtime_env_fn=lambda: {"device_name": "NVIDIA L4"},
        peak_vram_fn=lambda: next(vram_samples, 0),
    )
    assert summary.total_records == 2
    assert summary.peak_vram_bytes == 16384
    first_line = out_jsonl.read_bytes().splitlines()[0]
    assert len(first_line) > 1048576
    loaded = load_generation_records_jsonl(out_jsonl, limits=limits)
    assert len(loaded) == 2
    assert len(loaded[0].generated_token_ids) == 32768
