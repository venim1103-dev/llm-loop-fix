"""Pure-Python tests for CI failure annotations, clean corpus prep, and grade-records CLI bridge."""

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
from unittest import mock

from llm_loop_fix import cli
from llm_loop_fix.detector import TokenTailSpec
from llm_loop_fix.evaluation import grade_and_observe_batch
from llm_loop_fix.prepare import (
    BUILTIN_MIT_CLEAN_ITEMS,
    BUILTIN_MIT_CLEAN_REVISION,
    BUILTIN_MIT_CLEAN_SOURCE,
    prepare_clean_corpus,
    prepare_gsm8k_train_splits,
)
from llm_loop_fix.records import (
    BatchLimits,
    EvaluationRunIdentity,
    GenerationRecord,
    QualityObservation,
    SampleKey,
    load_generation_records_jsonl,
    record_to_json,
)

_SCRIPT_PATH = Path(__file__).resolve().parents[1] / ".github" / "scripts" / "run_with_annotations.py"


def _load_annotation_module():
    spec = importlib.util.spec_from_file_location("run_with_annotations", _SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _dummy_renderer(prompt: str) -> tuple[tuple[int, ...], bool]:
    digest = hashlib.sha256(prompt.encode("utf-8")).digest()
    tokens = tuple(100 + b for b in digest[:8])
    return tokens, True


def test_ci_annotation_wrapper_extracts_failures_and_escapes(tmp_path: Path):
    mod = _load_annotation_module()
    sample_output = (
        "....F...\n"
        "=================================== FAILURES ===================================\n"
        "___ test_sample ___\n"
        "AssertionError: 100% failed\n"
        "line two\n"
        "=========================== short test summary info ============================\n"
        "FAILED tests/test_x.py::test_sample\n"
    )
    chunks = mod.extract_failure_chunks(sample_output)
    assert len(chunks) == 1
    assert "FAILURES" in chunks[0]
    assert "AssertionError: 100% failed" in chunks[0]

    annotations = mod.format_error_annotations("Pytest (3.12)", sample_output)
    assert len(annotations) == 1
    assert annotations[0].startswith("::error title=Pytest (3.12)::")
    assert "%25" in annotations[0]
    assert "%0A" in annotations[0]

    # Passing subprocess emits zero ::error:: lines.
    ok = subprocess.run(
        [sys.executable, str(_SCRIPT_PATH), "--title", "PassCheck", "--", sys.executable, "-c", "print('hello ok')"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert ok.returncode == 0
    assert "::error" not in ok.stdout

    # Failing subprocess preserves exit code and emits ::error:: annotation with traceback.
    fail = subprocess.run(
        [
            sys.executable,
            str(_SCRIPT_PATH),
            "--title",
            "FailCheck",
            "--",
            sys.executable,
            "-c",
            "import sys; print('boom_marker_42'); sys.exit(3)",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert fail.returncode == 3
    assert "::error title=FailCheck::" in fail.stdout
    assert "boom_marker_42" in fail.stdout


def test_prepare_clean_corpus_builtin_and_manifest_quarantine(tmp_path: Path):
    assert len(BUILTIN_MIT_CLEAN_ITEMS) == 32
    assert len(BUILTIN_MIT_CLEAN_REVISION) == 40
    assert BUILTIN_MIT_CLEAN_SOURCE == "llm-loop-fix:builtin-mit-clean-v1"

    # Build a synthetic GSM8K train split and verify built-in clean corpus is cleanly disjoint.
    gsm_path = tmp_path / "gsm_train.jsonl"
    gsm_rows = [
        {"question": f"A bakery sells {i + 2} boxes of {i + 3} cookies each. How many cookies?", "answer": f"#### {(i + 2) * (i + 3)}"}
        for i in range(12)
    ]
    gsm_path.write_text("\n".join(json.dumps(r) for r in gsm_rows) + "\n", encoding="utf-8")
    splits = prepare_gsm8k_train_splits(
        gsm_path,
        tmp_path / "splits",
        diagnostic_count=4,
        development_count=4,
        confirmation_count=4,
        render_prompt_fn=_dummy_renderer,
        samples_per_item=1,
    )

    clean_receipt = prepare_clean_corpus(
        tmp_path / "clean",
        use_builtin_mit_corpus=True,
        render_prompt_fn=_dummy_renderer,
        quarantined_run_manifests=(
            splits.artifacts["diagnostic"].run_path,
            splits.artifacts["development"].run_path,
            splits.artifacts["confirmation"].run_path,
        ),
    )
    assert clean_receipt.mode == "builtin-mit"
    assert clean_receipt.license_id == "MIT"
    assert clean_receipt.selected_item_count == 32
    assert clean_receipt.quarantined_manifest_count == 3
    assert clean_receipt.artifact.role == "clean_reference"
    assert (tmp_path / "clean" / "clean_corpus_receipt.json").is_file()

    loaded_run = EvaluationRunIdentity.from_json(
        Path(clean_receipt.artifact.run_path).read_text(encoding="utf-8"),
        expected_sha256=clean_receipt.artifact.run_sha256,
        max_bytes=64 * 1048576,
    )
    assert loaded_run.profile.track == "validated_repair"
    assert all(item.role == "clean_reference" for item in loaded_run.dataset.items)
    assert all(item.evaluator_id == "math-verify" for item in loaded_run.dataset.items)

    # Custom JSONL overlapping a quarantined manifest prompt must fail closed.
    overlap_jsonl = tmp_path / "overlap_clean.jsonl"
    overlap_jsonl.write_text(
        json.dumps({"prompt": gsm_rows[0]["question"], "reference_answer": "6"}) + "\n",
        encoding="utf-8",
    )
    try:
        prepare_clean_corpus(
            tmp_path / "clean_overlap",
            input_jsonl=overlap_jsonl,
            source_name="custom:overlap-test",
            render_prompt_fn=_dummy_renderer,
            quarantined_run_manifests=(
                splits.artifacts["diagnostic"].run_path,
                splits.artifacts["development"].run_path,
                splits.artifacts["confirmation"].run_path,
            ),
        )
        raise AssertionError("Expected overlap quarantine failure")
    except ValueError as err:
        assert "quarantined" in str(err).lower()


def test_grade_and_observe_batch_and_cli_bridge_to_selection(tmp_path: Path):
    receipt = prepare_clean_corpus(
        tmp_path / "clean_sub",
        use_builtin_mit_corpus=True,
        item_count=4,
        render_prompt_fn=_dummy_renderer,
    )
    run = EvaluationRunIdentity.from_json(
        Path(receipt.artifact.run_path).read_text(encoding="utf-8"),
        expected_sha256=receipt.artifact.run_sha256,
        max_bytes=64 * 1048576,
    )
    prompts_raw = json.loads(Path(receipt.artifact.prompts_path).read_text(encoding="utf-8"))
    contexts = {k: (tuple(v[0]), bool(v[1])) for k, v in prompts_raw.items()}
    limits = BatchLimits.for_run(run)

    # Create raw ungraded GenerationRecord JSONL (as produced by NGC generate-records).
    raw_records = []
    for idx, item in enumerate(run.dataset.items):
        p_ids, t_open = contexts[item.item_id]
        if idx == 0:
            # Looping + whitespace tail + wrong answer
            gen_ids = (10, 11, 12) * 3 + (99, 99, 99)
            text = "looping </think>\\boxed{999}"
            finish = "length"
            stop_reason = None
        else:
            gen_ids = (20, 21, run.profile.eos_token_ids[0])
            text = f"concise reasoning </think>\\boxed{{{item.reference_answer}}}"
            finish = "stop"
            stop_reason = run.profile.eos_token_ids[0]
        raw_records.append(
            GenerationRecord(
                experiment_id=run.sha256,
                candidate_id="base",
                profile_id=run.profile.sha256,
                key=SampleKey(item.item_id, 0, run.profile.sampling_seed),
                prompt_tokens=len(p_ids),
                generated_token_ids=gen_ids,
                generated_text=text,
                finish_reason=finish,
                thinking_open_from_prompt=t_open,
                prompt_token_ids=p_ids,
                backend_finish_reason=finish,
                backend_stop_reason=stop_reason,
            )
        )

    raw_jsonl = tmp_path / "raw_base.jsonl"
    raw_jsonl.write_text("\n".join(record_to_json(r) for r in raw_records) + "\n", encoding="utf-8")

    # Deterministic mock grader when math_verify isn't installed locally; real math-verify runs in CI below.
    def _fake_eval_math(item, generation, profile, *, run_identity=None, allow_gsm8k_projection_bridge=False):
        from dataclasses import replace
        from llm_loop_fix.evaluation import _grading_health, extract_math_answer

        health = _grading_health(generation, profile)
        ext = extract_math_answer(generation.generated_text)
        ok = ext.answer == item.reference_answer
        q = QualityObservation(
            profile.extraction_version,
            f"{profile.grader}@{profile.grader_version}",
            ext.answer,
            "usable" if ext.answer is not None else "empty",
            ok,
            "graded",
        )
        return replace(generation, quality=q, health=health)

    tail_spec = TokenTailSpec(
        tokenizer_repo=run.profile.tokenizer_repo,
        tokenizer_revision=run.profile.tokenizer_revision,
        whitespace_token_ids=(99,),
        eos_token_ids=run.profile.eos_token_ids,
        min_run_tokens=3,
        max_tokens=run.profile.max_new_tokens,
    )

    with mock.patch("llm_loop_fix.evaluation.evaluate_math_generation", side_effect=_fake_eval_math):
        graded, summary = grade_and_observe_batch(
            run,
            tuple(raw_records),
            candidate_id="base",
            expected_prompt_contexts=contexts,
            tail_spec=tail_spec,
            limits=limits,
        )
    assert len(graded) == 4
    assert summary["counts"]["graded"] == 4
    assert summary["counts"]["correct"] == 3
    assert summary["counts"]["incorrect"] == 1
    assert summary["counts"]["cap_hits"] == 1
    assert summary["counts"]["repetition_detected"] == 1
    assert summary["counts"]["tail_degeneration_detected"] == 1
    assert summary["counts"]["tail_health_complete"] == 4

    # Exercise CLI grade-records end-to-end writing graded JSONL + summary receipt.
    graded_out = tmp_path / "graded_base.jsonl"
    summary_out = tmp_path / "graded_base.summary.json"
    argv = [
        "llm-loop-fix",
        "grade-records",
        "--run-manifest",
        receipt.artifact.run_path,
        "--expected-run-sha256",
        receipt.artifact.run_sha256,
        "--candidate-id",
        "base",
        "--generations",
        str(raw_jsonl),
        "--output-jsonl",
        str(graded_out),
        "--expected-prompt-contexts",
        receipt.artifact.prompts_path,
        "--expected-prompt-contexts-sha256",
        receipt.artifact.prompts_sha256,
        "--envelope",
        "profile",
        "--whitespace-token-ids",
        "99",
        "--tail-min-run-tokens",
        "3",
        "--summary-out",
        str(summary_out),
    ]
    with (
        mock.patch.object(sys, "argv", argv),
        mock.patch("llm_loop_fix.evaluation.evaluate_math_generation", side_effect=_fake_eval_math),
    ):
        cli.main()

    assert graded_out.is_file()
    assert summary_out.is_file()
    cli_summary = json.loads(summary_out.read_text(encoding="utf-8"))
    assert cli_summary["counts"]["correct"] == 3
    assert cli_summary["counts"]["tail_degeneration_detected"] == 1
    assert cli_summary["output_jsonl_sha256"] == hashlib.sha256(graded_out.read_bytes()).hexdigest()

    reloaded = load_generation_records_jsonl(graded_out, limits=limits)
    assert len(reloaded) == 4
    assert all(r.quality is not None and r.health is not None for r in reloaded)
    assert all(r.health.token_tail is not None and r.health.token_tail.status == "complete" for r in reloaded)


def test_builtin_mit_clean_items_grade_with_real_math_verify(tmp_path: Path):
    """In CI (where math-verify@0.9.0 is installed), verify all 32 built-in items grade cleanly."""
    if importlib.util.find_spec("math_verify") is None:
        return
    receipt = prepare_clean_corpus(
        tmp_path / "clean_all",
        use_builtin_mit_corpus=True,
        render_prompt_fn=_dummy_renderer,
    )
    run = EvaluationRunIdentity.from_json(
        Path(receipt.artifact.run_path).read_text(encoding="utf-8"),
        expected_sha256=receipt.artifact.run_sha256,
        max_bytes=64 * 1048576,
    )
    prompts_raw = json.loads(Path(receipt.artifact.prompts_path).read_text(encoding="utf-8"))
    contexts = {k: (tuple(v[0]), bool(v[1])) for k, v in prompts_raw.items()}
    limits = BatchLimits.for_run(run)

    records = tuple(
        GenerationRecord(
            experiment_id=run.sha256,
            candidate_id="base",
            profile_id=run.profile.sha256,
            key=SampleKey(item.item_id, 0, run.profile.sampling_seed),
            prompt_tokens=len(contexts[item.item_id][0]),
            generated_token_ids=(20, 21, run.profile.eos_token_ids[0]),
            generated_text=f"Direct fact </think>\\boxed{{{item.reference_answer}}}",
            finish_reason="stop",
            thinking_open_from_prompt=contexts[item.item_id][1],
            prompt_token_ids=contexts[item.item_id][0],
            backend_finish_reason="stop",
            backend_stop_reason=run.profile.eos_token_ids[0],
        )
        for item in run.dataset.items
    )
    graded, summary = grade_and_observe_batch(
        run,
        records,
        candidate_id="base",
        expected_prompt_contexts=contexts,
        limits=limits,
    )
    assert len(graded) == 32
    assert summary["counts"]["graded"] == 32
    assert summary["counts"]["correct"] == 32
    assert summary["counts"]["accuracy_graded"] == 1.0


def test_runner_vllm_runtime_options_validation():
    from llm_loop_fix.runner import _validate_vllm_runtime_options

    assert _validate_vllm_runtime_options(None, False) is None
    assert _validate_vllm_runtime_options(0.8, True) is None
    assert _validate_vllm_runtime_options(0.1, False) is None
    assert _validate_vllm_runtime_options(0.98, True) is None

    for bad_util in (0.05, 0.99, -0.5, float("nan"), float("inf"), True, "0.8"):
        try:
            _validate_vllm_runtime_options(bad_util, False)  # type: ignore[arg-type]
            raise AssertionError(f"Expected ValueError for gpu_memory_utilization={bad_util!r}")
        except ValueError:
            pass

    for bad_eager in (1, 0, "true", None):
        try:
            _validate_vllm_runtime_options(0.8, bad_eager)  # type: ignore[arg-type]
            raise AssertionError(f"Expected ValueError for enforce_eager={bad_eager!r}")
        except ValueError:
            pass



def test_runner_vllm_runtime_options_validation():
    from llm_loop_fix.runner import _validate_vllm_runtime_options

    assert _validate_vllm_runtime_options(None, False) is None
    assert _validate_vllm_runtime_options(0.8, True) is None
    assert _validate_vllm_runtime_options(0.1, False) is None
    assert _validate_vllm_runtime_options(0.98, True) is None

    for bad_util in (0.05, 0.99, -0.5, float("nan"), float("inf"), True, "0.8"):
        try:
            _validate_vllm_runtime_options(bad_util, False)  # type: ignore[arg-type]
            raise AssertionError(f"Expected ValueError for gpu_memory_utilization={bad_util!r}")
        except ValueError:
            pass

    for bad_eager in (1, 0, "true", None):
        try:
            _validate_vllm_runtime_options(0.8, bad_eager)  # type: ignore[arg-type]
            raise AssertionError(f"Expected ValueError for enforce_eager={bad_eager!r}")
        except ValueError:
            pass

