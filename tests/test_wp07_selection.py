"""Pure-Python tests for WP07 statistics, development selection, confirmation gating, and CLI."""

import json
import math
import sys
from dataclasses import replace
from pathlib import Path

from llm_loop_fix import cli as cli_module
from llm_loop_fix.detector import TokenTailSpec, observe_generation_health
from llm_loop_fix.records import (
    BatchLimits,
    DatasetManifest,
    EvaluationItem,
    EvaluationProfile,
    EvaluationRunIdentity,
    GenerationRecord,
    QualityObservation,
    SampleKey,
    record_to_json,
)
from llm_loop_fix.selection import (
    CandidateSelectionSpec,
    ConfirmationPolicy,
    DevelopmentSelectionPolicy,
    FrozenSelectionArtifact,
    compute_problem_clustered_stats,
    evaluate_confirmation_gate,
    select_development_candidate,
    student_t_cdf,
    student_t_quantile,
)


def _make_profile(samples_per_item: int = 2) -> EvaluationProfile:
    return EvaluationProfile(
        track="validated_repair",
        task="gsm8k",
        model_repo="Qwen/Qwen3.5-0.8B",
        model_revision="2fc06364715b967f1860aea9cf38778875588b17",
        tokenizer_repo="Qwen/Qwen3.5-0.8B",
        tokenizer_revision="2fc06364715b967f1860aea9cf38778875588b17",
        chat_template_sha256="a" * 64,
        backend="vllm",
        backend_version="0.20.1",
        grader="math-verify",
        grader_version="0.9.0",
        dependency_lock_sha256="b" * 64,
        eos_token_ids=(248046,),
        dtype="bfloat16",
        thinking=True,
        temperature=0.6,
        top_p=0.95,
        top_k=20,
        presence_penalty=1.5,
        max_new_tokens=512,
        max_model_len=1024,
        engine_seed=0,
        sampling_seed=0,
        samples_per_item=samples_per_item,
    )


def _make_tail_spec(profile: EvaluationProfile) -> TokenTailSpec:
    return TokenTailSpec(
        tokenizer_repo=profile.tokenizer_repo,
        tokenizer_revision=profile.tokenizer_revision,
        whitespace_token_ids=(99,),
        eos_token_ids=profile.eos_token_ids,
        min_run_tokens=2,
        max_tokens=profile.max_new_tokens,
    )


def _make_run(role: str, count: int, *, prefix: str, samples_per_item: int = 2) -> EvaluationRunIdentity:
    templates = {
        "development": (
            "A bakery in town {prefix} bakes {a} sourdough loaves on Monday and {b} rye loaves on Tuesday for batch {i}. "
            "How many loaves are baked in total?"
        ),
        "confirmation": (
            "During expedition {prefix}, a submarine descends {a} meters below the reef and later climbs {b} meters on leg {i}. "
            "What total vertical distance did it travel?"
        ),
        "clean_reference": (
            "An observatory catalog {prefix} records {a} asteroids in sector north and {b} comets in sector south for log {i}. "
            "How many celestial objects were cataloged altogether?"
        ),
    }
    tpl = templates.get(
        role,
        "Record {prefix} entry {i} combines quantity {a} with offset {b} for independent verification.",
    )
    items = tuple(
        EvaluationItem(
            item_id=f"{prefix}-{i:03d}",
            source="openai/gsm8k",
            source_revision="e53f048856ff4f594e959d75785d2c2d37b678ee",
            prompt=tpl.format(prefix=prefix, i=i, a=i * 7 + 3, b=i * 5 + 11),
            reference_answer=str(i * 12 + 14),
            evaluator_id="math-verify",
            role=role,
            subject=role,
        )
        for i in range(count)
    )
    return EvaluationRunIdentity(DatasetManifest(items), _make_profile(samples_per_item=samples_per_item), "c" * 40)


def _make_record(
    run: EvaluationRunIdentity,
    *,
    key: SampleKey,
    candidate_id: str,
    correct: bool | None,
    usability: str = "usable",
    grader_status: str = "graded",
    tail_degen: bool | None = False,
    with_quality: bool = True,
) -> GenerationRecord:
    text = f"Answer </think>\\boxed{{{key.sample_index}}}"
    quality = (
        None
        if not with_quality
        else QualityObservation(
            extractor_id="source-boxed-v1",
            grader_id="math-verify-0.9.0",
            extracted_answer="1" if usability == "usable" else None,
            usability=usability,
            correctness=correct,
            grader_status=grader_status,
        )
    )
    gen_tokens = (10, 99, 99, 248046) if tail_degen is True else (10, 11, 12, 248046)
    base_record = GenerationRecord(
        experiment_id=run.sha256,
        candidate_id=candidate_id,
        profile_id=run.profile.sha256,
        key=key,
        prompt_tokens=4,
        generated_token_ids=gen_tokens,
        generated_text=text,
        finish_reason="stop",
        quality=quality,
        thinking_open_from_prompt=True,
        prompt_token_ids=(1, 2, 3, 4),
    )
    tail_spec = None if tail_degen is None else _make_tail_spec(run.profile)
    health = observe_generation_health(
        base_record,
        thinking_required=run.profile.thinking,
        tail_spec=tail_spec,
        profile=run.profile,
    )
    return replace(base_record, health=health)


def test_student_t_quantile_matches_reference_tables():
    # Two-sided 95% (upper 0.975) critical values from standard Student-t tables
    expected = {
        1: 12.706204736432095,
        15: 2.131449545559323,
        31: 2.0395134463964077,
        63: 1.9983405417721956,
        127: 1.9788195346251133,
        10000: 1.9602012398,
    }
    for df, ref in expected.items():
        val = student_t_quantile(0.975, df)
        assert math.isclose(val, ref, rel_tol=1e-7, abs_tol=1e-7), (df, val, ref)
        cdf_back = student_t_cdf(val, df)
        assert math.isclose(cdf_back, 0.975, abs_tol=1e-10)
    assert math.isclose(student_t_cdf(0.0, 10), 0.5, abs_tol=1e-12)
    assert math.isclose(student_t_cdf(-2.0, 10) + student_t_cdf(2.0, 10), 1.0, abs_tol=1e-12)


def test_problem_clustered_stats_exact_and_monte_carlo_sign_flip():
    # Exact 2^8 = 256 enumeration for N=8 all +0.5
    exact = compute_problem_clustered_stats([0.5] * 8)
    assert exact.permutation_method == "exact_sign_flip"
    assert exact.permutation_replicates == 256
    assert math.isclose(exact.permutation_p_value, 1.0 / 256.0, abs_tol=1e-12)
    assert math.isclose(exact.ci_lower, 0.5, abs_tol=1e-12)
    assert math.isclose(exact.ci_upper, 0.5, abs_tol=1e-12)

    # Strong positive signal on N=32 problems (Monte Carlo sign-flip)
    pos_deltas = [0.5] * 24 + [0.0] * 6 + [-0.5] * 2
    pos_stats = compute_problem_clustered_stats(pos_deltas, permutation_replicates=2048, permutation_seed=7)
    assert pos_stats.permutation_method == "monte_carlo_sign_flip"
    assert pos_stats.ci_lower > 0.2
    assert pos_stats.permutation_p_value < 0.005
    # Deterministic across identical seeds
    assert pos_stats == compute_problem_clustered_stats(pos_deltas, permutation_replicates=2048, permutation_seed=7)

    # Balanced zero-mean null on N=32 problems
    null_deltas = [0.5] * 16 + [-0.5] * 16
    null_stats = compute_problem_clustered_stats(null_deltas, permutation_replicates=2048, permutation_seed=7)
    assert null_stats.ci_lower < 0.0 < null_stats.ci_upper
    assert null_stats.permutation_p_value > 0.4


def test_development_selection_order_invariance_and_tiebreak():
    run = _make_run("development", 10, prefix="dev", samples_per_item=2)
    limits = BatchLimits.for_run(run)
    base_records = tuple(
        _make_record(run, key=k, candidate_id="base", correct=(idx < 4))
        for idx, k in enumerate(run.expected_keys)
    )
    # Candidate A (alpha=2.0, norm=0.8) and Candidate B (alpha=4.0, norm=0.5) tie on net gain (+6),
    # so B wins via smaller stored_delta_frobenius_norm.
    cand_a = tuple(
        _make_record(run, key=k, candidate_id="cand-a", correct=(idx < 10))
        for idx, k in enumerate(run.expected_keys)
    )
    cand_b = tuple(
        _make_record(run, key=k, candidate_id="cand-b", correct=(idx < 10))
        for idx, k in enumerate(run.expected_keys)
    )
    spec_a = CandidateSelectionSpec("cand-a", alpha=2.0, proposal_sha256="1" * 64, stored_delta_frobenius_norm=0.8)
    spec_b = CandidateSelectionSpec("cand-b", alpha=4.0, proposal_sha256="2" * 64, stored_delta_frobenius_norm=0.5)

    res_ab = select_development_candidate(
        run, base_records, baseline_candidate_id="base",
        candidates=[(spec_a, cand_a), (spec_b, cand_b)], limits=limits,
    )
    res_ba = select_development_candidate(
        run, base_records, baseline_candidate_id="base",
        candidates=[(spec_b, cand_b), (spec_a, cand_a)], limits=limits,
    )
    assert res_ab.sha256 == res_ba.sha256
    assert res_ab.outcome == "selected"
    assert res_ab.selected_candidate_id == "cand-b"
    assert res_ab.selected_alpha == 4.0
    assert res_ab.repair_acceptance_validated is False

    # Round-trip JSON + external SHA-256 check
    reloaded = FrozenSelectionArtifact.from_json(res_ab.to_json(), expected_sha256=res_ab.sha256)
    assert reloaded == res_ab

    # Explicit min_net_accuracy_gain threshold rejects a positive but too-small gain
    small_gain_res = select_development_candidate(
        run, base_records, baseline_candidate_id="base",
        candidates=[(spec_a, cand_a)],
        policy=DevelopmentSelectionPolicy(min_net_accuracy_gain=0.5),
        limits=limits,
    )
    assert small_gain_res.outcome == "no_patch"
    assert "below_min_net_accuracy_gain" in small_gain_res.candidate_decisions[0].rejection_reasons

    # Baseline wins (no_patch) when candidate has zero net gain
    cand_noop = tuple(
        _make_record(run, key=k, candidate_id="cand-noop", correct=(idx < 4))
        for idx, k in enumerate(run.expected_keys)
    )
    no_gain = select_development_candidate(
        run, base_records, baseline_candidate_id="base",
        candidates=[(CandidateSelectionSpec("cand-noop", alpha=1.0), cand_noop)], limits=limits,
    )
    assert no_gain.outcome == "no_patch"
    assert no_gain.selected_candidate_id is None
    assert "no_net_correctness_gain" in no_gain.candidate_decisions[0].rejection_reasons


def test_development_selection_rejects_unusable_tail_degen_and_ppl():
    run = _make_run("development", 8, prefix="dev-guard", samples_per_item=1)
    base = tuple(_make_record(run, key=k, candidate_id="base", correct=(idx < 2)) for idx, k in enumerate(run.expected_keys))

    # 1) Usability regression (baseline usable -> candidate empty/EOS-only) despite positive net gain
    cand_empty = tuple(
        _make_record(
            run,
            key=k,
            candidate_id="empty",
            correct=(idx != 2),
            usability=("empty" if idx == 2 else "usable"),
        )
        for idx, k in enumerate(run.expected_keys)
    )
    # 2) New tail degeneration
    cand_tail = tuple(
        _make_record(run, key=k, candidate_id="tail", correct=True, tail_degen=(idx == 3))
        for idx, k in enumerate(run.expected_keys)
    )
    # 3) Clean perplexity ratio > 1.25
    cand_ppl = tuple(_make_record(run, key=k, candidate_id="ppl", correct=True) for k in run.expected_keys)

    res = select_development_candidate(
        run,
        base,
        baseline_candidate_id="base",
        baseline_clean_perplexity=4.0,
        candidates=[
            (CandidateSelectionSpec("empty", alpha=1.0, clean_perplexity=4.1), cand_empty),
            (CandidateSelectionSpec("tail", alpha=2.0, clean_perplexity=4.1), cand_tail),
            (CandidateSelectionSpec("ppl", alpha=3.0, clean_perplexity=5.5), cand_ppl),
        ],
    )
    assert res.outcome == "no_patch"
    by_cid = {d.candidate_id: d.rejection_reasons for d in res.candidate_decisions}
    assert "usability_regression_exceeded" in by_cid["empty"]
    assert "new_tail_degeneration_exceeded" in by_cid["tail"]
    assert "clean_perplexity_ratio_exceeded" in by_cid["ppl"]

    # 4) Missing quality on all candidates -> insufficient_evidence
    cand_missing = tuple(
        _make_record(run, key=k, candidate_id="miss", correct=None, with_quality=False) for k in run.expected_keys
    )
    insuff = select_development_candidate(
        run, base, baseline_candidate_id="base",
        candidates=[(CandidateSelectionSpec("miss", alpha=1.0), cand_missing)],
    )
    assert insuff.outcome == "insufficient_evidence"


def test_confirmation_gate_enforces_min_n_overlap_preservation_and_passes():
    # Hard floor on min_problems < 16
    try:
        ConfirmationPolicy(min_problems=2)
    except ValueError as err:
        assert "16" in str(err)
    else:
        raise AssertionError("ConfirmationPolicy must refuse min_problems < 16")

    dev_run = _make_run("development", 16, prefix="dev", samples_per_item=1)
    dev_limits = BatchLimits.for_run(dev_run)
    dev_base = tuple(_make_record(dev_run, key=k, candidate_id="base", correct=(i < 4)) for i, k in enumerate(dev_run.expected_keys))
    dev_cand = tuple(_make_record(dev_run, key=k, candidate_id="cand-6", correct=(i < 14)) for i, k in enumerate(dev_run.expected_keys))
    selection = select_development_candidate(
        dev_run, dev_base, baseline_candidate_id="base",
        candidates=[(CandidateSelectionSpec("cand-6", alpha=6.0, proposal_sha256="6" * 64), dev_cand)],
        limits=dev_limits,
    )
    assert selection.outcome == "selected"

    # A) Below min_problems (16 < 32) -> insufficient_evidence
    small_conf = _make_run("confirmation", 16, prefix="small-conf", samples_per_item=1)
    small_base = tuple(_make_record(small_conf, key=k, candidate_id="base", correct=False) for k in small_conf.expected_keys)
    small_cand = tuple(_make_record(small_conf, key=k, candidate_id="cand-6", correct=True) for k in small_conf.expected_keys)
    clean_run = _make_run("clean_reference", 8, prefix="clean", samples_per_item=1)
    clean_base = tuple(_make_record(clean_run, key=k, candidate_id="base", correct=True) for k in clean_run.expected_keys)
    clean_cand = tuple(_make_record(clean_run, key=k, candidate_id="cand-6", correct=True) for k in clean_run.expected_keys)

    small_report = evaluate_confirmation_gate(
        selection,
        development_run=dev_run,
        confirmation_run=small_conf,
        confirmation_baseline_records=small_base,
        confirmation_candidate_records=small_cand,
        clean_run=clean_run,
        clean_baseline_records=clean_base,
        clean_candidate_records=clean_cand,
        limits=BatchLimits.for_run(small_conf),
    )
    assert small_report.outcome == "insufficient_evidence"
    assert "below_min_confirmation_problems" in small_report.failure_reasons
    assert small_report.eligible_for_validated_export is False

    # B) Prompt overlap with development -> validation_failed
    leaky_items = list(_make_run("confirmation", 32, prefix="conf-leak", samples_per_item=1).dataset.items)
    leaky_items[0] = EvaluationItem(
        item_id="conf-leak-000",
        source=dev_run.dataset.items[0].source,
        source_revision=dev_run.dataset.items[0].source_revision,
        prompt=dev_run.dataset.items[0].prompt,
        reference_answer=dev_run.dataset.items[0].reference_answer,
        evaluator_id=dev_run.dataset.items[0].evaluator_id,
        role="confirmation",
        subject="confirmation",
    )
    leaky_conf = EvaluationRunIdentity(DatasetManifest(tuple(leaky_items)), _make_profile(samples_per_item=1), "c" * 40)
    leaky_base = tuple(_make_record(leaky_conf, key=k, candidate_id="base", correct=False) for k in leaky_conf.expected_keys)
    leaky_cand = tuple(_make_record(leaky_conf, key=k, candidate_id="cand-6", correct=True) for k in leaky_conf.expected_keys)
    leak_report = evaluate_confirmation_gate(
        selection,
        development_run=dev_run,
        confirmation_run=leaky_conf,
        confirmation_baseline_records=leaky_base,
        confirmation_candidate_records=leaky_cand,
        clean_run=clean_run,
        clean_baseline_records=clean_base,
        clean_candidate_records=clean_cand,
        limits=BatchLimits.for_run(leaky_conf),
    )
    assert leak_report.outcome == "validation_failed"
    assert leak_report.overlap_disjoint is False
    assert "development_confirmation_prompt_overlap" in leak_report.failure_reasons

    # C) Clean 32-problem disjoint confirmation with strong rescue + clean preservation
    conf_run = _make_run("confirmation", 32, prefix="conf-ok", samples_per_item=2)
    conf_limits = BatchLimits.for_run(conf_run)
    conf_base = tuple(_make_record(conf_run, key=k, candidate_id="base", correct=(i < 10)) for i, k in enumerate(conf_run.expected_keys))
    conf_cand = tuple(_make_record(conf_run, key=k, candidate_id="cand-6", correct=(i < 54)) for i, k in enumerate(conf_run.expected_keys))

    passed = evaluate_confirmation_gate(
        selection,
        development_run=dev_run,
        confirmation_run=conf_run,
        confirmation_baseline_records=conf_base,
        confirmation_candidate_records=conf_cand,
        clean_run=clean_run,
        clean_baseline_records=clean_base,
        clean_candidate_records=clean_cand,
        baseline_clean_perplexity=5.0,
        candidate_clean_perplexity=5.4,
        limits=conf_limits,
    )
    assert passed.outcome == "confirmed"
    assert passed.overlap_disjoint is True
    assert passed.stats is not None and passed.stats.ci_lower > 0.0 and passed.stats.permutation_p_value <= 0.025
    assert passed.eligible_for_validated_export is True
    assert passed.export_status == "validated_export_disabled_pending_empirical_gate"

    # D) Clean-preservation regression -> no_patch
    clean_cand_regressed = (
        _make_record(clean_run, key=clean_run.expected_keys[0], candidate_id="cand-6", correct=False),
        *clean_cand[1:],
    )
    regressed_report = evaluate_confirmation_gate(
        selection,
        development_run=dev_run,
        confirmation_run=conf_run,
        confirmation_baseline_records=conf_base,
        confirmation_candidate_records=conf_cand,
        clean_run=clean_run,
        clean_baseline_records=clean_base,
        clean_candidate_records=clean_cand_regressed,
        limits=conf_limits,
    )
    assert regressed_report.outcome == "no_patch"
    assert "clean_preservation_correctness_regression" in regressed_report.failure_reasons
    assert regressed_report.eligible_for_validated_export is False


def test_cli_select_development_and_confirm_repair_roundtrip(tmp_path: Path):
    def _write_jsonl(path: Path, records) -> None:
        path.write_text("\n".join(record_to_json(r) for r in records) + "\n", encoding="utf-8")

    dev_run = _make_run("development", 16, prefix="cli-dev", samples_per_item=1)
    conf_run = _make_run("confirmation", 32, prefix="cli-conf", samples_per_item=1)
    clean_run = _make_run("clean_reference", 8, prefix="cli-clean", samples_per_item=1)

    dev_run_path = tmp_path / "dev_run.json"
    conf_run_path = tmp_path / "conf_run.json"
    clean_run_path = tmp_path / "clean_run.json"
    dev_run_path.write_text(dev_run.to_json(), encoding="utf-8")
    conf_run_path.write_text(conf_run.to_json(), encoding="utf-8")
    clean_run_path.write_text(clean_run.to_json(), encoding="utf-8")

    dev_base_path = tmp_path / "dev_base.jsonl"
    dev_cand_path = tmp_path / "dev_cand.jsonl"
    _write_jsonl(dev_base_path, [_make_record(dev_run, key=k, candidate_id="base", correct=(i < 3)) for i, k in enumerate(dev_run.expected_keys)])
    _write_jsonl(dev_cand_path, [_make_record(dev_run, key=k, candidate_id="cand-3", correct=(i < 13)) for i, k in enumerate(dev_run.expected_keys)])

    cand_spec_path = tmp_path / "candidates.json"
    cand_spec_path.write_text(
        json.dumps([{"candidate_id": "cand-3", "alpha": 3.0, "generations_path": str(dev_cand_path), "stored_delta_frobenius_norm": 0.42}]),
        encoding="utf-8",
    )
    sel_out_path = tmp_path / "selection.json"

    old_argv = sys.argv
    try:
        sys.argv = [
            "llm-loop-fix", "select-development",
            "--run-manifest", str(dev_run_path),
            "--expected-run-sha256", dev_run.sha256,
            "--baseline-candidate-id", "base",
            "--baseline-generations", str(dev_base_path),
            "--candidates-json", str(cand_spec_path),
            "--envelope", "profile",
            "--output-json", str(sel_out_path),
        ]
        cli_module.main()
    finally:
        sys.argv = old_argv

    sel_payload = json.loads(sel_out_path.read_text(encoding="utf-8"))
    assert sel_payload["outcome"] == "selected"
    assert sel_payload["selected_candidate_id"] == "cand-3"
    sel_sha = sel_payload["artifact_sha256"]

    conf_base_path = tmp_path / "conf_base.jsonl"
    conf_cand_path = tmp_path / "conf_cand.jsonl"
    clean_base_path = tmp_path / "clean_base.jsonl"
    clean_cand_path = tmp_path / "clean_cand.jsonl"
    _write_jsonl(conf_base_path, [_make_record(conf_run, key=k, candidate_id="base", correct=(i < 5)) for i, k in enumerate(conf_run.expected_keys)])
    _write_jsonl(conf_cand_path, [_make_record(conf_run, key=k, candidate_id="cand-3", correct=(i < 27)) for i, k in enumerate(conf_run.expected_keys)])
    _write_jsonl(clean_base_path, [_make_record(clean_run, key=k, candidate_id="base", correct=True) for k in clean_run.expected_keys])
    _write_jsonl(clean_cand_path, [_make_record(clean_run, key=k, candidate_id="cand-3", correct=True) for k in clean_run.expected_keys])

    conf_out_path = tmp_path / "confirmation.json"
    try:
        sys.argv = [
            "llm-loop-fix", "confirm-repair",
            "--selection-artifact", str(sel_out_path),
            "--expected-selection-sha256", sel_sha,
            "--development-run-manifest", str(dev_run_path),
            "--expected-development-run-sha256", dev_run.sha256,
            "--confirmation-run-manifest", str(conf_run_path),
            "--expected-confirmation-run-sha256", conf_run.sha256,
            "--confirmation-baseline-generations", str(conf_base_path),
            "--confirmation-candidate-generations", str(conf_cand_path),
            "--clean-run-manifest", str(clean_run_path),
            "--expected-clean-run-sha256", clean_run.sha256,
            "--clean-baseline-generations", str(clean_base_path),
            "--clean-candidate-generations", str(clean_cand_path),
            "--baseline-clean-perplexity", "4.0",
            "--candidate-clean-perplexity", "4.2",
            "--envelope", "profile",
            "--output-json", str(conf_out_path),
        ]
        cli_module.main()
    finally:
        sys.argv = old_argv

    conf_payload = json.loads(conf_out_path.read_text(encoding="utf-8"))
    assert conf_payload["outcome"] == "confirmed"
    assert conf_payload["eligible_for_validated_export"] is True
    assert conf_payload["overlap_disjoint"] is True
    assert len(conf_payload["report_sha256"]) == 64
    assert conf_payload["development_run_sha256"] == dev_run.sha256
    assert conf_payload["confirmation_run_sha256"] == conf_run.sha256


def test_confirmation_rejects_clean_run_prompt_overlap():
    dev_run = _make_run("development", 4, prefix="dev-overlap")
    conf_run = _make_run("confirmation", 16, prefix="conf-overlap")
    # Deliberately copy a prompt from development_run into clean_run
    overlapping_clean_items = (
        EvaluationItem(
            item_id="clean-overlap-0",
            source="toy:clean",
            source_revision="1" * 40,
            role="clean_reference",
            prompt=dev_run.dataset.items[0].prompt,
            reference_answer="42",
            evaluator_id="math-verify",
        ),
    )
    clean_run = EvaluationRunIdentity(DatasetManifest(overlapping_clean_items), dev_run.profile, "a" * 40)

    dev_base = tuple(_make_record(dev_run, key=k, candidate_id="base", correct=False) for k in dev_run.expected_keys)
    dev_cand = tuple(_make_record(dev_run, key=k, candidate_id="cand-1", correct=True) for k in dev_run.expected_keys)
    selection = select_development_candidate(
        dev_run,
        dev_base,
        baseline_candidate_id="base",
        candidates=[(CandidateSelectionSpec("cand-1", 1.0), dev_cand)],
    )
    assert selection.outcome == "selected"

    conf_base = tuple(_make_record(conf_run, key=k, candidate_id="base", correct=False) for k in conf_run.expected_keys)
    conf_cand = tuple(_make_record(conf_run, key=k, candidate_id="cand-1", correct=True) for k in conf_run.expected_keys)
    clean_base = tuple(_make_record(clean_run, key=k, candidate_id="base", correct=True) for k in clean_run.expected_keys)
    clean_cand = tuple(_make_record(clean_run, key=k, candidate_id="cand-1", correct=True) for k in clean_run.expected_keys)

    report = evaluate_confirmation_gate(
        selection,
        development_run=dev_run,
        confirmation_run=conf_run,
        confirmation_baseline_records=conf_base,
        confirmation_candidate_records=conf_cand,
        clean_run=clean_run,
        clean_baseline_records=clean_base,
        clean_candidate_records=clean_cand,
        policy=ConfirmationPolicy(min_problems=16),
    )
    assert report.outcome == "validation_failed"
    assert report.overlap_disjoint is False
    assert "clean_preservation_prompt_overlap" in report.failure_reasons


def test_confirmation_gate_rejects_near_duplicate_clean_prompt_overlap():
    dev_run = _make_run("development", 4, prefix="dev-near-dup")
    conf_run = _make_run("confirmation", 16, prefix="conf-near-dup")

    # Near-duplicate of conf_run item 0: differs in exact prompt text (trailing punctuation/case)
    # so exact tuple check passes, but cross-role overlap audit must catch it.
    base_prompt = conf_run.dataset.items[0].prompt
    near_dup_clean_items = (
        EvaluationItem(
            item_id="clean-near-dup-0",
            source="toy:clean",
            source_revision="1" * 40,
            role="clean_reference",
            prompt=f"  {base_prompt.upper()}!  ",
            reference_answer="42",
            evaluator_id="math-verify",
        ),
    )
    clean_run = EvaluationRunIdentity(DatasetManifest(near_dup_clean_items), dev_run.profile, "a" * 40)

    dev_base = tuple(_make_record(dev_run, key=k, candidate_id="base", correct=False) for k in dev_run.expected_keys)
    dev_cand = tuple(_make_record(dev_run, key=k, candidate_id="cand-1", correct=True) for k in dev_run.expected_keys)
    selection = select_development_candidate(
        dev_run,
        dev_base,
        baseline_candidate_id="base",
        candidates=[(CandidateSelectionSpec("cand-1", 1.0), dev_cand)],
    )
    assert selection.outcome == "selected"

    conf_base = tuple(_make_record(conf_run, key=k, candidate_id="base", correct=False) for k in conf_run.expected_keys)
    conf_cand = tuple(_make_record(conf_run, key=k, candidate_id="cand-1", correct=True) for k in conf_run.expected_keys)
    clean_base = tuple(_make_record(clean_run, key=k, candidate_id="base", correct=True) for k in clean_run.expected_keys)
    clean_cand = tuple(_make_record(clean_run, key=k, candidate_id="cand-1", correct=True) for k in clean_run.expected_keys)

    report = evaluate_confirmation_gate(
        selection,
        development_run=dev_run,
        confirmation_run=conf_run,
        confirmation_baseline_records=conf_base,
        confirmation_candidate_records=conf_cand,
        clean_run=clean_run,
        clean_baseline_records=clean_base,
        clean_candidate_records=clean_cand,
        policy=ConfirmationPolicy(min_problems=16),
    )
    assert report.outcome == "validation_failed"
    assert report.overlap_disjoint is False
    assert "clean_preservation_prompt_overlap" in report.failure_reasons


def test_prospective_calibrated_clean_preservation_policy_gates():
    # Default policy preserves strict 0/32 caps and omits min_clean_net_accuracy_gain.
    default_policy = ConfirmationPolicy()
    assert default_policy.max_clean_correctness_regressions == 0
    assert default_policy.max_clean_usability_regressions == 0
    assert default_policy.min_clean_net_accuracy_gain is None
    assert "min_clean_net_accuracy_gain" not in default_policy.to_dict()

    # Prospective calibrated policy hashes cleanly and round-trips through from_dict.
    cal_policy = ConfirmationPolicy(
        min_problems=16,
        max_confirmation_usability_regressions=3,
        max_clean_correctness_regressions=4,
        max_clean_usability_regressions=2,
        min_clean_net_accuracy_gain=0.0,
    )
    assert cal_policy.sha256 != ConfirmationPolicy(min_problems=16).sha256
    assert ConfirmationPolicy.from_dict(cal_policy.to_dict()) == cal_policy

    for bad_val in (float("nan"), float("inf"), -1.5, 1.5, True):
        try:
            ConfirmationPolicy(min_clean_net_accuracy_gain=bad_val)  # type: ignore[arg-type]
        except ValueError:
            pass
        else:
            raise AssertionError(f"Expected ValueError for min_clean_net_accuracy_gain={bad_val!r}")

    dev_run = _make_run("development", 4, prefix="cal-dev", samples_per_item=1)
    conf_run = _make_run("confirmation", 16, prefix="cal-conf", samples_per_item=1)
    clean_run = _make_run("clean_reference", 12, prefix="cal-clean", samples_per_item=1)

    dev_base = tuple(_make_record(dev_run, key=k, candidate_id="base", correct=False) for k in dev_run.expected_keys)
    dev_cand = tuple(_make_record(dev_run, key=k, candidate_id="cand-1", correct=True) for k in dev_run.expected_keys)
    selection = select_development_candidate(
        dev_run,
        dev_base,
        baseline_candidate_id="base",
        candidates=[(CandidateSelectionSpec("cand-1", 1.0), dev_cand)],
    )
    assert selection.outcome == "selected"

    conf_base = tuple(_make_record(conf_run, key=k, candidate_id="base", correct=False) for k in conf_run.expected_keys)
    conf_cand = tuple(_make_record(conf_run, key=k, candidate_id="cand-1", correct=True) for k in conf_run.expected_keys)

    def _run_clean_case(clean_pairs_spec: list[tuple[bool, str, bool, str]]):
        clean_base = tuple(
            _make_record(clean_run, key=k, candidate_id="base", correct=bc, usability=bu)
            for k, (bc, bu, _cc, _cu) in zip(clean_run.expected_keys, clean_pairs_spec)
        )
        clean_cand = tuple(
            _make_record(clean_run, key=k, candidate_id="cand-1", correct=cc, usability=cu)
            for k, (_bc, _bu, cc, cu) in zip(clean_run.expected_keys, clean_pairs_spec)
        )
        return evaluate_confirmation_gate(
            selection,
            development_run=dev_run,
            confirmation_run=conf_run,
            confirmation_baseline_records=conf_base,
            confirmation_candidate_records=conf_cand,
            clean_run=clean_run,
            clean_baseline_records=clean_base,
            clean_candidate_records=clean_cand,
            policy=cal_policy,
        )

    # Case 1: 2 flips + 1 usability regression balanced by 3 rescues -> net +1 (+8.33 pp) -> CONFIRMED.
    pass_spec = [
        (True, "usable", False, "usable"),
        (True, "usable", False, "invalid_format"),
        (False, "usable", True, "usable"),
        (False, "usable", True, "usable"),
        (False, "invalid_format", True, "usable"),
    ] + [(True, "usable", True, "usable")] * 7
    ok_report = _run_clean_case(pass_spec)
    assert ok_report.outcome == "confirmed"
    assert ok_report.failure_reasons == ()
    assert ok_report.eligible_for_validated_export is True

    # Case 2: 2 flips (<=4) but only 1 rescue -> net accuracy drops -> rejected by min_clean_net_accuracy_gain.
    net_drop_spec = [
        (True, "usable", False, "usable"),
        (True, "usable", False, "usable"),
        (False, "usable", True, "usable"),
    ] + [(True, "usable", True, "usable")] * 9
    net_drop_report = _run_clean_case(net_drop_spec)
    assert net_drop_report.outcome == "no_patch"
    assert net_drop_report.failure_reasons == ("clean_preservation_net_accuracy_regression",)

    # Case 3: 5 flips (>4) even with 6 rescues (net +1) -> rejected by max_clean_correctness_regressions.
    too_many_flips_spec = (
        [(True, "usable", False, "usable")] * 5
        + [(False, "usable", True, "usable")] * 6
        + [(True, "usable", True, "usable")]
    )
    flip_cap_report = _run_clean_case(too_many_flips_spec)
    assert flip_cap_report.outcome == "no_patch"
    assert flip_cap_report.failure_reasons == ("clean_preservation_correctness_regression",)

    # Case 4: confirmation usable_regressions <= cap (6) passes when usable_rescues > usable_regressions,
    # and fails with confirmation_net_usability_not_improved when usable_rescues <= usable_regressions.
    r7_policy = ConfirmationPolicy(
        min_problems=16,
        max_confirmation_usability_regressions=6,
        max_clean_correctness_regressions=4,
        max_clean_usability_regressions=2,
        min_clean_net_accuracy_gain=0.0,
    )
    clean_ok_base = tuple(_make_record(clean_run, key=k, candidate_id="base", correct=True, usability="usable") for k in clean_run.expected_keys)
    clean_ok_cand = tuple(_make_record(clean_run, key=k, candidate_id="cand-1", correct=True, usability="usable") for k in clean_run.expected_keys)

    # 12 rescued (usable rescues) vs 2 usable regressions -> net +10 usable -> CONFIRMED.
    conf_net_pos_base = tuple(
        _make_record(conf_run, key=k, candidate_id="base", correct=(i < 2), usability="usable" if i < 2 else "invalid_format")
        for i, k in enumerate(conf_run.expected_keys)
    )
    conf_net_pos_cand = tuple(
        _make_record(conf_run, key=k, candidate_id="cand-1", correct=(i >= 2), usability="usable" if i >= 2 else "invalid_format")
        for i, k in enumerate(conf_run.expected_keys)
    )
    net_pos_report = evaluate_confirmation_gate(
        selection,
        development_run=dev_run,
        confirmation_run=conf_run,
        confirmation_baseline_records=conf_net_pos_base,
        confirmation_candidate_records=conf_net_pos_cand,
        clean_run=clean_run,
        clean_baseline_records=clean_ok_base,
        clean_candidate_records=clean_ok_cand,
        policy=r7_policy,
    )
    assert net_pos_report.outcome == "confirmed"
    assert net_pos_report.failure_reasons == ()

    # 2 usable regressions vs 1 usable rescue (all others already usable) -> net -1 usable -> rejected.
    conf_net_neg_base = tuple(
        _make_record(conf_run, key=k, candidate_id="base", correct=(i < 2), usability="invalid_format" if i == 2 else "usable")
        for i, k in enumerate(conf_run.expected_keys)
    )
    conf_net_neg_cand = tuple(
        _make_record(conf_run, key=k, candidate_id="cand-1", correct=(i >= 2), usability="invalid_format" if i < 2 else "usable")
        for i, k in enumerate(conf_run.expected_keys)
    )
    net_neg_report = evaluate_confirmation_gate(
        selection,
        development_run=dev_run,
        confirmation_run=conf_run,
        confirmation_baseline_records=conf_net_neg_base,
        confirmation_candidate_records=conf_net_neg_cand,
        clean_run=clean_run,
        clean_baseline_records=clean_ok_base,
        clean_candidate_records=clean_ok_cand,
        policy=r7_policy,
    )
    assert net_neg_report.outcome == "no_patch"
    assert "confirmation_net_usability_not_improved" in net_neg_report.failure_reasons

    # Case 5: max_clean_net_usability_drop (prospective Round 9 gate):
    # - 4 usable regressions vs 3 usable rescues (net drop 1 <= 2, raw 4 <= 6) -> CONFIRMED.
    # - 4 usable regressions vs 1 usable rescue (net drop 3 > 2, raw 4 <= 6) -> REJECTED.
    r9_policy = ConfirmationPolicy(
        min_problems=16,
        max_confirmation_usability_regressions=6,
        max_clean_correctness_regressions=4,
        max_clean_usability_regressions=6,
        max_clean_net_usability_drop=2,
        min_clean_net_accuracy_gain=0.0,
    )
    assert r9_policy.to_dict()["max_clean_net_usability_drop"] == 2
    assert ConfirmationPolicy.from_dict(r9_policy.to_dict()) == r9_policy

    def _run_r9_clean(spec):
        cb = tuple(
            _make_record(clean_run, key=k, candidate_id="base", correct=s[0], usability=s[1])
            for k, s in zip(clean_run.expected_keys, spec)
        )
        cc = tuple(
            _make_record(clean_run, key=k, candidate_id="cand-1", correct=s[2], usability=s[3])
            for k, s in zip(clean_run.expected_keys, spec)
        )
        return evaluate_confirmation_gate(
            selection,
            development_run=dev_run,
            confirmation_run=conf_run,
            confirmation_baseline_records=conf_net_pos_base,
            confirmation_candidate_records=conf_net_pos_cand,
            clean_run=clean_run,
            clean_baseline_records=cb,
            clean_candidate_records=cc,
            policy=r9_policy,
        )

    # 12 clean items: 2 wrong->invalid (use reg), 2 corr->invalid (use+corr reg), 3 invalid->corr (use+corr rescue), 5 unchanged.
    r8_like_spec = (
        [(False, "usable", False, "invalid_format")] * 2
        + [(True, "usable", False, "invalid_format")] * 2
        + [(False, "invalid_format", True, "usable")] * 3
        + [(True, "usable", True, "usable")] * 5
    )
    r8_like_report = _run_r9_clean(r8_like_spec)
    assert r8_like_report.outcome == "confirmed"
    assert r8_like_report.failure_reasons == ()

    # 12 clean items: 2 wrong->invalid, 2 corr->invalid, ONLY 1 invalid->corr (net drop 3 > 2), 2 wrong->corr (net acc >= 0), 5 unchanged.
    r7_like_spec = (
        [(False, "usable", False, "invalid_format")] * 2
        + [(True, "usable", False, "invalid_format")] * 2
        + [(False, "invalid_format", True, "usable")] * 1
        + [(False, "usable", True, "usable")] * 2
        + [(True, "usable", True, "usable")] * 5
    )
    r7_like_report = _run_r9_clean(r7_like_spec)
    assert r7_like_report.outcome == "no_patch"
    assert r7_like_report.failure_reasons == ("clean_preservation_net_usability_regression",)
