"""Pure-Python unit and CLI roundtrip tests for WP05-WP07 discovery orchestration, causal controls, and pruning."""

from __future__ import annotations

from dataclasses import replace
import hashlib
import json
from pathlib import Path
import sys
import pytest

from llm_loop_fix import cli
from llm_loop_fix.detector import observe_generation_health
from llm_loop_fix.discovery import (
    TRIAL_CHECKPOINT_SCHEMA_ID,
    assemble_development_candidates,
    compare_causal_controls,
    prune_trial_checkpoint,
    summarize_wp07_discovery,
    write_wp07_budget_contract,
)
from llm_loop_fix.pilot import _digest_dict, export_mit_gsm8k_jsonl
from llm_loop_fix.prepare import prepare_clean_corpus, prepare_gsm8k_train_splits
from llm_loop_fix.records import (
    EvaluationRunIdentity,
    GenerationRecord,
    QualityObservation,
    SampleKey,
    record_to_json,
)


def _dummy_renderer(prompt: str) -> tuple[tuple[int, ...], bool]:
    return (1, 2, 3, 4 + (len(prompt) % 7)), True


def _write_fake_gsm8k_train(path: Path, count: int = 80) -> Path:
    lines = [
        json.dumps(
            {
                "question": f"Train math problem #{i}: what is {i} + 3?",
                "answer": f"Compute {i} + 3 = {i + 3}.\n#### {i + 3}",
            }
        )
        for i in range(count)
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _make_graded_jsonl(
    out_path: Path,
    run: EvaluationRunIdentity,
    contexts: dict[str, tuple[tuple[int, ...], bool]],
    candidate_id: str,
    correct_flags: dict[str, bool],
    loop_flags: dict[str, bool] | None = None,
) -> Path:
    loop_flags = loop_flags or {}
    lines: list[str] = []
    for item in run.dataset.items:
        p_ids, open_think = contexts[item.item_id]
        is_ok = correct_flags[item.item_id]
        is_loop = loop_flags.get(item.item_id, False)
        for s_idx in range(run.profile.samples_per_item):
            quality = QualityObservation(
                extractor_id="source-boxed-v1",
                grader_id=f"{run.profile.grader}-{run.profile.grader_version}",
                extracted_answer=item.reference_answer if is_ok else "99999",
                usability="usable",
                correctness=is_ok,
                grader_status="graded",
            )
            gen_tokens = (
                (10, 11, 12) * 4
                if is_loop
                else (10, 11, 12, run.profile.eos_token_ids[0])
            )
            base_rec = GenerationRecord(
                experiment_id=run.sha256,
                candidate_id=candidate_id,
                profile_id=run.profile.sha256,
                key=SampleKey(item.item_id, s_idx, run.profile.sampling_seed + s_idx),
                prompt_tokens=len(p_ids),
                generated_token_ids=gen_tokens,
                generated_text=(
                    f"done</think>\\boxed{{{item.reference_answer}}}"
                    if is_ok
                    else ("looping forever" if is_loop else "wrong</think>\\boxed{99999}")
                ),
                finish_reason="length" if is_loop else "stop",
                thinking_open_from_prompt=open_think,
                prompt_token_ids=p_ids,
                backend_finish_reason="length" if is_loop else "stop",
                backend_stop_reason=None if is_loop else run.profile.eos_token_ids[0],
                quality=quality,
            )
            health = observe_generation_health(
                base_rec,
                thinking_required=run.profile.thinking,
                profile=run.profile,
            )
            rec = replace(base_rec, health=health)
            lines.append(record_to_json(rec))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


def _write_ppl_receipt(path: Path, run_sha: str, ppl: float) -> Path:
    payload = {
        "schema_version": 1,
        "record_type": "clean_perplexity_receipt",
        "run_sha256": run_sha,
        "prompts_sha256": "b" * 64,
        "model_label": "toy",
        "dtype": "torch.bfloat16",
        "sequence_count": 32,
        "total_predicted_tokens": 256,
        "clean_perplexity": ppl,
        "receipt_sha256": "c" * 64,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, sort_keys=True) + "\n", encoding="utf-8")
    return path


def _make_trial_manifest(trial_dir: Path, candidate_id: str, arm: str) -> dict:
    trial_dir.mkdir(parents=True, exist_ok=True)
    body = {
        "schema": TRIAL_CHECKPOINT_SCHEMA_ID,
        "claim_scope": "unvalidated_trial_candidate_only",
        "repair_acceptance_validated": False,
        "trial_only_unvalidated": True,
        "candidate_id": candidate_id,
        "arm": arm,
        "alpha": 1.0,
        "proposal_sha256": "1" * 64,
        "baseline_sha256": "2" * 64,
        "stored_delta_frobenius_norm": 0.42,
        "bitwise_changed_entries": 128,
        "shards": {},
        "edited_tensors": [],
    }
    body["manifest_sha256"] = _digest_dict(body)
    (trial_dir / "trial_manifest.json").write_text(json.dumps(body, sort_keys=True) + "\n", encoding="utf-8")
    (trial_dir / "config.json").write_text('{"model_type":"qwen3_5"}\n', encoding="utf-8")
    (trial_dir / "model.safetensors").write_bytes(b"FAKE_SAFETENSORS_BYTES" * 100)
    return body


def test_write_wp07_budget_contract_and_cli_roundtrip(tmp_path: Path, monkeypatch, capsys):
    raw_train = _write_fake_gsm8k_train(tmp_path / "raw_train.jsonl", count=80)
    exported = tmp_path / "gsm8k_train.jsonl"
    export_rec_path = tmp_path / "gsm8k_train.export_receipt.json"
    export_mit_gsm8k_jsonl(
        exported,
        split="train",
        local_source=raw_train,
        expected_row_count=80,
        receipt_path=export_rec_path,
    )

    splits_dir = tmp_path / "splits"
    prepare_gsm8k_train_splits(
        exported,
        splits_dir,
        render_prompt_fn=_dummy_renderer,
        diagnostic_count=8,
        development_count=12,
        confirmation_count=16,
        samples_per_item=2,
        seed=0,
    )
    clean_dir = tmp_path / "clean"
    prepare_clean_corpus(
        clean_dir,
        use_builtin_mit_corpus=True,
        render_prompt_fn=_dummy_renderer,
        quarantined_run_manifests=(
            splits_dir / "diagnostic" / "run.json",
            splits_dir / "development" / "run.json",
            splits_dir / "confirmation" / "run.json",
        ),
    )

    devc = tmp_path / "devcontainer.json"
    devc.write_text(
        json.dumps({"image": "nvcr.io/nvidia/vllm@sha256:" + "a" * 64}),
        encoding="utf-8",
    )
    budget_out = tmp_path / "wp07_budget_contract.json"
    contract = write_wp07_budget_contract(
        train_splits_receipt_path=splits_dir / "splits_receipt.json",
        clean_corpus_receipt_path=clean_dir / "clean_corpus_receipt.json",
        export_receipt_path=export_rec_path,
        output_path=budget_out,
        alphas=(0.5, 1.0, 2.0),
        devcontainer_json=devc,
    )
    assert contract.planned_trial_arms == 9
    assert contract.confirmation_item_count == 16
    assert contract.cleanup_policy == "prune_controls_immediately"
    assert contract.repair_acceptance_validated is False
    assert budget_out.is_file()

    # Refuses alpha > 6.0 (exceeds PatchBudget envelope)
    with pytest.raises(ValueError, match="alphas"):
        write_wp07_budget_contract(
            train_splits_receipt_path=splits_dir / "splits_receipt.json",
            clean_corpus_receipt_path=clean_dir / "clean_corpus_receipt.json",
            export_receipt_path=export_rec_path,
            output_path=tmp_path / "bad_budget.json",
            alphas=(7.0,),
            devcontainer_json=devc,
        )

    # CLI roundtrip
    cli_budget = tmp_path / "cli_budget.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "llm-loop-fix",
            "write-discovery-budget",
            "--train-splits-receipt",
            str(splits_dir / "splits_receipt.json"),
            "--clean-corpus-receipt",
            str(clean_dir / "clean_corpus_receipt.json"),
            "--export-receipt",
            str(export_rec_path),
            "--output-json",
            str(cli_budget),
            "--alphas",
            "0.5,1.0",
            "--devcontainer-json",
            str(devc),
        ],
    )
    cli.main()
    parsed = json.loads(capsys.readouterr().out)
    assert parsed["planned_trial_arms"] == 6
    assert cli_budget.is_file()

    # Container-free runtime_label works without ngc_image or devcontainer_json
    native_budget = tmp_path / "native_budget.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "llm-loop-fix",
            "write-discovery-budget",
            "--train-splits-receipt",
            str(splits_dir / "splits_receipt.json"),
            "--clean-corpus-receipt",
            str(clean_dir / "clean_corpus_receipt.json"),
            "--export-receipt",
            str(export_rec_path),
            "--output-json",
            str(native_budget),
            "--runtime-label",
            "native:strict-bf16:vllm:0.20.1",
            "--alphas",
            "0.5,1.0",
        ],
    )
    cli.main()
    native_parsed = json.loads(capsys.readouterr().out)
    assert native_parsed["ngc_image"] is None
    assert native_parsed["runtime_label"] == "native:strict-bf16:vllm:0.20.1"
    assert native_budget.is_file()

    # Refuses when neither ngc_image, devcontainer_json, nor runtime_label is given
    with pytest.raises(ValueError, match="runtime_label"):
        write_wp07_budget_contract(
            train_splits_receipt_path=splits_dir / "splits_receipt.json",
            clean_corpus_receipt_path=clean_dir / "clean_corpus_receipt.json",
            export_receipt_path=export_rec_path,
            output_path=tmp_path / "missing_runtime.json",
            alphas=(0.5,),
        )


def test_assemble_and_compare_causal_controls_verdicts(tmp_path: Path, monkeypatch, capsys):
    raw_train = _write_fake_gsm8k_train(tmp_path / "raw_train.jsonl", count=60)
    splits_dir = tmp_path / "splits"
    splits_rec = prepare_gsm8k_train_splits(
        raw_train,
        splits_dir,
        render_prompt_fn=_dummy_renderer,
        diagnostic_count=4,
        development_count=6,
        confirmation_count=16,
        samples_per_item=1,
        seed=0,
    )
    dev_art = splits_rec.artifacts["development"]
    dev_run = EvaluationRunIdentity.from_json(
        Path(dev_art.run_path).read_text(encoding="utf-8"),
        expected_sha256=dev_art.run_sha256,
        max_bytes=64 * 1048576,
    )
    raw_ctx = json.loads(Path(dev_art.prompts_path).read_text(encoding="utf-8"))
    contexts = {k: (tuple(v[0]), bool(v[1])) for k, v in raw_ctx.items()}
    item_ids = [item.item_id for item in dev_run.dataset.items]

    dev_dir = tmp_path / "dev"
    ppl_dir = tmp_path / "ppl"
    clean_sha = "e" * 64
    _write_ppl_receipt(ppl_dir / "base.perplexity.json", clean_sha, 10.0)

    # Baseline: 2/6 correct, 4/6 looping
    base_correct = {iid: (idx < 2) for idx, iid in enumerate(item_ids)}
    base_loop = {iid: (idx >= 2) for idx, iid in enumerate(item_ids)}
    base_jsonl = _make_graded_jsonl(dev_dir / "base.graded.jsonl", dev_run, contexts, "base", base_correct, base_loop)

    # Alpha 1.0: targeted rescues 3 items (5/6), both controls only rescue 0 (2/6) -> targeted_outperforms_controls
    _make_graded_jsonl(
        dev_dir / "targeted_a1.graded.jsonl",
        dev_run,
        contexts,
        "targeted_a1",
        {iid: (idx < 5) for idx, iid in enumerate(item_ids)},
        {iid: (idx >= 5) for idx, iid in enumerate(item_ids)},
    )
    _make_graded_jsonl(
        dev_dir / "ctrl_dir_a1.graded.jsonl",
        dev_run,
        contexts,
        "ctrl_dir_a1",
        base_correct,
        base_loop,
    )
    _make_graded_jsonl(
        dev_dir / "ctrl_col_a1.graded.jsonl",
        dev_run,
        contexts,
        "ctrl_col_a1",
        base_correct,
        base_loop,
    )
    for cid, ppl in (("targeted_a1", 10.2), ("ctrl_dir_a1", 10.3), ("ctrl_col_a1", 10.4)):
        _write_ppl_receipt(ppl_dir / f"{cid}.perplexity.json", clean_sha, ppl)

    # Alpha 2.0: control beats targeted -> control_matched_or_outperformed_targeted
    _make_graded_jsonl(
        dev_dir / "targeted_a2.graded.jsonl",
        dev_run,
        contexts,
        "targeted_a2",
        {iid: (idx < 3) for idx, iid in enumerate(item_ids)},
        {iid: (idx >= 3) for idx, iid in enumerate(item_ids)},
    )
    _make_graded_jsonl(
        dev_dir / "ctrl_dir_a2.graded.jsonl",
        dev_run,
        contexts,
        "ctrl_dir_a2",
        {iid: (idx < 4) for idx, iid in enumerate(item_ids)},
        {iid: (idx >= 4) for idx, iid in enumerate(item_ids)},
    )
    _make_graded_jsonl(
        dev_dir / "ctrl_col_a2.graded.jsonl",
        dev_run,
        contexts,
        "ctrl_col_a2",
        base_correct,
        base_loop,
    )
    for cid, ppl in (("targeted_a2", 10.5), ("ctrl_dir_a2", 10.5), ("ctrl_col_a2", 10.6)):
        _write_ppl_receipt(ppl_dir / f"{cid}.perplexity.json", clean_sha, ppl)

    trial_receipt_path = tmp_path / "trial_candidates_receipt.json"
    trial_receipt = {
        "schema_version": 1,
        "record_type": "trial_candidate_grid_receipt",
        "repair_acceptance_validated": False,
        "outcome": "materialized",
        "diagnostic_run_sha256": splits_rec.artifacts["diagnostic"].run_sha256,
        "candidates": [
            {"candidate_id": "targeted_a1", "arm": "targeted", "alpha": 1.0, "proposal_sha256": "1" * 64, "stored_delta_frobenius_norm": 0.50},
            {"candidate_id": "ctrl_dir_a1", "arm": "random_direction_control", "alpha": 1.0, "proposal_sha256": "2" * 64, "stored_delta_frobenius_norm": 0.501, "control_metrics": {"total_relative_error": 0.002}},
            {"candidate_id": "ctrl_col_a1", "arm": "random_column_control", "alpha": 1.1, "proposal_sha256": "3" * 64, "stored_delta_frobenius_norm": 0.499, "control_metrics": {"total_relative_error": 0.002}},
            {"candidate_id": "targeted_a2", "arm": "targeted", "alpha": 2.0, "proposal_sha256": "4" * 64, "stored_delta_frobenius_norm": 1.00},
            {"candidate_id": "ctrl_dir_a2", "arm": "random_direction_control", "alpha": 2.0, "proposal_sha256": "5" * 64, "stored_delta_frobenius_norm": 1.005, "control_metrics": {"total_relative_error": 0.005}},
            {"candidate_id": "ctrl_col_a2", "arm": "random_column_control", "alpha": 2.1, "proposal_sha256": "6" * 64, "stored_delta_frobenius_norm": 0.995, "control_metrics": {"total_relative_error": 0.005}},
        ],
    }
    trial_receipt_path.write_text(json.dumps(trial_receipt) + "\n", encoding="utf-8")

    # Assemble targeted-only candidates with clean perplexity verification
    dev_cand_json = tmp_path / "dev_candidates.json"
    specs = assemble_development_candidates(
        trial_receipt_path=trial_receipt_path,
        dev_generations_dir=dev_dir,
        output_json_path=dev_cand_json,
        perplexity_dir=ppl_dir,
        require_clean_perplexity=True,
        expected_clean_run_sha256=clean_sha,
    )
    assert [s["candidate_id"] for s in specs] == ["targeted_a1", "targeted_a2"]
    assert specs[0]["clean_perplexity"] == 10.2

    # Wrong clean_run_sha256 fails closed
    with pytest.raises(ValueError, match="run_sha256 mismatch"):
        assemble_development_candidates(
            trial_receipt_path=trial_receipt_path,
            dev_generations_dir=dev_dir,
            output_json_path=tmp_path / "bad_cands.json",
            perplexity_dir=ppl_dir,
            require_clean_perplexity=True,
            expected_clean_run_sha256="f" * 64,
        )

    # Compare causal controls via CLI roundtrip
    causal_json = tmp_path / "causal.json"
    causal_md = tmp_path / "causal.md"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "llm-loop-fix",
            "compare-causal-controls",
            "--dev-run-manifest",
            dev_art.run_path,
            "--expected-dev-run-sha256",
            dev_art.run_sha256,
            "--baseline-generations",
            str(base_jsonl),
            "--baseline-candidate-id",
            "base",
            "--trial-receipt",
            str(trial_receipt_path),
            "--dev-generations-dir",
            str(dev_dir),
            "--expected-prompt-contexts",
            dev_art.prompts_path,
            "--expected-prompt-contexts-sha256",
            dev_art.prompts_sha256,
            "--perplexity-dir",
            str(ppl_dir),
            "--baseline-perplexity",
            str(ppl_dir / "base.perplexity.json"),
            "--expected-clean-run-sha256",
            clean_sha,
            "--output-json",
            str(causal_json),
            "--output-md",
            str(causal_md),
        ],
    )
    cli.main()
    report = json.loads(capsys.readouterr().out)
    assert report["repair_acceptance_validated"] is False
    assert report["overall_verdict"] == "targeted_outperforms_controls"
    assert report["focus_candidate_id"] == "targeted_a1"
    by_alpha = {g["alpha"]: g for g in report["alpha_groups"]}
    assert by_alpha[1.0]["verdict"] == "targeted_outperforms_controls"
    assert by_alpha[2.0]["verdict"] == "control_matched_or_outperformed_targeted"
    assert causal_md.is_file() and "targeted_outperforms_controls" in causal_md.read_text(encoding="utf-8")

    # Missing control file produces incomplete_controls
    (dev_dir / "ctrl_col_a1.graded.jsonl").unlink()
    incomplete = compare_causal_controls(
        dev_run_manifest_path=dev_art.run_path,
        expected_dev_run_sha256=dev_art.run_sha256,
        baseline_generations_path=base_jsonl,
        baseline_candidate_id="base",
        trial_receipt_path=trial_receipt_path,
        dev_generations_dir=dev_dir,
        output_json_path=tmp_path / "causal_incomplete.json",
    )
    inc_by_alpha = {g["alpha"]: g for g in incomplete["alpha_groups"]}
    assert inc_by_alpha[1.0]["verdict"] == "incomplete_controls"


def test_prune_trial_checkpoint_fail_closed_and_idempotent(tmp_path: Path, monkeypatch, capsys):
    # 1. Refuses pruning a base checkpoint directory lacking trial_manifest.json
    base_dir = tmp_path / "base_ckpt"
    base_dir.mkdir()
    (base_dir / "model.safetensors").write_bytes(b"BASE_WEIGHTS")
    ev1 = tmp_path / "ev.jsonl"
    ev1.write_text('{"ok":true}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="trial_manifest.json"):
        prune_trial_checkpoint(base_dir, required_evidence_paths=[ev1])
    assert (base_dir / "model.safetensors").is_file()

    # 2. Valid trial dir: refuses missing evidence
    trial_dir = tmp_path / "trials" / "ctrl_dir_a1"
    _make_trial_manifest(trial_dir, "ctrl_dir_a1", "random_direction_control")
    with pytest.raises(ValueError, match="missing required evidence"):
        prune_trial_checkpoint(trial_dir, required_evidence_paths=[ev1, tmp_path / "missing.json"])
    assert (trial_dir / "model.safetensors").is_file()

    # 3. Protected candidate ID skips pruning without deleting shards
    skipped = prune_trial_checkpoint(
        trial_dir,
        required_evidence_paths=[ev1],
        protected_candidate_ids=["ctrl_dir_a1"],
    )
    assert skipped["status"] == "skipped_protected"
    assert (trial_dir / "model.safetensors").is_file()

    # 4. Valid CLI prune deletes only *.safetensors, keeps trial_manifest.json + config.json
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "llm-loop-fix",
            "prune-trial-checkpoint",
            "--trial-dir",
            str(trial_dir),
            "--require-evidence",
            str(ev1),
        ],
    )
    cli.main()
    pruned = json.loads(capsys.readouterr().out)
    assert pruned["status"] == "pruned"
    assert pruned["reclaimed_bytes"] == len(b"FAKE_SAFETENSORS_BYTES" * 100)
    assert not (trial_dir / "model.safetensors").exists()
    assert (trial_dir / "trial_manifest.json").is_file()
    assert (trial_dir / "config.json").is_file()
    assert (trial_dir / "pruned_receipt.json").is_file()

    # 5. Idempotent second call
    again = prune_trial_checkpoint(trial_dir, required_evidence_paths=[ev1])
    assert again["status"] == "already_pruned"


def test_summarize_wp07_discovery_abstained_and_confirmed(tmp_path: Path, monkeypatch, capsys):
    budget_path = tmp_path / "budget.json"
    budget_path.write_text(
        json.dumps({
            "schema_version": 1,
            "record_type": "wp07_discovery_budget_contract",
            "experiment_id": "wp07-test",
            "gpu_target": "RTX A3000 (12 GB VRAM, WSL2)",
            "ngc_image": "nvcr.io/nvidia/vllm@sha256:" + "a" * 64,
        }),
        encoding="utf-8",
    )
    abstained_trial = tmp_path / "abstained_trial.json"
    abstained_trial.write_text(
        json.dumps({
            "schema_version": 1,
            "record_type": "trial_candidate_grid_receipt",
            "repair_acceptance_validated": False,
            "outcome": "abstained",
            "abstention_reason": "no_literal_repetition",
            "candidates": [],
        }),
        encoding="utf-8",
    )
    ab_out = tmp_path / "summary_abstained.json"
    ab_md = tmp_path / "summary_abstained.md"
    ab_summary = summarize_wp07_discovery(
        budget_contract_path=budget_path,
        trial_receipt_path=abstained_trial,
        output_json_path=ab_out,
        output_md_path=ab_md,
    )
    assert ab_summary["overall_outcome"] == "abstained_at_localization"
    assert ab_summary["validated_export_enabled"] is False
    assert "no_literal_repetition" in ab_md.read_text(encoding="utf-8")

    # Confirmed path via CLI roundtrip (still keeps validated_export_enabled=False)
    mat_trial = tmp_path / "mat_trial.json"
    mat_trial.write_text(
        json.dumps({
            "schema_version": 1,
            "record_type": "trial_candidate_grid_receipt",
            "repair_acceptance_validated": False,
            "outcome": "materialized",
            "candidates": [{"candidate_id": "targeted_a1", "arm": "targeted"}],
        }),
        encoding="utf-8",
    )
    sel_path = tmp_path / "selection.json"
    sel_path.write_text(
        json.dumps({"outcome": "selected", "selected_candidate_id": "targeted_a1", "selected_alpha": 1.0}),
        encoding="utf-8",
    )
    conf_path = tmp_path / "confirmation.json"
    conf_path.write_text(
        json.dumps({
            "outcome": "confirmed",
            "failure_reasons": [],
            "clean_preservation_summary": {"paired_records": 32},
            "stats": {
                "problem_count": 32,
                "mean_delta": 0.125,
                "ci_lower": 0.04,
                "ci_upper": 0.21,
                "permutation_p_value": 0.002,
            },
        }),
        encoding="utf-8",
    )
    telem_path = tmp_path / "arm.telemetry.json"
    telem_path.write_text(json.dumps({"wall_time_seconds": 120.5, "peak_vram_mib": 7820.0}), encoding="utf-8")
    pruned_path = tmp_path / "pruned_receipt.json"
    pruned_path.write_text(
        json.dumps({"record_type": "trial_checkpoint_prune_receipt", "reclaimed_bytes": 1600000000}),
        encoding="utf-8",
    )
    sum_json = tmp_path / "summary_conf.json"
    sum_md = tmp_path / "summary_conf.md"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "llm-loop-fix",
            "summarize-discovery",
            "--budget-contract",
            str(budget_path),
            "--trial-receipt",
            str(mat_trial),
            "--selection-artifact",
            str(sel_path),
            "--confirmation-report",
            str(conf_path),
            "--telemetry",
            str(telem_path),
            "--pruned-receipt",
            str(pruned_path),
            "--output-json",
            str(sum_json),
            "--output-md",
            str(sum_md),
        ],
    )
    cli.main()
    conf_summary = json.loads(capsys.readouterr().out)
    assert conf_summary["overall_outcome"] == "confirmation_confirmed_export_still_disabled"
    assert conf_summary["validated_export_enabled"] is False
    assert conf_summary["clean_preservation_passed"] is True
    assert conf_summary["hardware_and_disk"]["peak_vram_mib"] == 7820.0
    assert conf_summary["hardware_and_disk"]["reclaimed_bytes"] == 1600000000
    assert hashlib.sha256(sum_json.read_bytes()).hexdigest() is not None
    conf_md_text = sum_md.read_text(encoding="utf-8")
    assert "Confirmation Statistics" in conf_md_text
    assert "nvcr.io/nvidia/vllm@sha256:" in conf_md_text

    # Container-free budget contract carries runtime_label into summary JSON + Markdown
    native_budget = tmp_path / "native_budget.json"
    native_budget.write_text(
        json.dumps({
            "schema_version": 1,
            "record_type": "wp07_discovery_budget_contract",
            "experiment_id": "wp07-native-test",
            "gpu_target": "NVIDIA L4 (24 GB VRAM, Colab)",
            "ngc_image": None,
            "runtime_label": "native:strict-bf16:vllm:0.10.0",
        }),
        encoding="utf-8",
    )
    native_sum_json = tmp_path / "native_summary.json"
    native_sum_md = tmp_path / "native_summary.md"
    native_summary = summarize_wp07_discovery(
        budget_contract_path=native_budget,
        trial_receipt_path=abstained_trial,
        output_json_path=native_sum_json,
        output_md_path=native_sum_md,
    )
    assert native_summary["ngc_image"] is None
    assert native_summary["runtime_label"] == "native:strict-bf16:vllm:0.10.0"
    native_md_text = native_sum_md.read_text(encoding="utf-8")
    assert "native:strict-bf16:vllm:0.10.0" in native_md_text
    assert "**NGC Image**" not in native_md_text


def test_summarize_wp07_discovery_refuses_stale_or_mismatched_confirmation_report(tmp_path: Path):
    dev_sha = "1" * 64
    conf_sha = "2" * 64
    clean_sha = "3" * 64
    sel_sha = "4" * 64
    stale_sel_sha = "5" * 64

    budget_path = tmp_path / "budget.json"
    budget_path.write_text(
        json.dumps({
            "schema_version": 1,
            "record_type": "wp07_discovery_budget_contract",
            "experiment_id": "wp07-bind-test",
            "gpu_target": "NVIDIA L4",
            "ngc_image": None,
            "runtime_label": "native:strict-bf16:vllm:0.10.0",
            "development_run_sha256": dev_sha,
            "confirmation_run_sha256": conf_sha,
            "clean_run_sha256": clean_sha,
        }),
        encoding="utf-8",
    )
    trial_path = tmp_path / "trial.json"
    trial_path.write_text(
        json.dumps({
            "schema_version": 1,
            "record_type": "trial_candidate_grid_receipt",
            "outcome": "materialized",
            "candidates": [{"candidate_id": "targeted_a1", "arm": "targeted"}],
        }),
        encoding="utf-8",
    )
    stale_conf = tmp_path / "confirmation_report.json"
    stale_conf.write_text(
        json.dumps({
            "schema_version": 1,
            "record_type": "wp07_confirmation_report",
            "selection_artifact_sha256": stale_sel_sha,
            "development_run_sha256": dev_sha,
            "confirmation_run_sha256": conf_sha,
            "clean_run_sha256": clean_sha,
            "selected_candidate_id": "targeted_a1",
            "outcome": "confirmed",
            "failure_reasons": [],
        }),
        encoding="utf-8",
    )

    # 1. Selection outcome == no_patch refuses stale confirmation report
    no_patch_sel = tmp_path / "sel_no_patch.json"
    no_patch_sel.write_text(
        json.dumps({
            "schema_version": 1,
            "record_type": "wp07_development_selection",
            "artifact_sha256": sel_sha,
            "development_run_sha256": dev_sha,
            "outcome": "no_patch",
            "selected_candidate_id": None,
        }),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="outcome is 'no_patch'"):
        summarize_wp07_discovery(
            budget_contract_path=budget_path,
            trial_receipt_path=trial_path,
            selection_artifact_path=no_patch_sel,
            confirmation_report_path=stale_conf,
            output_json_path=tmp_path / "out_err.json",
        )
    # Without stale confirmation report, summary cleanly reports development_no_patch
    clean_no_patch = summarize_wp07_discovery(
        budget_contract_path=budget_path,
        trial_receipt_path=trial_path,
        selection_artifact_path=no_patch_sel,
        output_json_path=tmp_path / "out_no_patch.json",
    )
    assert clean_no_patch["overall_outcome"] == "development_no_patch"
    assert clean_no_patch["confirmation_outcome"] == "not_run"

    # 2. Selection outcome == selected refuses confirmation report from a different selection artifact
    selected_sel = tmp_path / "sel_selected.json"
    selected_sel.write_text(
        json.dumps({
            "schema_version": 1,
            "record_type": "wp07_development_selection",
            "artifact_sha256": sel_sha,
            "development_run_sha256": dev_sha,
            "outcome": "selected",
            "selected_candidate_id": "targeted_a1",
            "selected_alpha": 1.0,
        }),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="selection_artifact_sha256"):
        summarize_wp07_discovery(
            budget_contract_path=budget_path,
            trial_receipt_path=trial_path,
            selection_artifact_path=selected_sel,
            confirmation_report_path=stale_conf,
            output_json_path=tmp_path / "out_err2.json",
        )

    # 3. Verify runner.py telemetry fields (elapsed_seconds + peak_vram_bytes) are aggregated accurately
    runner_telem_1 = tmp_path / "arm1.telemetry.json"
    runner_telem_2 = tmp_path / "arm2.telemetry.json"
    runner_telem_1.write_text(
        json.dumps({"elapsed_seconds": 42.5, "peak_vram_bytes": 4 * 1024 * 1024 * 1024}),
        encoding="utf-8",
    )
    runner_telem_2.write_text(
        json.dumps({"elapsed_seconds": 17.5, "peak_vram_bytes": 6 * 1024 * 1024 * 1024}),
        encoding="utf-8",
    )
    telem_md = tmp_path / "out_telem.md"
    telem_summary = summarize_wp07_discovery(
        budget_contract_path=budget_path,
        trial_receipt_path=trial_path,
        selection_artifact_path=selected_sel,
        telemetry_paths=(runner_telem_1, runner_telem_2),
        output_json_path=tmp_path / "out_telem.json",
        output_md_path=telem_md,
    )
    assert telem_summary["hardware_and_disk"]["telemetry_files_count"] == 2
    assert telem_summary["hardware_and_disk"]["total_wall_seconds"] == 60.0
    assert telem_summary["hardware_and_disk"]["peak_vram_mib"] == 6144.0
    assert "## Hardware Telemetry & Disk Hygiene" in telem_md.read_text(encoding="utf-8")
