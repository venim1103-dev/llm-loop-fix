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


def test_localize_target_family_filters_mlp_only_and_attn_only():
    import torch
    import torch.nn as nn
    from llm_loop_fix.localize import localize_loop_culprits
    from llm_loop_fix.probe import TrajectoryActivations

    class _Block(nn.Module):
        def __init__(self, d_model: int, d_mlp: int):
            super().__init__()
            self.self_attn = nn.Module()
            self.self_attn.o_proj = nn.Linear(d_model, d_model, bias=False)
            self.mlp = nn.Module()
            self.mlp.down_proj = nn.Linear(d_mlp, d_model, bias=False)

    class _MiniQwen(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = nn.Module()
            self.model.layers = nn.ModuleList([_Block(4, 6), _Block(4, 6)])

    model = _MiniQwen().eval()
    with torch.no_grad():
        for p in model.parameters():
            p.zero_()
        # Make layer 0 mlp.down_proj strongest (#1), layer 0 self_attn.o_proj second (#2),
        # and layer 1 mlp.down_proj third (#3) — mirroring Round-1 L4 dilution.
        model.model.layers[0].mlp.down_proj.weight[0, :] = 3.0
        model.model.layers[0].self_attn.o_proj.weight[0, :] = 2.5
        model.model.layers[1].mlp.down_proj.weight[0, :] = 1.5
        model.model.layers[1].self_attn.o_proj.weight[0, :] = 0.5

    u = torch.tensor([1.0, 0.0, 0.0, 0.0])
    acts = TrajectoryActivations(
        residual_loop_sum={0: u * 2.0, 1: u * 2.0},
        residual_clean_sum={0: torch.zeros(4), 1: torch.zeros(4)},
        residual_loop_count={0: 2, 1: 2},
        residual_clean_count={0: 2, 1: 2},
        module_input_loop_sum={
            "model.layers.0.mlp.down_proj": torch.ones(6) * 2.0,
            "model.layers.0.self_attn.o_proj": torch.ones(4) * 2.0,
            "model.layers.1.mlp.down_proj": torch.ones(6) * 2.0,
            "model.layers.1.self_attn.o_proj": torch.ones(4) * 2.0,
        },
        module_input_clean_sum={
            "model.layers.0.mlp.down_proj": torch.zeros(6),
            "model.layers.0.self_attn.o_proj": torch.zeros(4),
            "model.layers.1.mlp.down_proj": torch.zeros(6),
            "model.layers.1.self_attn.o_proj": torch.zeros(4),
        },
        module_input_loop_count={
            "model.layers.0.mlp.down_proj": 2,
            "model.layers.0.self_attn.o_proj": 2,
            "model.layers.1.mlp.down_proj": 2,
            "model.layers.1.self_attn.o_proj": 2,
        },
        module_input_clean_count={
            "model.layers.0.mlp.down_proj": 2,
            "model.layers.0.self_attn.o_proj": 2,
            "model.layers.1.mlp.down_proj": 2,
            "model.layers.1.self_attn.o_proj": 2,
        },
    )

    rep_all = localize_loop_culprits(model, acts, top_columns_per_matrix=4, target_family="all")
    assert [c.module_name for c in rep_all.ranked_culprits[:3]] == [
        "model.layers.0.mlp.down_proj",
        "model.layers.0.self_attn.o_proj",
        "model.layers.1.mlp.down_proj",
    ]
    assert rep_all.to_summary_dict()["target_family"] == "all"

    # mlp_only excludes self_attn.o_proj and promotes layer 1 mlp.down_proj to #2.
    rep_mlp = localize_loop_culprits(model, acts, top_columns_per_matrix=4, target_family="mlp_only")
    assert [c.module_name for c in rep_mlp.ranked_culprits] == [
        "model.layers.0.mlp.down_proj",
        "model.layers.1.mlp.down_proj",
    ]
    assert rep_mlp.to_summary_dict()["target_family"] == "mlp_only"

    rep_attn = localize_loop_culprits(model, acts, top_columns_per_matrix=4, target_family="attn_only")
    assert [c.module_name for c in rep_attn.ranked_culprits] == [
        "model.layers.0.self_attn.o_proj",
        "model.layers.1.self_attn.o_proj",
    ]
    assert rep_attn.to_summary_dict()["target_family"] == "attn_only"

    with pytest.raises(ValueError, match="target_family"):
        localize_loop_culprits(model, acts, target_family="bogus")  # type: ignore[arg-type]

    # Model with only MLP projections abstains cleanly when attn_only is requested.
    class _MlpOnlyBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.mlp = nn.Module()
            self.mlp.down_proj = nn.Linear(6, 4, bias=False)

    class _MlpOnlyModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = nn.Module()
            self.model.layers = nn.ModuleList([_MlpOnlyBlock()])

    abstained = localize_loop_culprits(_MlpOnlyModel().eval(), acts, target_family="attn_only")
    assert abstained.abstained is True
    assert abstained.abstention_reason == "no_matching_target_family_modules"
    assert abstained.target_family == "attn_only"


def test_discovery_budget_contract_records_target_family_and_expanded_alphas(tmp_path: Path, monkeypatch, capsys):
    train_sha = "1" * 64
    diag_sha = "2" * 64
    dev_sha = "3" * 64
    conf_sha = "4" * 64
    clean_sha = "5" * 64

    splits_rec = tmp_path / "splits_receipt.json"
    splits_rec.write_text(
        json.dumps({
            "schema_version": 1,
            "record_type": "prepared_gsm8k_train_splits",
            "disjoint_verified": True,
            "source_rows_total": 7473,
            "artifacts": {
                "diagnostic": {"run_sha256": diag_sha, "item_count": 16, "sample_count": 32},
                "development": {"run_sha256": dev_sha, "item_count": 16, "sample_count": 32},
                "confirmation": {"run_sha256": conf_sha, "item_count": 32, "sample_count": 64},
            },
        }),
        encoding="utf-8",
    )
    clean_rec = tmp_path / "clean_receipt.json"
    clean_rec.write_text(
        json.dumps({
            "schema_version": 1,
            "record_type": "prepared_clean_corpus",
            "artifact": {"run_sha256": clean_sha, "item_count": 32, "sample_count": 32},
        }),
        encoding="utf-8",
    )
    export_rec = tmp_path / "export_receipt.json"
    export_rec.write_text(
        json.dumps({
            "schema_version": 1,
            "record_type": "mit_gsm8k_export_receipt",
            "split": "train",
            "license_id": "MIT",
            "row_count": 7473,
            "output_jsonl_sha256": train_sha,
        }),
        encoding="utf-8",
    )
    out_json = tmp_path / "budget_r2.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "llm-loop-fix",
            "write-discovery-budget",
            "--train-splits-receipt",
            str(splits_rec),
            "--clean-corpus-receipt",
            str(clean_rec),
            "--export-receipt",
            str(export_rec),
            "--output-json",
            str(out_json),
            "--runtime-label",
            "native:strict-bf16:vllm:0.34.0",
            "--alphas",
            "1.0,2.0,4.0",
            "--target-family",
            "mlp_only",
        ],
    )
    cli.main()
    payload = json.loads(capsys.readouterr().out)
    assert payload["target_family"] == "mlp_only"
    assert payload["alphas"] == [1.0, 2.0, 4.0]
    assert payload["confirmation_item_count"] == 32
    assert payload["repair_acceptance_validated"] is False

    # Confirm summarize_wp07_discovery propagates target_family.
    trial_path = tmp_path / "trial.json"
    trial_path.write_text(
        json.dumps({
            "schema_version": 1,
            "record_type": "trial_candidate_grid_receipt",
            "repair_acceptance_validated": False,
            "outcome": "abstained",
            "abstention_reason": "no_literal_repetition",
            "target_family": "mlp_only",
            "candidates": [],
        }),
        encoding="utf-8",
    )
    summary = summarize_wp07_discovery(
        budget_contract_path=out_json,
        trial_receipt_path=trial_path,
        output_json_path=tmp_path / "summary.json",
    )
    assert summary["target_family"] == "mlp_only"
    assert summary["validated_export_enabled"] is False


def test_probe_exclude_cap_hit_from_clean_filters_non_span_and_post_span_cap_hits():
    from dataclasses import replace as dc_replace
    import torch
    import torch.nn as nn
    from llm_loop_fix.detector import RepetitionSpec, observe_generation_health
    from llm_loop_fix.probe import collect_recorded_contrastive_activations

    class _Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.mlp = nn.Module()
            self.mlp.down_proj = nn.Linear(4, 4, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.mlp.down_proj(x)

    class _ToyModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = nn.Embedding(64, 4)
            self.model = nn.Module()
            self.model.layers = nn.ModuleList([_Block()])
            self.forward_calls = 0

        def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
            self.forward_calls += 1
            x = self.embed(input_ids)
            for layer in self.model.layers:
                x = layer(x)
            return x

    model = _ToyModel().eval()
    with torch.no_grad():
        # Encode token_id directly into channel 0 so we can read back exact token averages!
        model.embed.weight.zero_()
        for tok in range(64):
            model.embed.weight[tok, 0] = float(tok)
        model.model.layers[0].mlp.down_proj.weight.copy_(torch.eye(4))

    spec = RepetitionSpec(min_period=1, max_period=4, min_repeats=3)
    exp_id, prof_id = "e" * 64, "p" * 64

    def _rec(item_id: str, gen_ids: tuple[int, ...], finish_reason: str) -> GenerationRecord:
        raw = GenerationRecord(
            experiment_id=exp_id,
            candidate_id="base",
            profile_id=prof_id,
            key=SampleKey(item_id, 0, 0),
            prompt_tokens=2,
            generated_token_ids=gen_ids,
            generated_text="ok",
            finish_reason=finish_reason,
            prompt_token_ids=(1, 2),
        )
        health = observe_generation_health(raw, thinking_required=False, repetition_spec=spec)
        return dc_replace(raw, health=health)

    # Record 0: normal clean stop (token value 10.0)
    r_clean = _rec("item-0", (10, 10), "stop")
    # Record 1: 32K cap-hit WITHOUT exact spans (token values 50, 51 -> mean 50.5) — poisons clean mean unless excluded
    r_cap_no_span = _rec("item-1", (50, 51), "length")
    # Record 2: 32K cap-hit WITH exact span [2, 5) (tokens 30, 30, 30):
    # pre-onset prefix [0, 2) = (20, 20), loop span [2, 5) = (30, 30, 30), post-span tail [5, 7) = (60, 60)
    r_cap_with_span = _rec("item-2", (20, 20, 30, 30, 30, 60, 60), "length")
    assert r_clean.health is not None and not r_clean.health.repetition.spans
    assert r_cap_no_span.health is not None and not r_cap_no_span.health.repetition.spans
    assert r_cap_with_span.health is not None and len(r_cap_with_span.health.repetition.spans) == 1

    model.forward_calls = 0
    stats_default = collect_recorded_contrastive_activations(
        model,
        [r_clean, r_cap_no_span, r_cap_with_span],
        convention="observed_token",
        prompt_balanced=True,
        balance_by="item",
        include_post_recovery_clean=True,
        exclude_cap_hit_from_clean=False,
    )
    assert model.forward_calls == 3
    assert stats_default.num_clean_prompts == 2
    assert stats_default.num_looping_prompts == 1
    # Clean item means: item-0 = 10, item-1 = 50.5, item-2 = mean(20,20,60,60)=40 -> average = 100.5/3
    default_clean_mean = (stats_default.residual_clean_sum[0] / stats_default.residual_clean_count[0])[0].item()
    assert default_clean_mean == pytest.approx((10.0 + 50.5 + 40.0) / 3.0)

    model.forward_calls = 0
    stats_excl = collect_recorded_contrastive_activations(
        model,
        [r_clean, r_cap_no_span, r_cap_with_span],
        convention="observed_token",
        prompt_balanced=True,
        balance_by="item",
        include_post_recovery_clean=True,
        exclude_cap_hit_from_clean=True,
    )
    # Forward pass for non-span cap-hit is skipped completely!
    assert model.forward_calls == 2
    assert stats_excl.num_clean_prompts == 1
    assert stats_excl.num_looping_prompts == 1
    # Clean item means: item-0 = 10, item-2 pre-onset only = 20 (post-span 60 excluded) -> average = 15.0
    excl_clean_mean = (stats_excl.residual_clean_sum[0] / stats_excl.residual_clean_count[0])[0].item()
    assert excl_clean_mean == pytest.approx(15.0)
    # Loop mean unchanged = 30.0
    excl_loop_mean = (stats_excl.residual_loop_sum[0] / stats_excl.residual_loop_count[0])[0].item()
    assert excl_loop_mean == pytest.approx(30.0)


def test_localize_matrix_score_top_k_sum_outranks_diffuse_noise():
    import torch
    import torch.nn as nn
    from llm_loop_fix.localize import localize_loop_culprits
    from llm_loop_fix.probe import TrajectoryActivations

    class _Block(nn.Module):
        def __init__(self, d_model: int, d_mlp: int):
            super().__init__()
            self.mlp = nn.Module()
            self.mlp.down_proj = nn.Linear(d_mlp, d_model, bias=False)

    class _MiniModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = nn.Module()
            self.model.layers = nn.ModuleList([_Block(4, 6), _Block(4, 6)])

    model = _MiniModel().eval()
    with torch.no_grad():
        for p in model.parameters():
            p.zero_()
        # Layer 0: diffuse noise across all 6 cols (each col score = 0.4 -> all_pos_sum = 2.4, top-2 sum = 0.8)
        model.model.layers[0].mlp.down_proj.weight[0, :] = 0.4
        # Layer 1: concentrated loop writer in 2 cols (col 0,1 = 0.9, rest 0 -> all_pos_sum = 1.8, top-2 sum = 1.8)
        model.model.layers[1].mlp.down_proj.weight[0, :2] = 0.9

    u = torch.tensor([1.0, 0.0, 0.0, 0.0])
    acts = TrajectoryActivations(
        residual_loop_sum={0: u * 2.0, 1: u * 2.0},
        residual_clean_sum={0: torch.zeros(4), 1: torch.zeros(4)},
        residual_loop_count={0: 2, 1: 2},
        residual_clean_count={0: 2, 1: 2},
        module_input_loop_sum={
            "model.layers.0.mlp.down_proj": torch.ones(6) * 2.0,
            "model.layers.1.mlp.down_proj": torch.ones(6) * 2.0,
        },
        module_input_clean_sum={
            "model.layers.0.mlp.down_proj": torch.zeros(6),
            "model.layers.1.mlp.down_proj": torch.zeros(6),
        },
        module_input_loop_count={
            "model.layers.0.mlp.down_proj": 2,
            "model.layers.1.mlp.down_proj": 2,
        },
        module_input_clean_count={
            "model.layers.0.mlp.down_proj": 2,
            "model.layers.1.mlp.down_proj": 2,
        },
    )

    rep_all_pos = localize_loop_culprits(
        model, acts, top_columns_per_matrix=2, matrix_score_mode="all_pos_sum"
    )
    assert rep_all_pos.ranked_culprits[0].module_name == "model.layers.0.mlp.down_proj"
    assert rep_all_pos.ranked_culprits[0].combined_score == pytest.approx(2.4)
    assert rep_all_pos.ranked_culprits[1].combined_score == pytest.approx(1.8)
    assert rep_all_pos.to_summary_dict()["matrix_score_mode"] == "all_pos_sum"

    rep_top_k = localize_loop_culprits(
        model, acts, top_columns_per_matrix=2, matrix_score_mode="top_k_sum"
    )
    assert rep_top_k.ranked_culprits[0].module_name == "model.layers.1.mlp.down_proj"
    assert rep_top_k.ranked_culprits[0].combined_score == pytest.approx(1.8)
    assert rep_top_k.ranked_culprits[1].module_name == "model.layers.0.mlp.down_proj"
    assert rep_top_k.ranked_culprits[1].combined_score == pytest.approx(0.8)
    assert rep_top_k.to_summary_dict()["matrix_score_mode"] == "top_k_sum"

    with pytest.raises(ValueError, match="matrix_score_mode"):
        localize_loop_culprits(model, acts, matrix_score_mode="bogus")  # type: ignore[arg-type]


def test_budget_contract_and_causal_controls_selected_only_mode(tmp_path: Path, monkeypatch, capsys):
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

    clean_sha = "c" * 64
    clean_rec = tmp_path / "clean_receipt.json"
    clean_rec.write_text(
        json.dumps({
            "schema_version": 1,
            "record_type": "prepared_clean_corpus",
            "artifact": {"run_sha256": clean_sha, "item_count": 32, "sample_count": 32},
        }),
        encoding="utf-8",
    )
    export_rec = tmp_path / "export_receipt.json"
    export_rec.write_text(
        json.dumps({
            "schema_version": 1,
            "record_type": "mit_gsm8k_export_receipt",
            "split": "train",
            "license_id": "MIT",
            "row_count": 60,
            "output_jsonl_sha256": "1" * 64,
        }),
        encoding="utf-8",
    )

    budget_json = tmp_path / "budget_selected_only.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "llm-loop-fix",
            "write-discovery-budget",
            "--train-splits-receipt",
            str(splits_dir / "splits_receipt.json"),
            "--clean-corpus-receipt",
            str(clean_rec),
            "--export-receipt",
            str(export_rec),
            "--output-json",
            str(budget_json),
            "--runtime-label",
            "native:strict-bf16:vllm:0.34.0",
            "--alphas",
            "1.0,2.0",
            "--target-family",
            "mlp_only",
            "--matrix-score",
            "top_k_sum",
            "--exclude-cap-hit-clean",
            "--controls-scope",
            "selected_only",
        ],
    )
    cli.main()
    bud_payload = json.loads(capsys.readouterr().out)
    assert bud_payload["matrix_score_mode"] == "top_k_sum"
    assert bud_payload["exclude_cap_hit_from_clean"] is True
    assert bud_payload["controls_scope"] == "selected_only"

    # Evaluate base, targeted_a1, targeted_a2, and ONLY the selected winner's controls (ctrl_dir_a1 + ctrl_col_a1).
    # Unselected alpha 2.0 controls (ctrl_dir_a2, ctrl_col_a2) are intentionally NOT written to disk.
    dev_dir = tmp_path / "dev"
    ppl_dir = tmp_path / "ppl"
    base_correct = {iid: (idx < 2) for idx, iid in enumerate(item_ids)}
    base_loop = {iid: (idx >= 2) for idx, iid in enumerate(item_ids)}
    base_jsonl = _make_graded_jsonl(dev_dir / "base.graded.jsonl", dev_run, contexts, "base", base_correct, base_loop)
    _make_graded_jsonl(
        dev_dir / "targeted_a1.graded.jsonl",
        dev_run,
        contexts,
        "targeted_a1",
        {iid: (idx < 5) for idx, iid in enumerate(item_ids)},
        {iid: (idx >= 5) for idx, iid in enumerate(item_ids)},
    )
    _make_graded_jsonl(
        dev_dir / "targeted_a2.graded.jsonl",
        dev_run,
        contexts,
        "targeted_a2",
        {iid: (idx < 3) for idx, iid in enumerate(item_ids)},
        {iid: (idx >= 3) for idx, iid in enumerate(item_ids)},
    )
    _make_graded_jsonl(dev_dir / "ctrl_dir_a1.graded.jsonl", dev_run, contexts, "ctrl_dir_a1", base_correct, base_loop)
    _make_graded_jsonl(dev_dir / "ctrl_col_a1.graded.jsonl", dev_run, contexts, "ctrl_col_a1", base_correct, base_loop)
    for cid, ppl in (("base", 10.0), ("targeted_a1", 10.1), ("targeted_a2", 10.2), ("ctrl_dir_a1", 10.2), ("ctrl_col_a1", 10.3)):
        _write_ppl_receipt(ppl_dir / f"{cid}.perplexity.json", clean_sha, ppl)

    trial_receipt_path = tmp_path / "trial_candidates_receipt.json"
    trial_receipt_path.write_text(
        json.dumps({
            "schema_version": 1,
            "record_type": "trial_candidate_grid_receipt",
            "repair_acceptance_validated": False,
            "outcome": "materialized",
            "target_family": "mlp_only",
            "matrix_score_mode": "top_k_sum",
            "exclude_cap_hit_from_clean": True,
            "diagnostic_run_sha256": splits_rec.artifacts["diagnostic"].run_sha256,
            "candidates": [
                {"candidate_id": "targeted_a1", "arm": "targeted", "alpha": 1.0, "proposal_sha256": "1" * 64, "stored_delta_frobenius_norm": 0.50},
                {"candidate_id": "ctrl_dir_a1", "arm": "random_direction_control", "alpha": 1.0, "proposal_sha256": "2" * 64, "stored_delta_frobenius_norm": 0.501, "control_metrics": {"total_relative_error": 0.002}},
                {"candidate_id": "ctrl_col_a1", "arm": "random_column_control", "alpha": 1.08, "proposal_sha256": "3" * 64, "stored_delta_frobenius_norm": 0.499, "control_metrics": {"total_relative_error": 0.002}},
                {"candidate_id": "targeted_a2", "arm": "targeted", "alpha": 2.0, "proposal_sha256": "4" * 64, "stored_delta_frobenius_norm": 1.00},
                {"candidate_id": "ctrl_dir_a2", "arm": "random_direction_control", "alpha": 2.0, "proposal_sha256": "5" * 64, "stored_delta_frobenius_norm": 1.001, "control_metrics": {"total_relative_error": 0.001}},
                {"candidate_id": "ctrl_col_a2", "arm": "random_column_control", "alpha": 2.12, "proposal_sha256": "6" * 64, "stored_delta_frobenius_norm": 0.999, "control_metrics": {"total_relative_error": 0.001}},
            ],
        })
        + "\n",
        encoding="utf-8",
    )

    sel_path = tmp_path / "selection.json"
    sel_path.write_text(
        json.dumps({
            "schema_version": 1,
            "record_type": "wp07_development_selection",
            "artifact_sha256": "a" * 64,
            "development_run_sha256": dev_art.run_sha256,
            "outcome": "selected",
            "selected_candidate_id": "targeted_a1",
            "selected_alpha": 1.0,
        }),
        encoding="utf-8",
    )

    causal_json = tmp_path / "causal.json"
    causal_report = compare_causal_controls(
        dev_run_manifest_path=dev_art.run_path,
        expected_dev_run_sha256=dev_art.run_sha256,
        baseline_generations_path=base_jsonl,
        baseline_candidate_id="base",
        trial_receipt_path=trial_receipt_path,
        dev_generations_dir=dev_dir,
        expected_prompt_contexts_path=dev_art.prompts_path,
        expected_prompt_contexts_sha256=dev_art.prompts_sha256,
        selection_artifact_path=sel_path,
        perplexity_dir=ppl_dir,
        baseline_perplexity_path=ppl_dir / "base.perplexity.json",
        expected_clean_run_sha256=clean_sha,
        output_json_path=causal_json,
    )
    assert causal_report["focus_alpha"] == 1.0
    assert causal_report["focus_candidate_id"] == "targeted_a1"
    assert causal_report["overall_verdict"] == "targeted_outperforms_controls"
    by_alpha = {g["alpha"]: g["verdict"] for g in causal_report["alpha_groups"]}
    assert by_alpha == {1.0: "targeted_outperforms_controls", 2.0: "incomplete_controls"}

    summary = summarize_wp07_discovery(
        budget_contract_path=budget_json,
        trial_receipt_path=trial_receipt_path,
        causal_report_path=causal_json,
        selection_artifact_path=sel_path,
        output_json_path=tmp_path / "summary_sel_only.json",
    )
    assert summary["matrix_score_mode"] == "top_k_sum"
    assert summary["exclude_cap_hit_from_clean"] is True
    assert summary["controls_scope"] == "selected_only"
    assert summary["causal_control_verdict"] == "targeted_outperforms_controls"

    # Verify controls_scope=skip plans targeted-only arms and records max_clean_net_usability_drop.
    skip_budget_json = tmp_path / "budget_skip.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "llm-loop-fix",
            "write-discovery-budget",
            "--train-splits-receipt",
            str(splits_dir / "splits_receipt.json"),
            "--clean-corpus-receipt",
            str(clean_rec),
            "--export-receipt",
            str(export_rec),
            "--output-json",
            str(skip_budget_json),
            "--runtime-label",
            "native:strict-bf16:vllm:0.35.0",
            "--alphas",
            "3.0,4.0",
            "--controls-scope",
            "skip",
            "--max-clean-usability-regressions",
            "6",
            "--max-clean-net-usability-drop",
            "2",
        ],
    )
    cli.main()
    skip_payload = json.loads(capsys.readouterr().out)
    assert skip_payload["controls_scope"] == "skip"
    assert skip_payload["include_norm_matched_controls"] is False
    assert skip_payload["planned_trial_arms"] == 2
    assert skip_payload["max_clean_usability_regressions"] == 6
    assert skip_payload["max_clean_net_usability_drop"] == 2


def test_probe_paired_onset_matches_adjacent_windows_and_truncates_forward_pass():
    from dataclasses import replace as dc_replace
    import torch
    import torch.nn as nn
    from llm_loop_fix.detector import RepetitionSpec, observe_generation_health
    from llm_loop_fix.probe import collect_recorded_contrastive_activations

    class _Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.mlp = nn.Module()
            self.mlp.down_proj = nn.Linear(4, 4, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.mlp.down_proj(x)

    class _ToyModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = nn.Embedding(64, 4)
            self.model = nn.Module()
            self.model.layers = nn.ModuleList([_Block()])
            self.seen_lengths: list[int] = []

        def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
            self.seen_lengths.append(int(input_ids.shape[1]))
            x = self.embed(input_ids)
            for layer in self.model.layers:
                x = layer(x)
            return x

    model = _ToyModel().eval()
    with torch.no_grad():
        model.embed.weight.zero_()
        for tok in range(64):
            model.embed.weight[tok, 0] = float(tok)
        model.model.layers[0].mlp.down_proj.weight.copy_(torch.eye(4))

    spec = RepetitionSpec(min_period=1, max_period=4, min_repeats=3)
    exp_id, prof_id = "e" * 64, "p" * 64

    def _rec(item_id: str, gen_ids: tuple[int, ...], finish_reason: str) -> GenerationRecord:
        raw = GenerationRecord(
            experiment_id=exp_id,
            candidate_id="base",
            profile_id=prof_id,
            key=SampleKey(item_id, 0, 0),
            prompt_tokens=2,
            generated_token_ids=gen_ids,
            generated_text="ok",
            finish_reason=finish_reason,
            prompt_token_ids=(1, 2),
        )
        health = observe_generation_health(raw, thinking_required=False, repetition_spec=spec)
        return dc_replace(raw, health=health)

    # Record 0: clean trajectory (no spans) -> skipped in paired_onset
    r_clean = _rec("item-0", (10, 11, 12, 13), "stop")
    # Record 1: onset at gen idx 6, span [6, 12) (six 30s), trailing [12, 15) (60s).
    # Early prefix [0, 3) = (5, 6, 7), immediate pre-onset [3, 6) = (19, 20, 21) (mean 20.0), loop = (30, ...), tail = (60, 61, 62).
    r_loop = _rec("item-1", (5, 6, 7, 19, 20, 21, 30, 30, 30, 30, 30, 30, 60, 61, 62), "length")
    # Record 2: onset == 0 (no pre-onset clean prefix) -> skipped in paired_onset
    r_onset0 = _rec("item-2", (40, 40, 40, 40), "length")

    assert r_loop.health is not None and r_loop.health.repetition.spans[0].start == 6
    assert r_onset0.health is not None and r_onset0.health.repetition.spans[0].start == 0

    stats = collect_recorded_contrastive_activations(
        model,
        [r_clean, r_loop, r_onset0],
        convention="observed_token",
        prompt_balanced=True,
        balance_by="item",
        contrastive_mode="paired_onset",
        onset_window=3,
    )
    # Only r_loop ran, truncated at prompt(2) + onset(6) + win(3) = 11 tokens (instead of 17)!
    assert model.seen_lengths == [11]
    assert stats.num_looping_prompts == 1
    assert stats.num_clean_prompts == 0
    clean_mean = (stats.residual_clean_sum[0] / stats.residual_clean_count[0])[0].item()
    loop_mean = (stats.residual_loop_sum[0] / stats.residual_loop_count[0])[0].item()
    assert clean_mean == pytest.approx(20.0)
    assert loop_mean == pytest.approx(30.0)

    with pytest.raises(ValueError, match="contrastive_mode"):
        collect_recorded_contrastive_activations(
            model, [r_loop], convention="observed_token", contrastive_mode="bogus"  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError, match="onset_window"):
        collect_recorded_contrastive_activations(
            model, [r_loop], convention="observed_token", contrastive_mode="paired_onset", onset_window=0
        )


def test_localize_column_score_loop_excess_rejects_anti_loop_brakes():
    import torch
    import torch.nn as nn
    from llm_loop_fix.localize import localize_loop_culprits
    from llm_loop_fix.probe import TrajectoryActivations

    class _Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.mlp = nn.Module()
            self.mlp.down_proj = nn.Linear(4, 4, bias=False)

    class _MiniModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = nn.Module()
            self.model.layers = nn.ModuleList([_Block()])

    model = _MiniModel().eval()
    with torch.no_grad():
        model.model.layers[0].mlp.down_proj.weight.zero_()
        # u = [1, 0, 0, 0] -> row 0 sets s_j = u^T W_{:, j}:
        # col 0: s=+1, m_clean=0.0, m_loop=+2.0 -> true loop writer (delta=+2.0, loop_excess=+2.0)
        # col 1: s=-1, m_clean=+5.0, m_loop=+1.0 -> anti-loop brake! (delta=+4.0, loop_excess=-6.0)
        # col 2: s=+1, m_clean=-3.0, m_loop=+1.0 -> mixed clean-heavy anti-loop (delta=+4.0, loop_excess=-2.0)
        # col 3: s=+1, m_clean=+0.5, m_loop=+2.0 -> loop-amplified writer (delta=+1.5, loop_excess=+1.5)
        model.model.layers[0].mlp.down_proj.weight[0, :] = torch.tensor([1.0, -1.0, 1.0, 1.0])

    u = torch.tensor([1.0, 0.0, 0.0, 0.0])
    acts = TrajectoryActivations(
        residual_loop_sum={0: u},
        residual_clean_sum={0: torch.zeros(4)},
        residual_loop_count={0: 1},
        residual_clean_count={0: 1},
        module_input_loop_sum={"model.layers.0.mlp.down_proj": torch.tensor([2.0, 1.0, 1.0, 2.0])},
        module_input_clean_sum={"model.layers.0.mlp.down_proj": torch.tensor([0.0, 5.0, -3.0, 0.5])},
        module_input_loop_count={"model.layers.0.mlp.down_proj": 1},
        module_input_clean_count={"model.layers.0.mlp.down_proj": 1},
    )

    rep_delta = localize_loop_culprits(
        model, acts, top_columns_per_matrix=4, column_score_mode="contrastive_delta"
    )
    # Legacy contrastive_delta puts anti-loop brake col 1 and mixed-sign col 2 at the top!
    assert set(rep_delta.ranked_culprits[0].top_column_indices[:2]) == {1, 2}
    assert rep_delta.ranked_culprits[0].positive_column_count == 4
    assert rep_delta.to_summary_dict()["column_score_mode"] == "contrastive_delta"

    rep_excess = localize_loop_culprits(
        model, acts, top_columns_per_matrix=4, matrix_score_mode="top_k_sum", column_score_mode="loop_excess"
    )
    # loop_excess strictly rejects anti-loop brake col 1 and mixed-sign col 2, keeping ONLY [0, 3]!
    c0 = rep_excess.ranked_culprits[0]
    assert c0.top_column_indices == [0, 3]
    assert c0.top_column_scores == pytest.approx([2.0, 1.5])
    assert c0.positive_column_count == 2
    assert c0.combined_score == pytest.approx(3.5)
    assert rep_excess.to_summary_dict()["column_score_mode"] == "loop_excess"

    with pytest.raises(ValueError, match="column_score_mode"):
        localize_loop_culprits(model, acts, column_score_mode="bogus")  # type: ignore[arg-type]


def test_budget_contract_and_summary_propagate_paired_onset_and_loop_excess(tmp_path: Path, monkeypatch, capsys):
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
    clean_rec = tmp_path / "clean_receipt.json"
    clean_rec.write_text(
        json.dumps({
            "schema_version": 1,
            "record_type": "prepared_clean_corpus",
            "artifact": {"run_sha256": "c" * 64, "item_count": 32, "sample_count": 32},
        }),
        encoding="utf-8",
    )
    export_rec = tmp_path / "export_receipt.json"
    export_rec.write_text(
        json.dumps({
            "schema_version": 1,
            "record_type": "mit_gsm8k_export_receipt",
            "split": "train",
            "license_id": "MIT",
            "row_count": 60,
            "output_jsonl_sha256": "1" * 64,
        }),
        encoding="utf-8",
    )
    budget_json = tmp_path / "budget_r3.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "llm-loop-fix",
            "write-discovery-budget",
            "--train-splits-receipt",
            str(splits_dir / "splits_receipt.json"),
            "--clean-corpus-receipt",
            str(clean_rec),
            "--export-receipt",
            str(export_rec),
            "--output-json",
            str(budget_json),
            "--runtime-label",
            "native:strict-bf16:vllm:0.35.0",
            "--alphas",
            "1.0,2.0,4.0",
            "--target-family",
            "all",
            "--matrix-score",
            "top_k_sum",
            "--column-score",
            "loop_excess",
            "--contrastive-mode",
            "paired_onset",
            "--onset-window",
            "256",
            "--controls-scope",
            "selected_only",
        ],
    )
    cli.main()
    bud_payload = json.loads(capsys.readouterr().out)
    assert bud_payload["column_score_mode"] == "loop_excess"
    assert bud_payload["contrastive_mode"] == "paired_onset"
    assert bud_payload["onset_window"] == 256

    trial_path = tmp_path / "trial.json"
    trial_path.write_text(
        json.dumps({
            "schema_version": 1,
            "record_type": "trial_candidate_grid_receipt",
            "repair_acceptance_validated": False,
            "outcome": "abstained",
            "abstention_reason": "insufficient_contrastive_spans",
            "target_family": "all",
            "matrix_score_mode": "top_k_sum",
            "column_score_mode": "loop_excess",
            "contrastive_mode": "paired_onset",
            "onset_window": 256,
            "diagnostic_run_sha256": splits_rec.artifacts["diagnostic"].run_sha256,
            "candidates": [],
        }),
        encoding="utf-8",
    )
    summary = summarize_wp07_discovery(
        budget_contract_path=budget_json,
        trial_receipt_path=trial_path,
        output_json_path=tmp_path / "summary_r3.json",
    )
    assert summary["column_score_mode"] == "loop_excess"
    assert summary["contrastive_mode"] == "paired_onset"
    assert summary["onset_window"] == 256


def test_v2_greedy_nothink_clean_profile_and_vllm_greedy_sampling(tmp_path: Path, monkeypatch, capsys):
    """Prospective v2_greedy_nothink clean profile sets thinking=False, greedy decoding, and vLLM-compliant top_k=-1."""
    from llm_loop_fix.prepare import V2_CLEAN_MAX_NEW_TOKENS
    from llm_loop_fix.records import EvaluationRunIdentity

    def _nothink_renderer(prompt: str) -> tuple[tuple[int, ...], bool]:
        digest = hashlib.sha256(prompt.encode("utf-8")).digest()
        return tuple(100 + b for b in digest[:8]), False

    clean_v2_dir = tmp_path / "clean_v2"
    rec = prepare_clean_corpus(
        clean_v2_dir,
        use_builtin_mit_corpus=True,
        item_count=4,
        backend="vllm",
        backend_version="0.35.0",
        dtype="bfloat16",
        max_new_tokens=32768,
        max_model_len=34816,
        clean_profile="v2_greedy_nothink",
        render_prompt_fn=_nothink_renderer,
    )
    assert rec.clean_profile == "v2_greedy_nothink"
    ident = EvaluationRunIdentity.from_json(
        (clean_v2_dir / "run.json").read_text(encoding="utf-8"),
        expected_sha256=rec.artifact.run_sha256,
    )
    p = ident.profile
    assert p.thinking is False
    assert p.temperature == 0.0
    assert p.top_p == 1.0
    assert p.top_k == 1
    assert p.presence_penalty == 0.0
    assert p.max_new_tokens == V2_CLEAN_MAX_NEW_TOKENS

    vllm_kw = p.vllm_sampling_kwargs(backend_version="0.35.0")
    assert vllm_kw["temperature"] == 0.0
    assert vllm_kw["top_p"] == 1.0
    assert vllm_kw["top_k"] == -1
    assert vllm_kw["presence_penalty"] == 0.0
    assert vllm_kw["max_tokens"] == V2_CLEAN_MAX_NEW_TOKENS

    # Non-greedy v1_thinking default remains untouched
    clean_v1_dir = tmp_path / "clean_v1"
    rec_v1 = prepare_clean_corpus(
        clean_v1_dir,
        use_builtin_mit_corpus=True,
        item_count=4,
        backend="vllm",
        backend_version="0.35.0",
        dtype="bfloat16",
        max_new_tokens=32768,
        max_model_len=34816,
        render_prompt_fn=_dummy_renderer,
    )
    assert rec_v1.clean_profile == "v1_thinking"
    ident_v1 = EvaluationRunIdentity.from_json(
        (clean_v1_dir / "run.json").read_text(encoding="utf-8"),
        expected_sha256=rec_v1.artifact.run_sha256,
    )
    assert ident_v1.profile.thinking is True
    assert ident_v1.profile.temperature == 0.6
    v1_kw = ident_v1.profile.vllm_sampling_kwargs(backend_version="0.35.0")
    assert v1_kw["top_p"] == 0.95
    assert v1_kw["top_k"] == 20

    with pytest.raises(ValueError, match="clean_profile"):
        prepare_clean_corpus(
            tmp_path / "clean_bad",
            use_builtin_mit_corpus=True,
            clean_profile="bogus",  # type: ignore[arg-type]
            render_prompt_fn=_nothink_renderer,
        )

    # Budget contract and discovery summary propagate clean_profile and max_confirmation_usability_regressions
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
    export_rec = tmp_path / "export_receipt.json"
    export_rec.write_text(
        json.dumps({
            "schema_version": 1,
            "record_type": "mit_gsm8k_export_receipt",
            "split": "train",
            "license_id": "MIT",
            "row_count": 60,
            "output_jsonl_sha256": "1" * 64,
        }),
        encoding="utf-8",
    )
    budget_json = tmp_path / "budget_r4b.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "llm-loop-fix",
            "write-discovery-budget",
            "--train-splits-receipt",
            str(splits_dir / "splits_receipt.json"),
            "--clean-corpus-receipt",
            str(clean_v2_dir / "clean_corpus_receipt.json"),
            "--export-receipt",
            str(export_rec),
            "--output-json",
            str(budget_json),
            "--runtime-label",
            "native:strict-bf16:vllm:0.35.0",
            "--alphas",
            "2.0,4.0,6.0",
            "--column-score",
            "loop_excess",
            "--clean-profile",
            "v2_greedy_nothink",
            "--max-dev-correctness-regression-rate",
            "0.15",
            "--max-dev-usability-regressions",
            "1",
            "--max-confirmation-usability-regressions",
            "3",
            "--max-clean-correctness-regressions",
            "4",
            "--max-clean-usability-regressions",
            "2",
            "--min-clean-net-accuracy-gain",
            "0.0",
        ],
    )
    cli.main()
    bud_payload = json.loads(capsys.readouterr().out)
    assert bud_payload["clean_profile"] == "v2_greedy_nothink"
    assert bud_payload["max_dev_correctness_regression_rate"] == 0.15
    assert bud_payload["max_dev_usability_regressions"] == 1
    assert bud_payload["max_confirmation_usability_regressions"] == 3
    assert bud_payload["max_clean_correctness_regressions"] == 4
    assert bud_payload["max_clean_usability_regressions"] == 2
    assert bud_payload["min_clean_net_accuracy_gain"] == 0.0

    trial_path = tmp_path / "trial_r4b.json"
    trial_path.write_text(
        json.dumps({
            "schema_version": 1,
            "record_type": "trial_candidate_grid_receipt",
            "repair_acceptance_validated": False,
            "outcome": "abstained",
            "abstention_reason": "insufficient_contrastive_spans",
            "diagnostic_run_sha256": splits_rec.artifacts["diagnostic"].run_sha256,
            "candidates": [],
        }),
        encoding="utf-8",
    )
    summary = summarize_wp07_discovery(
        budget_contract_path=budget_json,
        trial_receipt_path=trial_path,
        output_json_path=tmp_path / "summary_r4b.json",
    )
    assert summary["clean_profile"] == "v2_greedy_nothink"
    assert summary["max_dev_correctness_regression_rate"] == 0.15
    assert summary["max_dev_usability_regressions"] == 1
    assert summary["max_confirmation_usability_regressions"] == 3
    assert summary["max_clean_correctness_regressions"] == 4
    assert summary["max_clean_usability_regressions"] == 2
    assert summary["min_clean_net_accuracy_gain"] == 0.0

    # Runner discovery_splits_match enforces CLEAN_PROFILE match and rejects mismatch
    import re
    import subprocess

    repo_root = Path(__file__).resolve().parents[1]
    script_text = (repo_root / "scripts" / "run_native_gpu.sh").read_text(encoding="utf-8")
    match = re.search(r"(discovery_splits_match\(\) \{.*?\n\})", script_text, flags=re.DOTALL)
    assert match is not None

    def _check_splits(clean_dir: Path, clean_profile: str) -> int:
        harness = (
            "set -euo pipefail\n"
            f"REPO_ROOT={json.dumps(str(repo_root))}\n"
            f"PYTHON_BIN={json.dumps(sys.executable)}\n"
            "DIAG_COUNT=4\nDEV_COUNT=6\nCONF_COUNT=16\nSAMPLES_PER_ITEM=1\nSEED=0\n"
            "EFFECTIVE_BACKEND=vllm\nEFFECTIVE_BACKEND_VERSION=0.20.1+7124b12a.nv26.5.50625635\n"
            "EFFECTIVE_DTYPE=bfloat16\nEFFECTIVE_MAX_NEW=32768\nEFFECTIVE_MAX_LEN=34816\n"
            "EXCLUDE_RUN_MANIFESTS=\n"
            f"CLEAN_PROFILE={json.dumps(clean_profile)}\n"
            f"{match.group(1)}\n"
            f"discovery_splits_match {json.dumps(str(splits_dir))} {json.dumps(str(clean_dir))}\n"
        )
        return subprocess.run(["bash", "-c", harness], capture_output=True, text=True, check=False).returncode

    # Build a matching v2 clean corpus with the exact split backend_version for runner reuse verification
    clean_v2_match = tmp_path / "clean_v2_match"
    prepare_clean_corpus(
        clean_v2_match,
        use_builtin_mit_corpus=True,
        item_count=4,
        backend="vllm",
        backend_version="0.20.1+7124b12a.nv26.5.50625635",
        dtype="bfloat16",
        max_new_tokens=32768,
        max_model_len=34816,
        clean_profile="v2_greedy_nothink",
        render_prompt_fn=_nothink_renderer,
    )
    assert _check_splits(clean_v2_match, "v2_greedy_nothink") == 0
    assert _check_splits(clean_v2_match, "v1_thinking") != 0

    assert summary["validated_export_enabled"] is False
