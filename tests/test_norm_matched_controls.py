"""PyTorch tests for post-cast Frobenius norm-matched controls and profile-scaled WP07 grid integration."""

import math
from dataclasses import replace
from types import SimpleNamespace
import pytest
import torch
import torch.nn as nn

from llm_loop_fix.detector import TokenTailSpec, observe_generation_health
from llm_loop_fix.localize import (
    build_norm_matched_random_column_control,
    build_norm_matched_random_direction_control,
    build_random_direction_control,
)
from llm_loop_fix.patch import (
    PatchBudget,
    PatchProposal,
    PatchTarget,
    capture_model_baseline,
)
from llm_loop_fix.records import (
    BatchLimits,
    DatasetManifest,
    EvaluationItem,
    EvaluationProfile,
    EvaluationRunIdentity,
    GenerationRecord,
    QualityObservation,
)
from llm_loop_fix.verify import (
    DevelopmentGridIdentity,
    RecordedBaseline,
    audit_control_perturbations,
)


class _TwoLayerMLPModel(nn.Module):
    def __init__(self, d_out: int = 16, d_in: int = 32, *, seed: int = 42, dtype: torch.dtype = torch.bfloat16):
        super().__init__()
        gen = torch.Generator(device="cpu").manual_seed(seed)
        self.config = SimpleNamespace(model_type="qwen2")
        layers = []
        for _ in range(2):
            block = nn.Module()
            mlp = nn.Module()
            down = nn.Linear(d_in, d_out, bias=False)
            with torch.no_grad():
                down.weight.copy_(torch.randn((d_out, d_in), generator=gen).to(dtype=dtype))
            mlp.down_proj = down
            block.mlp = mlp
            layers.append(block)
        inner = nn.Module()
        inner.layers = nn.ModuleList(layers)
        self.model = inner


def _make_targeted_proposal(model: _TwoLayerMLPModel, *, alpha: float = 3.0, max_alpha: float = 6.0):
    baseline = capture_model_baseline(model)
    params = {t.name: t for t in baseline.tensors if t.kind == "parameter"}
    targets = []
    for layer_idx in (0, 1):
        name = f"model.layers.{layer_idx}.mlp.down_proj.weight"
        d_out = params[name].shape[0]
        u = torch.zeros((d_out,), dtype=torch.float32)
        u[layer_idx] = 1.0
        targets.append(
            PatchTarget(
                parameter=params[name],
                layer_idx=layer_idx,
                direction=tuple(u.tolist()),
                columns=(0, 1, 2, 3),
            )
        )
    budget = PatchBudget(
        max_alpha=max_alpha,
        max_matrices=2,
        max_distinct_layers=2,
        max_touched_entries=2 * 16 * 4,
        max_bitwise_changed_entries=2 * 16 * 4,
        max_matrix_relative_frobenius_change=10.0,
        max_model_relative_frobenius_change=10.0,
    )
    proposal = PatchProposal(baseline=baseline, budget=budget, alpha=alpha, targets=tuple(targets))
    return baseline, proposal


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_norm_matched_orthogonal_random_direction_single_and_multi_layer(dtype):
    model = _TwoLayerMLPModel(d_out=16, d_in=32, seed=101, dtype=dtype)
    baseline, targeted = _make_targeted_proposal(model, alpha=3.0)

    calibrated = build_norm_matched_random_direction_control(
        model, targeted, seed=7, norm_rel_tol=0.02, orthogonalize=True
    )
    # Deterministic on identical seed
    calibrated_again = build_norm_matched_random_direction_control(
        model, targeted, seed=7, norm_rel_tol=0.02, orthogonalize=True
    )
    assert calibrated.sha256 == calibrated_again.sha256
    assert calibrated.total_relative_error <= 0.02
    assert all(err <= 0.02 for _, err in calibrated.per_matrix_relative_errors)
    # Orthogonal to targeted direction per layer
    for t_target, t_ctrl in zip(targeted.targets, calibrated.control_proposal.targets):
        dot = sum(a * b for a, b in zip(t_target.direction, t_ctrl.direction))
        assert abs(dot) < 1e-4

    # Auditor certifies norm matching ONLY when norm_rel_tol is supplied
    legacy_audit = audit_control_perturbations(model, targeted, {"orth": calibrated.control_proposal})
    assert legacy_audit["norm_matching_validated"] is False
    assert capture_model_baseline(model) == baseline

    certified = audit_control_perturbations(
        model, targeted, {"orth": calibrated.control_proposal}, norm_rel_tol=0.02
    )
    assert certified["norm_matching_validated"] is True
    assert certified["causal_utility_measured"] is False
    assert certified["repair_acceptance_validated"] is False
    assert certified["controls"][0]["within_norm_tolerance"] is True
    assert certified["controls"][0]["stored_norm_relative_error"] <= 0.02
    assert capture_model_baseline(model) == baseline

    # Uncalibrated control fails tight tolerance
    uncal = build_random_direction_control(targeted, seed=7)
    uncal_audit = audit_control_perturbations(model, targeted, {"uncal": uncal}, norm_rel_tol=0.005)
    assert uncal_audit["norm_matching_validated"] is False
    assert capture_model_baseline(model) == baseline


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_norm_matched_random_column_control_and_unmatchable_budget_refusal(dtype):
    model = _TwoLayerMLPModel(d_out=16, d_in=32, seed=202, dtype=dtype)
    baseline, multi = _make_targeted_proposal(model, alpha=1.5, max_alpha=6.0)
    # Single-layer proposal ensures exact scalar-alpha random-column calibration
    single = PatchProposal(
        baseline=baseline,
        budget=multi.budget,
        alpha=1.5,
        targets=(multi.targets[0],),
    )
    calibrated = build_norm_matched_random_column_control(model, single, seed=13, norm_rel_tol=0.02)
    assert calibrated.total_relative_error <= 0.02
    audit = audit_control_perturbations(
        model, single, {"rand_cols": calibrated.control_proposal}, norm_rel_tol=0.02
    )
    assert audit["norm_matching_validated"] is True
    assert capture_model_baseline(model) == baseline

    # Make 8 columns huge and remaining 24 tiny so random 8-column draws cannot match at max_alpha=1.0
    with torch.no_grad():
        w = model.model.layers[0].mlp.down_proj.weight
        w.fill_(0.001)
        w[0, :8] = 50.0
    hard_base = capture_model_baseline(model)
    p = next(t for t in hard_base.tensors if t.name == "model.layers.0.mlp.down_proj.weight")
    u = (1.0,) + (0.0,) * 15
    hard_budget = PatchBudget(1.0, 1, 1, 16 * 8, 16 * 8, 10.0, 10.0)
    hard_target = PatchProposal(
        baseline=hard_base,
        budget=hard_budget,
        alpha=1.0,
        targets=(PatchTarget(p, 0, u, tuple(range(8))),),
    )
    with pytest.raises(ValueError, match="Failed to calibrate random-column control"):
        build_norm_matched_random_column_control(model, hard_target, seed=1, norm_rel_tol=0.01, max_draws=8)
    assert capture_model_baseline(model) == hard_base


def test_development_grid_profile_envelope_and_select_candidate_bridge():
    model = _TwoLayerMLPModel(d_out=16, d_in=32, seed=303, dtype=torch.float32)
    baseline, prop_a = _make_targeted_proposal(model, alpha=1.0)
    prop_b = PatchProposal(baseline=baseline, budget=prop_a.budget, alpha=2.5, targets=prop_a.targets)

    profile = EvaluationProfile(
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
        samples_per_item=1,
    )
    tail_spec = TokenTailSpec(
        tokenizer_repo=profile.tokenizer_repo,
        tokenizer_revision=profile.tokenizer_revision,
        whitespace_token_ids=(99,),
        eos_token_ids=profile.eos_token_ids,
        min_run_tokens=2,
        max_tokens=profile.max_new_tokens,
    )
    items = tuple(
        EvaluationItem(
            item_id=f"dev-scale-{i:02d}",
            source="openai/gsm8k",
            source_revision="e53f048856ff4f594e959d75785d2c2d37b678ee",
            prompt=f"Scaled dev problem {i}",
            reference_answer=str(i),
            evaluator_id="math-verify",
            role="development",
            subject="development",
        )
        for i in range(24)
    )
    run = EvaluationRunIdentity(DatasetManifest(items), profile, "c" * 40)
    limits = BatchLimits.for_run(run)
    grid = DevelopmentGridIdentity(run, (prop_b, prop_a), limits=limits)

    def _rec(key, cid, ok):
        base_rec = GenerationRecord(
            experiment_id=run.sha256,
            candidate_id=cid,
            profile_id=profile.sha256,
            key=key,
            prompt_tokens=2,
            generated_token_ids=(5, 248046),
            generated_text="ok </think>\\boxed{1}",
            finish_reason="stop",
            quality=QualityObservation("src", "math-verify-0.9.0", "1", "usable", ok, "graded"),
            thinking_open_from_prompt=True,
            prompt_token_ids=(1, 2),
        )
        health = observe_generation_health(
            base_rec,
            thinking_required=profile.thinking,
            tail_spec=tail_spec,
            profile=profile,
        )
        return replace(base_rec, health=health)

    base_cid = grid.baseline_candidate_id
    id_a, id_b = (i.proposal_candidate_id for i in grid.candidate_identities)
    base_recs = tuple(_rec(k, base_cid, i < 4) for i, k in enumerate(run.expected_keys))
    cand_a_recs = tuple(_rec(k, id_a, i < 12) for i, k in enumerate(run.expected_keys))
    cand_b_recs = tuple(_rec(k, id_b, i < 20) for i, k in enumerate(run.expected_keys))
    contexts = tuple((item.item_id, (1, 2), True) for item in items)

    # RecordedBaseline scales past 16 records when profile limits are supplied
    cached = RecordedBaseline(run, baseline, base_recs, contexts, limits=limits)
    reused = cached.records_for_grid(
        grid, expected_sha256=cached.sha256, expected_prompt_contexts={i.item_id: ((1, 2), True) for i in items}
    )
    assert len(reused) == 24

    artifact = grid.select_candidate(
        reused,
        {id_a: cand_a_recs, id_b: cand_b_recs},
        expected_prompt_contexts={i.item_id: ((1, 2), True) for i in items},
    )
    assert artifact.outcome == "selected"
    assert artifact.development_grid_sha256 == grid.sha256
    assert artifact.selected_candidate_id == id_b
    assert math.isclose(artifact.selected_alpha, 2.5)


def test_measure_recorded_clean_perplexity_deterministic_and_fail_closed():
    from llm_loop_fix.verify import measure_recorded_clean_perplexity

    class _TinyCausalLM(nn.Module):
        def __init__(self, vocab: int = 32, hidden: int = 16):
            super().__init__()
            torch.manual_seed(77)
            self.embed = nn.Embedding(vocab, hidden)
            self.head = nn.Linear(hidden, vocab)

        def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
            return self.head(self.embed(input_ids))

    model = _TinyCausalLM().eval()
    profile = EvaluationProfile(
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
        max_new_tokens=64,
        max_model_len=128,
        samples_per_item=1,
    )
    clean_items = tuple(
        EvaluationItem(
            item_id=f"clean-{i:02d}",
            source="llm-loop-fix:builtin-mit-clean-v1",
            source_revision="d" * 40,
            role="clean_reference",
            prompt=f"Clean fact {i}",
            reference_answer=str(i),
            evaluator_id="math-verify",
        )
        for i in range(4)
    )
    clean_run = EvaluationRunIdentity(DatasetManifest(clean_items), profile, "e" * 40)
    contexts = {f"clean-{i:02d}": ((1, 2, 3, 4 + i, 5), True) for i in range(4)}

    r1 = measure_recorded_clean_perplexity(model, clean_run, contexts, model_label="tiny-offline")
    r2 = measure_recorded_clean_perplexity(model, clean_run, contexts, model_label="tiny-offline")
    assert r1.clean_perplexity == r2.clean_perplexity
    assert math.isfinite(r1.clean_perplexity) and r1.clean_perplexity >= 1.0
    assert r1.sequence_count == 4
    assert r1.total_predicted_tokens == 16
    assert r1.sha256 == r2.sha256
    assert r1.run_sha256 == clean_run.sha256

    # Non-clean_reference run must be refused fail-closed.
    dev_item = EvaluationItem(
        item_id="dev-00",
        source="openai/gsm8k",
        source_revision="e53f048856ff4f594e959d75785d2c2d37b678ee",
        role="development",
        prompt="Dev item",
        reference_answer="1",
        evaluator_id="math-verify",
    )
    dev_run = EvaluationRunIdentity(DatasetManifest((dev_item,)), profile, "e" * 40)
    with pytest.raises(ValueError, match="clean_reference"):
        measure_recorded_clean_perplexity(model, dev_run, {"dev-00": ((1, 2, 3), True)})


def test_materialize_trial_checkpoint_preserves_untouched_and_mtp_tensors(tmp_path):
    import json
    from safetensors.torch import save_file as save_safetensors

    from llm_loop_fix.manifest import TRIAL_CHECKPOINT_SCHEMA, materialize_trial_checkpoint
    from llm_loop_fix.replay import audit_safetensors

    model = _TwoLayerMLPModel(d_out=16, d_in=32, seed=404, dtype=torch.bfloat16).eval()
    _, proposal = _make_targeted_proposal(model, alpha=2.0)

    base_dir = tmp_path / "base_ckpt"
    base_dir.mkdir()
    tensors = {name: param.detach().cpu().contiguous() for name, param in model.named_parameters()}
    tensors["mtp.0.weight"] = torch.arange(32, dtype=torch.bfloat16).reshape(4, 8)
    save_safetensors(tensors, str(base_dir / "model.safetensors"))
    (base_dir / "config.json").write_text('{"model_type": "qwen2"}\n', encoding="utf-8")

    before_audit = audit_safetensors(base_dir / "model.safetensors")
    out_dir = tmp_path / "trial_targeted"
    manifest = materialize_trial_checkpoint(
        base_checkpoint_dir=base_dir,
        proposal=proposal,
        output_dir=out_dir,
        candidate_id="targeted_a2",
        arm="targeted",
    )

    assert manifest["schema"] == TRIAL_CHECKPOINT_SCHEMA
    assert manifest["repair_acceptance_validated"] is False
    assert manifest["trial_only_unvalidated"] is True
    assert manifest["candidate_id"] == "targeted_a2"
    assert manifest["bitwise_changed_entries"] > 0
    assert manifest["stored_delta_frobenius_norm"] > 0.0
    assert (out_dir / "config.json").read_text(encoding="utf-8") == '{"model_type": "qwen2"}\n'

    disk_manifest = json.loads((out_dir / "trial_manifest.json").read_text(encoding="utf-8"))
    assert disk_manifest["manifest_sha256"] == manifest["manifest_sha256"]

    after_trial = audit_safetensors(out_dir / "model.safetensors")
    after_base = audit_safetensors(base_dir / "model.safetensors")
    # Immutable base shard remained untouched.
    assert after_base["file_sha256"] == before_audit["file_sha256"]
    # Untouched MTP tensor stayed byte-for-byte identical.
    assert after_trial["tensors"]["mtp.0.weight"] == before_audit["tensors"]["mtp.0.weight"]
    # Both targeted tensors changed to exact manifest hashes.
    for edited in manifest["edited_tensors"]:
        name = edited["checkpoint_name"]
        assert after_trial["tensors"][name]["sha256"] == edited["edited_sha256"]
        assert edited["edited_sha256"] != edited["base_sha256"]

    # Refuses overwriting an existing trial directory.
    with pytest.raises(FileExistsError):
        materialize_trial_checkpoint(
            base_checkpoint_dir=base_dir,
            proposal=proposal,
            output_dir=out_dir,
            candidate_id="targeted_a2",
            arm="targeted",
        )


def test_build_trial_candidate_grid_materializes_targeted_and_controls(tmp_path):
    import json
    from safetensors.torch import save_file as save_safetensors

    from llm_loop_fix.detector import RepetitionSpec
    from llm_loop_fix.records import SampleKey
    from llm_loop_fix.replay import audit_safetensors
    from llm_loop_fix.verify import build_trial_candidate_grid

    class _TinyGridBlock(nn.Module):
        def __init__(self, hidden: int = 8):
            super().__init__()
            self.mlp = nn.Module()
            self.mlp.down_proj = nn.Linear(hidden, hidden, bias=False)
            with torch.no_grad():
                self.mlp.down_proj.weight.copy_(0.5 * torch.eye(hidden) + 0.25 * torch.ones(hidden, hidden))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + self.mlp.down_proj(x)

    class _TinyGridModel(nn.Module):
        def __init__(self, vocab: int = 16, hidden: int = 8):
            super().__init__()
            self.embed = nn.Embedding(vocab, hidden)
            with torch.no_grad():
                self.embed.weight.zero_()
                for tok in (5, 6, 7):
                    self.embed.weight[tok, 0] = 2.0
                    self.embed.weight[tok, 1] = 2.0
                for tok in (2, 3, 4):
                    self.embed.weight[tok, 2] = 1.0
            self.layers = nn.ModuleList([_TinyGridBlock(hidden), _TinyGridBlock(hidden)])

        def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
            h = self.embed(input_ids)
            for layer in self.layers:
                h = layer(h)
            return h

    model = _TinyGridModel().eval()
    base_dir = tmp_path / "base_grid_ckpt"
    base_dir.mkdir()
    tensors = {name: param.detach().cpu().contiguous() for name, param in model.named_parameters()}
    tensors["mtp.0.weight"] = torch.ones((2, 4), dtype=torch.float32) * 3.0
    save_safetensors(tensors, str(base_dir / "model.safetensors"))
    before_audit = audit_safetensors(base_dir / "model.safetensors")

    profile = EvaluationProfile(
        track="validated_repair",
        task="gsm8k",
        model_repo="toy/model",
        model_revision="b" * 40,
        tokenizer_repo="toy/model",
        tokenizer_revision="b" * 40,
        chat_template_sha256="c" * 64,
        backend="vllm",
        backend_version="0.20.1",
        grader="math-verify",
        grader_version="0.9.0",
        dependency_lock_sha256="d" * 64,
        eos_token_ids=(15,),
        samples_per_item=1,
        max_new_tokens=32,
        max_model_len=64,
    )
    diag_items = (
        EvaluationItem("clean", "toy:diag", "a" * 40, "diagnostic", "clean", "4", evaluator_id="math-verify"),
        EvaluationItem("loop", "toy:diag", "a" * 40, "diagnostic", "loop", "4", evaluator_id="math-verify"),
    )
    diag_run = EvaluationRunIdentity(DatasetManifest(diag_items), profile, "e" * 40)
    contexts = {"clean": ((1,), True), "loop": ((1,), True)}
    records = (
        GenerationRecord(
            diag_run.sha256, "base", profile.sha256, SampleKey("clean", 0, 0),
            1, (2, 3, 4, 15), r"ok</think>\boxed{4}", "stop",
            thinking_open_from_prompt=True, prompt_token_ids=(1,),
            backend_finish_reason="stop", backend_stop_reason=15,
        ),
        GenerationRecord(
            diag_run.sha256, "base", profile.sha256, SampleKey("loop", 0, 0),
            1, (2, 3) + (5, 6, 7) * 3, "looping", "length",
            thinking_open_from_prompt=True, prompt_token_ids=(1,),
            backend_finish_reason="length", backend_stop_reason=None,
        ),
    )

    out_dir = tmp_path / "grid_out"
    receipt = build_trial_candidate_grid(
        model,
        base_checkpoint_dir=base_dir,
        diagnostic_run=diag_run,
        diagnostic_records=records,
        output_dir=out_dir,
        candidate_id="base",
        expected_prompt_contexts=contexts,
        alphas=(0.5,),
        top_k_matrices=1,
        top_k_columns=2,
        include_norm_matched_controls=True,
        control_seed=7,
        repetition_spec=RepetitionSpec(min_period=3, min_repeats=3, max_tokens=32),
    )
    assert receipt["outcome"] == "materialized"
    assert receipt["repair_acceptance_validated"] is False
    assert len(receipt["candidates"]) == 3
    arms = {c["arm"] for c in receipt["candidates"]}
    assert arms == {"targeted", "random_direction_control", "random_column_control"}
    assert (out_dir / "trial_candidates_receipt.json").is_file()
    dev_template = json.loads((out_dir / "development_candidates.template.json").read_text(encoding="utf-8"))
    assert len(dev_template) == 1 and dev_template[0]["candidate_id"] == "targeted_a0p5"

    for cand in receipt["candidates"]:
        trial_audit = audit_safetensors(f"{cand['checkpoint_dir']}/model.safetensors")
        assert trial_audit["tensors"]["mtp.0.weight"] == before_audit["tensors"]["mtp.0.weight"]

    # Non-diagnostic (development) run manifest must fail closed to prevent leakage.
    dev_run = EvaluationRunIdentity(
        DatasetManifest((EvaluationItem("dev0", "toy:dev", "a" * 40, "development", "q", "4", evaluator_id="math-verify"),)),
        profile,
        "e" * 40,
    )
    with pytest.raises(ValueError, match="pure diagnostic"):
        build_trial_candidate_grid(
            model,
            base_checkpoint_dir=base_dir,
            diagnostic_run=dev_run,
            diagnostic_records=(),
            output_dir=tmp_path / "bad_grid",
            candidate_id="base",
            expected_prompt_contexts={"dev0": ((1,), True)},
            alphas=(0.5,),
        )



def test_materialize_trial_checkpoint_preserves_untouched_and_mtp_tensors(tmp_path):
    import json
    from safetensors.torch import save_file as save_safetensors

    from llm_loop_fix.manifest import TRIAL_CHECKPOINT_SCHEMA, materialize_trial_checkpoint
    from llm_loop_fix.replay import audit_safetensors

    model = _TwoLayerMLPModel(d_out=16, d_in=32, seed=404, dtype=torch.bfloat16).eval()
    _, proposal = _make_targeted_proposal(model, alpha=2.0)

    base_dir = tmp_path / "base_ckpt"
    base_dir.mkdir()
    tensors = {name: param.detach().cpu().contiguous() for name, param in model.named_parameters()}
    tensors["mtp.0.weight"] = torch.arange(32, dtype=torch.bfloat16).reshape(4, 8)
    save_safetensors(tensors, str(base_dir / "model.safetensors"))
    (base_dir / "config.json").write_text('{"model_type": "qwen2"}\n', encoding="utf-8")

    before_audit = audit_safetensors(base_dir / "model.safetensors")
    out_dir = tmp_path / "trial_targeted"
    manifest = materialize_trial_checkpoint(
        base_checkpoint_dir=base_dir,
        proposal=proposal,
        output_dir=out_dir,
        candidate_id="targeted_a2",
        arm="targeted",
    )

    assert manifest["schema"] == TRIAL_CHECKPOINT_SCHEMA
    assert manifest["repair_acceptance_validated"] is False
    assert manifest["trial_only_unvalidated"] is True
    assert manifest["candidate_id"] == "targeted_a2"
    assert manifest["bitwise_changed_entries"] > 0
    assert manifest["stored_delta_frobenius_norm"] > 0.0
    assert (out_dir / "config.json").read_text(encoding="utf-8") == '{"model_type": "qwen2"}\n'

    disk_manifest = json.loads((out_dir / "trial_manifest.json").read_text(encoding="utf-8"))
    assert disk_manifest["manifest_sha256"] == manifest["manifest_sha256"]

    after_trial = audit_safetensors(out_dir / "model.safetensors")
    after_base = audit_safetensors(base_dir / "model.safetensors")
    # Immutable base shard remained untouched.
    assert after_base["file_sha256"] == before_audit["file_sha256"]
    # Untouched MTP tensor stayed byte-for-byte identical.
    assert after_trial["tensors"]["mtp.0.weight"] == before_audit["tensors"]["mtp.0.weight"]
    # Both targeted tensors changed to exact manifest hashes.
    for edited in manifest["edited_tensors"]:
        name = edited["checkpoint_name"]
        assert after_trial["tensors"][name]["sha256"] == edited["edited_sha256"]
        assert edited["edited_sha256"] != edited["base_sha256"]

    # Refuses overwriting an existing trial directory.
    with pytest.raises(FileExistsError):
        materialize_trial_checkpoint(
            base_checkpoint_dir=base_dir,
            proposal=proposal,
            output_dir=out_dir,
            candidate_id="targeted_a2",
            arm="targeted",
        )


def test_build_trial_candidate_grid_materializes_targeted_and_controls(tmp_path):
    import json
    from safetensors.torch import save_file as save_safetensors

    from llm_loop_fix.detector import RepetitionSpec
    from llm_loop_fix.records import SampleKey
    from llm_loop_fix.replay import audit_safetensors
    from llm_loop_fix.verify import build_trial_candidate_grid

    class _TinyGridBlock(nn.Module):
        def __init__(self, hidden: int = 8):
            super().__init__()
            self.mlp = nn.Module()
            self.mlp.down_proj = nn.Linear(hidden, hidden, bias=False)
            with torch.no_grad():
                self.mlp.down_proj.weight.copy_(0.5 * torch.eye(hidden) + 0.25 * torch.ones(hidden, hidden))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + self.mlp.down_proj(x)

    class _TinyGridModel(nn.Module):
        def __init__(self, vocab: int = 16, hidden: int = 8):
            super().__init__()
            self.embed = nn.Embedding(vocab, hidden)
            with torch.no_grad():
                self.embed.weight.zero_()
                for tok in (5, 6, 7):
                    self.embed.weight[tok, 0] = 2.0
                    self.embed.weight[tok, 1] = 2.0
                for tok in (2, 3, 4):
                    self.embed.weight[tok, 2] = 1.0
            self.layers = nn.ModuleList([_TinyGridBlock(hidden), _TinyGridBlock(hidden)])

        def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
            h = self.embed(input_ids)
            for layer in self.layers:
                h = layer(h)
            return h

    model = _TinyGridModel().eval()
    base_dir = tmp_path / "base_grid_ckpt"
    base_dir.mkdir()
    tensors = {name: param.detach().cpu().contiguous() for name, param in model.named_parameters()}
    tensors["mtp.0.weight"] = torch.ones((2, 4), dtype=torch.float32) * 3.0
    save_safetensors(tensors, str(base_dir / "model.safetensors"))
    before_audit = audit_safetensors(base_dir / "model.safetensors")

    profile = EvaluationProfile(
        track="validated_repair",
        task="gsm8k",
        model_repo="toy/model",
        model_revision="b" * 40,
        tokenizer_repo="toy/model",
        tokenizer_revision="b" * 40,
        chat_template_sha256="c" * 64,
        backend="vllm",
        backend_version="0.20.1",
        grader="math-verify",
        grader_version="0.9.0",
        dependency_lock_sha256="d" * 64,
        eos_token_ids=(15,),
        samples_per_item=1,
        max_new_tokens=32,
        max_model_len=64,
    )
    diag_items = (
        EvaluationItem("clean", "toy:diag", "a" * 40, "diagnostic", "clean", "4", evaluator_id="math-verify"),
        EvaluationItem("loop", "toy:diag", "a" * 40, "diagnostic", "loop", "4", evaluator_id="math-verify"),
    )
    diag_run = EvaluationRunIdentity(DatasetManifest(diag_items), profile, "e" * 40)
    contexts = {"clean": ((1,), True), "loop": ((1,), True)}
    records = (
        GenerationRecord(
            diag_run.sha256, "base", profile.sha256, SampleKey("clean", 0, 0),
            1, (2, 3, 4, 15), r"ok</think>\boxed{4}", "stop",
            thinking_open_from_prompt=True, prompt_token_ids=(1,),
            backend_finish_reason="stop", backend_stop_reason=15,
        ),
        GenerationRecord(
            diag_run.sha256, "base", profile.sha256, SampleKey("loop", 0, 0),
            1, (2, 3) + (5, 6, 7) * 3, "looping", "length",
            thinking_open_from_prompt=True, prompt_token_ids=(1,),
            backend_finish_reason="length", backend_stop_reason=None,
        ),
    )

    out_dir = tmp_path / "grid_out"
    receipt = build_trial_candidate_grid(
        model,
        base_checkpoint_dir=base_dir,
        diagnostic_run=diag_run,
        diagnostic_records=records,
        output_dir=out_dir,
        candidate_id="base",
        expected_prompt_contexts=contexts,
        alphas=(0.5,),
        top_k_matrices=1,
        top_k_columns=2,
        include_norm_matched_controls=True,
        control_seed=7,
        repetition_spec=RepetitionSpec(min_period=3, min_repeats=3, max_tokens=32),
    )
    assert receipt["outcome"] == "materialized"
    assert receipt["repair_acceptance_validated"] is False
    assert len(receipt["candidates"]) == 3
    arms = {c["arm"] for c in receipt["candidates"]}
    assert arms == {"targeted", "random_direction_control", "random_column_control"}
    assert (out_dir / "trial_candidates_receipt.json").is_file()
    dev_template = json.loads((out_dir / "development_candidates.template.json").read_text(encoding="utf-8"))
    assert len(dev_template) == 1 and dev_template[0]["candidate_id"] == "targeted_a0p5"

    for cand in receipt["candidates"]:
        trial_audit = audit_safetensors(f"{cand['checkpoint_dir']}/model.safetensors")
        assert trial_audit["tensors"]["mtp.0.weight"] == before_audit["tensors"]["mtp.0.weight"]

    # Non-diagnostic (development) run manifest must fail closed to prevent leakage.
    dev_run = EvaluationRunIdentity(
        DatasetManifest((EvaluationItem("dev0", "toy:dev", "a" * 40, "development", "q", "4", evaluator_id="math-verify"),)),
        profile,
        "e" * 40,
    )
    with pytest.raises(ValueError, match="pure diagnostic"):
        build_trial_candidate_grid(
            model,
            base_checkpoint_dir=base_dir,
            diagnostic_run=dev_run,
            diagnostic_records=(),
            output_dir=tmp_path / "bad_grid",
            candidate_id="base",
            expected_prompt_contexts={"dev0": ((1,), True)},
            alphas=(0.5,),
        )


