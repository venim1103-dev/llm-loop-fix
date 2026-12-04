"""Unit tests for P1-2 probing/discovery unification and hardened legacy edit-manifest validation."""

from dataclasses import replace
import pytest
import torch
import torch.nn as nn

from llm_loop_fix.detector import RepetitionSpec, TokenTailSpec, observe_generation_health
from llm_loop_fix.manifest import MANIFEST_SCHEMA, digest_object, validate_edit_manifest
from llm_loop_fix.patch import PatchBudget, PatchConfig, capture_model_baseline
from llm_loop_fix.probe import (
    ProbeCaptureBudget,
    collect_recorded_contrastive_activations,
    find_transformer_layers,
)
from llm_loop_fix.records import (
    DatasetManifest,
    EvaluationItem,
    EvaluationProfile,
    EvaluationRunIdentity,
    GenerationRecord,
    SampleKey,
)
from llm_loop_fix.verify import run_recorded_alpha_sweep, run_recorded_discovery_trial


class _TinyBlock(nn.Module):
    def __init__(self, hidden: int = 4):
        super().__init__()
        self.mlp = nn.Module()
        self.mlp.down_proj = nn.Linear(hidden, hidden, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.mlp.down_proj(x)


class _ToyRecognizedModel(nn.Module):
    """Minimal recognized transformer stack with deterministic token embeddings."""

    def __init__(self, vocab: int = 32, hidden: int = 4):
        super().__init__()
        self.embed = nn.Embedding(vocab, hidden)
        with torch.no_grad():
            self.embed.weight.zero_()
            for idx in range(vocab):
                self.embed.weight[idx, idx % hidden] = float(idx + 1)
        self.layers = nn.ModuleList([_TinyBlock(hidden), _TinyBlock(hidden)])
        with torch.no_grad():
            for layer in self.layers:
                layer.mlp.down_proj.weight.copy_(torch.eye(hidden) * 0.25)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        h = self.embed(input_ids)
        for layer in self.layers:
            h = layer(h)
        return h


class _UnrecognizedModuleListModel(nn.Module):
    """Model exposing only an unrecognized nested ModuleList (e.g., vision encoder blocks)."""

    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(16, 4)
        self.vision_encoder = nn.Module()
        self.vision_encoder.blocks = nn.ModuleList([_TinyBlock(4)])

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        h = self.embed(input_ids)
        for blk in self.vision_encoder.blocks:
            h = blk(h)
        return h


def _make_record(item_id: str, sample_idx: int, prompt_ids: tuple[int, ...], gen_ids: tuple[int, ...], rep_spec: RepetitionSpec) -> GenerationRecord:
    rec = GenerationRecord(
        experiment_id="p12-exp",
        candidate_id="base",
        profile_id="a" * 64,
        key=SampleKey(item_id, sample_idx, 0),
        prompt_tokens=len(prompt_ids),
        prompt_token_ids=prompt_ids,
        generated_token_ids=gen_ids,
        generated_text="text",
        finish_reason="stop",
    )
    return replace(rec, health=observe_generation_health(rec, thinking_required=False, repetition_spec=rep_spec))


def test_find_transformer_layers_fail_closed_refuses_arbitrary_modulelist():
    model = _UnrecognizedModuleListModel().eval()
    assert len(find_transformer_layers(model, allow_fallback=True)) == 1
    with pytest.raises(ValueError, match="without fallback"):
        find_transformer_layers(model, allow_fallback=False)

    rep_spec = RepetitionSpec(min_period=3, min_repeats=3, max_tokens=64)
    rec = _make_record("i0", 0, (1, 2), (3, 4, 5, 6), rep_spec)
    with pytest.raises(ValueError, match="without fallback"):
        collect_recorded_contrastive_activations(model, [rec], convention="observed_token")


def test_recorded_probe_post_recovery_clean_spans_and_per_item_balancing():
    model = _ToyRecognizedModel().eval()
    rep_spec = RepetitionSpec(min_period=3, min_repeats=3, max_tokens=64)

    # 2 pre-loop tokens + 9 loop tokens [(2, 11)] + 3 post-recovery clean tokens [(11, 14)].
    rec_recover = _make_record("item-r", 0, (1, 2), (3, 4) + (5, 6, 7) * 3 + (8, 9, 10), rep_spec)
    assert [(s.start, s.end) for s in rec_recover.health.repetition.spans] == [(2, 11)]

    pre_only = collect_recorded_contrastive_activations(
        model, [rec_recover], convention="observed_token", prompt_balanced=False,
        include_post_recovery_clean=False,
    )
    with_recovery = collect_recorded_contrastive_activations(
        model, [rec_recover], convention="observed_token", prompt_balanced=False,
        include_post_recovery_clean=True,
    )
    assert pre_only.residual_clean_count[1] == 2
    assert with_recovery.residual_clean_count[1] == 5
    assert pre_only.residual_loop_count[1] == 9
    assert with_recovery.residual_loop_count[1] == 9

    # Problem-level balancing: item-a has 3 samples, item-b has 1 sample.
    batch = [
        _make_record("item-a", 0, (1, 2), (3, 4, 5, 6), rep_spec),
        _make_record("item-a", 1, (1, 2), (3, 4, 5, 6), rep_spec),
        _make_record("item-a", 2, (1, 2), (3, 4, 5, 6), rep_spec),
        _make_record("item-b", 0, (1, 2), (11, 12, 13, 14), rep_spec),
    ]
    item_bal = collect_recorded_contrastive_activations(
        model, batch, convention="observed_token", prompt_balanced=True, balance_by="item",
    )
    sample_bal = collect_recorded_contrastive_activations(
        model, batch, convention="observed_token", prompt_balanced=True, balance_by="sample",
    )
    assert item_bal.residual_clean_count[1] == 2
    assert sample_bal.residual_clean_count[1] == 4
    # Item-balanced mean must give item-a and item-b equal 50/50 weight, distinct from 75/25 sample weight.
    mean_item = item_bal.residual_clean_sum[1] / float(item_bal.residual_clean_count[1])
    mean_sample = sample_bal.residual_clean_sum[1] / float(sample_bal.residual_clean_count[1])
    assert not torch.allclose(mean_item, mean_sample)


class _ToyDiscoveryModel(nn.Module):
    """Toy 2-layer model where only column 0 of layer 1 down_proj writes positively along the loop direction."""

    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(16, 4)
        with torch.no_grad():
            self.embed.weight.zero_()
            # Loop tokens (5,6,7) drive feature 0; clean tokens (2,3,4) stay near 0.
            for tok in (5, 6, 7):
                self.embed.weight[tok, 0] = 2.0
            for tok in (2, 3, 4):
                self.embed.weight[tok, 1] = 1.0
        self.layers = nn.ModuleList([_TinyBlock(4), _TinyBlock(4)])
        with torch.no_grad():
            self.layers[0].mlp.down_proj.weight.zero_()
            self.layers[1].mlp.down_proj.weight.zero_()
            # Only column 0 has positive writer score (u.W[:,0]*delta_in[0] > 0); column 1 is negative, 2..3 are zero.
            self.layers[1].mlp.down_proj.weight[0, 0] = 1.0
            self.layers[1].mlp.down_proj.weight[0, 1] = 0.5

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        h = self.embed(input_ids)
        for layer in self.layers:
            h = layer(h)
        return h


def test_recorded_discovery_trial_tail_spec_flexible_min_cols_and_alpha_sweep():
    model = _ToyDiscoveryModel().eval()
    before = capture_model_baseline(model)
    items = (
        EvaluationItem("clean", "toy:dev", "a" * 40, "development", "clean", "4", evaluator_id="math-verify-0.9.0"),
        EvaluationItem("loop", "toy:dev", "a" * 40, "development", "loop", "4", evaluator_id="math-verify-0.9.0"),
    )
    profile = EvaluationProfile(
        track="validated_repair", task="gsm8k", model_repo="toy/model", model_revision="b" * 40,
        tokenizer_repo="toy/model", tokenizer_revision="b" * 40, chat_template_sha256="c" * 64,
        backend="vllm", backend_version="0.20.1", grader="math-verify", grader_version="0.9.0",
        dependency_lock_sha256="d" * 64, eos_token_ids=(15,), samples_per_item=1,
        max_new_tokens=32, max_model_len=64,
    )
    run = EvaluationRunIdentity(DatasetManifest(items), profile, "e" * 40)
    contexts = {"clean": ((1,), True), "loop": ((1,), True)}
    rep_spec = RepetitionSpec(min_period=3, min_repeats=3, max_tokens=32)
    tail_spec = TokenTailSpec(
        tokenizer_repo="toy/model", tokenizer_revision="b" * 40,
        eos_token_ids=(15,), whitespace_token_ids=(14,), min_run_tokens=2,
    )
    probe_budget = ProbeCaptureBudget(4, 64, 256, 512, 8192)
    budget = PatchBudget(2.0, 1, 2, 16, 16, 1.0, 1.0)
    cfg = PatchConfig(alpha=1.0, top_k_matrices=1, top_k_columns=2, baseline=before, budget=budget)

    def make_records(active_model: nn.Module, candidate_id: str):
        w00 = float(active_model.layers[1].mlp.down_proj.weight[0, 0].item())
        edited = w00 < 0.99
        return (
            GenerationRecord(
                run.sha256, candidate_id, profile.sha256, SampleKey("clean", 0, 0),
                1, (2, 3, 4, 15), r"ok</think>\boxed{4}", "stop",
                thinking_open_from_prompt=True, prompt_token_ids=(1,),
                backend_finish_reason="stop", backend_stop_reason=15,
            ),
            GenerationRecord(
                run.sha256, candidate_id, profile.sha256, SampleKey("loop", 0, 0),
                1, (2, 3, 4, 15) if edited else (2, 3) + (5, 6, 7) * 3 + (14, 14),
                r"fixed</think>\boxed{4}" if edited else "looping",
                "stop" if edited else "length",
                thinking_open_from_prompt=True, prompt_token_ids=(1,),
                backend_finish_reason="stop" if edited else "length",
                backend_stop_reason=15 if edited else None,
            ),
        )

    # Default min_positive_columns (= top_k_columns = 2) abstains because only 1 column is positive.
    abstained = run_recorded_discovery_trial(
        model, run, make_records, expected_prompt_contexts=contexts,
        repetition_spec=rep_spec, tail_spec=tail_spec, probe_budget=probe_budget,
        position_convention="observed_token", patch_config=cfg,
    )
    assert abstained.outcome == "abstained"

    # Explicit min_positive_columns=1 succeeds and attaches TokenTailSpec observations.
    observed = run_recorded_discovery_trial(
        model, run, make_records, expected_prompt_contexts=contexts,
        repetition_spec=rep_spec, tail_spec=tail_spec, probe_budget=probe_budget,
        position_convention="observed_token", patch_config=cfg,
        min_positive_columns=1, include_post_recovery_clean=True,
    )
    assert observed.outcome == "trial_observed"
    assert all(orig.health.token_tail is not None and cand.health.token_tail is not None for orig, cand in observed.pairs)
    loop_orig, loop_cand = {orig.key.item_id: (orig, cand) for orig, cand in observed.pairs}["loop"]
    assert loop_orig.health.token_tail.meets_threshold is True
    assert loop_cand.health.token_tail.meets_threshold is False
    assert capture_model_baseline(model) == before

    # Multi-alpha sweep runs both alphas from exact restored zero baseline.
    seen_candidates: list[str] = []

    def tracking_cb(active_model: nn.Module, candidate_id: str):
        seen_candidates.append(candidate_id)
        return make_records(active_model, candidate_id)

    sweep = run_recorded_alpha_sweep(
        model, run, tracking_cb, expected_prompt_contexts=contexts,
        repetition_spec=rep_spec, tail_spec=tail_spec, probe_budget=probe_budget,
        position_convention="observed_token", patch_config=cfg,
        alphas=(0.5, 1.0), min_positive_columns=1,
    )
    assert len(sweep) == 2
    assert [t.proposal.alpha for t in sweep] == [0.5, 1.0]
    assert len(seen_candidates) == 3  # 1 baseline + 2 candidate alphas
    assert capture_model_baseline(model) == before

    # Mid-sweep exception must restore exact baseline weights.
    call_count = 0

    def crashing_cb(active_model: nn.Module, candidate_id: str):
        nonlocal call_count
        call_count += 1
        if call_count == 3:
            raise RuntimeError("boom on second alpha")
        return make_records(active_model, candidate_id)

    with pytest.raises(RuntimeError, match="boom on second alpha"):
        run_recorded_alpha_sweep(
            model, run, crashing_cb, expected_prompt_contexts=contexts,
            repetition_spec=rep_spec, probe_budget=probe_budget,
            position_convention="observed_token", patch_config=cfg,
            alphas=(0.5, 1.0), min_positive_columns=1,
        )
    assert capture_model_baseline(model) == before


def _valid_legacy_manifest() -> dict:
    body = {
        "schema": MANIFEST_SCHEMA,
        "model_id": "toy/model",
        "prompts_sha256": None,
        "intervention": {
            "formula": "W_new = W_orig - alpha * outer(u, mask_K * (u @ W_orig))",
            "mode": "top_k_columns",
            "alpha": 1.0,
            "top_k_matrices": 1,
            "top_k_columns": 2,
            "sparse_column_fraction": 0.05,
        },
        "summary": {
            "total_model_params": 100,
            "touched_params": 8,
            "bitwise_changed_params": 6,
            "touched_percentage": 8.0,
            "modified_modules": ["layers.1.mlp.down_proj"],
        },
        "edited_matrices": [
            {
                "module_name": "layers.1.mlp.down_proj",
                "layer_idx": 1,
                "shape": [4, 4],
                "num_selected_columns": 2,
                "selected_columns": [0, 1],
                "touched_entries": 8,
                "bitwise_changed_entries": 6,
                "relative_frobenius_change": 0.1,
                "pre_edit_sha256": "1" * 64,
                "post_edit_sha256": "2" * 64,
            }
        ],
    }
    body["manifest_sha256"] = digest_object(body)
    return body


@pytest.mark.parametrize("defect", [
    "summary_touched_mismatch",
    "summary_changed_mismatch",
    "modified_modules_mismatch",
    "changed_without_digest_diff",
    "unchanged_with_digest_diff",
    "invalid_intervention_mode",
    "nonfinite_alpha",
    "invalid_sparse_fraction",
])
def test_validate_edit_manifest_hardened_invariants(defect):
    valid = _valid_legacy_manifest()
    validate_edit_manifest(valid)

    bad = _valid_legacy_manifest()
    del bad["manifest_sha256"]
    if defect == "summary_touched_mismatch":
        bad["summary"]["touched_params"] = 10
    elif defect == "summary_changed_mismatch":
        bad["summary"]["bitwise_changed_params"] = 5
    elif defect == "modified_modules_mismatch":
        bad["summary"]["modified_modules"] = ["layers.0.mlp.down_proj"]
    elif defect == "changed_without_digest_diff":
        bad["edited_matrices"][0]["post_edit_sha256"] = bad["edited_matrices"][0]["pre_edit_sha256"]
    elif defect == "unchanged_with_digest_diff":
        bad["edited_matrices"][0]["bitwise_changed_entries"] = 0
        bad["summary"]["bitwise_changed_params"] = 0
    elif defect == "invalid_intervention_mode":
        bad["intervention"]["mode"] = "unknown_mode"
    elif defect == "nonfinite_alpha":
        bad["intervention"]["alpha"] = float("nan")
    elif defect == "invalid_sparse_fraction":
        bad["intervention"]["sparse_column_fraction"] = 1.5
    bad["manifest_sha256"] = "0" * 64 if defect == "nonfinite_alpha" else digest_object(bad)

    with pytest.raises(ValueError):
        validate_edit_manifest(bad)
