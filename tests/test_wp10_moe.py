"""Unit tests for WP10 Slice 3 Sparse MoE generalization (pure-Python + PyTorch synthetic MoE)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from llm_loop_fix.cloud import diagnose_environment
from llm_loop_fix.export import write_safetensors_pure
from llm_loop_fix.moe import (
    MODEL_PRESETS,
    TARGET_FAMILIES,
    classify_residual_writer,
    detect_local_checkpoint_eos_token_ids,
    extract_routed_expert_index,
    inspect_moe_checkpoint_layout,
    is_checkpoint_mlp_writer_tensor,
    is_routed_expert_module,
    is_shared_expert_module,
    model_slug_for_repo,
    module_matches_target_family,
    target_family_includes_routed_experts,
)
from llm_loop_fix.runner import _audit_checkpoint_tensors
from llm_loop_fix.staging import stage_hf_model


def test_moe_writer_classification_and_target_family_filters():
    # Dense Qwen3.5 / Llama
    assert classify_residual_writer("model.language_model.layers.19.mlp.down_proj") == "dense_mlp"
    assert classify_residual_writer("model.language_model.layers.19.mlp.down_proj.weight") == "dense_mlp"
    assert classify_residual_writer("model.language_model.layers.11.self_attn.o_proj") == "attn"
    assert classify_residual_writer("model.language_model.layers.5.linear_attn.out_proj") == "attn"

    # Qwen3.5-35B-A3B / Qwen4 MoE hybrid (shared expert + fused 3D experts + gate)
    shared = "model.language_model.layers.12.mlp.shared_expert.down_proj"
    shared_gate = "model.language_model.layers.12.mlp.shared_expert_gate"
    fused_routed = "model.language_model.layers.12.mlp.experts.down_proj"
    unfused_routed = "model.layers.12.mlp.experts.17.down_proj"
    mixtral_routed = "model.layers.4.block_sparse_moe.experts.3.w2.weight"
    deepseek_shared = "model.layers.6.mlp.shared_experts.down_proj.weight"

    assert classify_residual_writer(shared) == "shared_mlp"
    assert is_shared_expert_module(shared) is True
    assert is_routed_expert_module(shared) is False

    assert classify_residual_writer(deepseek_shared) == "shared_mlp"
    assert classify_residual_writer(shared_gate) == "other"

    assert classify_residual_writer(fused_routed) == "routed_expert"
    assert is_routed_expert_module(fused_routed) is True
    assert extract_routed_expert_index(fused_routed) is None

    assert classify_residual_writer(unfused_routed) == "routed_expert"
    assert extract_routed_expert_index(unfused_routed) == 17

    assert classify_residual_writer(mixtral_routed) == "routed_expert"
    assert extract_routed_expert_index(mixtral_routed) == 3

    # Default "all" covers always-active dense/shared/attn writers, safely excluding sparse routed experts!
    assert module_matches_target_family("model.language_model.layers.19.mlp.down_proj", "all") is True
    assert module_matches_target_family(shared, "all") is True
    assert module_matches_target_family("model.language_model.layers.11.self_attn.o_proj", "all") is True
    assert module_matches_target_family(unfused_routed, "all") is False
    assert module_matches_target_family(fused_routed, "all") is False

    # Specialized families
    assert module_matches_target_family(shared, "mlp_only") is True
    assert module_matches_target_family(shared, "shared_mlp_only") is True
    assert module_matches_target_family("model.language_model.layers.19.mlp.down_proj", "shared_mlp_only") is False
    assert module_matches_target_family(unfused_routed, "routed_experts_only") is True
    assert module_matches_target_family(shared, "routed_experts_only") is False
    assert module_matches_target_family(unfused_routed, "all_with_experts") is True
    assert module_matches_target_family(shared, "all_with_experts") is True
    assert module_matches_target_family("model.language_model.layers.11.self_attn.o_proj", "all_with_experts") is True

    assert target_family_includes_routed_experts("all") is False
    assert target_family_includes_routed_experts("shared_mlp_only") is False
    assert target_family_includes_routed_experts("routed_experts_only") is True
    assert target_family_includes_routed_experts("all_with_experts") is True
    assert len(TARGET_FAMILIES) == 6


def test_moe_checkpoint_layout_audit_and_doctor_summary(tmp_path: Path):
    # Synthetic Qwen3.5-35B-A3B style checkpoint directory (shared expert + fused 3D experts + MTP)
    ckpt = tmp_path / "qwen35_35b_moe_fixture"
    ckpt.mkdir()
    (ckpt / "config.json").write_text(
        json.dumps(
            {
                "model_type": "qwen3_5_moe",
                "architectures": ["Qwen3_5MoeForConditionalGeneration"],
                "text_config": {
                    "model_type": "qwen3_5_moe_text",
                    "num_experts": 256,
                    "num_experts_per_tok": 8,
                },
            }
        ),
        encoding="utf-8",
    )
    (ckpt / "tokenizer_config.json").write_text(json.dumps({"eos_token": "<|im_end|>"}), encoding="utf-8")

    # 2 bytes per BF16 element
    tensors_to_write = {
        "model.language_model.layers.0.linear_attn.out_proj.weight": ("BF16", [8, 8], b"\x00\x3f" * 64),
        "model.language_model.layers.0.mlp.shared_expert.down_proj.weight": ("BF16", [8, 4], b"\x00\x3f" * 32),
        "model.language_model.layers.0.mlp.experts.down_proj": ("BF16", [4, 8, 4], b"\x00\x3f" * 128),
        "model.visual.blocks.0.mlp.down_proj.weight": ("BF16", [4, 4], b"\x00\x3f" * 16),
    }
    for i in range(15):
        tensors_to_write[f"mtp.layers.{i}.weight"] = ("BF16", [4], b"\x00\x3f" * 4)
    write_safetensors_pure(ckpt / "model.safetensors", tensors_to_write)

    report = diagnose_environment(
        required_mode="strict-bf16",
        output_dir=tmp_path / "out",
        base_model_dir=ckpt,
        env_probe_fn=lambda: {
            "python": "3.13.18",
            "torch": "2.14.0",
            "transformers": "5.24.1",
            "safetensors": "0.5.3",
            "vllm": "0.35.0",
            "math_verify": "0.9.0",
            "in_colab": False,
            "cuda_available": True,
            "gpu_count": 2,
            "device_name": "NVIDIA GeForce RTX 3090",
            "cuda_capability": (8, 6),
            "vram_free_bytes": 23 * 1024**3,
            "vram_total_bytes": 24 * 1024**3,
        },
        disk_free_fn=lambda _: 200 * 1024**3,
    )
    assert report.base_model_ok is True
    assert report.base_model_summary is not None
    moe = report.base_model_summary["moe_layout"]
    assert moe["is_moe"] is True
    assert moe["num_experts"] == 256
    assert moe["num_experts_per_tok"] == 8
    assert moe["has_shared_expert"] is True
    assert moe["has_fused_routed_experts"] is True
    assert moe["has_unfused_routed_experts"] is False
    assert moe["shared_expert_writer_count"] == 1
    assert moe["fused_routed_writer_count"] == 1
    assert moe["attn_writer_count"] == 1

    # Also check _audit_checkpoint_tensors on Mixtral/Qwen3 unfused MoE (no shared expert)
    mixtral_tensors = {
        "model.layers.0.self_attn.o_proj.weight": {"dtype": "BF16", "shape": (8, 8)},
        "model.layers.0.block_sparse_moe.experts.0.w2.weight": {"dtype": "BF16", "shape": (8, 4)},
        "model.layers.0.block_sparse_moe.experts.1.w2.weight": {"dtype": "BF16", "shape": (8, 4)},
    }
    assert is_checkpoint_mlp_writer_tensor("model.layers.0.block_sparse_moe.experts.0.w2.weight") is True
    summary, reasons = _audit_checkpoint_tensors(mixtral_tensors, expected_mtp_count=0, expected_target_dtype="BF16")
    assert reasons == []
    assert summary["down_proj_count"] == 2
    assert summary["moe_layout"]["is_moe"] is True
    assert summary["moe_layout"]["has_unfused_routed_experts"] is True
    assert summary["moe_layout"]["num_experts"] == 2

    # Dense checkpoint reports is_moe=False
    dense_layout = inspect_moe_checkpoint_layout(
        {
            "model.language_model.layers.0.mlp.down_proj.weight": {"dtype": "BF16", "shape": (8, 16)},
            "model.language_model.layers.0.self_attn.o_proj.weight": {"dtype": "BF16", "shape": (8, 8)},
        }
    )
    assert dense_layout["is_moe"] is False
    assert dense_layout["dense_mlp_writer_count"] == 1


def _make_moe_loop_record():
    from dataclasses import replace

    from llm_loop_fix.detector import RepetitionSpec, observe_generation_health
    from llm_loop_fix.records import GenerationRecord, SampleKey

    raw = GenerationRecord(
        experiment_id="exp",
        candidate_id="base",
        profile_id="prof",
        key=SampleKey(item_id="i1", sample_index=0, seed=0),
        prompt_tokens=2,
        prompt_token_ids=(1, 2),
        generated_token_ids=(3, 4, 5, 6, 7, 7, 7, 7, 7, 7),
        generated_text="loop",
        finish_reason="length",
        thinking_open_from_prompt=False,
    )
    spec = RepetitionSpec(min_period=1, max_period=8, min_repeats=3, max_tokens=64)
    health = observe_generation_health(raw, thinking_required=False, repetition_spec=spec)
    return replace(raw, health=health)


def test_moe_loop_record_fixture_validates_in_pure_python():
    rec = _make_moe_loop_record()
    assert rec.prompt_tokens == 2
    assert rec.health is not None and rec.health.repetition is not None
    assert rec.health.repetition.status == "complete"
    assert len(rec.health.repetition.spans) == 1
    assert rec.health.repetition.spans[0].start == 4
    assert rec.health.repetition.spans[0].end == 10


def test_model_presets_eos_detection_and_generic_stage_hf_model(tmp_path: Path):
    # 1. Curated presets and backwards-compatible slugs
    assert "Qwen/Qwen3.5-0.8B" in MODEL_PRESETS
    assert "Qwen/Qwen3.5-2B" in MODEL_PRESETS
    assert "Qwen/Qwen3.8-27B" in MODEL_PRESETS
    assert "Qwen/Qwen3.6-35B-A3B" in MODEL_PRESETS
    assert "Qwen/Qwen4-35B-A3B" in MODEL_PRESETS
    assert model_slug_for_repo("Qwen/Qwen3.5-0.8B") == "qwen35_0.8b"
    assert model_slug_for_repo("Qwen/Qwen3.8-27B") == "qwen38_27b"
    assert model_slug_for_repo("Qwen/Qwen4-35B-A3B") == "qwen4_35b_a3b"
    assert model_slug_for_repo("custom-org/My-Model-14B") == "my-model-14b"

    # 2. Pure-Python EOS auto-detection from config/tokenizer JSON
    q3_dir = tmp_path / "qwen3_tok"
    q3_dir.mkdir()
    (q3_dir / "config.json").write_text(json.dumps({"model_type": "qwen3_moe", "eos_token_id": 151645}), encoding="utf-8")
    (q3_dir / "tokenizer_config.json").write_text(
        json.dumps(
            {
                "eos_token": "<|im_end|>",
                "added_tokens_decoder": {
                    "151643": {"content": "<|endoftext|>"},
                    "151645": {"content": "<|im_end|>"},
                },
            }
        ),
        encoding="utf-8",
    )
    assert detect_local_checkpoint_eos_token_ids(q3_dir) == (151645, 151643)

    # 3. Generic stage_hf_model: downloads once, records exact SHA + MoE layout + EOS, reuses on 2nd call!
    out_dir = tmp_path / "qwen4_35b_a3b_base"
    receipt_path = tmp_path / "model_stage_receipt.json"
    fetch_calls: list[tuple[str, str]] = []
    pinned_sha = "1" * 40

    def _fake_fetch(repo: str, rev: str, dest: Path) -> None:
        fetch_calls.append((repo, rev))
        dest.mkdir(parents=True, exist_ok=True)
        (dest / "config.json").write_text(
            json.dumps(
                {
                    "model_type": "qwen4_moe",
                    "text_config": {
                        "model_type": "qwen4_moe_text",
                        "num_experts": 256,
                        "num_experts_per_tok": 8,
                        "eos_token_id": [248046, 248044],
                    },
                }
            ),
            encoding="utf-8",
        )
        (dest / "tokenizer_config.json").write_text(json.dumps({"eos_token": "<|im_end|>"}), encoding="utf-8")
        write_safetensors_pure(
            dest / "model-00001-of-00001.safetensors",
            {
                "model.language_model.layers.0.linear_attn.out_proj.weight": ("BF16", [8, 8], b"\x00\x3f" * 64),
                "model.language_model.layers.0.mlp.shared_expert.down_proj.weight": ("BF16", [8, 4], b"\x00\x3f" * 32),
                "model.language_model.layers.0.mlp.experts.down_proj": ("BF16", [4, 8, 4], b"\x00\x3f" * 128),
            },
        )

    rec1 = stage_hf_model(
        repo_id="Qwen/Qwen4-35B-A3B",
        output_dir=out_dir,
        receipt_path=receipt_path,
        resolve_revision_fn=lambda repo, rev: pinned_sha,
        fetch_model_fn=_fake_fetch,
    )
    assert len(fetch_calls) == 1
    assert rec1.reused is False
    assert rec1.resolved_revision == pinned_sha
    assert rec1.model_type == "qwen4_moe"
    assert rec1.eos_token_ids == (248046, 248044)
    assert rec1.moe_layout["is_moe"] is True
    assert rec1.moe_layout["num_experts"] == 256
    assert rec1.moe_layout["has_shared_expert"] is True
    assert receipt_path.is_file()

    # Second call reuses existing staged directory without re-downloading!
    rec2 = stage_hf_model(
        repo_id="Qwen/Qwen4-35B-A3B",
        output_dir=out_dir,
        receipt_path=receipt_path,
        resolve_revision_fn=lambda repo, rev: (_ for _ in ()).throw(AssertionError("should not re-resolve")),
        fetch_model_fn=lambda repo, rev, dest: (_ for _ in ()).throw(AssertionError("should not re-fetch")),
    )
    assert rec2.reused is True
    assert rec2.resolved_revision == pinned_sha
    assert rec2.shard_count == 1


def test_torch_synthetic_qwen35_moe_2d_shared_expert_and_unfused_routed_experts():
    torch = pytest.importorskip("torch")
    nn = torch.nn

    from llm_loop_fix.localize import localize_loop_culprits
    from llm_loop_fix.probe import (
        collect_recorded_contrastive_activations,
        find_output_projections,
        inspect_qwen_text_adapter,
    )

    # --- Part A: Synthetic Qwen3.5-MoE VLM with 2D-flattened shared_expert.down_proj + fused 3D experts ---
    class _FakeQwen35MoeMLP(nn.Module):
        def __init__(self, hidden: int, inter: int):
            super().__init__()
            self.up_proj = nn.Linear(hidden, inter, bias=False)
            self.down_proj = nn.Linear(inter, hidden, bias=False)

        def forward(self, x):
            return self.down_proj(torch.relu(self.up_proj(x)))

    class _FakeQwen35MoeBlock(nn.Module):
        def __init__(self, hidden: int, inter: int, num_experts: int):
            super().__init__()
            self.shared_expert = _FakeQwen35MoeMLP(hidden, inter)
            self.shared_expert_gate = nn.Linear(hidden, 1, bias=False)
            self.experts = nn.Module()
            self.experts.down_proj = nn.Parameter(torch.zeros(num_experts, hidden, inter))

        def forward(self, x):
            # Matches HuggingFace Qwen3_5MoeSparseMoeBlock flattening [1, T, H] -> [T, H] before shared_expert!
            bsz, seq_len, hidden = x.shape
            flat = x.reshape(-1, hidden)
            out = torch.sigmoid(self.shared_expert_gate(flat)) * self.shared_expert(flat)
            return out.reshape(bsz, seq_len, hidden)

    class _FakeQwen35MoeLayer(nn.Module):
        def __init__(self, hidden: int, inter: int):
            super().__init__()
            self.self_attn = nn.Module()
            self.self_attn.o_proj = nn.Linear(hidden, hidden, bias=False)
            self.mlp = _FakeQwen35MoeBlock(hidden, inter, num_experts=4)

        def forward(self, x):
            x = x + self.self_attn.o_proj(x)
            x = x + self.mlp(x)
            return x

    class _FakeQwen35MoeModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(model_type="qwen3_5_moe")
            self.model = nn.Module()
            self.model.language_model = nn.Module()
            self.model.language_model.embed_tokens = nn.Embedding(32, 8)
            self.model.language_model.layers = nn.ModuleList([_FakeQwen35MoeLayer(8, 16)])
            self.lm_head = nn.Linear(8, 32, bias=False)

        def forward(self, input_ids, **kwargs):
            h = self.model.language_model.embed_tokens(input_ids)
            for layer in self.model.language_model.layers:
                h = layer(h)
            return self.lm_head(h)

    torch.manual_seed(0)
    moe_vlm = _FakeQwen35MoeModel().eval()
    adapter = inspect_qwen_text_adapter(moe_vlm, position_convention="observed_token")
    assert adapter.model_type == "qwen3_5_moe"
    assert adapter.layer_prefix == "model.language_model.layers"
    assert "model.language_model.layers.0.mlp.shared_expert.down_proj" in adapter.projection_shapes
    assert "model.language_model.layers.0.self_attn.o_proj" in adapter.projection_shapes

    rec_loop = _make_moe_loop_record()
    stats_vlm = collect_recorded_contrastive_activations(
        moe_vlm,
        (rec_loop,),
        convention="observed_token",
    )
    shared_key = "model.language_model.layers.0.mlp.shared_expert.down_proj"
    assert shared_key in stats_vlm.module_input_loop_sum
    assert shared_key in stats_vlm.module_input_clean_sum
    loc_shared = localize_loop_culprits(moe_vlm, stats_vlm, target_family="shared_mlp_only", top_columns_per_matrix=4)
    if not loc_shared.abstained:
        assert loc_shared.ranked_culprits[0].module_name == shared_key
        assert loc_shared.ranked_culprits[0].writer_family == "shared_mlp"

    # --- Part B: Synthetic unfused Sparse MoE with sparse token dispatch + dead expert ---
    class _SparseMoeBlock(nn.Module):
        def __init__(self, hidden: int, inter: int):
            super().__init__()
            self.top_k = 1
            self.norm_topk_prob = True
            self.gate = nn.Linear(hidden, 4, bias=False)
            self.experts = nn.ModuleList([_FakeQwen35MoeMLP(hidden, inter) for _ in range(4)])

        def forward(self, x):
            bsz, seq_len, hidden = x.shape
            flat = x.reshape(-1, hidden)
            logits = self.gate(flat)
            probs = torch.softmax(logits, dim=-1)
            weights, selected = torch.topk(probs, k=1, dim=-1)
            weights = weights / weights.sum(dim=-1, keepdim=True)
            out = torch.zeros_like(flat)
            for exp_idx in range(4):
                tok_mask = selected[:, 0] == exp_idx
                if tok_mask.any():
                    exp_out = self.experts[exp_idx](flat[tok_mask])
                    out[tok_mask] = exp_out * weights[tok_mask, 0:1]
            return out.reshape(bsz, seq_len, hidden)

    class _SparseLayer(nn.Module):
        def __init__(self, hidden: int, inter: int):
            super().__init__()
            self.self_attn = nn.Module()
            self.self_attn.o_proj = nn.Linear(hidden, hidden, bias=False)
            self.mlp = _SparseMoeBlock(hidden, inter)

        def forward(self, x):
            return x + self.self_attn.o_proj(x) + self.mlp(x)

    class _SparseQwen3Moe(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(model_type="qwen3_moe", num_experts=4, num_experts_per_tok=1, norm_topk_prob=True)
            self.model = nn.Module()
            self.model.embed_tokens = nn.Embedding(32, 8)
            self.model.layers = nn.ModuleList([_SparseLayer(8, 8)])
            self.lm_head = nn.Linear(8, 32, bias=False)

        def forward(self, input_ids, **kwargs):
            h = self.model.embed_tokens(input_ids)
            for layer in self.model.layers:
                h = layer(h)
            return self.lm_head(h)

    sparse_moe = _SparseQwen3Moe().eval()
    with torch.no_grad():
        # Clean tokens (3,4,5,6) embed to +e0 -> route to Expert 0; Loop token (7) embeds to +e1 -> route to Expert 2!
        # Expert 3 is NEVER routed (dead expert).
        sparse_moe.model.embed_tokens.weight.zero_()
        for tok in (1, 2, 3, 4, 5, 6):
            sparse_moe.model.embed_tokens.weight[tok, 0] = 5.0
        sparse_moe.model.embed_tokens.weight[7, 1] = 5.0
        gate_w = sparse_moe.model.layers[0].mlp.gate.weight
        gate_w.zero_()
        gate_w[0, 0] = 5.0  # e0 -> expert 0
        gate_w[2, 1] = 5.0  # e1 -> expert 2
        # Make Expert 2 push strongly along +e2 during loop tokens!
        sparse_moe.model.layers[0].self_attn.o_proj.weight.zero_()
        for e in sparse_moe.model.layers[0].mlp.experts:
            e.up_proj.weight.zero_()
            e.down_proj.weight.zero_()
        sparse_moe.model.layers[0].mlp.experts[2].up_proj.weight[:, 1] = 1.0
        sparse_moe.model.layers[0].mlp.experts[2].down_proj.weight[2, :] = 2.0

    # Default find_output_projections excludes routed experts!
    projs_default = find_output_projections(sparse_moe)
    assert list(projs_default.keys()) == ["model.layers.0.self_attn.o_proj"]

    # Opt-in include_routed_experts includes all 4 experts!
    projs_all = find_output_projections(sparse_moe, include_routed_experts=True)
    assert "model.layers.0.mlp.experts.2.down_proj" in projs_all

    stats_sparse = collect_recorded_contrastive_activations(
        sparse_moe,
        (rec_loop,),
        convention="observed_token",
        include_routed_experts=True,
    )
    exp2_name = "model.layers.0.mlp.experts.2.down_proj"
    assert stats_sparse.expert_routing_loop_count.get(exp2_name, 0) == 6
    assert stats_sparse.expert_routing_clean_count.get(exp2_name, 0) == 0
    loc_routed = localize_loop_culprits(
        sparse_moe,
        stats_sparse,
        target_family="routed_experts_only",
        top_columns_per_matrix=4,
    )
    assert loc_routed.abstained is False
    assert loc_routed.ranked_culprits[0].module_name == exp2_name
    assert loc_routed.ranked_culprits[0].writer_family == "routed_expert"


def test_default_probe_capture_limits_scale_for_27b_and_moe():
    from llm_loop_fix.moe import compute_default_probe_capture_limits

    # Qwen3.8-27B actual geometry: 64 layers, hidden=5120, 64*17408 MLP + 64*6144 attn/deltanet
    proj_width_27b = 64 * 17408 + 64 * 6144
    actual_per_token_27b = 64 * 5120 + proj_width_27b  # 1,835,008 (> old 1,048,576 cap)
    limits = compute_default_probe_capture_limits(
        sequence_count=64,
        max_sequence_tokens=4096,
        total_tokens=55302,
        num_layers=64,
        hidden_size=5120,
        proj_in_features_sum=proj_width_27b,
    )
    assert limits["max_reduction_elements"] >= 55302 * actual_per_token_27b
    assert limits["max_summary_elements"] >= 64 * 2 * actual_per_token_27b


def test_materialize_trial_checkpoint_hardlinks_untouched_shards_and_caches_audits(tmp_path: Path):
    import math
    import os

    torch = pytest.importorskip("torch")
    st_torch = pytest.importorskip("safetensors.torch")
    nn = torch.nn
    save_file = st_torch.save_file

    from llm_loop_fix.discovery import prune_trial_checkpoint
    from llm_loop_fix.localize import CulpritMatrix, LocalizationReport
    from llm_loop_fix.manifest import materialize_trial_checkpoint
    from llm_loop_fix.patch import PatchBudget, PatchConfig, capture_model_baseline, freeze_patch_proposal

    class _Mini2Layer(nn.Module):
        def __init__(self):
            super().__init__()
            self.l0_down = nn.Linear(8, 8, bias=False)
            self.l1_down = nn.Linear(8, 8, bias=False)
            with torch.no_grad():
                self.l0_down.weight.copy_(torch.eye(8, dtype=torch.float32))
                self.l1_down.weight.copy_(torch.eye(8, dtype=torch.float32) * 2.0)

    model = _Mini2Layer().to(torch.bfloat16)
    base_dir = tmp_path / "base"
    base_dir.mkdir()
    (base_dir / "config.json").write_text('{"model_type":"qwen3_5"}', encoding="utf-8")
    save_file({"l0_down.weight": model.l0_down.weight.detach().clone()}, str(base_dir / "model-00001-of-00002.safetensors"))
    save_file({"l1_down.weight": model.l1_down.weight.detach().clone()}, str(base_dir / "model-00002-of-00002.safetensors"))

    baseline = capture_model_baseline(model)
    unit_dir = torch.ones(8, dtype=torch.float32) / math.sqrt(8.0)
    loc = LocalizationReport(
        layer_directions={0: unit_dir},
        layer_separation_norms={0: 2.0},
        ranked_culprits=[
            CulpritMatrix(
                module_name="l0_down",
                layer_idx=0,
                shape=[8, 8],
                static_alignment_score=5.0,
                activation_contribution_score=5.0,
                combined_score=10.0,
                top_column_indices=[0, 1],
                top_column_scores=[5.0, 5.0],
                positive_column_count=2,
                total_column_count=8,
                writer_family="dense_mlp",
            )
        ],
    )
    budget = PatchBudget(6.0, 2, 2, 1024, 1024, 1.0, 1.0)
    prop = freeze_patch_proposal(loc, PatchConfig(alpha=2.0, top_k_matrices=1, mode="top_k_columns", top_k_columns=2, baseline=baseline, budget=budget))

    cache: dict = {}
    trial1 = tmp_path / "trial_a2"
    m1 = materialize_trial_checkpoint(
        base_checkpoint_dir=base_dir,
        proposal=prop,
        output_dir=trial1,
        candidate_id="targeted_a2",
        base_shard_audits_cache=cache,
    )
    assert len(cache) == 2
    assert os.path.samefile(base_dir / "model-00002-of-00002.safetensors", trial1 / "model-00002-of-00002.safetensors")
    assert not os.path.samefile(base_dir / "model-00001-of-00002.safetensors", trial1 / "model-00001-of-00002.safetensors")
    assert m1["shards"]["model-00002-of-00002.safetensors"]["base_file_sha256"] == m1["shards"]["model-00002-of-00002.safetensors"]["trial_file_sha256"]
    assert m1["shards"]["model-00001-of-00002.safetensors"]["base_file_sha256"] != m1["shards"]["model-00001-of-00002.safetensors"]["trial_file_sha256"]

    # Pruning trial1 removes hardlink without touching base shard!
    ev = tmp_path / "ev.json"
    ev.write_text('{"ok":true}', encoding="utf-8")
    prune_trial_checkpoint(trial1, required_evidence_paths=[ev])
    assert (base_dir / "model-00002-of-00002.safetensors").is_file()
    assert not (trial1 / "model-00002-of-00002.safetensors").exists()


def test_resolve_offloaded_meta_tensors_in_baseline_and_localization():
    from types import SimpleNamespace
    import torch
    import torch.nn as nn

    from llm_loop_fix.localize import localize_loop_culprits
    from llm_loop_fix.patch import capture_model_baseline
    from llm_loop_fix.probe import TrajectoryActivations, resolve_offloaded_tensor

    class _MiniBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.mlp = nn.Module()
            self.mlp.down_proj = nn.Linear(4, 4, bias=False)

    class _MiniModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(model_type="qwen3_5_text", num_hidden_layers=1)
            self.model = nn.Module()
            self.model.layers = nn.ModuleList([_MiniBlock()])

    m = _MiniModel()
    real_w = torch.eye(4, dtype=torch.bfloat16)
    with torch.no_grad():
        m.model.layers[0].mlp.down_proj.weight = nn.Parameter(real_w.clone())
    expected_baseline = capture_model_baseline(m)

    # Simulate accelerate CPU-offload: live weight is on 'meta', real CPU tensor lives in _hf_hook.weights_map
    m.model.layers[0].mlp.down_proj.weight = nn.Parameter(torch.empty((4, 4), dtype=torch.bfloat16, device="meta"))

    # Without an offload hook, meta tensor must STILL fail closed
    with pytest.raises(ValueError, match="Unsupported baseline tensor layout/device"):
        capture_model_baseline(m)

    # With an accelerate-style hook on parent layer, both baseline and localization resolve cleanly
    m.model.layers[0]._hf_hook = SimpleNamespace(weights_map={"mlp.down_proj.weight": real_w.clone()})
    resolved = resolve_offloaded_tensor(m, "model.layers.0.mlp.down_proj.weight", m.model.layers[0].mlp.down_proj.weight)
    assert resolved.device.type == "cpu"
    assert torch.equal(resolved, real_w)
    assert capture_model_baseline(m) == expected_baseline

    acts = TrajectoryActivations(
        residual_loop_sum={0: torch.tensor([2.0, 0.0, 0.0, 0.0])},
        residual_clean_sum={0: torch.tensor([0.0, 0.0, 0.0, 0.0])},
        residual_loop_count={0: 1},
        residual_clean_count={0: 1},
        module_input_loop_sum={"model.layers.0.mlp.down_proj": torch.tensor([3.0, 0.0, 0.0, 0.0])},
        module_input_clean_sum={"model.layers.0.mlp.down_proj": torch.tensor([0.0, 0.0, 0.0, 0.0])},
        module_input_loop_count={"model.layers.0.mlp.down_proj": 1},
        module_input_clean_count={"model.layers.0.mlp.down_proj": 1},
    )
    report = localize_loop_culprits(m, acts, top_columns_per_matrix=2, min_positive_columns=1)
    assert not report.abstained
    assert report.ranked_culprits[0].module_name == "model.layers.0.mlp.down_proj"
    assert report.ranked_culprits[0].top_column_indices[0] == 0
