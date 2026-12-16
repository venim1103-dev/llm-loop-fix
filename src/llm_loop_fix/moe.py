"""Pure-Python Sparse MoE & residual-writer architecture taxonomy.

Zero heavy ML dependencies (`torch`, `transformers`, `safetensors`) so every
classification rule, target-family filter, and safetensors header layout audit
works identically in minimal CPU environments, CLI parsers, and GPU discovery.

Supports dense and Sparse MoE decoder architectures including:
- Qwen2 / Qwen3 / Qwen3.5 / Qwen4 dense models (`mlp.down_proj`, `self_attn.o_proj`, `linear_attn.out_proj`)
- Qwen3.5-35B-A3B / Qwen3.6 / Qwen3.8 / Qwen4 MoE hybrid models
  (`mlp.shared_expert.down_proj`, `self_attn.o_proj`, `linear_attn.out_proj`,
   plus fused 3D `mlp.experts.down_proj` detection)
- Qwen2-MoE / Qwen3-MoE / Qwen3-Next / DeepSeek / Mixtral unfused MoE models
  (`mlp.shared_expert.down_proj`, `mlp.experts.<e>.down_proj`, `block_sparse_moe.experts.<e>.w2`)
"""

from __future__ import annotations

from dataclasses import dataclass as _dataclass
import json as _json
from pathlib import Path as _Path
import re as _re
from typing import Any, Literal, Mapping

TARGET_FAMILIES: tuple[str, ...] = (
    "all",
    "mlp_only",
    "attn_only",
    "shared_mlp_only",
    "routed_experts_only",
    "all_with_experts",
)
TargetFamily = Literal[
    "all",
    "mlp_only",
    "attn_only",
    "shared_mlp_only",
    "routed_experts_only",
    "all_with_experts",
]

WriterFamily = Literal["dense_mlp", "shared_mlp", "attn", "routed_expert", "other"]

OUTPUT_PROJECTION_SUFFIXES: tuple[str, ...] = (
    "down_proj",
    "o_proj",
    "c_proj",
    "out_proj",
    "w2",
)

QWEN_VLM_MODEL_TYPES: frozenset[str] = frozenset(
    {
        "qwen3_5",
        "qwen3_5_moe",
        "qwen4",
        "qwen4_moe",
    }
)

QWEN_TEXT_MODEL_TYPES: frozenset[str] = frozenset(
    {
        "qwen2",
        "qwen2_moe",
        "qwen3",
        "qwen3_moe",
        "qwen3_next",
        "qwen3_5",
        "qwen3_5_text",
        "qwen3_5_moe",
        "qwen3_5_moe_text",
        "qwen4",
        "qwen4_text",
        "qwen4_moe",
        "qwen4_moe_text",
    }
)

_SHARED_EXPERT_PARENTS: frozenset[str] = frozenset({"shared_expert", "shared_experts"})
_ROUTED_EXPERT_PARENTS: frozenset[str] = frozenset({"experts", "routed_experts", "local_experts"})
_MLP_PARENTS: tuple[str, ...] = ("mlp", "ffn", "feed_forward", "block_sparse_moe", "moe")
_ATTN_PARENTS: tuple[str, ...] = ("attn", "attention")


def _strip_param_suffix(name: str) -> str:
    if name.endswith(".weight"):
        return name[:-7]
    if name.endswith(".bias"):
        return name[:-5]
    return name


def classify_residual_writer(module_or_tensor_name: str) -> WriterFamily:
    """Classify a module path or checkpoint weight key into its residual-writer family."""
    cleaned = _strip_param_suffix(str(module_or_tensor_name).strip())
    parts = [part.lower() for part in cleaned.split(".") if part]
    if not parts:
        return "other"
    leaf = parts[-1]
    parents = parts[:-1]

    is_shared_parent = any(p in _SHARED_EXPERT_PARENTS for p in parents)
    is_routed_parent = any(p in _ROUTED_EXPERT_PARENTS for p in parents)
    is_attn_parent = any(tok in p for p in parents for tok in _ATTN_PARENTS)
    is_mlp_parent = any(tok in p for p in parents for tok in _MLP_PARENTS)

    if is_shared_parent and leaf in ("down_proj", "w2", "c_proj"):
        return "shared_mlp"
    if is_routed_parent and leaf in ("down_proj", "w2", "c_proj"):
        return "routed_expert"
    if leaf in ("o_proj", "out_proj"):
        return "attn"
    if leaf == "wo" and is_attn_parent:
        return "attn"
    if leaf == "c_proj" and is_attn_parent:
        return "attn"
    if leaf in ("down_proj", "w2"):
        return "dense_mlp"
    if leaf == "c_proj" and is_mlp_parent and not is_attn_parent:
        return "dense_mlp"
    return "other"


def is_shared_expert_module(module_or_tensor_name: str) -> bool:
    """Return True if the module/tensor is an always-active MoE shared expert writer."""
    return classify_residual_writer(module_or_tensor_name) == "shared_mlp"


def is_routed_expert_module(module_or_tensor_name: str) -> bool:
    """Return True if the module/tensor belongs to a sparse routed MoE expert."""
    return classify_residual_writer(module_or_tensor_name) == "routed_expert"


def extract_routed_expert_index(module_or_tensor_name: str) -> int | None:
    """Extract integer expert index from `...experts.<idx>.down_proj`, or None if fused/non-expert."""
    cleaned = _strip_param_suffix(str(module_or_tensor_name).strip())
    parts = [part for part in cleaned.split(".") if part]
    for idx, part in enumerate(parts[:-1]):
        if part.lower() in _ROUTED_EXPERT_PARENTS and idx + 1 < len(parts):
            nxt = parts[idx + 1]
            if nxt.isdigit():
                return int(nxt)
    return None


def target_family_includes_routed_experts(target_family: str) -> bool:
    """Return True iff `target_family` explicitly opts into sparse routed MoE experts."""
    if type(target_family) is not str or target_family not in TARGET_FAMILIES:
        raise ValueError(f"target_family must be one of {TARGET_FAMILIES}")
    return target_family in ("routed_experts_only", "all_with_experts")


def module_matches_target_family(module_name: str, target_family: str) -> bool:
    """Return True iff `module_name` belongs to the requested residual-writer family.

    Note: ``"all"`` covers all always-active residual writers (``dense_mlp``,
    ``shared_mlp``, and ``attn``), keeping dense models unchanged while preventing
    unintended hooking/editing of hundreds of sparse routed experts on MoE models
    unless ``"all_with_experts"`` or ``"routed_experts_only"`` is explicitly requested.
    """
    if type(target_family) is not str or target_family not in TARGET_FAMILIES:
        raise ValueError(f"target_family must be one of {TARGET_FAMILIES}")
    family = classify_residual_writer(module_name)
    if target_family == "all":
        return family in ("dense_mlp", "shared_mlp", "attn")
    if target_family == "mlp_only":
        return family in ("dense_mlp", "shared_mlp")
    if target_family == "attn_only":
        return family == "attn"
    if target_family == "shared_mlp_only":
        return family == "shared_mlp"
    if target_family == "routed_experts_only":
        return family == "routed_expert"
    if target_family == "all_with_experts":
        return family in ("dense_mlp", "shared_mlp", "attn", "routed_expert")
    return False


def is_checkpoint_mlp_writer_tensor(tensor_name: str) -> bool:
    """Return True for dense, shared-expert, unfused-expert, or fused-3D MLP writer tensors."""
    if tensor_name.startswith("mtp."):
        return False
    family = classify_residual_writer(tensor_name)
    return family in ("dense_mlp", "shared_mlp", "routed_expert")


def inspect_moe_checkpoint_layout(
    tensors: Mapping[str, Mapping[str, Any]],
    config: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Summarize dense vs. Sparse MoE residual-writer layout from safetensors headers & config."""
    shared_writers: list[str] = []
    dense_writers: list[str] = []
    attn_writers: list[str] = []
    unfused_routed_writers: list[str] = []
    fused_routed_writers: list[str] = []
    routed_indices: set[int] = set()
    inferred_fused_experts: int | None = None

    for name, meta in tensors.items():
        if name.startswith("mtp.") or ".visual." in name or name.startswith("visual."):
            continue
        family = classify_residual_writer(name)
        shape = tuple(meta.get("shape", ())) if isinstance(meta, Mapping) else ()
        if family == "shared_mlp":
            shared_writers.append(name)
        elif family == "dense_mlp":
            dense_writers.append(name)
        elif family == "attn":
            attn_writers.append(name)
        elif family == "routed_expert":
            exp_idx = extract_routed_expert_index(name)
            if exp_idx is not None and len(shape) == 2:
                unfused_routed_writers.append(name)
                routed_indices.add(exp_idx)
            elif len(shape) == 3:
                fused_routed_writers.append(name)
                if inferred_fused_experts is None and int(shape[0]) > 0:
                    inferred_fused_experts = int(shape[0])
            else:
                unfused_routed_writers.append(name)

    cfg_text: Mapping[str, Any] = {}
    if isinstance(config, Mapping):
        text_cfg = config.get("text_config")
        cfg_text = text_cfg if isinstance(text_cfg, Mapping) else config

    cfg_num_experts: int | None = None
    for key in ("num_experts", "num_local_experts", "n_routed_experts"):
        val = cfg_text.get(key)
        if type(val) is int and val > 0:
            cfg_num_experts = val
            break
    cfg_top_k: int | None = None
    for key in ("num_experts_per_tok", "top_k", "topk"):
        val = cfg_text.get(key)
        if type(val) is int and val > 0:
            cfg_top_k = val
            break

    num_experts = cfg_num_experts
    if num_experts is None:
        if inferred_fused_experts is not None:
            num_experts = inferred_fused_experts
        elif routed_indices:
            num_experts = len(routed_indices)

    is_moe = bool(
        (num_experts is not None and num_experts > 1)
        or shared_writers
        or unfused_routed_writers
        or fused_routed_writers
    )
    return {
        "is_moe": is_moe,
        "num_experts": num_experts,
        "num_experts_per_tok": cfg_top_k,
        "has_shared_expert": bool(shared_writers),
        "has_unfused_routed_experts": bool(unfused_routed_writers),
        "has_fused_routed_experts": bool(fused_routed_writers),
        "dense_mlp_writer_count": len(dense_writers),
        "shared_expert_writer_count": len(shared_writers),
        "attn_writer_count": len(attn_writers),
        "unfused_routed_writer_count": len(unfused_routed_writers),
        "fused_routed_writer_count": len(fused_routed_writers),
    }


@_dataclass(frozen=True)
class ModelPreset:
    """Curated model metadata for staging and recommended discovery defaults."""

    repo_id: str
    slug: str
    architecture: str
    is_moe: bool
    approx_bf16_gib: float
    approx_fp8_gib: float
    pinned_revision: str | None = None
    has_wp01_replay: bool = False
    recommended_target_family: TargetFamily = "all"
    recommended_vllm_quantization: str = ""
    recommended_probe_device_map: str = ""
    notes: str = ""


MODEL_PRESETS: dict[str, ModelPreset] = {
    "Qwen/Qwen3.5-0.8B": ModelPreset(
        repo_id="Qwen/Qwen3.5-0.8B",
        slug="qwen35_0.8b",
        architecture="qwen3_5",
        is_moe=False,
        approx_bf16_gib=1.6,
        approx_fp8_gib=1.0,
        pinned_revision="2fc06364715b967f1860aea9cf38778875588b17",
        has_wp01_replay=True,
        recommended_target_family="all",
        recommended_vllm_quantization="",
        recommended_probe_device_map="",
        notes="Latest 0.8B dense & WP01/WP07 validated reference (fits any 16+ GB GPU in BF16).",
    ),
    "Qwen/Qwen3.5-2B": ModelPreset(
        repo_id="Qwen/Qwen3.5-2B",
        slug="qwen35_2b",
        architecture="qwen3_5",
        is_moe=False,
        approx_bf16_gib=4.4,
        approx_fp8_gib=2.4,
        recommended_target_family="all",
        recommended_vllm_quantization="auto_fp8",
        recommended_probe_device_map="",
        notes="Latest 2B dense hybrid GatedDeltaNet; fast step up from 0.8B, fits any 16+ GB GPU.",
    ),
    "Qwen/Qwen3.5-4B": ModelPreset(
        repo_id="Qwen/Qwen3.5-4B",
        slug="qwen35_4b",
        architecture="qwen3_5",
        is_moe=False,
        approx_bf16_gib=8.4,
        approx_fp8_gib=4.5,
        recommended_target_family="all",
        recommended_vllm_quantization="auto_fp8",
        recommended_probe_device_map="",
        notes="Latest 4B dense hybrid GatedDeltaNet; fits L4 / A100 / single RTX 3090.",
    ),
    "Qwen/Qwen3.5-9B": ModelPreset(
        repo_id="Qwen/Qwen3.5-9B",
        slug="qwen35_9b",
        architecture="qwen3_5",
        is_moe=False,
        approx_bf16_gib=18.0,
        approx_fp8_gib=9.5,
        recommended_target_family="all",
        recommended_vllm_quantization="auto_fp8",
        recommended_probe_device_map="",
        notes="Latest 9B dense hybrid GatedDeltaNet; fits L4 (FP8) / A100 / single RTX 3090.",
    ),
    "Qwen/Qwen3.8-27B": ModelPreset(
        repo_id="Qwen/Qwen3.8-27B",
        slug="qwen38_27b",
        architecture="qwen3_5",
        is_moe=False,
        approx_bf16_gib=54.0,
        approx_fp8_gib=28.0,
        recommended_target_family="all",
        recommended_vllm_quantization="auto_fp8",
        recommended_probe_device_map="auto",
        notes="Latest 27B dense (Aug 2026, supersedes 3.5/3.6-27B; 64L hybrid DeltaNet + MTP); fits G4 96GB / A100 80GB / 2x3090 NVLink (TP=2, FP8-Marlin).",
    ),
    "Qwen/Qwen3.6-35B-A3B": ModelPreset(
        repo_id="Qwen/Qwen3.6-35B-A3B",
        slug="qwen36_35b_a3b",
        architecture="qwen3_5_moe",
        is_moe=True,
        approx_bf16_gib=70.0,
        approx_fp8_gib=36.0,
        recommended_target_family="all",
        recommended_vllm_quantization="auto_fp8",
        recommended_probe_device_map="auto",
        notes="Latest 36B-total classic hybrid MoE (256 routed + 1 shared expert, no 41GB n-gram table; supersedes 3.5-35B-A3B & 3-30B-A3B); fits G4 / A100 80GB / 2x3090 NVLink (TP=2, FP8-Marlin).",
    ),
    "Qwen/Qwen4-35B-A3B": ModelPreset(
        repo_id="Qwen/Qwen4-35B-A3B",
        slug="qwen4_35b_a3b",
        architecture="qwen4_moe",
        is_moe=True,
        approx_bf16_gib=114.0,
        approx_fp8_gib=58.0,
        recommended_target_family="all",
        recommended_vllm_quantization="auto_fp8",
        recommended_probe_device_map="auto",
        notes="Latest Dec 2026 Qwen4 MoE (DeltaNet + Qwen Sparse Attention + 256 routed + 1 shared + 20B PLE n-gram table = 57B total); requires qwen4_moe Transformers/vLLM and G4 96GB / high-RAM CPU offload.",
    ),
}


def model_slug_for_repo(repo_id: str) -> str:
    """Return a clean filesystem-safe slug for a HuggingFace model repo ID."""
    cleaned = str(repo_id).strip()
    if not cleaned:
        raise ValueError("repo_id must be a nonempty string")
    if cleaned in MODEL_PRESETS:
        return MODEL_PRESETS[cleaned].slug
    tail = cleaned.split("/")[-1].lower()
    slug = _re.sub(r"[^a-z0-9._-]+", "_", tail).strip("._-")
    return slug or "custom_model"


def detect_local_checkpoint_eos_token_ids(checkpoint_dir: str | _Path) -> tuple[int, ...]:
    """Pure-Python detection of EOS/stop token IDs from local HF config/tokenizer JSON files."""
    root = _Path(checkpoint_dir)
    if not root.is_dir() or root.is_symlink():
        raise ValueError(f"Checkpoint directory must be a real non-symlink directory: {root}")

    eos_ids: list[int] = []

    def _add(val: Any) -> None:
        if type(val) is int and val >= 0 and val not in eos_ids:
            eos_ids.append(val)
        elif isinstance(val, list):
            for item in val:
                if type(item) is int and item >= 0 and item not in eos_ids:
                    eos_ids.append(item)

    for fname in ("generation_config.json", "config.json"):
        fpath = root / fname
        if fpath.is_file() and not fpath.is_symlink():
            try:
                obj = _json.loads(fpath.read_text(encoding="utf-8"))
            except (OSError, UnicodeError, ValueError):
                continue
            if isinstance(obj, dict):
                _add(obj.get("eos_token_id"))
                text_cfg = obj.get("text_config")
                if isinstance(text_cfg, dict):
                    _add(text_cfg.get("eos_token_id"))

    tok_cfg_path = root / "tokenizer_config.json"
    if tok_cfg_path.is_file() and not tok_cfg_path.is_symlink():
        try:
            tok_cfg = _json.loads(tok_cfg_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, ValueError):
            tok_cfg = None
        if isinstance(tok_cfg, dict):
            special_targets: set[str] = {"<|im_end|>", "<|endoftext|>", "<|eot_id|>"}
            raw_eos = tok_cfg.get("eos_token")
            if isinstance(raw_eos, str) and raw_eos:
                special_targets.add(raw_eos)
            elif isinstance(raw_eos, dict) and isinstance(raw_eos.get("content"), str):
                special_targets.add(raw_eos["content"])
            decoder = tok_cfg.get("added_tokens_decoder")
            if isinstance(decoder, dict):
                by_content: dict[str, int] = {}
                for tid_str, meta in decoder.items():
                    if tid_str.isdigit() and isinstance(meta, dict):
                        content = meta.get("content")
                        if isinstance(content, str) and content in special_targets:
                            by_content[content] = int(tid_str)
                for preferred in ("<|im_end|>", "<|endoftext|>", "<|eot_id|>"):
                    if preferred in by_content:
                        _add(by_content[preferred])
                for content, tid in sorted(by_content.items()):
                    _add(tid)

    if not eos_ids:
        raise ValueError(f"Could not detect EOS token IDs from local checkpoint metadata: {root}")
    return tuple(eos_ids)


def compute_default_probe_capture_limits(
    *,
    sequence_count: int,
    max_sequence_tokens: int,
    total_tokens: int,
    num_layers: int,
    hidden_size: int,
    proj_in_features_sum: int,
) -> dict[str, int]:
    """Compute safe ProbeCaptureBudget integer limits scaled to the model's actual hook channel width."""
    seq_n = max(1, int(sequence_count))
    max_seq = max(64, int(max_sequence_tokens))
    tot_tok = max(512, int(total_tokens))
    layer_width = max(0, int(num_layers)) * max(0, int(hidden_size))
    proj_width = max(0, int(proj_in_features_sum))
    per_token_elements = max(1024 * 1024, layer_width + proj_width)
    chunk_factor = max(4, (max_seq // 2048) + 4)
    return {
        "max_sequences": max(16, seq_n),
        "max_sequence_tokens": max_seq,
        "max_total_tokens": tot_tok,
        "max_summary_elements": max(65536, seq_n * per_token_elements * chunk_factor),
        "max_reduction_elements": max(262144, tot_tok * per_token_elements * 2),
    }
