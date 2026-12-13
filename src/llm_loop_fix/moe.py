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
