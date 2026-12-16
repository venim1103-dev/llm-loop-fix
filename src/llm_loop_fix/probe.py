"""Contrastive activation and layer input probing via PyTorch forward hooks."""

from dataclasses import dataclass, field
import inspect
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple
import torch
import torch.nn as nn

from .detector import LoopAnalysis, detect_loop_onset
from .moe import (
    OUTPUT_PROJECTION_SUFFIXES,
    QWEN_TEXT_MODEL_TYPES,
    QWEN_VLM_MODEL_TYPES,
    extract_routed_expert_index,
    is_routed_expert_module,
)
from .records import GenerationRecord


_QWEN_TEXT_MODEL_TYPES = QWEN_TEXT_MODEL_TYPES


@dataclass(frozen=True)
class ProbeCaptureBudget:
    """Explicit collector work limits, not backend memory or execution deadlines.

    Summary elements count channel scalars transferred for all selected spans.
    Reduction elements count selected token/channel scalars before FP32 conversion.
    Both accumulate across sequences and overwritten or repeated hook invocations.
    """

    max_sequences: int
    max_sequence_tokens: int
    max_total_tokens: int
    max_summary_elements: int
    max_reduction_elements: int

    def __post_init__(self) -> None:
        for value in (self.max_sequences, self.max_sequence_tokens, self.max_total_tokens,
                      self.max_summary_elements, self.max_reduction_elements):
            if type(value) is not int or value < 0:
                raise ValueError("Probe capture budget requires nonnegative plain integer limits")


@dataclass
class TrajectoryActivations:
    """Stores contrastive summary statistics across model layers and target projections."""

    num_looping_prompts: int = 0
    num_clean_prompts: int = 0
    # layer_idx -> [loop_mean_vec, clean_mean_vec] in R^{d_model}
    residual_loop_sum: Dict[int, torch.Tensor] = field(default_factory=dict)
    residual_clean_sum: Dict[int, torch.Tensor] = field(default_factory=dict)
    residual_loop_count: Dict[int, int] = field(default_factory=dict)
    residual_clean_count: Dict[int, int] = field(default_factory=dict)

    # module_name -> pre-projection input activation mean in R^{d_in}
    module_input_loop_sum: Dict[str, torch.Tensor] = field(default_factory=dict)
    module_input_clean_sum: Dict[str, torch.Tensor] = field(default_factory=dict)
    module_input_loop_count: Dict[str, int] = field(default_factory=dict)
    module_input_clean_count: Dict[str, int] = field(default_factory=dict)
    # Optional sparse MoE routing token counts per routed expert module
    expert_routing_loop_count: Dict[str, int] = field(default_factory=dict)
    expert_routing_clean_count: Dict[str, int] = field(default_factory=dict)
    position_convention: Optional[Literal["observed_token", "predictive_next_token"]] = None


@dataclass(frozen=True)
class QwenTextAdapter:
    """Declared canonical shape snapshot, not authenticated architecture/runtime behavior."""

    model_type: str
    layer_prefix: str
    num_layers: int
    hidden_size: int
    projection_shapes: Dict[str, Tuple[int, int]]
    projection_layers: Dict[str, int]
    weight_dtypes: Dict[str, str]
    device: str
    position_convention: Literal["observed_token", "predictive_next_token"]
    backend: str = "pytorch_forward_hooks"


def inspect_qwen_text_adapter(
    model: nn.Module,
    *,
    position_convention: Literal["observed_token", "predictive_next_token"] = "observed_token",
    target_suffixes: Tuple[str, ...] = OUTPUT_PROJECTION_SUFFIXES,
    include_routed_experts: bool = False,
    allow_multi_device: bool = False,
) -> QwenTextAdapter:
    """Validate an explicit Qwen text stack (dense or MoE) and return its canonical module/shape contract."""
    if type(position_convention) is not str or position_convention not in ("observed_token", "predictive_next_token"):
        raise ValueError("Qwen text adapter requires an explicit supported position convention")
    if type(include_routed_experts) is not bool:
        raise ValueError("include_routed_experts must be a boolean")
    if type(allow_multi_device) is not bool:
        raise ValueError("allow_multi_device must be a boolean")
    model_type = getattr(getattr(model, "config", None), "model_type", None)
    if type(model_type) is not str or model_type not in _QWEN_TEXT_MODEL_TYPES:
        raise ValueError("Qwen text adapter requires an explicit supported Qwen config.model_type")
    layers = find_transformer_layers(model)
    if not layers:
        raise ValueError("Qwen adapter requires nonempty canonical text layers")
    canonical_modules = {id(module): name for name, module in model.named_modules()}
    layer_names = [canonical_modules[id(layer)] for layer in layers]
    layer_prefix = layer_names[0].rsplit(".", 1)[0] if "." in layer_names[0] else ""
    allowed_prefixes = (
        ("model.language_model.layers", "language_model.layers")
        if model_type in QWEN_VLM_MODEL_TYPES
        else ("model.layers", "layers")
    )
    if layer_prefix not in allowed_prefixes or layer_names != [f"{layer_prefix}.{index}" for index in range(len(layers))]:
        raise ValueError("Qwen adapter requires registered canonical text layer paths")
    projections = find_output_projections(
        model,
        target_suffixes=target_suffixes,
        include_routed_experts=include_routed_experts,
    )
    if not projections:
        raise ValueError("Qwen text adapter requires at least one residual-writing output projection")
    hidden_size: Optional[int] = None
    device_str: Optional[str] = None
    projection_shapes: Dict[str, Tuple[int, int]] = {}
    projection_layers: Dict[str, int] = {}
    weight_dtypes: Dict[str, str] = {}
    for name, (layer_idx, mod) in projections.items():
        weight = getattr(mod, "weight", None)
        if not isinstance(weight, torch.Tensor) or weight.ndim != 2 or weight.shape[0] <= 0 or weight.shape[1] <= 0:
            raise ValueError(f"Qwen text adapter projection {name!r} has invalid 2D weight shape")
        out_features, in_features = int(weight.shape[0]), int(weight.shape[1])
        if hidden_size is None:
            hidden_size = out_features
        elif out_features != hidden_size:
            raise ValueError("Qwen text adapter projections disagree on output hidden_size")
        mod_device = str(weight.device)
        if device_str is None:
            device_str = mod_device
        elif mod_device != device_str:
            if allow_multi_device:
                device_str = "multi_device"
            else:
                raise ValueError("Qwen text adapter projections span inconsistent devices")
        projection_shapes[name] = (out_features, in_features)
        projection_layers[name] = layer_idx
        weight_dtypes[name] = str(weight.dtype)
    assert hidden_size is not None and device_str is not None
    return QwenTextAdapter(
        model_type=model_type,
        layer_prefix=layer_prefix,
        num_layers=len(layers),
        hidden_size=hidden_size,
        projection_shapes=projection_shapes,
        projection_layers=projection_layers,
        weight_dtypes=weight_dtypes,
        device=device_str,
        position_convention=position_convention,
    )


def generated_span_activation_bounds(
    *, sequence_tokens: int, prompt_tokens: int, generated_start: int, generated_end: int,
    convention: Literal["observed_token", "predictive_next_token"],
) -> Tuple[int, int]:
    """Map nonempty generated offsets to exclusive activation bounds.

    Coordinates do not authenticate tokens or select matched contrastive spans.
    """
    if any(type(value) is not int for value in (sequence_tokens, prompt_tokens, generated_start, generated_end)):
        raise ValueError("Generated span bounds require plain integer positions")
    if (sequence_tokens <= 0 or not 0 <= prompt_tokens < sequence_tokens
            or not 0 <= generated_start < generated_end <= sequence_tokens - prompt_tokens):
        raise ValueError("Generated span bounds require a nonempty in-range generation span")
    if type(convention) is not str or convention not in ("observed_token", "predictive_next_token"):
        raise ValueError("Generated span bounds require an explicit supported position convention")
    shift = 1 if convention == "predictive_next_token" else 0
    start, end = prompt_tokens + generated_start - shift, prompt_tokens + generated_end - shift
    if start < 0:
        raise ValueError("Predictive span requires a preceding token context")
    return start, end


def find_transformer_layers(model: nn.Module, *, allow_fallback: bool = True) -> List[nn.Module]:
    """Locate the sequential list of transformer decoder blocks across common dense and MoE architectures."""
    if type(allow_fallback) is not bool:
        raise ValueError("allow_fallback must be a boolean")
    paths = [
        "model.language_model.layers",
        "language_model.layers",
        "model.layers",
        "transformer.h",
        "gpt_neox.layers",
        "layers",
        "blocks",
    ]
    model_type = getattr(getattr(model, "config", None), "model_type", None)
    declared_qwen_vlm = type(model_type) is str and model_type in QWEN_VLM_MODEL_TYPES
    declared_qwen_strict_text = type(model_type) is str and model_type in (
        "qwen3_5_text",
        "qwen3_5_moe_text",
        "qwen4_text",
        "qwen4_moe_text",
    )
    declared_qwen = declared_qwen_vlm or declared_qwen_strict_text
    if declared_qwen_vlm:
        paths = ["model.language_model.layers", "language_model.layers"]
    elif declared_qwen_strict_text:
        paths = ["model.layers", "layers"]
    for path in paths:
        curr = model
        found = True
        for part in path.split("."):
            if hasattr(curr, part):
                curr = getattr(curr, part)
            else:
                found = False
                break
        if found and isinstance(curr, (nn.ModuleList, list)):
            if declared_qwen and (not isinstance(curr, nn.ModuleList) or not len(curr)
                                  or any(not isinstance(layer, nn.Module) for layer in curr)):
                raise ValueError("Declared Qwen3.5 text stack requires registered nonempty module layers")
            return list(curr)

    if declared_qwen:
        raise ValueError("Declared Qwen3.5 text stack is missing or incompatible")
    if not allow_fallback:
        raise ValueError("Could not locate a recognized transformer layer list without fallback.")
    # Legacy fallback: find the first ModuleList inside the model
    for module in model.modules():
        if isinstance(module, nn.ModuleList) and len(module) > 0:
            return list(module)
    raise ValueError("Could not automatically discover transformer layer list in model.")


def find_output_projections(
    model: nn.Module,
    target_suffixes: Tuple[str, ...] = OUTPUT_PROJECTION_SUFFIXES,
    *,
    allow_fallback: bool = True,
    include_routed_experts: bool = False,
) -> Dict[str, Tuple[int, nn.Linear]]:
    """Return mapping of `module_name -> (layer_idx, nn.Linear)` for residual-writing matrices.

    By default (`include_routed_experts=False`), returns always-active residual writers
    (dense MLPs, MoE `shared_expert.down_proj`, `self_attn.o_proj`, `linear_attn.out_proj`).
    Set `include_routed_experts=True` to additionally include unfused sparse routed experts
    such as `mlp.experts.<e>.down_proj` or `block_sparse_moe.experts.<e>.w2`.
    """
    if type(include_routed_experts) is not bool:
        raise ValueError("include_routed_experts must be a boolean")
    layers = find_transformer_layers(model, allow_fallback=allow_fallback)
    canonical_names = {id(module): name for name, module in model.named_modules()}

    results: Dict[str, Tuple[int, nn.Linear]] = {}
    for layer_idx, layer in enumerate(layers):
        for sub_name, sub_mod in layer.named_modules():
            if isinstance(sub_mod, nn.Linear) and any(
                sub_name.endswith(sfx) for sfx in target_suffixes
            ):
                full_name = canonical_names[id(sub_mod)]
                if not include_routed_experts and is_routed_expert_module(full_name):
                    continue
                results[full_name] = (layer_idx, sub_mod)
    return results


def _explicit_analysis_slices(
    *,
    sequence_tokens: int,
    prompt_tokens: int,
    analysis: LoopAnalysis,
    convention: Literal["observed_token", "predictive_next_token"],
) -> Tuple[slice, Optional[slice]]:
    """Compute generated-span activation slices under an explicit position convention."""
    gen_len = sequence_tokens - prompt_tokens
    if analysis.is_looping and analysis.onset_index is not None:
        onset = analysis.onset_index
        if onset > 0:
            c_start, c_end = generated_span_activation_bounds(
                sequence_tokens=sequence_tokens,
                prompt_tokens=prompt_tokens,
                generated_start=0,
                generated_end=onset,
                convention=convention,
            )
            clean_slice = slice(c_start, c_end)
        else:
            clean_slice = slice(0, 0)
        l_start, l_end = generated_span_activation_bounds(
            sequence_tokens=sequence_tokens,
            prompt_tokens=prompt_tokens,
            generated_start=onset,
            generated_end=gen_len,
            convention=convention,
        )
        return clean_slice, slice(l_start, l_end)
    c_start, c_end = generated_span_activation_bounds(
        sequence_tokens=sequence_tokens,
        prompt_tokens=prompt_tokens,
        generated_start=0,
        generated_end=gen_len,
        convention=convention,
    )
    return slice(c_start, c_end), None


def _normalize_single_sequence_activation(
    hidden: Any,
    expected_sequence_tokens: int,
    *,
    allow_2d: bool = False,
) -> torch.Tensor:
    """Normalize a batch-1 activation tensor to 2D `[seq_len, d]`.

    Decoder layer outputs strictly require 3D `[1, seq_len, d]` (`allow_2d=False`).
    Projection inputs (`allow_2d=True`) additionally accept 2D flattened
    `[seq_len, d]` tensors emitted inside MoE blocks such as
    `Qwen3_5MoeSparseMoeBlock.shared_expert`.
    """
    if not isinstance(hidden, torch.Tensor):
        raise ValueError("Probe capture budget requires full single-sequence activation shapes")
    if hidden.ndim == 3 and hidden.shape[0] == 1 and hidden.shape[1] == expected_sequence_tokens and hidden.shape[2] > 0:
        return hidden.detach()[0]
    if allow_2d and hidden.ndim == 2 and hidden.shape[0] == expected_sequence_tokens and hidden.shape[1] > 0:
        return hidden.detach()
    raise ValueError("Probe capture budget requires full single-sequence activation shapes")


def _find_moe_router_modules(
    model: nn.Module,
    selected_layers: Sequence[Tuple[int, nn.Module]],
) -> Dict[int, Tuple[nn.Module, int, bool]]:
    """Locate per-layer MoE router modules (`mlp.gate`, `block_sparse_moe.gate`, etc.).

    Returns ``layer_idx -> (router_module, top_k, norm_topk_prob)``.
    """
    cfg = getattr(model, "config", None)
    text_cfg = getattr(cfg, "text_config", None) if cfg is not None else None
    cfg_top_k = (
        getattr(text_cfg, "num_experts_per_tok", None)
        or getattr(cfg, "num_experts_per_tok", None)
        or getattr(text_cfg, "top_k", None)
        or getattr(cfg, "top_k", None)
        or 2
    )
    cfg_norm = bool(
        getattr(text_cfg, "norm_topk_prob", getattr(cfg, "norm_topk_prob", False))
    )
    routers: Dict[int, Tuple[nn.Module, int, bool]] = {}
    for layer_idx, layer in selected_layers:
        for block_attr in ("mlp", "block_sparse_moe", "feed_forward", "moe"):
            block = getattr(layer, block_attr, None)
            if block is None or not isinstance(block, nn.Module):
                continue
            gate = getattr(block, "gate", None) or getattr(block, "router", None)
            if gate is not None and isinstance(gate, nn.Module):
                top_k = int(getattr(block, "top_k", getattr(gate, "top_k", cfg_top_k)) or cfg_top_k)
                norm_topk = bool(getattr(block, "norm_topk_prob", getattr(gate, "norm_topk_prob", cfg_norm)))
                routers[layer_idx] = (gate, max(1, top_k), norm_topk)
                break
    return routers


def _extract_routing_map(
    router_out: Any,
    expected_sequence_tokens: int,
    top_k: int,
    norm_topk_prob: bool,
) -> Dict[int, Tuple[torch.Tensor, torch.Tensor]]:
    """Convert MoE router output into `expert_idx -> (token_indices_1d, routing_weights_1d)` on CPU."""
    routing_weights: Optional[torch.Tensor] = None
    selected_experts: Optional[torch.Tensor] = None

    if isinstance(router_out, tuple) and len(router_out) >= 3:
        # HuggingFace Qwen3_5MoeTopKRouter returns (router_logits, routing_weights, selected_experts)
        cand_w = router_out[1]
        cand_e = router_out[2]
        if isinstance(cand_w, torch.Tensor) and isinstance(cand_e, torch.Tensor):
            routing_weights = cand_w.detach().float().cpu()
            selected_experts = cand_e.detach().long().cpu()
    if routing_weights is None or selected_experts is None:
        logits = router_out[0] if isinstance(router_out, tuple) else router_out
        if not isinstance(logits, torch.Tensor):
            return {}
        logits_2d = logits.detach().float().cpu()
        if logits_2d.ndim == 3 and logits_2d.shape[0] == 1:
            logits_2d = logits_2d[0]
        if logits_2d.ndim != 2 or logits_2d.shape[0] != expected_sequence_tokens or logits_2d.shape[1] == 0:
            return {}
        probs = torch.softmax(logits_2d, dim=-1)
        k = min(max(1, int(top_k)), int(probs.shape[1]))
        routing_weights, selected_experts = torch.topk(probs, k=k, dim=-1)
        if norm_topk_prob:
            denom = routing_weights.sum(dim=-1, keepdim=True).clamp_min(1e-12)
            routing_weights = routing_weights / denom
    else:
        if routing_weights.ndim == 3 and routing_weights.shape[0] == 1:
            routing_weights = routing_weights[0]
        if selected_experts.ndim == 3 and selected_experts.shape[0] == 1:
            selected_experts = selected_experts[0]
        if (
            routing_weights.ndim != 2
            or selected_experts.ndim != 2
            or routing_weights.shape != selected_experts.shape
            or routing_weights.shape[0] != expected_sequence_tokens
        ):
            return {}

    per_expert: Dict[int, Tuple[List[int], List[float]]] = {}
    sel_list = selected_experts.tolist()
    wt_list = routing_weights.tolist()
    for tok_pos, (experts_row, weights_row) in enumerate(zip(sel_list, wt_list)):
        for exp_id, weight_val in zip(experts_row, weights_row):
            bucket = per_expert.setdefault(int(exp_id), ([], []))
            bucket[0].append(tok_pos)
            bucket[1].append(float(weight_val))
    return {
        exp_id: (
            torch.tensor(tok_idxs, dtype=torch.long),
            torch.tensor(wts, dtype=torch.float32),
        )
        for exp_id, (tok_idxs, wts) in per_expert.items()
    }


def _build_span_mask(spans: Tuple[slice, ...], seq_len: int) -> Tuple[torch.Tensor, int]:
    mask = torch.zeros(seq_len, dtype=torch.bool)
    count = 0
    for span in spans:
        if span.stop > span.start:
            mask[span] = True
            count += span.stop - span.start
    return mask, count


def _probe_forward_kwargs(model: nn.Module) -> Dict[str, Any]:
    """Return memory-saving forward kwargs (use_cache=False, logits_to_keep=1) when supported.

    Hooked transformer layers and MLP down_proj inputs are unaffected because
    logits_to_keep only slices the hidden states after the final layer norm
    before lm_head, preventing 16+ GiB logit allocations on 32K-token sequences.
    """
    kwargs: Dict[str, Any] = {}
    try:
        params = inspect.signature(model.forward).parameters
    except (TypeError, ValueError):
        return kwargs
    if "use_cache" in params:
        kwargs["use_cache"] = False
    if "logits_to_keep" in params:
        kwargs["logits_to_keep"] = 1
    return kwargs


def _supports_chunked_prefill(model: nn.Module) -> bool:
    """Return True if model.forward accepts past_key_values and use_cache (or **kwargs)."""
    try:
        params = inspect.signature(model.forward).parameters
    except (TypeError, ValueError):
        return False
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    return has_var_kw or ("past_key_values" in params and "use_cache" in params)


def _clip_slices_to_chunk(
    spans: Tuple[slice, ...],
    chunk_start: int,
    chunk_end: int,
) -> Tuple[slice, ...]:
    """Project sequence-level [start, stop) slices onto a [chunk_start, chunk_end) window."""
    clipped: List[slice] = []
    for span in spans:
        lo = max(span.start, chunk_start)
        hi = min(span.stop, chunk_end)
        if hi > lo:
            clipped.append(slice(lo - chunk_start, hi - chunk_start))
    return tuple(clipped)


def _merge_span_summary(
    store: Dict[Any, Dict[str, Tuple[torch.Tensor, int]]],
    key: Any,
    incoming: Dict[str, Tuple[torch.Tensor, int]],
) -> None:
    """Accumulate per-chunk (sum_vec, count) span statistics into store[key]."""
    if not incoming:
        return
    dest = store.setdefault(key, {})
    for label, (vec, cnt) in incoming.items():
        if label in dest:
            prev_vec, prev_cnt = dest[label]
            dest[label] = (prev_vec + vec, prev_cnt + cnt)
        else:
            dest[label] = (vec, cnt)


@torch.no_grad()
def collect_contrastive_activations(
    model: nn.Module,
    sequences: List[torch.Tensor] | Tuple[torch.Tensor, ...],
    prompt_lengths: List[int] | Tuple[int, ...],
    min_ngram: int = 3,
    min_repeats: int = 3,
    *,
    convention: Optional[Literal["observed_token", "predictive_next_token"]] = None,
    capture_budget: ProbeCaptureBudget | None = None,
) -> Tuple[TrajectoryActivations, List[LoopAnalysis]]:
    """Run forward passes on generated sequences and aggregate looping vs. clean activations.

    Args:
        model: PyTorch transformer model.
        sequences: List of 1D token ID tensors `[seq_len]` containing prompt + generation.
        prompt_lengths: Prompt token length for each sequence.
        min_ngram: Minimum n-gram size for loop detection.
        min_repeats: Minimum consecutive repeats to classify as a loop.
        convention: Optional explicit token-position convention (`"observed_token"` or
            `"predictive_next_token"`). When omitted, retains legacy boundary slicing.
        capture_budget: Optional complete-input and cumulative hook-work limits.
    """
    if convention is not None and (
        type(convention) is not str or convention not in ("observed_token", "predictive_next_token")
    ):
        raise ValueError("Probe position convention must be 'observed_token' or 'predictive_next_token'")
    if capture_budget is not None and type(capture_budget) is not ProbeCaptureBudget:
        raise ValueError("Probe capture budget requires a frozen ProbeCaptureBudget")
    if type(sequences) not in (list, tuple) or type(prompt_lengths) not in (list, tuple) or not sequences or len(sequences) != len(prompt_lengths):
        raise ValueError("Probe inputs require complete nonempty plain sequence/prompt-length batches")
    if capture_budget is not None and len(sequences) > capture_budget.max_sequences:
        raise ValueError("Probe capture budget sequence limit exceeded")
    paired_inputs = tuple(zip(sequences, prompt_lengths))
    total_tokens = 0
    preflight_analyses: List[LoopAnalysis] = []
    preflight_slices: List[Tuple[slice, Optional[slice]]] = []
    for sequence, prompt_length in paired_inputs:
        if (not isinstance(sequence, torch.Tensor) or sequence.ndim != 1 or sequence.numel() == 0
                or sequence.dtype not in (torch.int32, torch.int64) or type(prompt_length) is not int
                or not 0 <= prompt_length < sequence.numel()):
            raise ValueError("Probe inputs require integer token vectors and prompt lengths leaving generated tokens")
        total_tokens += sequence.numel()
        if capture_budget is not None and (sequence.numel() > capture_budget.max_sequence_tokens
                                           or total_tokens > capture_budget.max_total_tokens):
            raise ValueError("Probe capture budget token limit exceeded")
        if convention is not None:
            analysis = detect_loop_onset(
                sequence[prompt_length:].tolist(), min_ngram=min_ngram, min_repeats=min_repeats
            )
            preflight_analyses.append(analysis)
            preflight_slices.append(
                _explicit_analysis_slices(
                    sequence_tokens=sequence.numel(),
                    prompt_tokens=prompt_length,
                    analysis=analysis,
                    convention=convention,
                )
            )
    input_metadata = tuple((tuple(sequence.shape), sequence.dtype) for sequence, _ in paired_inputs) if capture_budget is not None else ()
    model.eval()
    layers = find_transformer_layers(model)
    proj_modules = find_output_projections(model)

    stats = TrajectoryActivations(position_convention=convention)
    analyses: List[LoopAnalysis] = []

    current_layer_outputs: Dict[int, Dict[str, Tuple[torch.Tensor, int]]] = {}
    current_proj_inputs: Dict[str, Dict[str, Tuple[torch.Tensor, int]]] = {}
    hooks = []
    clean_slice = slice(0, 0)
    loop_slice = None
    expected_sequence_tokens = 0
    summary_elements = 0
    reduction_elements = 0

    def summarize_spans(hidden: torch.Tensor, *, allow_2d: bool = False) -> Dict[str, Tuple[torch.Tensor, int]]:
        nonlocal summary_elements, reduction_elements
        if capture_budget is not None:
            values = _normalize_single_sequence_activation(hidden, expected_sequence_tokens, allow_2d=allow_2d)
        elif allow_2d and isinstance(hidden, torch.Tensor) and hidden.ndim == 2:
            values = hidden.detach()
        else:
            values = hidden.detach()[0]
        summary = {}
        for label, span in (("clean", clean_slice), ("loop", loop_slice)):
            if span is not None and span.stop > span.start:
                vectors = values[span]
                if capture_budget is not None:
                    summary_elements += vectors.shape[1]
                    reduction_elements += vectors.numel()
                    if (summary_elements > capture_budget.max_summary_elements
                            or reduction_elements > capture_budget.max_reduction_elements):
                        raise ValueError("Probe capture budget cumulative hook-work limit exceeded")
                summary[label] = (vectors.float().sum(dim=0).cpu(), vectors.shape[0])
        return summary

    def make_layer_hook(idx: int):
        def hook(_mod, _inp, out):
            hidden = out[0] if isinstance(out, tuple) else out
            current_layer_outputs[idx] = summarize_spans(hidden, allow_2d=False)
        return hook

    def make_proj_hook(name: str):
        def hook(_mod, inp, _out):
            x = inp[0] if isinstance(inp, tuple) else inp
            current_proj_inputs[name] = summarize_spans(x, allow_2d=True)
        return hook

    try:
        for idx, layer in enumerate(layers):
            hooks.append(layer.register_forward_hook(make_layer_hook(idx)))
        for name, (_idx, mod) in proj_modules.items():
            hooks.append(mod.register_forward_hook(make_proj_hook(name)))

        device = next(model.parameters()).device
        fwd_kwargs = _probe_forward_kwargs(model)

        for input_index, (seq, p_len) in enumerate(paired_inputs):
            if capture_budget is not None and (tuple(seq.shape), seq.dtype) != input_metadata[input_index]:
                raise ValueError("Probe capture budget input metadata changed after preflight")
            if convention is not None:
                analysis = preflight_analyses[input_index]
                clean_slice, loop_slice = preflight_slices[input_index]
            else:
                gen_ids = seq[p_len:].tolist()
                analysis = detect_loop_onset(
                    gen_ids, min_ngram=min_ngram, min_repeats=min_repeats
                )
                if analysis.is_looping and analysis.onset_index is not None:
                    abs_onset = p_len + analysis.onset_index
                    clean_slice = slice(max(0, p_len - 1), max(p_len, abs_onset))
                    loop_slice = slice(abs_onset, len(seq))
                else:
                    clean_slice = slice(max(0, p_len - 1), len(seq))
                    loop_slice = None
            analyses.append(analysis)

            current_layer_outputs.clear()
            current_proj_inputs.clear()

            expected_sequence_tokens = seq.numel()
            input_ids = seq.unsqueeze(0).to(device)
            model(input_ids, **fwd_kwargs)
            if loop_slice is not None:
                stats.num_looping_prompts += 1
            else:
                stats.num_clean_prompts += 1

            for idx, summary in current_layer_outputs.items():
                if "clean" in summary:
                    c_sum, c_count = summary["clean"]
                    stats.residual_clean_sum[idx] = (
                        stats.residual_clean_sum.get(idx, torch.zeros_like(c_sum)) + c_sum
                    )
                    stats.residual_clean_count[idx] = (
                        stats.residual_clean_count.get(idx, 0) + c_count
                    )

                if "loop" in summary:
                    l_sum, l_count = summary["loop"]
                    stats.residual_loop_sum[idx] = (
                        stats.residual_loop_sum.get(idx, torch.zeros_like(l_sum)) + l_sum
                    )
                    stats.residual_loop_count[idx] = (
                        stats.residual_loop_count.get(idx, 0) + l_count
                    )

            for name, summary in current_proj_inputs.items():
                if "clean" in summary:
                    c_sum, c_count = summary["clean"]
                    stats.module_input_clean_sum[name] = (
                        stats.module_input_clean_sum.get(name, torch.zeros_like(c_sum))
                        + c_sum
                    )
                    stats.module_input_clean_count[name] = (
                        stats.module_input_clean_count.get(name, 0) + c_count
                    )

                if "loop" in summary:
                    l_sum, l_count = summary["loop"]
                    stats.module_input_loop_sum[name] = (
                        stats.module_input_loop_sum.get(name, torch.zeros_like(l_sum))
                        + l_sum
                    )
                    stats.module_input_loop_count[name] = (
                        stats.module_input_loop_count.get(name, 0) + l_count
                    )
    finally:
        for h in hooks:
            h.remove()

    return stats, analyses


CONTRASTIVE_MODES: Tuple[str, ...] = ("pooled", "paired_onset")
ContrastiveMode = Literal["pooled", "paired_onset"]


@torch.no_grad()
def collect_recorded_contrastive_activations(
    model: nn.Module,
    records: Sequence[GenerationRecord],
    *,
    convention: Literal["observed_token", "predictive_next_token"],
    target_layers: Optional[Sequence[int]] = None,
    target_projections: Optional[Sequence[str]] = None,
    prompt_balanced: bool = True,
    capture_budget: ProbeCaptureBudget | None = None,
    include_post_recovery_clean: bool = False,
    balance_by: Literal["item", "sample"] = "item",
    exclude_cap_hit_from_clean: bool = False,
    contrastive_mode: ContrastiveMode = "pooled",
    onset_window: int = 512,
    include_routed_experts: bool = False,
    prefill_chunk_size: Optional[int] = None,
) -> TrajectoryActivations:
    """Reduce declared recorded spans; optional work bounds do not authenticate a run.

    Consumes persisted `GenerationRecord.health.repetition.spans` directly rather than
    recomputing repetition labels, maps spans under an explicit position convention,
    and hooks only requested layers and output projections (refusing arbitrary fallback
    ModuleList discovery). When `prompt_balanced=True`, `balance_by="item"` weights each
    contributing problem (`item_id`) equally across its samples; `include_post_recovery_clean=True`
    additionally includes non-overlapping clean spans occurring between or after loop spans.
    When `exclude_cap_hit_from_clean=True`, `finish_reason=="length"` (cap-hit) trajectories
    without exact repetition spans are excluded from `clean_slices` rather than polluting the
    productive reference mean, and cap-hit trajectories with spans contribute only their
    pre-onset prefix to `clean_slices`.
    When `contrastive_mode="paired_onset"`, only looping trajectories with a non-empty pre-onset
    prefix (`onset > 0`) are probed, pairing equal-length adjacent windows `[onset - w, onset)`
    (productive pre-onset) against `[onset, onset + w)` (post-onset loop) where
    `w = min(onset_window, onset, first_span_len)`, cancelling problem-content and
    sequence-position drift by construction and truncating the forward pass at `onset + w`.
    When `include_routed_experts=True` (or when `target_projections` names routed experts),
    hooks per-layer MoE routers alongside unfused routed experts and accumulates exact
    routing-frequency-weighted expected activations `E[g_{t,e} * x_{t,e}]`.
    When `prefill_chunk_size` is a positive integer, sequences longer than `prefill_chunk_size`
    are streamed through `model(..., use_cache=True, past_key_values=...)` in bounded chunks
    (zero hook work on prompt-only chunks; exact sum/count accumulation across generated spans),
    enabling activation probing on 64K-200K+ long-context trajectories without activation OOM.
    """
    if type(convention) is not str or convention not in ("observed_token", "predictive_next_token"):
        raise ValueError("Recorded probe requires an explicit supported position convention")
    if type(prompt_balanced) is not bool:
        raise ValueError("Recorded probe prompt_balanced flag must be boolean")
    if type(include_post_recovery_clean) is not bool:
        raise ValueError("Recorded probe include_post_recovery_clean flag must be boolean")
    if type(exclude_cap_hit_from_clean) is not bool:
        raise ValueError("Recorded probe exclude_cap_hit_from_clean flag must be boolean")
    if type(include_routed_experts) is not bool:
        raise ValueError("Recorded probe include_routed_experts flag must be boolean")
    if type(balance_by) is not str or balance_by not in ("item", "sample"):
        raise ValueError("Recorded probe balance_by must be 'item' or 'sample'")
    if type(contrastive_mode) is not str or contrastive_mode not in CONTRASTIVE_MODES:
        raise ValueError(f"Recorded probe contrastive_mode must be one of {CONTRASTIVE_MODES}")
    if type(onset_window) is not int or onset_window < 1:
        raise ValueError("Recorded probe onset_window must be a positive integer")
    if prefill_chunk_size is not None and (type(prefill_chunk_size) is not int or prefill_chunk_size < 1):
        raise ValueError("Recorded probe prefill_chunk_size must be a positive integer or None")
    if capture_budget is not None and type(capture_budget) is not ProbeCaptureBudget:
        raise ValueError("Probe capture budget requires a frozen ProbeCaptureBudget")
    if type(records) not in (list, tuple) or not records or any(not isinstance(r, GenerationRecord) for r in records):
        raise ValueError("Recorded probe requires a nonempty sequence of GenerationRecord instances")
    records = tuple(records)
    if capture_budget is not None and len(records) > capture_budget.max_sequences:
        raise ValueError("Probe capture budget sequence limit exceeded")
    if target_layers is not None:
        if (
            type(target_layers) not in (list, tuple)
            or not target_layers
            or any(type(idx) is not int or idx < 0 for idx in target_layers)
            or len(set(target_layers)) != len(target_layers)
        ):
            raise ValueError("Recorded probe target_layers must be nonempty unique nonnegative integers")
    if target_projections is not None:
        if (
            type(target_projections) not in (list, tuple)
            or not target_projections
            or any(type(name) is not str or not name for name in target_projections)
            or len(set(target_projections)) != len(target_projections)
        ):
            raise ValueError("Recorded probe target_projections must be nonempty unique module names")

    prepared_items: List[Tuple[str, Tuple[int, ...], Tuple[slice, ...], Tuple[slice, ...]]] = []
    total_tokens = 0
    declaration = (records[0].experiment_id, records[0].candidate_id, records[0].profile_id)
    repetition_spec = None
    seen_keys = set()
    for record in records:
        if (record.experiment_id, record.candidate_id, record.profile_id) != declaration:
            raise ValueError("Recorded probe batch identity must match one experiment/candidate/profile")
        if record.key in seen_keys:
            raise ValueError("Recorded probe refuses duplicate sample identity")
        seen_keys.add(record.key)
        if record.finish_reason in ("cancelled", "error"):
            raise ValueError("Recorded probe refuses cancelled or errored generation records")
        if record.prompt_token_ids is None or not record.generated_token_ids:
            raise ValueError("Recorded probe requires prompt_token_ids and nonempty generated_token_ids")
        if (
            record.health is None
            or record.health.repetition is None
            or record.health.repetition.status != "complete"
            or record.health.repetition.token_count != len(record.generated_token_ids)
        ):
            raise ValueError("Recorded probe requires complete attached repetition observations")
        if repetition_spec is not None and repetition_spec != record.health.repetition.spec_sha256:
            raise ValueError("Recorded probe repetition specification identity must match")
        repetition_spec = record.health.repetition.spec_sha256
        gen_len = len(record.generated_token_ids)
        spans = record.health.repetition.spans

        if contrastive_mode == "paired_onset":
            if not spans:
                continue
            ordered_spans = sorted(spans, key=lambda span: (span.start, span.end))
            first_span = ordered_spans[0]
            onset = first_span.start
            span_len = first_span.end - onset
            if onset <= 0 or span_len <= 0:
                continue
            win = min(onset_window, onset, span_len)
            trunc_gen_end = onset + win
            seq_tokens = record.prompt_token_ids + record.generated_token_ids[:trunc_gen_end]
            seq_len = len(seq_tokens)
            total_tokens += seq_len
            if capture_budget is not None and (
                seq_len > capture_budget.max_sequence_tokens or total_tokens > capture_budget.max_total_tokens
            ):
                raise ValueError("Probe capture budget token limit exceeded")
            c_start, c_end = generated_span_activation_bounds(
                sequence_tokens=seq_len,
                prompt_tokens=record.prompt_tokens,
                generated_start=onset - win,
                generated_end=onset,
                convention=convention,
            )
            l_start, l_end = generated_span_activation_bounds(
                sequence_tokens=seq_len,
                prompt_tokens=record.prompt_tokens,
                generated_start=onset,
                generated_end=onset + win,
                convention=convention,
            )
            prepared_items.append((record.key.item_id, seq_tokens, (slice(c_start, c_end),), (slice(l_start, l_end),)))
            continue

        seq_len = record.prompt_tokens + gen_len
        total_tokens += seq_len
        if capture_budget is not None and (
            seq_len > capture_budget.max_sequence_tokens or total_tokens > capture_budget.max_total_tokens
        ):
            raise ValueError("Probe capture budget token limit exceeded")
        is_cap_hit = record.finish_reason == "length" or bool(record.health.cap_hit)
        if spans:
            ordered_spans = sorted(spans, key=lambda span: (span.start, span.end))
            clean_intervals: List[Tuple[int, int]] = []
            if include_post_recovery_clean and not (exclude_cap_hit_from_clean and is_cap_hit):
                cursor = 0
                for span in ordered_spans:
                    if span.start > cursor:
                        clean_intervals.append((cursor, span.start))
                    cursor = max(cursor, span.end)
                if cursor < gen_len:
                    clean_intervals.append((cursor, gen_len))
            elif ordered_spans[0].start > 0:
                clean_intervals.append((0, ordered_spans[0].start))
            clean_slices = tuple(
                slice(*generated_span_activation_bounds(
                    sequence_tokens=seq_len,
                    prompt_tokens=record.prompt_tokens,
                    generated_start=start,
                    generated_end=end,
                    convention=convention,
                )) for start, end in clean_intervals
            )
            loop_slices = tuple(
                slice(*generated_span_activation_bounds(
                    sequence_tokens=seq_len,
                    prompt_tokens=record.prompt_tokens,
                    generated_start=span.start,
                    generated_end=span.end,
                    convention=convention,
                )) for span in ordered_spans
            )
        elif exclude_cap_hit_from_clean and is_cap_hit:
            # Ambiguous non-exact cap-hit trajectory: exclude from clean reference mean and skip forward pass.
            continue
        else:
            c_start, c_end = generated_span_activation_bounds(
                sequence_tokens=seq_len,
                prompt_tokens=record.prompt_tokens,
                generated_start=0,
                generated_end=gen_len,
                convention=convention,
            )
            clean_slices = (slice(c_start, c_end),)
            loop_slices = ()
        prepared_items.append((record.key.item_id, record.prompt_token_ids + record.generated_token_ids, clean_slices, loop_slices))

    effective_include_routed = include_routed_experts or (
        target_projections is not None and any(is_routed_expert_module(name) for name in target_projections)
    )
    all_layers = find_transformer_layers(model, allow_fallback=False)
    all_projs = find_output_projections(
        model,
        allow_fallback=False,
        include_routed_experts=effective_include_routed,
    )
    if target_layers is not None:
        if any(idx >= len(all_layers) for idx in target_layers):
            raise ValueError("Recorded probe target_layers index is out of range")
        selected_layers = [(idx, all_layers[idx]) for idx in target_layers]
    else:
        selected_layers = list(enumerate(all_layers))
    if target_projections is not None:
        missing = [name for name in target_projections if name not in all_projs]
        if missing:
            raise ValueError(f"Recorded probe target_projections not found: {missing[0]}")
        selected_projs = [(name, all_projs[name][0], all_projs[name][1]) for name in target_projections]
    else:
        selected_projs = [(name, idx, mod) for name, (idx, mod) in all_projs.items()]

    routed_projs: Dict[str, Tuple[int, Optional[int], nn.Linear]] = {
        name: (layer_idx, extract_routed_expert_index(name), mod)
        for name, layer_idx, mod in selected_projs
        if is_routed_expert_module(name)
    }
    moe_routers = _find_moe_router_modules(model, selected_layers) if routed_projs else {}

    model.eval()
    stats = TrajectoryActivations(position_convention=convention)
    current_layer_outputs: Dict[int, Dict[str, Tuple[torch.Tensor, int]]] = {}
    current_proj_inputs: Dict[str, Dict[str, Tuple[torch.Tensor, int]]] = {}
    current_layer_routing: Dict[int, Dict[int, Tuple[torch.Tensor, torch.Tensor]]] = {}
    hooks = []
    active_cleans: Tuple[slice, ...] = ()
    active_loops: Tuple[slice, ...] = ()
    active_clean_mask: Optional[torch.Tensor] = None
    active_loop_mask: Optional[torch.Tensor] = None
    active_clean_count = 0
    active_loop_count = 0
    expected_sequence_tokens = 0
    summary_elements = 0
    reduction_elements = 0

    item_layer_clean: Dict[int, Dict[str, Tuple[torch.Tensor, int]]] = {}
    item_layer_loop: Dict[int, Dict[str, Tuple[torch.Tensor, int]]] = {}
    item_proj_clean: Dict[str, Dict[str, Tuple[torch.Tensor, int]]] = {}
    item_proj_loop: Dict[str, Dict[str, Tuple[torch.Tensor, int]]] = {}

    def summarize_spans(hidden: torch.Tensor, *, allow_2d: bool = False) -> Dict[str, Tuple[torch.Tensor, int]]:
        nonlocal summary_elements, reduction_elements
        if not active_cleans and not active_loops:
            return {}
        values = _normalize_single_sequence_activation(hidden, expected_sequence_tokens, allow_2d=allow_2d)
        summary: Dict[str, Tuple[torch.Tensor, int]] = {}
        for label, spans in (("clean", active_cleans), ("loop", active_loops)):
            spans = tuple(span for span in spans if span.stop > span.start)
            if spans:
                count = sum(span.stop - span.start for span in spans)
                if capture_budget is not None:
                    summary_elements += values.shape[1]
                    reduction_elements += count * values.shape[1]
                    if (
                        summary_elements > capture_budget.max_summary_elements
                        or reduction_elements > capture_budget.max_reduction_elements
                    ):
                        raise ValueError("Probe capture budget cumulative hook-work limit exceeded")
                reduced = values[spans[0]].float().sum(dim=0)
                for span in spans[1:]:
                    reduced = reduced + values[span].float().sum(dim=0)
                summary[label] = (reduced.cpu(), count)
        return summary

    def summarize_routed_expert_spans(
        name: str,
        layer_idx: int,
        exp_idx: Optional[int],
        hidden: torch.Tensor,
    ) -> Dict[str, Tuple[torch.Tensor, int]]:
        nonlocal summary_elements, reduction_elements
        if active_clean_count <= 0 and active_loop_count <= 0:
            return {}
        if not isinstance(hidden, torch.Tensor):
            raise ValueError(f"Routed expert hook requires Tensor input for {name}")
        routing_for_layer = current_layer_routing.get(layer_idx)
        routing_entry = routing_for_layer.get(exp_idx) if (routing_for_layer is not None and exp_idx is not None) else None

        # Full-sequence input (either dense-dispatched expert or batch-1 3D/2D tensor)
        is_full_seq = (
            (hidden.ndim == 3 and hidden.shape[0] == 1 and hidden.shape[1] == expected_sequence_tokens)
            or (hidden.ndim == 2 and hidden.shape[0] == expected_sequence_tokens)
        )
        if routing_entry is None:
            if is_full_seq:
                return summarize_spans(hidden, allow_2d=True)
            return {}

        tok_idxs, weights = routing_entry
        if is_full_seq and int(tok_idxs.numel()) != expected_sequence_tokens:
            values = _normalize_single_sequence_activation(hidden, expected_sequence_tokens, allow_2d=True)
            routed_vals = values[tok_idxs.to(values.device)].float().cpu()
        elif hidden.ndim == 2 and int(hidden.shape[0]) == int(tok_idxs.numel()) and hidden.shape[1] > 0:
            routed_vals = hidden.detach().float().cpu()
        elif is_full_seq and int(tok_idxs.numel()) == expected_sequence_tokens:
            values = _normalize_single_sequence_activation(hidden, expected_sequence_tokens, allow_2d=True)
            routed_vals = values[tok_idxs.to(values.device)].float().cpu()
        else:
            return {}

        d_in = int(routed_vals.shape[1])
        summary: Dict[str, Tuple[torch.Tensor, int]] = {}
        for label, span_mask, total_count in (
            ("clean", active_clean_mask, active_clean_count),
            ("loop", active_loop_mask, active_loop_count),
        ):
            if total_count <= 0 or span_mask is None:
                continue
            in_span = span_mask[tok_idxs]
            matched_rows = int(in_span.sum().item())
            if capture_budget is not None:
                summary_elements += d_in
                reduction_elements += matched_rows * d_in
                if (
                    summary_elements > capture_budget.max_summary_elements
                    or reduction_elements > capture_budget.max_reduction_elements
                ):
                    raise ValueError("Probe capture budget cumulative hook-work limit exceeded")
            if matched_rows > 0:
                weighted_sum = (routed_vals[in_span] * weights[in_span].unsqueeze(-1)).sum(dim=0)
            else:
                weighted_sum = torch.zeros(d_in, dtype=torch.float32)
            summary[label] = (weighted_sum, total_count)
            if label == "clean":
                stats.expert_routing_clean_count[name] = stats.expert_routing_clean_count.get(name, 0) + matched_rows
            else:
                stats.expert_routing_loop_count[name] = stats.expert_routing_loop_count.get(name, 0) + matched_rows
        return summary

    def make_layer_hook(idx: int):
        def hook(_mod, _inp, out):
            hidden = out[0] if isinstance(out, tuple) else out
            _merge_span_summary(current_layer_outputs, idx, summarize_spans(hidden, allow_2d=False))

        return hook

    def make_router_hook(idx: int, top_k: int, norm_topk: bool):
        def hook(_mod, _inp, out):
            if active_clean_count <= 0 and active_loop_count <= 0:
                return
            current_layer_routing[idx] = _extract_routing_map(out, expected_sequence_tokens, top_k, norm_topk)

        return hook

    def make_proj_hook(name: str, layer_idx: int):
        is_routed = name in routed_projs
        exp_idx = routed_projs[name][1] if is_routed else None

        def hook(_mod, inp, _out):
            x = inp[0] if isinstance(inp, tuple) else inp
            if is_routed:
                _merge_span_summary(current_proj_inputs, name, summarize_routed_expert_spans(name, layer_idx, exp_idx, x))
            else:
                _merge_span_summary(current_proj_inputs, name, summarize_spans(x, allow_2d=True))

        return hook

    def _accum_item(store: Dict[Any, Dict[str, Tuple[torch.Tensor, int]]], key: Any, item_id: str, mean_vec: torch.Tensor) -> None:
        bucket = store.setdefault(key, {})
        if item_id in bucket:
            prev_sum, prev_count = bucket[item_id]
            bucket[item_id] = (prev_sum + mean_vec, prev_count + 1)
        else:
            bucket[item_id] = (mean_vec, 1)

    try:
        for idx, layer in selected_layers:
            hooks.append(layer.register_forward_hook(make_layer_hook(idx)))
        for idx, (router_mod, top_k, norm_topk) in moe_routers.items():
            hooks.append(router_mod.register_forward_hook(make_router_hook(idx, top_k, norm_topk)))
        for name, layer_idx, mod in selected_projs:
            hooks.append(mod.register_forward_hook(make_proj_hook(name, layer_idx)))

        device = next(model.parameters()).device
        if device.type == "meta":
            device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        fwd_kwargs = _probe_forward_kwargs(model)
        can_chunk = _supports_chunked_prefill(model)
        use_item_balancing = prompt_balanced and balance_by == "item"
        for item_id, token_ids, clean_slices, loop_slices in prepared_items:
            current_layer_outputs.clear()
            current_proj_inputs.clear()
            current_layer_routing.clear()
            seq_len = len(token_ids)
            seq_clean_count = sum(max(0, s.stop - s.start) for s in clean_slices)
            seq_loop_count = sum(max(0, s.stop - s.start) for s in loop_slices)

            if prefill_chunk_size is not None and seq_len > prefill_chunk_size:
                if not can_chunk:
                    raise ValueError(
                        "Chunked-prefill probing requires a model whose forward() accepts past_key_values and use_cache"
                    )
                all_spans = clean_slices + loop_slices
                effective_len = max((s.stop for s in all_spans), default=seq_len)
                past_kv: Any = None
                chunk_base_kwargs = {**fwd_kwargs, "use_cache": True}
                for chunk_start in range(0, effective_len, prefill_chunk_size):
                    chunk_end = min(chunk_start + prefill_chunk_size, effective_len)
                    current_layer_routing.clear()
                    active_cleans = _clip_slices_to_chunk(clean_slices, chunk_start, chunk_end)
                    active_loops = _clip_slices_to_chunk(loop_slices, chunk_start, chunk_end)
                    expected_sequence_tokens = chunk_end - chunk_start
                    if routed_projs and (active_cleans or active_loops):
                        active_clean_mask, active_clean_count = _build_span_mask(active_cleans, expected_sequence_tokens)
                        active_loop_mask, active_loop_count = _build_span_mask(active_loops, expected_sequence_tokens)
                    else:
                        active_clean_mask = None
                        active_loop_mask = None
                        active_clean_count = 0
                        active_loop_count = 0
                    chunk_tensor = torch.tensor(token_ids[chunk_start:chunk_end], dtype=torch.int64)
                    call_kwargs = dict(chunk_base_kwargs)
                    if past_kv is not None:
                        call_kwargs["past_key_values"] = past_kv
                    out = model(chunk_tensor.unsqueeze(0).to(device), **call_kwargs)
                    past_kv = getattr(out, "past_key_values", None)
                    if past_kv is None and isinstance(out, tuple) and len(out) > 1:
                        past_kv = out[1]
                    del out
                    if past_kv is None and chunk_end < effective_len:
                        raise ValueError("Model forward() did not return past_key_values during chunked-prefill probing")
                del past_kv
            else:
                active_cleans = clean_slices
                active_loops = loop_slices
                expected_sequence_tokens = seq_len
                if routed_projs:
                    active_clean_mask, active_clean_count = _build_span_mask(clean_slices, expected_sequence_tokens)
                    active_loop_mask, active_loop_count = _build_span_mask(loop_slices, expected_sequence_tokens)
                else:
                    active_clean_mask = None
                    active_loop_mask = None
                    active_clean_count = 0
                    active_loop_count = 0
                seq_tensor = torch.tensor(token_ids, dtype=torch.int64)
                model(seq_tensor.unsqueeze(0).to(device), **fwd_kwargs)
            if device.type == "cuda":
                torch.cuda.empty_cache()
            # Ensure unrouted sparse experts still contribute zero to the unbiased expected residual denominator
            if routed_projs:
                for name, (_lidx, _eidx, mod) in routed_projs.items():
                    if name not in current_proj_inputs:
                        zero_summary: Dict[str, Tuple[torch.Tensor, int]] = {}
                        if seq_clean_count > 0:
                            zero_summary["clean"] = (torch.zeros(mod.in_features, dtype=torch.float32), seq_clean_count)
                        if seq_loop_count > 0:
                            zero_summary["loop"] = (torch.zeros(mod.in_features, dtype=torch.float32), seq_loop_count)
                        if zero_summary:
                            current_proj_inputs[name] = zero_summary
            if loop_slices:
                stats.num_looping_prompts += 1
            else:
                stats.num_clean_prompts += 1

            for idx, summary in current_layer_outputs.items():
                if "clean" in summary:
                    c_sum, c_count = summary["clean"]
                    if use_item_balancing:
                        _accum_item(item_layer_clean, idx, item_id, c_sum / float(c_count))
                    else:
                        vec = (c_sum / float(c_count)) if prompt_balanced else c_sum
                        weight = 1 if prompt_balanced else c_count
                        stats.residual_clean_sum[idx] = stats.residual_clean_sum.get(idx, torch.zeros_like(vec)) + vec
                        stats.residual_clean_count[idx] = stats.residual_clean_count.get(idx, 0) + weight
                if "loop" in summary:
                    l_sum, l_count = summary["loop"]
                    if use_item_balancing:
                        _accum_item(item_layer_loop, idx, item_id, l_sum / float(l_count))
                    else:
                        vec = (l_sum / float(l_count)) if prompt_balanced else l_sum
                        weight = 1 if prompt_balanced else l_count
                        stats.residual_loop_sum[idx] = stats.residual_loop_sum.get(idx, torch.zeros_like(vec)) + vec
                        stats.residual_loop_count[idx] = stats.residual_loop_count.get(idx, 0) + weight

            for name, summary in current_proj_inputs.items():
                if "clean" in summary:
                    c_sum, c_count = summary["clean"]
                    if use_item_balancing:
                        _accum_item(item_proj_clean, name, item_id, c_sum / float(c_count))
                    else:
                        vec = (c_sum / float(c_count)) if prompt_balanced else c_sum
                        weight = 1 if prompt_balanced else c_count
                        stats.module_input_clean_sum[name] = (
                            stats.module_input_clean_sum.get(name, torch.zeros_like(vec)) + vec
                        )
                        stats.module_input_clean_count[name] = stats.module_input_clean_count.get(name, 0) + weight
                if "loop" in summary:
                    l_sum, l_count = summary["loop"]
                    if use_item_balancing:
                        _accum_item(item_proj_loop, name, item_id, l_sum / float(l_count))
                    else:
                        vec = (l_sum / float(l_count)) if prompt_balanced else l_sum
                        weight = 1 if prompt_balanced else l_count
                        stats.module_input_loop_sum[name] = (
                            stats.module_input_loop_sum.get(name, torch.zeros_like(vec)) + vec
                        )
                        stats.module_input_loop_count[name] = stats.module_input_loop_count.get(name, 0) + weight

        if use_item_balancing:
            for idx, per_item in item_layer_clean.items():
                for item_sum, item_samples in per_item.values():
                    vec = item_sum / float(item_samples)
                    stats.residual_clean_sum[idx] = stats.residual_clean_sum.get(idx, torch.zeros_like(vec)) + vec
                    stats.residual_clean_count[idx] = stats.residual_clean_count.get(idx, 0) + 1
            for idx, per_item in item_layer_loop.items():
                for item_sum, item_samples in per_item.values():
                    vec = item_sum / float(item_samples)
                    stats.residual_loop_sum[idx] = stats.residual_loop_sum.get(idx, torch.zeros_like(vec)) + vec
                    stats.residual_loop_count[idx] = stats.residual_loop_count.get(idx, 0) + 1
            for name, per_item in item_proj_clean.items():
                for item_sum, item_samples in per_item.values():
                    vec = item_sum / float(item_samples)
                    stats.module_input_clean_sum[name] = (
                        stats.module_input_clean_sum.get(name, torch.zeros_like(vec)) + vec
                    )
                    stats.module_input_clean_count[name] = stats.module_input_clean_count.get(name, 0) + 1
            for name, per_item in item_proj_loop.items():
                for item_sum, item_samples in per_item.values():
                    vec = item_sum / float(item_samples)
                    stats.module_input_loop_sum[name] = (
                        stats.module_input_loop_sum.get(name, torch.zeros_like(vec)) + vec
                    )
                    stats.module_input_loop_count[name] = stats.module_input_loop_count.get(name, 0) + 1
    finally:
        for h in hooks:
            h.remove()

    return stats


def _iter_hf_hooks(mod: nn.Module):
    hook = getattr(mod, "_hf_hook", None)
    if hook is None:
        return
    sub_hooks = getattr(hook, "hooks", None)
    if isinstance(sub_hooks, (list, tuple)):
        for sub in sub_hooks:
            yield sub
    else:
        yield hook


def resolve_offloaded_tensor(model: nn.Module, full_name: str, tensor: torch.Tensor) -> torch.Tensor:
    """Resolve an accelerate CPU/disk-offloaded meta tensor back to its materialized tensor.

    Returns ``tensor`` unchanged when not on the ``meta`` device or when no
    matching ``accelerate`` ``_hf_hook.weights_map`` entry exists (preserving
    fail-closed errors for genuinely uninitialized meta tensors).
    """
    if not isinstance(tensor, torch.Tensor) or tensor.device.type != "meta":
        return tensor
    parts = full_name.split(".")
    for split_idx in range(len(parts) - 1, -1, -1):
        mod_path = ".".join(parts[:split_idx])
        rel_key = ".".join(parts[split_idx:])
        try:
            owner = model if not mod_path else model.get_submodule(mod_path)
        except (AttributeError, KeyError):
            continue
        for hook in _iter_hf_hooks(owner):
            weights_map = getattr(hook, "weights_map", None)
            if weights_map is None:
                continue
            for candidate_key in (rel_key, full_name):
                try:
                    if candidate_key in weights_map:
                        real = weights_map[candidate_key]
                        if (
                            isinstance(real, torch.Tensor)
                            and real.device.type != "meta"
                            and real.shape == tensor.shape
                            and real.dtype == tensor.dtype
                        ):
                            return real
                except (KeyError, TypeError, ValueError):
                    continue
    return tensor
