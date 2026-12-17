"""Contrastive repetition vector extraction and culprit weight matrix attribution."""

from dataclasses import dataclass, field
import hashlib
import json
import math
from typing import TYPE_CHECKING, Any, Dict, List, Literal, Optional, Sequence
import torch
import torch.nn as nn

from .moe import (
    TARGET_FAMILIES,
    TargetFamily,
    classify_residual_writer,
    is_routed_expert_module,
    module_matches_target_family,
    target_family_includes_routed_experts,
)
from .probe import TrajectoryActivations, find_output_projections, resolve_offloaded_tensor

if TYPE_CHECKING:
    from .patch import PatchProposal


MATRIX_SCORE_MODES: tuple[str, ...] = ("all_pos_sum", "top_k_sum")
MatrixScoreMode = Literal["all_pos_sum", "top_k_sum"]
COLUMN_SCORE_MODES: tuple[str, ...] = ("contrastive_delta", "loop_excess")
ColumnScoreMode = Literal["contrastive_delta", "loop_excess"]


def _module_matches_target_family(module_name: str, target_family: str) -> bool:
    """Return True iff `module_name` belongs to the requested residual-writer family."""
    return module_matches_target_family(module_name, target_family)


@dataclass
class CulpritMatrix:
    """Attribution score and top offending neuron columns for a single Linear projection."""

    module_name: str
    layer_idx: int
    shape: List[int]
    static_alignment_score: float
    activation_contribution_score: float
    combined_score: float
    top_column_indices: List[int]
    top_column_scores: List[float]
    positive_column_count: int = 0
    total_column_count: int = 0
    writer_family: str = "other"


@dataclass
class LocalizationReport:
    """Full diagnostic report mapping layer-wise repetition directions and culprit weights."""

    layer_directions: Dict[int, torch.Tensor]
    layer_separation_norms: Dict[int, float]
    ranked_culprits: List[CulpritMatrix]
    estimator: str = "signed_writer"
    abstained: bool = False
    abstention_reason: Optional[str] = None
    target_family: str = "all"
    matrix_score_mode: str = "all_pos_sum"
    column_score_mode: str = "contrastive_delta"
    column_block_size: Optional[int] = None

    def to_summary_dict(self, top_k: int = 5) -> dict:
        """Serialize a lightweight diagnostic summary suitable for JSON or LLM inspection."""
        summary: dict = {
            "estimator": self.estimator,
            "target_family": self.target_family,
            "matrix_score_mode": self.matrix_score_mode,
            "column_score_mode": self.column_score_mode,
            "abstained": self.abstained,
            "layer_separation_norms": {
                str(k): round(v, 4) for k, v in self.layer_separation_norms.items()
            },
            "top_culprits": [
                {
                    "module_name": c.module_name,
                    "writer_family": c.writer_family,
                    "layer_idx": c.layer_idx,
                    "shape": c.shape,
                    "combined_score": round(c.combined_score, 5),
                    "activation_contribution_score": round(
                        c.activation_contribution_score, 5
                    ),
                    "static_alignment_score": round(c.static_alignment_score, 5),
                    "positive_column_count": c.positive_column_count,
                    "top_column_indices": c.top_column_indices[:16],
                    "top_column_scores": [round(s, 5) for s in c.top_column_scores[:16]],
                }
                for c in self.ranked_culprits[:top_k]
            ],
        }
        if self.column_block_size is not None:
            summary["column_block_size"] = self.column_block_size
        if self.abstention_reason is not None:
            summary["abstention_reason"] = self.abstention_reason
        return summary


def _mean_activation_pair(loop_sum, clean_sum, loop_count, clean_count, *, label, width=None):
    if type(loop_count) is not int or type(clean_count) is not int or loop_count <= 0 or clean_count <= 0:
        raise ValueError(f"Positive plain integer activation counts required for {label}")
    if (not isinstance(loop_sum, torch.Tensor) or not isinstance(clean_sum, torch.Tensor)
            or loop_sum.ndim != 1 or loop_sum.numel() == 0 or loop_sum.shape != clean_sum.shape
            or not loop_sum.is_floating_point() or not clean_sum.is_floating_point()
            or loop_sum.device.type == "meta" or clean_sum.device.type == "meta"
            or (width is not None and loop_sum.numel() != width)):
        raise ValueError(f"Matching one-dimensional activation vectors required for {label}")
    m_loop = loop_sum.float().cpu() / loop_count
    m_clean = clean_sum.float().cpu() / clean_count
    if not bool(torch.isfinite(m_loop).all()) or not bool(torch.isfinite(m_clean).all()):
        raise ValueError(f"Nonfinite activation difference for {label}")
    return m_loop, m_clean


def _contrastive_delta(loop_sum, clean_sum, loop_count, clean_count, *, label, width=None):
    m_loop, m_clean = _mean_activation_pair(
        loop_sum, clean_sum, loop_count, clean_count, label=label, width=width
    )
    delta = m_loop - m_clean
    if not bool(torch.isfinite(delta).all()):
        raise ValueError(f"Nonfinite activation difference for {label}")
    return delta


def compute_direction_stability(
    activations_a: TrajectoryActivations,
    activations_b: TrajectoryActivations,
    *,
    min_direction_norm: float = 1e-8,
) -> Dict[int, float]:
    """Compute per-layer cosine similarity between contrastive directions from two subsets."""
    if isinstance(min_direction_norm, bool) or not isinstance(min_direction_norm, (int, float)) or not math.isfinite(min_direction_norm) or min_direction_norm < 0:
        raise ValueError("min_direction_norm must be finite and nonnegative")
    threshold = max(1e-8, float(min_direction_norm))
    shared_layers = sorted(
        set(activations_a.residual_loop_sum.keys())
        & set(activations_a.residual_clean_sum.keys())
        & set(activations_b.residual_loop_sum.keys())
        & set(activations_b.residual_clean_sum.keys())
    )
    if not shared_layers:
        raise ValueError("Both activation subsets must share at least one layer with loop and clean states")
    cosines: Dict[int, float] = {}
    for idx in shared_layers:
        delta_a = _contrastive_delta(
            activations_a.residual_loop_sum[idx], activations_a.residual_clean_sum[idx],
            activations_a.residual_loop_count.get(idx, 0), activations_a.residual_clean_count.get(idx, 0), label=idx,
        )
        delta_b = _contrastive_delta(
            activations_b.residual_loop_sum[idx], activations_b.residual_clean_sum[idx],
            activations_b.residual_loop_count.get(idx, 0), activations_b.residual_clean_count.get(idx, 0),
            label=idx, width=delta_a.numel(),
        )
        norm_a = float(torch.linalg.norm(delta_a.double()).item())
        norm_b = float(torch.linalg.norm(delta_b.double()).item())
        if norm_a <= threshold or norm_b <= threshold:
            cosines[idx] = 0.0
        else:
            cosines[idx] = float(torch.dot(delta_a / norm_a, delta_b / norm_b).item())
    return cosines


@torch.no_grad()
def localize_loop_culprits(
    model: nn.Module,
    activations: TrajectoryActivations,
    top_columns_per_matrix: int = 128,
    *,
    estimator: Literal["signed_writer", "static_alignment_control"] = "signed_writer",
    min_direction_norm: float = 1e-8,
    min_positive_columns: int = 1,
    target_family: TargetFamily = "all",
    matrix_score_mode: MatrixScoreMode = "all_pos_sum",
    column_score_mode: ColumnScoreMode = "contrastive_delta",
    column_block_size: Optional[int] = None,
) -> LocalizationReport:
    """Compute per-layer repetition unit vectors `u` and rank output matrices by signed loop contribution."""
    if type(top_columns_per_matrix) is not int or top_columns_per_matrix < 1:
        raise ValueError("top_columns_per_matrix must be a positive integer")
    if type(estimator) is not str or estimator not in ("signed_writer", "static_alignment_control"):
        raise ValueError("estimator must be 'signed_writer' or 'static_alignment_control'")
    if isinstance(min_direction_norm, bool) or not isinstance(min_direction_norm, (int, float)) or not math.isfinite(min_direction_norm) or min_direction_norm < 0:
        raise ValueError("min_direction_norm must be finite and nonnegative")
    if type(min_positive_columns) is not int or min_positive_columns < 1:
        raise ValueError("min_positive_columns must be a positive integer")
    if type(target_family) is not str or target_family not in TARGET_FAMILIES:
        raise ValueError(f"target_family must be one of {TARGET_FAMILIES}")
    if type(matrix_score_mode) is not str or matrix_score_mode not in MATRIX_SCORE_MODES:
        raise ValueError(f"matrix_score_mode must be one of {MATRIX_SCORE_MODES}")
    if type(column_score_mode) is not str or column_score_mode not in COLUMN_SCORE_MODES:
        raise ValueError(f"column_score_mode must be one of {COLUMN_SCORE_MODES}")
    if column_block_size is not None and (type(column_block_size) is not int or column_block_size < 1):
        raise ValueError("column_block_size must be a positive integer or None")

    norm_threshold = max(1e-8, float(min_direction_norm))
    layer_directions: Dict[int, torch.Tensor] = {}
    layer_norms: Dict[int, float] = {}
    active_layers = set()

    all_layers = sorted(
        set(activations.residual_loop_sum.keys())
        & set(activations.residual_clean_sum.keys())
    )
    if not all_layers:
        raise ValueError(
            "Both looping and clean token activations are required to compute contrastive directions."
        )

    for idx in all_layers:
        delta = _contrastive_delta(
            activations.residual_loop_sum[idx], activations.residual_clean_sum[idx],
            activations.residual_loop_count.get(idx, 0), activations.residual_clean_count.get(idx, 0), label=idx,
        )
        norm = float(torch.linalg.norm(delta.double()).item())
        layer_norms[idx] = norm
        if norm > norm_threshold:
            layer_directions[idx] = delta / norm
            active_layers.add(idx)
        else:
            layer_directions[idx] = torch.zeros_like(delta)

    if not active_layers:
        return LocalizationReport(
            layer_directions=layer_directions,
            layer_separation_norms=layer_norms,
            ranked_culprits=[],
            estimator=estimator,
            abstained=True,
            abstention_reason="negligible_direction_norm",
            target_family=target_family,
            matrix_score_mode=matrix_score_mode,
            column_score_mode=column_score_mode,
            column_block_size=column_block_size,
        )

    include_routed = target_family_includes_routed_experts(target_family)
    proj_modules = {
        name: entry
        for name, entry in find_output_projections(model, include_routed_experts=include_routed).items()
        if _module_matches_target_family(name, target_family)
    }
    if not proj_modules:
        return LocalizationReport(
            layer_directions=layer_directions,
            layer_separation_norms=layer_norms,
            ranked_culprits=[],
            estimator=estimator,
            abstained=True,
            abstention_reason="no_matching_target_family_modules",
            target_family=target_family,
            matrix_score_mode=matrix_score_mode,
            column_score_mode=column_score_mode,
            column_block_size=column_block_size,
        )
    culprits: List[CulpritMatrix] = []

    for name, (layer_idx, mod) in proj_modules.items():
        if layer_idx not in active_layers:
            continue
        u = layer_directions[layer_idx]
        # Weight shape in nn.Linear: [d_out, d_in] where d_out == d_model
        raw_weight = resolve_offloaded_tensor(model, f"{name}.weight", mod.weight)
        w = raw_weight.detach().float().cpu()
        if w.ndim != 2 or not bool(torch.isfinite(w).all()):
            raise ValueError(f"Nonfinite or malformed projection weight for {name}")
        if w.shape[0] != u.shape[0]:
            continue

        # 1. Static alignment: how strongly columns of W align with u
        u_t_w = torch.mv(w.t(), u)
        if not bool(torch.isfinite(u_t_w).all()):
            raise ValueError(f"Nonfinite projection alignment for {name}")
        w_frob = float(torch.linalg.norm(w.double()).item()) + 1e-8
        static_score = float(torch.linalg.norm(u_t_w.double()).item()) / w_frob

        # 2. Signed activation-weighted contribution or explicitly declared static control
        if estimator == "signed_writer":
            if (
                name not in activations.module_input_loop_sum
                or name not in activations.module_input_clean_sum
            ):
                if is_routed_expert_module(name):
                    # Sparse routed expert never activated across diagnostic sequences -> zero contribution
                    continue
                raise ValueError(
                    f"Missing module input activations for signed writer attribution: {name}"
                )
            m_loop, m_clean = _mean_activation_pair(
                activations.module_input_loop_sum[name], activations.module_input_clean_sum[name],
                activations.module_input_loop_count.get(name, 0), activations.module_input_clean_count.get(name, 0),
                label=name, width=w.shape[1],
            )
            delta_m = m_loop - m_clean
            if not bool(torch.isfinite(delta_m).all()):
                raise ValueError(f"Nonfinite activation difference for {name}")
            if column_score_mode == "loop_excess":
                # Clean-safe loop-writer excess: s_j * m_loop_j - |s_j * m_clean_j|.
                # Eliminates clean-protective anti-loop brake columns (s_j * m_clean_j < 0)
                # whose removal under W' = W - alpha * u * (u^T W) would push clean tokens into +u.
                col_contributions = (u_t_w * m_loop) - (u_t_w * m_clean).abs()
            else:
                # Per-column signed contribution: c_j = (u^T W_{:, j}) * delta_m_j
                col_contributions = u_t_w * delta_m
            act_score = float((u_t_w * delta_m).sum().item())
        else:
            col_contributions = u_t_w.abs()
            act_score = static_score
        if not bool(torch.isfinite(col_contributions).all()) or not math.isfinite(act_score):
            raise ValueError(f"Nonfinite writer contributions for {name}")

        # Strictly select positive writer columns; never include zero or protective (negative) columns
        pos_indices = torch.nonzero(col_contributions > 0, as_tuple=False).flatten()
        pos_count = int(pos_indices.numel())
        if pos_count < min_positive_columns:
            continue

        pos_scores = col_contributions[pos_indices]
        if column_block_size is not None:
            from .cvec_export import select_block_aligned_columns

            selected_indices, selected_scores, _blk_meta = select_block_aligned_columns(
                col_contributions.tolist(),
                top_k_columns=top_columns_per_matrix,
                block_size=column_block_size,
            )
            if not selected_indices:
                continue
            top_k_score_sum = float(sum(s for s in selected_scores if s > 0.0))
        else:
            k = min(top_columns_per_matrix, pos_count)
            top_vals, rel_idxs = torch.topk(pos_scores, k=k)
            top_idxs = pos_indices[rel_idxs]
            selected_indices = [int(i) for i in top_idxs.tolist()]
            selected_scores = [float(v) for v in top_vals.tolist()]
            top_k_score_sum = float(top_vals.sum().item())

        if estimator == "signed_writer":
            combined = (
                top_k_score_sum
                if matrix_score_mode == "top_k_sum"
                else float(pos_scores.sum().item())
            )
        else:
            combined = static_score
        if not math.isfinite(combined):
            raise ValueError(f"Nonfinite writer score for {name}")
        culprits.append(
            CulpritMatrix(
                module_name=name,
                layer_idx=layer_idx,
                shape=list(w.shape),
                static_alignment_score=static_score,
                activation_contribution_score=act_score,
                combined_score=combined,
                top_column_indices=selected_indices,
                top_column_scores=selected_scores,
                positive_column_count=pos_count,
                total_column_count=int(col_contributions.numel()),
                writer_family=classify_residual_writer(name),
            )
        )

    if not culprits:
        return LocalizationReport(
            layer_directions=layer_directions,
            layer_separation_norms=layer_norms,
            ranked_culprits=[],
            estimator=estimator,
            abstained=True,
            abstention_reason="no_positive_writer_columns",
            target_family=target_family,
            matrix_score_mode=matrix_score_mode,
            column_score_mode=column_score_mode,
            column_block_size=column_block_size,
        )

    culprits.sort(key=lambda c: c.combined_score, reverse=True)
    return LocalizationReport(
        layer_directions=layer_directions,
        layer_separation_norms=layer_norms,
        ranked_culprits=culprits,
        estimator=estimator,
        abstained=False,
        abstention_reason=None,
        target_family=target_family,
        matrix_score_mode=matrix_score_mode,
        column_score_mode=column_score_mode,
        column_block_size=column_block_size,
    )


def build_random_direction_control(proposal: "PatchProposal", *, seed: int) -> "PatchProposal":
    """Match support and unit-direction norm, not measured stored perturbation norm."""
    from .patch import PatchProposal, PatchTarget

    if not isinstance(proposal, PatchProposal):
        raise ValueError("Random direction control requires an immutable PatchProposal")
    if type(seed) is not int:
        raise ValueError("Random direction control seed must be a plain integer")
    gen = torch.Generator(device="cpu").manual_seed(seed)
    layer_dirs: Dict[tuple[int, int], tuple[float, ...]] = {}
    control_targets: List[PatchTarget] = []
    for target in proposal.targets:
        key = (target.layer_idx, target.parameter.shape[0])
        if key not in layer_dirs:
            vector = torch.randn((target.parameter.shape[0],), generator=gen, dtype=torch.float32)
            norm = float(torch.linalg.vector_norm(vector).item())
            if not math.isfinite(norm) or norm <= 1e-8:
                raise ValueError("Random direction draw is nonfinite or negligible")
            layer_dirs[key] = tuple((vector / norm).tolist())
        control_targets.append(
            PatchTarget(
                parameter=target.parameter,
                layer_idx=target.layer_idx,
                direction=layer_dirs[key],
                columns=target.columns,
            )
        )
    return PatchProposal(
        baseline=proposal.baseline,
        budget=proposal.budget,
        alpha=proposal.alpha,
        targets=tuple(control_targets),
        working_dtype=proposal.working_dtype,
    )


def build_random_column_control(proposal: "PatchProposal", *, seed: int) -> "PatchProposal":
    """Construct a direction- and support-cardinality-matched random column control proposal."""
    from .patch import PatchProposal, PatchTarget

    if not isinstance(proposal, PatchProposal):
        raise ValueError("Random column control requires an immutable PatchProposal")
    if type(seed) is not int:
        raise ValueError("Random column control seed must be a plain integer")
    gen = torch.Generator(device="cpu").manual_seed(seed)
    control_targets: List[PatchTarget] = []
    for target in proposal.targets:
        d_in = target.parameter.shape[1]
        k = len(target.columns)
        perm = torch.randperm(d_in, generator=gen)[:k].tolist()
        control_targets.append(
            PatchTarget(
                parameter=target.parameter,
                layer_idx=target.layer_idx,
                direction=target.direction,
                columns=tuple(int(idx) for idx in perm),
            )
        )
    return PatchProposal(
        baseline=proposal.baseline,
        budget=proposal.budget,
        alpha=proposal.alpha,
        targets=tuple(control_targets),
        working_dtype=proposal.working_dtype,
    )


def isolate_layer_proposal(proposal: "PatchProposal", *, layer_idx: int) -> "PatchProposal":
    """Construct a single-layer isolated intervention proposal from a multi-layer proposal."""
    from .patch import PatchProposal

    if not isinstance(proposal, PatchProposal):
        raise ValueError("Layer isolation requires an immutable PatchProposal")
    if type(layer_idx) is not int or layer_idx < 0:
        raise ValueError("Layer isolation requires a nonnegative integer layer_idx")
    isolated = tuple(target for target in proposal.targets if target.layer_idx == layer_idx)
    if not isolated:
        raise ValueError(f"Proposal contains no targets in layer {layer_idx}")
    return PatchProposal(
        baseline=proposal.baseline,
        budget=proposal.budget,
        alpha=proposal.alpha,
        targets=isolated,
        working_dtype=proposal.working_dtype,
    )


@dataclass(frozen=True)
class ControlConstructionIdentity:
    """Frozen existing control recipe, not authenticated experimental provenance."""

    targeted: "PatchProposal"
    kind: Literal["random_direction", "random_columns", "layer_isolated"]
    seed: Optional[int] = None
    layer_idx: Optional[int] = None
    control_proposal: "PatchProposal" = field(init=False)

    def __post_init__(self) -> None:
        from .patch import PatchProposal

        if (type(self.targeted) is not PatchProposal or not self.targeted.alpha or not self.targeted.targets
                or type(self.kind) is not str or self.kind not in ("random_direction", "random_columns", "layer_isolated")):
            raise ValueError("Control construction requires a nonzero frozen target and an existing control kind")
        if self.kind == "layer_isolated":
            if (self.seed is not None or type(self.layer_idx) is not int
                    or self.layer_idx not in {target.layer_idx for target in self.targeted.targets}):
                raise ValueError("Layer control requires a declared target layer without a random seed")
            control = isolate_layer_proposal(self.targeted, layer_idx=self.layer_idx)
        else:
            if type(self.seed) is not int or not 0 <= self.seed < 2 ** 32 or self.layer_idx is not None:
                raise ValueError("Random control requires a bounded plain seed without a layer selector")
            control = (build_random_direction_control(self.targeted, seed=self.seed) if self.kind == "random_direction"
                       else build_random_column_control(self.targeted, seed=self.seed))
        object.__setattr__(self, "control_proposal", control)

    @property
    def scope(self) -> str:
        return "declared_numerical_control_construction_only"

    @property
    def sha256(self) -> str:
        payload = {"schema_version": 1, "scope": self.scope, "builder": "unit-direction-support-controls-v1",
                   "targeted_proposal_sha256": self.targeted.sha256, "kind": self.kind,
                   "seed": self.seed, "layer_idx": self.layer_idx,
                   "control_proposal_sha256": self.control_proposal.sha256}
        return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("ascii")).hexdigest()


@dataclass(frozen=True)
class NormMatchedControlResult:
    """Calibrated control proposal matched on actual post-cast stored-dtype Frobenius delta norm."""

    targeted_proposal_sha256: str
    control_proposal: "PatchProposal"
    kind: Literal["orthogonal_random_direction", "random_direction", "random_columns"]
    seed: int
    norm_rel_tol: float
    target_stored_frobenius_norm: float
    control_stored_frobenius_norm: float
    total_relative_error: float
    per_matrix_relative_errors: tuple[tuple[str, float], ...]
    draws_attempted: int

    @property
    def scope(self) -> str:
        return "post_cast_stored_norm_matched_control_only"

    @property
    def sha256(self) -> str:
        payload = {
            "schema_version": 1,
            "scope": self.scope,
            "targeted_proposal_sha256": self.targeted_proposal_sha256,
            "control_proposal_sha256": self.control_proposal.sha256,
            "kind": self.kind,
            "seed": self.seed,
            "norm_rel_tol": float(self.norm_rel_tol),
            "target_stored_frobenius_norm": float(self.target_stored_frobenius_norm),
            "control_stored_frobenius_norm": float(self.control_stored_frobenius_norm),
            "total_relative_error": float(self.total_relative_error),
            "per_matrix_relative_errors": [
                [name, float(err)] for name, err in self.per_matrix_relative_errors
            ],
            "draws_attempted": self.draws_attempted,
        }
        return hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("ascii")
        ).hexdigest()


@torch.no_grad()
def _stored_delta_stats(
    weight: torch.Tensor,
    direction: torch.Tensor,
    columns: tuple[int, ...],
    alpha: float,
) -> tuple[float, int]:
    """Return exact post-cast stored-dtype Frobenius delta norm and bitwise changed count without mutating weight."""
    col_idx = torch.tensor(columns, dtype=torch.long, device=weight.device)
    sub_orig = weight.detach().index_select(1, col_idx).cpu().contiguous()
    sub_f32 = sub_orig.float()
    u = direction.detach().float().cpu()
    proj = torch.mv(sub_f32.t(), u)
    edited_f32 = sub_f32 - float(alpha) * torch.outer(u, proj)
    edited_stored = edited_f32.to(dtype=weight.dtype).contiguous()
    delta = edited_stored.float() - sub_f32
    frob_norm = float(torch.linalg.norm(delta.double()).item())
    elem_bytes = sub_orig.element_size()
    orig_bytes = sub_orig.reshape(-1).view(torch.uint8).reshape(-1, elem_bytes)
    edit_bytes = edited_stored.reshape(-1).view(torch.uint8).reshape(-1, elem_bytes)
    changed_entries = int((orig_bytes != edit_bytes).any(dim=1).sum().item())
    return frob_norm, changed_entries


@torch.no_grad()
def _stored_delta_frob_norm(
    weight: torch.Tensor,
    direction: torch.Tensor,
    columns: tuple[int, ...],
    alpha: float,
) -> float:
    """Compute exact post-cast stored-dtype Frobenius delta norm without mutating weight."""
    frob_norm, _ = _stored_delta_stats(weight, direction, columns, alpha)
    return frob_norm


@torch.no_grad()
def _control_within_budget(
    targets: Sequence,
    weights: Dict[str, torch.Tensor],
    alpha: float,
    budget: Any,
) -> bool:
    """Verify calibrated control respects per-matrix relative norm and nonzero bitwise-change budgets."""
    total_changed = 0
    for target in targets:
        weight = weights[target.parameter.name]
        u = torch.tensor(target.direction, dtype=torch.float32, device="cpu")
        delta_norm, changed = _stored_delta_stats(weight, u, target.columns, alpha)
        if not math.isfinite(delta_norm) or changed <= 0:
            return False
        orig_norm = float(torch.linalg.vector_norm(weight.detach().cpu().double()).item())
        rel = delta_norm / orig_norm if orig_norm > 0.0 else (0.0 if delta_norm == 0.0 else math.inf)
        if not math.isfinite(rel) or rel > budget.max_matrix_relative_frobenius_change:
            return False
        total_changed += changed
    return 0 < total_changed <= budget.max_bitwise_changed_entries


@torch.no_grad()
def _orthogonalize_unit(vector: torch.Tensor, reference: torch.Tensor) -> Optional[torch.Tensor]:
    """Return a float32 unit vector orthogonal to reference, or None if degenerate."""
    v = vector.detach().double().cpu()
    ref = reference.detach().double().cpu()
    ref_norm = float(torch.linalg.vector_norm(ref).item())
    if not math.isfinite(ref_norm) or ref_norm <= 1e-12:
        return None
    ref = ref / ref_norm
    v = v - torch.dot(v, ref) * ref
    v = v - torch.dot(v, ref) * ref
    norm = float(torch.linalg.vector_norm(v).item())
    if not math.isfinite(norm) or norm <= 1e-8:
        return None
    v_f32 = (v / norm).float()
    final_norm = float(torch.linalg.vector_norm(v_f32).item())
    if not math.isfinite(final_norm) or final_norm <= 1e-8:
        return None
    return v_f32 / final_norm


@torch.no_grad()
def _validate_norm_match_inputs(
    model: nn.Module,
    proposal: "PatchProposal",
    *,
    seed: int,
    norm_rel_tol: float,
    max_draws: int,
) -> tuple[Dict[str, torch.Tensor], Dict[str, float], float]:
    from .patch import PatchProposal, capture_model_baseline

    if not isinstance(model, nn.Module) or type(proposal) is not PatchProposal:
        raise ValueError("Norm-matched control requires a model and immutable PatchProposal")
    if not proposal.alpha or not proposal.targets:
        raise ValueError("Norm-matched control requires a nonzero proposal with declared targets")
    if type(seed) is not int or not 0 <= seed < 2 ** 32:
        raise ValueError("Norm-matched control requires a bounded plain integer seed")
    if isinstance(norm_rel_tol, bool) or not isinstance(norm_rel_tol, (int, float)) or not math.isfinite(norm_rel_tol) or not 0.0 < norm_rel_tol <= 1.0:
        raise ValueError("norm_rel_tol must be finite and in (0, 1]")
    if type(max_draws) is not int or not 1 <= max_draws <= 1024:
        raise ValueError("max_draws must be an integer in [1, 1024]")
    if capture_model_baseline(model) != proposal.baseline:
        raise ValueError("Norm-matched control model does not match the registered baseline")

    weights: Dict[str, torch.Tensor] = {}
    target_norms: Dict[str, float] = {}
    sq_total = 0.0
    for target in proposal.targets:
        mod_name = target.parameter.name.removesuffix(".weight")
        mod = model.get_submodule(mod_name)
        weight = resolve_offloaded_tensor(model, target.parameter.name, mod.weight)
        weights[target.parameter.name] = weight
        u = torch.tensor(target.direction, dtype=torch.float32, device="cpu")
        norm = _stored_delta_frob_norm(weight, u, target.columns, proposal.alpha)
        target_norms[target.parameter.name] = norm
        sq_total += norm * norm
    total_target_norm = math.sqrt(sq_total)
    if not math.isfinite(total_target_norm) or total_target_norm <= 0.0:
        raise ValueError("Targeted proposal has zero post-cast stored Frobenius norm; cannot norm-match a no-op")
    return weights, target_norms, total_target_norm


@torch.no_grad()
def _calibrate_layer_direction_for_alpha(
    layer_targets: Sequence,
    weights: Dict[str, torch.Tensor],
    target_norms: Dict[str, float],
    *,
    alpha: float,
    gen: torch.Generator,
    orthogonalize: bool,
) -> Optional[torch.Tensor]:
    """Find a unit vector (orthogonal to u_target if requested) matching layer stored Frobenius norm."""
    first = layer_targets[0]
    d_out = first.parameter.shape[0]
    u_ref = torch.tensor(first.direction, dtype=torch.float32, device="cpu")

    def layer_stored_norm(vec: torch.Tensor) -> float:
        return math.sqrt(
            sum(
                _stored_delta_frob_norm(weights[t.parameter.name], vec, t.columns, alpha) ** 2
                for t in layer_targets
            )
        )

    goal = math.sqrt(sum(target_norms[t.parameter.name] ** 2 for t in layer_targets))
    raw = torch.randn((d_out,), generator=gen, dtype=torch.float32)
    if orthogonalize:
        if d_out < 2:
            return None
        base = _orthogonalize_unit(raw, u_ref)
    else:
        n = float(torch.linalg.vector_norm(raw).item())
        base = raw / n if math.isfinite(n) and n > 1e-8 else None
    if base is None:
        return None

    base_norm = layer_stored_norm(base)
    if goal > 0.0 and abs(base_norm - goal) / goal <= 1e-6:
        return base

    # Build concatenated selected-column matrix in float64 to locate high/low energy orthogonal directions
    cols_list = [
        weights[t.parameter.name].detach().index_select(
            1, torch.tensor(t.columns, dtype=torch.long, device=weights[t.parameter.name].device)
        ).cpu().double()
        for t in layer_targets
    ]
    mat = torch.cat(cols_list, dim=1)  # [d_out, K_total]
    u_ref_d = u_ref.double()
    if orthogonalize:
        mat_proj = mat - torch.outer(u_ref_d, torch.mv(mat.t(), u_ref_d))
    else:
        mat_proj = mat

    u_svd, s_svd, _ = torch.linalg.svd(mat_proj, full_matrices=False)
    if base_norm < goal:
        # Rotate toward the highest-energy direction in the allowed subspace
        partner = u_svd[:, 0].float()
        if orthogonalize:
            partner = _orthogonalize_unit(partner, u_ref)
            if partner is None:
                return base
        else:
            partner = partner / float(torch.linalg.vector_norm(partner).item())
    else:
        # Rotate toward a low-energy (or nullspace) direction in the allowed subspace
        r_alt = torch.randn((d_out,), generator=gen, dtype=torch.float32).double()
        if orthogonalize:
            r_alt = r_alt - torch.dot(r_alt, u_ref_d) * u_ref_d
        # Project out active column span of mat_proj to enter nullspace if available
        active = s_svd > 1e-10
        if bool(active.any()):
            u_act = u_svd[:, active]
            null_cand = r_alt - u_act @ (u_act.t() @ r_alt)
        else:
            null_cand = r_alt
        null_norm = float(torch.linalg.vector_norm(null_cand).item())
        if math.isfinite(null_norm) and null_norm > 1e-8:
            partner = (null_cand / null_norm).float()
        else:
            # Full-rank subspace: use smallest singular vector
            partner = u_svd[:, -1].float()
        if orthogonalize:
            partner = _orthogonalize_unit(partner, u_ref)
            if partner is None:
                return base
        else:
            p_n = float(torch.linalg.vector_norm(partner).item())
            if not math.isfinite(p_n) or p_n <= 1e-8:
                return base
            partner = partner / p_n

    # Orthogonalize partner against base to span a clean 2D rotation circle
    e1 = base.double()
    e2_raw = partner.double() - torch.dot(partner.double(), e1) * e1
    if orthogonalize:
        e2_raw = e2_raw - torch.dot(e2_raw, u_ref_d) * u_ref_d
    e2_norm = float(torch.linalg.vector_norm(e2_raw).item())
    if not math.isfinite(e2_norm) or e2_norm <= 1e-8:
        return base
    e2 = e2_raw / e2_norm

    def at_angle(theta: float) -> torch.Tensor:
        vec = (math.cos(theta) * e1 + math.sin(theta) * e2).float()
        return vec / float(torch.linalg.vector_norm(vec).item())

    end_norm = layer_stored_norm(at_angle(math.pi / 2.0))
    if (base_norm < goal and end_norm < goal) or (base_norm > goal and end_norm > goal):
        # Pick whichever endpoint is closer to goal
        return at_angle(math.pi / 2.0) if abs(end_norm - goal) < abs(base_norm - goal) else base

    lo, hi = 0.0, math.pi / 2.0
    increasing = end_norm >= base_norm
    best_vec = base
    best_err = abs(base_norm - goal)
    if abs(end_norm - goal) < best_err:
        best_vec = at_angle(hi)
        best_err = abs(end_norm - goal)
    for _ in range(44):
        mid = 0.5 * (lo + hi)
        vec = at_angle(mid)
        val = layer_stored_norm(vec)
        err = abs(val - goal)
        if err < best_err:
            best_vec = vec
            best_err = err
        if (val < goal) == increasing:
            lo = mid
        else:
            hi = mid
    return best_vec


@torch.no_grad()
def _bisect_alpha_for_stored_norm(
    targets: Sequence,
    weights: Dict[str, torch.Tensor],
    goal_total_norm: float,
    max_alpha: float,
) -> tuple[float, float]:
    """Bisect scalar alpha in (0, max_alpha] to minimize |stored_total_norm - goal_total_norm|."""
    dirs = [torch.tensor(t.direction, dtype=torch.float32, device="cpu") for t in targets]

    def total_norm(alpha: float) -> float:
        return math.sqrt(
            sum(
                _stored_delta_frob_norm(weights[t.parameter.name], u, t.columns, alpha) ** 2
                for t, u in zip(targets, dirs)
            )
        )

    hi_val = total_norm(max_alpha)
    if hi_val <= goal_total_norm:
        return float(max_alpha), hi_val
    lo, hi = 0.0, float(max_alpha)
    best_alpha = hi
    best_val = hi_val
    best_err = abs(hi_val - goal_total_norm)
    for _ in range(48):
        mid = 0.5 * (lo + hi)
        if mid <= 0.0:
            break
        val = total_norm(mid)
        err = abs(val - goal_total_norm)
        if err < best_err:
            best_alpha = mid
            best_val = val
            best_err = err
        if val < goal_total_norm:
            lo = mid
        else:
            hi = mid
    return best_alpha, best_val


def _evaluate_control_norm_errors(
    targets: Sequence,
    weights: Dict[str, torch.Tensor],
    target_norms: Dict[str, float],
    total_target_norm: float,
    alpha: float,
) -> tuple[float, float, tuple[tuple[str, float], ...]]:
    sq_total = 0.0
    per_matrix: List[tuple[str, float]] = []
    for t in targets:
        u = torch.tensor(t.direction, dtype=torch.float32, device="cpu")
        c_norm = _stored_delta_frob_norm(weights[t.parameter.name], u, t.columns, alpha)
        sq_total += c_norm * c_norm
        t_norm = target_norms[t.parameter.name]
        rel_err = abs(c_norm - t_norm) / t_norm if t_norm > 0.0 else (0.0 if c_norm == 0.0 else math.inf)
        per_matrix.append((t.parameter.name.removesuffix(".weight"), rel_err))
    total_ctrl = math.sqrt(sq_total)
    total_rel = abs(total_ctrl - total_target_norm) / total_target_norm
    return total_ctrl, total_rel, tuple(per_matrix)


@torch.no_grad()
def build_norm_matched_random_direction_control(
    model: nn.Module,
    proposal: "PatchProposal",
    *,
    seed: int,
    norm_rel_tol: float = 0.02,
    orthogonalize: bool = True,
    max_draws: int = 64,
) -> NormMatchedControlResult:
    """Build a seeded (optionally orthogonal) random-direction control calibrated on post-cast stored Frobenius norm."""
    from .patch import PatchProposal, PatchTarget

    if type(orthogonalize) is not bool:
        raise ValueError("orthogonalize must be a boolean")
    weights, target_norms, total_target_norm = _validate_norm_match_inputs(
        model, proposal, seed=seed, norm_rel_tol=norm_rel_tol, max_draws=max_draws
    )
    gen = torch.Generator(device="cpu").manual_seed(seed)

    # Group targets by layer_idx preserving order
    layer_groups: Dict[int, List] = {}
    for target in proposal.targets:
        layer_groups.setdefault(target.layer_idx, []).append(target)

    control_kind: Literal["orthogonal_random_direction", "random_direction"] = (
        "orthogonal_random_direction" if orthogonalize else "random_direction"
    )
    best_attempt: Optional[tuple[float, float, NormMatchedControlResult]] = None
    for draw in range(1, max_draws + 1):
        layer_dirs: Dict[int, tuple[float, ...]] = {}
        failed_layer = False
        for layer_idx, group in layer_groups.items():
            vec = _calibrate_layer_direction_for_alpha(
                group, weights, target_norms,
                alpha=proposal.alpha, gen=gen, orthogonalize=orthogonalize,
            )
            if vec is None:
                failed_layer = True
                break
            layer_dirs[layer_idx] = tuple(vec.tolist())
        if failed_layer:
            continue

        control_targets = tuple(
            PatchTarget(
                parameter=target.parameter,
                layer_idx=target.layer_idx,
                direction=layer_dirs[target.layer_idx],
                columns=target.columns,
            )
            for target in proposal.targets
        )
        ctrl_alpha = proposal.alpha
        ctrl_total, total_rel, per_mat = _evaluate_control_norm_errors(
            control_targets, weights, target_norms, total_target_norm, ctrl_alpha
        )
        max_mat_err = max(err for _, err in per_mat)
        # If fixed-alpha rotation fell short (e.g., 1D orthogonal complement at d_out=2), bisect alpha within budget
        if total_rel > norm_rel_tol or max_mat_err > norm_rel_tol:
            cal_alpha, _ = _bisect_alpha_for_stored_norm(
                control_targets, weights, total_target_norm, proposal.budget.max_alpha
            )
            if cal_alpha > 0.0:
                cal_total, cal_rel, cal_per_mat = _evaluate_control_norm_errors(
                    control_targets, weights, target_norms, total_target_norm, cal_alpha
                )
                cal_max_mat = max(err for _, err in cal_per_mat)
                if max(cal_rel, cal_max_mat) < max(total_rel, max_mat_err):
                    ctrl_alpha, ctrl_total, total_rel, per_mat, max_mat_err = (
                        cal_alpha, cal_total, cal_rel, cal_per_mat, cal_max_mat
                    )

        if ctrl_alpha <= 0.0 or ctrl_alpha > proposal.budget.max_alpha:
            continue
        if not _control_within_budget(control_targets, weights, ctrl_alpha, proposal.budget):
            continue
        candidate = PatchProposal(
            baseline=proposal.baseline,
            budget=proposal.budget,
            alpha=ctrl_alpha,
            targets=control_targets,
            working_dtype=proposal.working_dtype,
        )
        result = NormMatchedControlResult(
            targeted_proposal_sha256=proposal.sha256,
            control_proposal=candidate,
            kind=control_kind,
            seed=seed,
            norm_rel_tol=float(norm_rel_tol),
            target_stored_frobenius_norm=total_target_norm,
            control_stored_frobenius_norm=ctrl_total,
            total_relative_error=total_rel,
            per_matrix_relative_errors=per_mat,
            draws_attempted=draw,
        )
        if total_rel <= norm_rel_tol and max_mat_err <= norm_rel_tol:
            return result
        worst = max(total_rel, max_mat_err)
        if best_attempt is None or worst < best_attempt[0]:
            best_attempt = (worst, total_rel, result)

    detail = (
        f"best achieved total_rel_err={best_attempt[2].total_relative_error:.4f}, "
        f"max_matrix_rel_err={best_attempt[0]:.4f}"
        if best_attempt is not None
        else "no valid orthogonal direction found"
    )
    raise ValueError(
        f"Failed to calibrate random-direction control within norm_rel_tol={norm_rel_tol} "
        f"over {max_draws} draws ({detail})"
    )


def _sample_energy_matched_disjoint_columns(
    energies: Sequence[float],
    pool: Sequence[int],
    k: int,
    goal_energy: float,
    *,
    gen: torch.Generator,
    rel_norm_tol: float,
) -> Optional[tuple[int, ...]]:
    """Draw `k` seeded random disjoint columns and run bounded 1-swap energy balancing."""
    if len(pool) < k or k <= 0 or not math.isfinite(goal_energy) or goal_energy < 0.0:
        return None
    perm = torch.randperm(len(pool), generator=gen).tolist()
    chosen = [int(pool[idx]) for idx in perm[:k]]
    unused = [int(pool[idx]) for idx in perm[k:]]
    cur_e = sum(energies[c] for c in chosen)
    target_norm = math.sqrt(max(goal_energy, 0.0))
    # Aim strictly tighter than rel_norm_tol so post-cast BF16 rounding stays well inside tolerance.
    stop_rel = max(1e-4, 0.15 * rel_norm_tol)

    max_swaps = min(len(unused), max(64, 4 * k))
    for _ in range(max_swaps):
        cur_norm = math.sqrt(max(cur_e, 0.0))
        if target_norm > 0.0 and abs(cur_norm - target_norm) / target_norm <= stop_rel:
            break
        if target_norm == 0.0 and cur_norm == 0.0:
            break
        need = goal_energy - cur_e
        if need > 0.0:
            pos_in = min(range(k), key=lambda i: energies[chosen[i]])
            e_in = energies[chosen[pos_in]]
            best_pos_out = -1
            best_gap = abs(need)
            for u_idx, col_out in enumerate(unused):
                delta = energies[col_out] - e_in
                if delta <= 0.0:
                    continue
                gap = abs(need - delta)
                if gap < best_gap:
                    best_gap = gap
                    best_pos_out = u_idx
            if best_pos_out < 0:
                break
            col_out = unused[best_pos_out]
            unused[best_pos_out] = chosen[pos_in]
            chosen[pos_in] = col_out
            cur_e += energies[col_out] - e_in
        else:
            pos_in = max(range(k), key=lambda i: energies[chosen[i]])
            e_in = energies[chosen[pos_in]]
            best_pos_out = -1
            best_gap = abs(need)
            for u_idx, col_out in enumerate(unused):
                delta = energies[col_out] - e_in
                if delta >= 0.0:
                    continue
                gap = abs(need - delta)
                if gap < best_gap:
                    best_gap = gap
                    best_pos_out = u_idx
            if best_pos_out < 0:
                break
            col_out = unused[best_pos_out]
            unused[best_pos_out] = chosen[pos_in]
            chosen[pos_in] = col_out
            cur_e += energies[col_out] - e_in

    return tuple(chosen)


@torch.no_grad()
def build_norm_matched_random_column_control(
    model: nn.Module,
    proposal: "PatchProposal",
    *,
    seed: int,
    norm_rel_tol: float = 0.02,
    max_draws: int = 64,
) -> NormMatchedControlResult:
    """Build a seeded random-column control calibrated on post-cast stored Frobenius norm within budget."""
    from .patch import PatchProposal, PatchTarget

    weights, target_norms, total_target_norm = _validate_norm_match_inputs(
        model, proposal, seed=seed, norm_rel_tol=norm_rel_tol, max_draws=max_draws
    )
    gen = torch.Generator(device="cpu").manual_seed(seed)

    # Precompute per-column squared projection energies on disjoint non-targeted columns
    # so multi-matrix controls and high-alpha sweeps can balance per-matrix ratios within max_alpha.
    per_target_meta: list[tuple[list[float], list[int], float, float, float]] = []
    disjoint_feasible = True
    alpha_lo = 0.0
    alpha_lo_matrix: Optional[str] = None
    alpha_hi = float(proposal.budget.max_alpha)
    expected_random_energy_sq_sum = 0.0
    for target in proposal.targets:
        w_cpu = weights[target.parameter.name].float().cpu()
        u_cpu = torch.tensor(target.direction, dtype=torch.float32, device="cpu")
        energies = torch.mv(w_cpu.t(), u_cpu).double().pow(2).tolist()
        targeted_set = set(target.columns)
        pool = [j for j in range(target.parameter.shape[1]) if j not in targeted_set]
        k = len(target.columns)
        if len(pool) < k:
            disjoint_feasible = False
            per_target_meta.append((energies, pool, 0.0, 0.0, 0.0))
            continue
        pool_e = sorted(energies[j] for j in pool)
        min_e = sum(pool_e[:k])
        max_e = sum(pool_e[-k:])
        mean_e = sum(pool_e) / len(pool_e)
        expected_random_energy_sq_sum += k * mean_e
        per_target_meta.append((energies, pool, min_e, max_e, mean_e))
        t_norm = target_norms[target.parameter.name]
        if t_norm > 0.0:
            if max_e <= 0.0:
                disjoint_feasible = False
            else:
                req_alpha = t_norm / math.sqrt(max_e)
                if req_alpha > alpha_lo:
                    alpha_lo = req_alpha
                    alpha_lo_matrix = target.parameter.name
                if min_e > 0.0:
                    alpha_hi = min(alpha_hi, t_norm / math.sqrt(min_e))

    balanced_alphas: list[float] = []
    if disjoint_feasible and alpha_hi > 0.0 and alpha_lo <= alpha_hi * (1.0 + norm_rel_tol):
        eff_lo = min(alpha_lo, alpha_hi)
        eff_hi = alpha_hi
        margin_lo = min(eff_hi, eff_lo * 1.005) if eff_lo > 0.0 else eff_hi * 0.1
        margin_hi = max(margin_lo, eff_hi * 0.995)
        raw_candidates: list[float] = []
        if expected_random_energy_sq_sum > 0.0:
            natural_alpha = total_target_norm / math.sqrt(expected_random_energy_sq_sum)
            raw_candidates.append(min(margin_hi, max(margin_lo, natural_alpha)))
        raw_candidates.append(min(margin_hi, max(margin_lo, float(proposal.alpha))))
        raw_candidates.append(0.5 * (margin_lo + margin_hi))
        raw_candidates.append(margin_hi)
        raw_candidates.append(eff_hi)
        for cand_a in raw_candidates:
            if math.isfinite(cand_a) and 0.0 < cand_a <= float(proposal.budget.max_alpha):
                if all(abs(cand_a - prev) > 1e-6 for prev in balanced_alphas):
                    balanced_alphas.append(cand_a)

    best_attempt: Optional[tuple[float, NormMatchedControlResult]] = None
    for draw in range(1, max_draws + 1):
        # First draw tries unstratified uniform random columns; subsequent draws use
        # seeded disjoint energy-balanced columns when multi-matrix ratios or max_alpha require it.
        if draw == 1 or not balanced_alphas:
            control_targets = tuple(
                PatchTarget(
                    parameter=target.parameter,
                    layer_idx=target.layer_idx,
                    direction=target.direction,
                    columns=tuple(
                        int(idx) for idx in torch.randperm(target.parameter.shape[1], generator=gen)[: len(target.columns)].tolist()
                    ),
                )
                for target in proposal.targets
            )
        else:
            alpha_c = balanced_alphas[(draw - 2) % len(balanced_alphas)]
            built_targets = []
            failed_draw = False
            for target, (energies, pool, _min_e, _max_e, _mean_e) in zip(proposal.targets, per_target_meta):
                t_norm = target_norms[target.parameter.name]
                goal_e = (t_norm / alpha_c) ** 2
                cols = _sample_energy_matched_disjoint_columns(
                    energies,
                    pool,
                    len(target.columns),
                    goal_e,
                    gen=gen,
                    rel_norm_tol=norm_rel_tol,
                )
                if cols is None:
                    failed_draw = True
                    break
                built_targets.append(
                    PatchTarget(
                        parameter=target.parameter,
                        layer_idx=target.layer_idx,
                        direction=target.direction,
                        columns=cols,
                    )
                )
            if failed_draw:
                continue
            control_targets = tuple(built_targets)

        cal_alpha, _ = _bisect_alpha_for_stored_norm(
            control_targets, weights, total_target_norm, proposal.budget.max_alpha
        )
        if cal_alpha <= 0.0 or cal_alpha > proposal.budget.max_alpha:
            continue
        if not _control_within_budget(control_targets, weights, cal_alpha, proposal.budget):
            continue
        ctrl_total, total_rel, per_mat = _evaluate_control_norm_errors(
            control_targets, weights, target_norms, total_target_norm, cal_alpha
        )
        max_mat_err = max(err for _, err in per_mat)
        candidate = PatchProposal(
            baseline=proposal.baseline,
            budget=proposal.budget,
            alpha=cal_alpha,
            targets=control_targets,
            working_dtype=proposal.working_dtype,
        )
        result = NormMatchedControlResult(
            targeted_proposal_sha256=proposal.sha256,
            control_proposal=candidate,
            kind="random_columns",
            seed=seed,
            norm_rel_tol=float(norm_rel_tol),
            target_stored_frobenius_norm=total_target_norm,
            control_stored_frobenius_norm=ctrl_total,
            total_relative_error=total_rel,
            per_matrix_relative_errors=per_mat,
            draws_attempted=draw,
        )
        if total_rel <= norm_rel_tol and max_mat_err <= norm_rel_tol:
            return result
        worst = max(total_rel, max_mat_err)
        if best_attempt is None or worst < best_attempt[0]:
            best_attempt = (worst, result)

    detail = (
        f"best achieved total_rel_err={best_attempt[1].total_relative_error:.4f}, "
        f"max_matrix_rel_err={best_attempt[0]:.4f}"
        if best_attempt is not None
        else "no valid random column subset found"
    )
    ceiling_note = ""
    if alpha_lo > float(proposal.budget.max_alpha):
        mat_label = f" on {alpha_lo_matrix}" if alpha_lo_matrix else ""
        ceiling_note = (
            f"; proposal_alpha={float(proposal.alpha):.4g}, "
            f"min_disjoint_alpha={alpha_lo:.4f} > max_alpha={float(proposal.budget.max_alpha):.4g}{mat_label} "
            f"(reduce max sweep alpha below max_alpha for disjoint norm-matched controls)"
        )
    raise ValueError(
        f"Failed to calibrate random-column control within norm_rel_tol={norm_rel_tol} "
        f"over {max_draws} draws ({detail}{ceiling_note})"
    )

