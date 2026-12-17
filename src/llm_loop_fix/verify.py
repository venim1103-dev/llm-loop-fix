"""Closed-loop alpha sweep verification with paired rescue/regression accounting."""

from contextlib import contextmanager
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Callable, Dict, Iterator, List, Literal, Optional, Sequence, Set
import math
import hashlib
import json
import random
import statistics
import torch
import torch.nn as nn
import torch.nn.functional as F

from .detector import LoopAnalysis, NoEditDiagnosis, RepetitionSpec, TokenTailSpec, detect_loop_onset, diagnose_generation_batch, observe_generation_health
from .evaluation import InstructionRegistry, _validate_grading_batch, evaluate_generation_batch
from .localize import (
    COLUMN_SCORE_MODES,
    ColumnScoreMode,
    MATRIX_SCORE_MODES,
    MatrixScoreMode,
    TARGET_FAMILIES,
    TargetFamily,
    LocalizationReport,
    build_norm_matched_random_column_control,
    build_norm_matched_random_direction_control,
    localize_loop_culprits,
)
from .patch import ModelBaseline, PatchBudget, PatchConfig, PatchProposal, PatchResult, RestorationError, _tensor_sha256, _validate_patch_config, apply_patch_proposal, apply_surgical_patch, capture_model_baseline, freeze_patch_proposal, restore_weights
from .probe import CONTRASTIVE_MODES, ContrastiveMode, ProbeCaptureBudget, collect_recorded_contrastive_activations, find_output_projections
from .records import BatchLimits, EvaluationRunIdentity, GenerationRecord, pair_generation_records, record_to_json
from .selection import (
    CandidateSelectionSpec,
    DevelopmentSelectionPolicy,
    FrozenSelectionArtifact,
    select_development_candidate,
)


_PROBLEM_RESAMPLING_MAX_CELLS = 524288


@dataclass(frozen=True)
class ProblemResamplingSpec:
    replicates: int
    seed: int
    central_percent: int = field(default=95, init=False)
    method: str = field(default="python-mt19937-inclusive-40-bin-v1", init=False)
    schema_version: int = field(default=1, init=False)

    def __post_init__(self) -> None:
        if (type(self.replicates) is not int or not 128 <= self.replicates <= 1024
                or type(self.seed) is not int or not 0 <= self.seed < 2 ** 32):
            raise ValueError("Problem resampling requires bounded plain-integer replicates/seed")
        if (type(self.central_percent) is not int or self.central_percent != 95
            or type(self.schema_version) is not int or self.schema_version != 1
            or type(self.method) is not str or self.method != "python-mt19937-inclusive-40-bin-v1"):
            raise ValueError("Problem resampling requires exact versioned method/schema fields")

    @property
    def sha256(self) -> str:
        payload = {"schema_version": self.schema_version, "method": self.method,
                   "central_percent": self.central_percent, "replicates": self.replicates, "seed": self.seed}
        return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("ascii")).hexdigest()


@dataclass(frozen=True)
class ProposalEvaluationIdentity:
    run_identity: EvaluationRunIdentity
    proposal: PatchProposal

    def __post_init__(self) -> None:
        if type(self.run_identity) is not EvaluationRunIdentity or type(self.proposal) is not PatchProposal:
            raise ValueError("Proposal evaluation requires frozen run/numerical declarations")
        if self.run_identity.profile.track != "validated_repair" or any(item.role not in ("diagnostic", "development") for item in self.run_identity.dataset.items):
            raise ValueError("Proposal evaluation requires declared repair diagnostic/development roles")

    @property
    def scope(self) -> str:
        return "declared_run_numerical_proposal_only"

    @property
    def sha256(self) -> str:
        payload = {"schema_version": 1, "scope": self.scope, "run_sha256": self.run_identity.sha256,
                   "baseline_sha256": self.proposal.baseline.sha256, "proposal_sha256": self.proposal.sha256}
        return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("ascii")).hexdigest()

    @property
    def baseline_candidate_id(self) -> str:
        return "baseline:" + self.proposal.baseline.sha256

    @property
    def proposal_candidate_id(self) -> str:
        return "proposal:" + self.proposal.sha256

    def pair_records(
        self, baseline: Sequence[GenerationRecord], candidate: Sequence[GenerationRecord], *,
        expected_prompt_contexts: dict[str, tuple[tuple[int, ...], bool]] | None = None,
        limits: BatchLimits | None = None,
    ) -> tuple[tuple[GenerationRecord, GenerationRecord], ...]:
        contexts = self.run_identity.snapshot_prompt_contexts(expected_prompt_contexts, limits=limits)
        original = self.run_identity.validate_generations(baseline, candidate_id=self.baseline_candidate_id,
                                                         expected_prompt_contexts=contexts, limits=limits)
        edited = self.run_identity.validate_generations(candidate, candidate_id=self.proposal_candidate_id,
                                                       expected_prompt_contexts=contexts, limits=limits)
        return pair_generation_records(original, edited, expected_keys=self.run_identity.expected_keys)

    def summarize_quality(
        self, baseline: Sequence[GenerationRecord], candidate: Sequence[GenerationRecord], *,
        expected_prompt_contexts: dict[str, tuple[tuple[int, ...], bool]] | None = None,
        limits: BatchLimits | None = None,
    ) -> dict:
        """Count recorded quality transitions without accepting or selecting an edit."""
        pairs = self.pair_records(baseline, candidate, expected_prompt_contexts=expected_prompt_contexts, limits=limits)
        return {"scope": "recorded_quality_counts_only", "proposal_evaluation_sha256": self.sha256,
                **_paired_quality_counts(pairs)}

    def summarize_quality_by_item(
        self, baseline: Sequence[GenerationRecord], candidate: Sequence[GenerationRecord], *,
        expected_prompt_contexts: dict[str, tuple[tuple[int, ...], bool]] | None = None,
        limits: BatchLimits | None = None,
    ) -> tuple[dict, ...]:
        """Keep descriptive sample counts grouped by problem, without uncertainty claims."""
        pairs = self.pair_records(baseline, candidate, expected_prompt_contexts=expected_prompt_contexts, limits=limits)
        return _paired_quality_by_item(pairs, self.sha256)

    def summarize_outcomes(
        self, baseline: Sequence[GenerationRecord], candidate: Sequence[GenerationRecord], *,
        expected_prompt_contexts: dict[str, tuple[tuple[int, ...], bool]] | None = None,
        limits: BatchLimits | None = None,
    ) -> dict:
        """Keep reported usability and health distinct from recorded correctness."""
        pairs = self.pair_records(baseline, candidate, expected_prompt_contexts=expected_prompt_contexts, limits=limits)
        return _paired_outcome_summary(pairs, self.sha256)

    def summarize_quality_resampling(
        self, baseline: Sequence[GenerationRecord], candidate: Sequence[GenerationRecord], *,
        resampling_spec: ProblemResamplingSpec,
        expected_prompt_contexts: dict[str, tuple[tuple[int, ...], bool]] | None = None,
        limits: BatchLimits | None = None,
    ) -> dict:
        """Resample complete recorded problems without coverage or acceptance claims."""
        if type(resampling_spec) is not ProblemResamplingSpec:
            raise ValueError("A frozen problem resampling specification is required")
        ProblemResamplingSpec.__post_init__(resampling_spec)
        item_count = len(self.run_identity.dataset.items)
        if item_count * resampling_spec.replicates > _PROBLEM_RESAMPLING_MAX_CELLS:
            raise ValueError("Problem resampling exceeds the sampled-problem work budget")
        pairs = self.pair_records(baseline, candidate, expected_prompt_contexts=expected_prompt_contexts, limits=limits)
        rows = _paired_quality_by_item(pairs, self.sha256)
        result = {"scope": "recorded_problem_resampling_only", "proposal_evaluation_sha256": self.sha256,
                  "resampling_spec_sha256": resampling_spec.sha256, "method": resampling_spec.method,
                  "seed": resampling_spec.seed,
                  "central_percent": resampling_spec.central_percent, "item_count": item_count,
                  "samples_per_item": self.run_identity.profile.samples_per_item, "paired_samples": len(pairs),
                  "by_item": rows, "available": False, "reason": None, "point_delta": None,
                  "central_interval": None, "replicates_planned": resampling_spec.replicates,
                  "replicates_used": 0, "sampled_problem_cells": 0,
                  "confidence_coverage_claimed": False, "acceptance_decision": None}
        contracts = {(record.quality.extractor_id, record.quality.grader_id)
                     for pair in pairs for record in pair if record.quality is not None}
        if any(not row["quality_complete"] for row in rows):
            result["reason"] = "quality_incomplete"
        elif len(contracts) != 1:
            result["reason"] = "quality_contracts_differ_across_items"
        elif item_count < 2:
            result["reason"] = "fewer_than_two_items"
        else:
            nets = [row["net_correct_samples"] for row in rows]
            denominator = len(pairs)
            rng = random.Random(resampling_spec.seed)
            draws = [sum(rng.choices(nets, k=item_count)) / denominator
                     for _ in range(resampling_spec.replicates)]
            quantiles = statistics.quantiles(draws, n=40, method="inclusive")
            result.update({"available": True, "point_delta": sum(nets) / denominator,
                           "central_interval": (quantiles[0], quantiles[-1]),
                           "replicates_used": resampling_spec.replicates,
                           "sampled_problem_cells": item_count * resampling_spec.replicates})
        return result


@dataclass(frozen=True)
class DevelopmentGridIdentity:
    """Declared alpha-only grid; no data admission, selection or confirmation."""

    run_identity: EvaluationRunIdentity
    proposals: tuple[PatchProposal, ...]
    limits: BatchLimits | None = None

    def __post_init__(self) -> None:
        if (type(self.run_identity) is not EvaluationRunIdentity
                or self.run_identity.profile.track != "validated_repair"
                or any(item.role != "development" for item in self.run_identity.dataset.items)):
            raise ValueError("Development grid requires one frozen repair run with only development roles")
        if self.limits is not None and type(self.limits) is not BatchLimits:
            raise ValueError("Development grid limits must be a BatchLimits instance")
        if (type(self.proposals) is not tuple or not 0 < len(self.proposals) <= 16
                or any(type(proposal) is not PatchProposal for proposal in self.proposals)):
            raise ValueError("Development grid requires 1 to 16 immutable numerical proposals")
        planned_samples = len(self.run_identity.expected_keys) * (len(self.proposals) + 1)
        max_planned = 4096 if self.limits is None else self.limits.max_samples * (len(self.proposals) + 1)
        if planned_samples > max_planned:
            raise ValueError("Development grid exceeds the total planned-sample envelope")
        if any(proposal.alpha == 0.0 or not proposal.targets for proposal in self.proposals):
            raise ValueError("Development candidates require nonzero alpha and nonempty support; baseline is separate")
        if len({proposal.alpha for proposal in self.proposals}) != len(self.proposals):
            raise ValueError("Development grid requires unique nonzero alphas")
        baseline_proposal = replace(self.proposals[0], alpha=0.0)
        if any(replace(proposal, alpha=0.0) != baseline_proposal for proposal in self.proposals):
            raise ValueError("Development grid candidates must share baseline, direction, support and budget")
        object.__setattr__(self, "proposals", tuple(sorted(self.proposals, key=lambda proposal: proposal.alpha)))

    @property
    def scope(self) -> str:
        return "declared_development_alpha_grid_only"

    @property
    def sha256(self) -> str:
        payload = {"schema_version": 1, "scope": self.scope, "run_sha256": self.run_identity.sha256,
                   "proposal_sha256s": [proposal.sha256 for proposal in self.proposals]}
        return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("ascii")).hexdigest()

    @property
    def baseline_proposal(self) -> PatchProposal:
        return replace(self.proposals[0], alpha=0.0)

    @property
    def baseline_candidate_id(self) -> str:
        return "baseline:" + self.baseline_proposal.baseline.sha256

    @property
    def candidate_identities(self) -> tuple[ProposalEvaluationIdentity, ...]:
        return tuple(ProposalEvaluationIdentity(self.run_identity, proposal) for proposal in self.proposals)

    def summarize_quality(
        self, baseline: Sequence[GenerationRecord], candidates: dict[str, Sequence[GenerationRecord]], *,
        expected_prompt_contexts: dict[str, tuple[tuple[int, ...], bool]] | None = None,
        limits: BatchLimits | None = None,
    ) -> dict:
        """Join every recorded candidate before reporting descriptive quality."""
        paired_batches = self._pair_batches(baseline, candidates, expected_prompt_contexts=expected_prompt_contexts, limits=limits)
        rows = tuple({
            "alpha": identity.proposal.alpha, "candidate_id": identity.proposal_candidate_id,
            "quality": {"scope": "recorded_quality_counts_only", "proposal_evaluation_sha256": identity.sha256,
                        **_paired_quality_counts(pairs)},
            "by_item": _paired_quality_by_item(pairs, identity.sha256),
        } for identity, pairs in paired_batches)
        return {"scope": "recorded_development_grid_quality_only", "development_grid_sha256": self.sha256,
                "baseline_candidate_id": self.baseline_candidate_id, "candidates": rows,
                "selection_decision": None, "repair_acceptance_validated": False}

    def summarize_outcomes(
        self, baseline: Sequence[GenerationRecord], candidates: dict[str, Sequence[GenerationRecord]], *,
        expected_prompt_contexts: dict[str, tuple[tuple[int, ...], bool]] | None = None,
        limits: BatchLimits | None = None,
    ) -> dict:
        """Report all recorded outcomes without selecting or accepting an edit."""
        paired_batches = self._pair_batches(baseline, candidates, expected_prompt_contexts=expected_prompt_contexts, limits=limits)
        rows = tuple({"alpha": identity.proposal.alpha, "candidate_id": identity.proposal_candidate_id,
                      "outcomes": _paired_outcome_summary(pairs, identity.sha256)}
                     for identity, pairs in paired_batches)
        return {"scope": "recorded_development_grid_outcomes_only", "development_grid_sha256": self.sha256,
                "baseline_candidate_id": self.baseline_candidate_id, "candidates": rows,
                "selection_decision": None, "repair_acceptance_validated": False}

    def select_candidate(
        self,
        baseline: Sequence[GenerationRecord],
        candidates: dict[str, Sequence[GenerationRecord]],
        *,
        policy: DevelopmentSelectionPolicy | None = None,
        stored_norms: dict[str, float] | None = None,
        clean_perplexities: dict[str, float] | None = None,
        baseline_clean_perplexity: float | None = None,
        expected_prompt_contexts: dict[str, tuple[tuple[int, ...], bool]] | None = None,
        limits: BatchLimits | None = None,
    ) -> FrozenSelectionArtifact:
        """Run deterministic WP07 development selection across this grid and emit a frozen selection artifact."""
        identities = self.candidate_identities
        expected_ids = {identity.proposal_candidate_id for identity in identities}
        if type(candidates) is not dict or set(candidates) != expected_ids:
            raise ValueError("Development grid selection requires exactly the declared candidate batches")
        effective_limits = limits if limits is not None else self.limits
        entries = [
            (
                CandidateSelectionSpec(
                    candidate_id=identity.proposal_candidate_id,
                    alpha=identity.proposal.alpha,
                    proposal_sha256=identity.proposal.sha256,
                    stored_delta_frobenius_norm=(
                        None if stored_norms is None else stored_norms.get(identity.proposal_candidate_id)
                    ),
                    clean_perplexity=(
                        None if clean_perplexities is None else clean_perplexities.get(identity.proposal_candidate_id)
                    ),
                ),
                candidates[identity.proposal_candidate_id],
            )
            for identity in identities
        ]
        return select_development_candidate(
            self.run_identity,
            baseline,
            baseline_candidate_id=self.baseline_candidate_id,
            candidates=entries,
            policy=policy,
            baseline_clean_perplexity=baseline_clean_perplexity,
            expected_prompt_contexts=expected_prompt_contexts,
            limits=effective_limits,
            development_grid_sha256=self.sha256,
        )

    def _pair_batches(
        self, baseline: Sequence[GenerationRecord], candidates: dict[str, Sequence[GenerationRecord]], *,
        expected_prompt_contexts: dict[str, tuple[tuple[int, ...], bool]] | None,
        limits: BatchLimits | None = None,
    ) -> tuple[tuple[ProposalEvaluationIdentity, tuple[tuple[GenerationRecord, GenerationRecord], ...]], ...]:
        identities = self.candidate_identities
        if (type(candidates) is not dict or any(type(key) is not str for key in candidates)
                or set(candidates) != {identity.proposal_candidate_id for identity in identities}):
            raise ValueError("Development grid requires exactly the declared candidate batches")
        effective_limits = limits if limits is not None else self.limits
        batches = dict(candidates)
        contexts = self.run_identity.snapshot_prompt_contexts(expected_prompt_contexts, limits=effective_limits)
        paired_batches = tuple(identity.pair_records(baseline, batches[identity.proposal_candidate_id],
                                                     expected_prompt_contexts=contexts, limits=effective_limits)
                               for identity in identities)
        return tuple(zip(identities, paired_batches))


@dataclass(frozen=True)
class RecordedBaseline:
    """Pinned recorded outputs, not proof that a native zero-edit run occurred."""

    run_identity: EvaluationRunIdentity
    baseline: ModelBaseline
    records: tuple[GenerationRecord, ...]
    prompt_contexts: tuple[tuple[str, tuple[int, ...], bool], ...]
    limits: BatchLimits | None = None
    records_sha256: str = field(init=False)

    def __post_init__(self) -> None:
        if (type(self.run_identity) is not EvaluationRunIdentity or type(self.baseline) is not ModelBaseline
                or self.run_identity.profile.track != "validated_repair"
                or any(item.role != "development" for item in self.run_identity.dataset.items)):
            raise ValueError("Recorded baseline requires a frozen development run and registered baseline")
        if self.limits is not None and type(self.limits) is not BatchLimits:
            raise ValueError("Recorded baseline limits must be a BatchLimits instance")
        max_records = 16 if self.limits is None else self.limits.max_samples
        max_serialized = 8 * 1024 * 1024 if self.limits is None else max(8 * 1024 * 1024, self.limits.max_jsonl_bytes)
        if (type(self.records) is not tuple or not 0 < len(self.records) <= max_records
                or any(type(record) is not GenerationRecord for record in self.records)):
            raise ValueError(f"Recorded baseline requires at most {max_records} immutable generation records")
        if (type(self.prompt_contexts) is not tuple or not 0 < len(self.prompt_contexts) <= max_records
                or any(type(context) is not tuple or len(context) != 3 or type(context[0]) is not str
                       for context in self.prompt_contexts)
                or len({context[0] for context in self.prompt_contexts}) != len(self.prompt_contexts)):
            raise ValueError("Recorded baseline requires unique immutable independent prompt contexts")
        contexts = {item_id: (tokens, thinking) for item_id, tokens, thinking in self.prompt_contexts}
        records = self.run_identity.validate_generations(
            self.records, candidate_id="baseline:" + self.baseline.sha256,
            expected_prompt_contexts=contexts, limits=self.limits)
        digest = hashlib.sha256()
        serialized_bytes = 0
        for record in records:
            encoded = record_to_json(record).encode("utf-8")
            serialized_bytes += 8 + len(encoded)
            if serialized_bytes > max_serialized:
                raise ValueError("Recorded baseline exceeds the serialized-record byte envelope")
            digest.update(len(encoded).to_bytes(8, "big"))
            digest.update(encoded)
        object.__setattr__(self, "records", records)
        object.__setattr__(self, "prompt_contexts", tuple(sorted(self.prompt_contexts)))
        object.__setattr__(self, "records_sha256", digest.hexdigest())

    @property
    def scope(self) -> str:
        return "declared_run_registered_baseline_records_only"

    @property
    def cache_key(self) -> str:
        payload = {"schema_version": 1, "scope": self.scope, "run_sha256": self.run_identity.sha256,
                   "baseline_sha256": self.baseline.sha256, "prompt_contexts": self.prompt_contexts}
        return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("ascii")).hexdigest()

    @property
    def sha256(self) -> str:
        payload = {"schema_version": 1, "cache_key": self.cache_key,
                   "records_encoding": "length-prefixed-generation-json-v1", "records_sha256": self.records_sha256}
        return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("ascii")).hexdigest()

    def records_for_grid(
        self, grid: DevelopmentGridIdentity, *, expected_sha256: str,
        expected_prompt_contexts: dict[str, tuple[tuple[int, ...], bool]],
    ) -> tuple[GenerationRecord, ...]:
        if type(grid) is not DevelopmentGridIdentity:
            raise ValueError("Recorded baseline reuse requires an admitted development grid")
        if type(expected_sha256) is not str or expected_sha256 != self.sha256:
            raise ValueError("Recorded baseline content digest does not match the independent pin")
        if self.run_identity.sha256 != grid.run_identity.sha256 or self.baseline != grid.baseline_proposal.baseline:
            raise ValueError("Recorded baseline does not match the full grid run/numerical identity")
        contexts = self.run_identity.snapshot_prompt_contexts(expected_prompt_contexts, limits=self.limits)
        if contexts is None or tuple(sorted((item_id, tokens, thinking) for item_id, (tokens, thinking) in contexts.items())) != self.prompt_contexts:
            raise ValueError("Recorded baseline does not match independent grid prompt contexts")
        return self.records


def _pairs_by_item(
    pairs: Sequence[tuple[GenerationRecord, GenerationRecord]],
) -> dict[str, list[tuple[GenerationRecord, GenerationRecord]]]:
    pairs_by_item: dict[str, list[tuple[GenerationRecord, GenerationRecord]]] = {}
    for pair in pairs:
        pairs_by_item.setdefault(pair[0].key.item_id, []).append(pair)
    return pairs_by_item


def _paired_quality_by_item(pairs: Sequence[tuple[GenerationRecord, GenerationRecord]], identity_sha256: str) -> tuple[dict, ...]:
    pairs_by_item = _pairs_by_item(pairs)
    return tuple({"scope": "recorded_quality_by_item_only", "proposal_evaluation_sha256": identity_sha256,
                  "item_id": item_id, **_paired_quality_counts(pairs_by_item[item_id])}
                 for item_id in sorted(pairs_by_item))


def _paired_quality_counts(pairs: Sequence[tuple[GenerationRecord, GenerationRecord]]) -> dict:
    phase_counts = [{key: 0 for key in ("correct", "wrong", "missing", "unavailable", "error")} for _ in range(2)]
    transitions = {key: 0 for key in ("both_correct", "rescued", "regressed", "both_wrong", "not_comparable")}
    for original, edited in pairs:
        outcomes = []
        for counts, record in zip(phase_counts, (original, edited)):
            quality = record.quality
            if quality is None:
                outcome = "missing"
            elif quality.grader_status == "graded":
                outcome = "correct" if quality.correctness else "wrong"
            else:
                outcome = quality.grader_status
            counts[outcome] += 1
            outcomes.append(outcome)
        if (any(outcome not in ("correct", "wrong") for outcome in outcomes)
                or (original.quality.extractor_id, original.quality.grader_id) != (
                    edited.quality.extractor_id, edited.quality.grader_id)):
            transitions["not_comparable"] += 1
        elif outcomes == ["correct", "correct"]:
            transitions["both_correct"] += 1
        elif outcomes == ["wrong", "correct"]:
            transitions["rescued"] += 1
        elif outcomes == ["correct", "wrong"]:
            transitions["regressed"] += 1
        else:
            transitions["both_wrong"] += 1
    complete = transitions["not_comparable"] == 0
    return {"paired_samples": len(pairs), "baseline": phase_counts[0], "candidate": phase_counts[1],
            "transitions": transitions, "quality_complete": complete,
            "net_correct_samples": transitions["rescued"] - transitions["regressed"] if complete else None}


def _paired_boolean_counts(values: Sequence[tuple[bool | None, bool | None]]) -> dict:
    phases = [{key: 0 for key in ("true", "false", "unavailable")} for _ in range(2)]
    transitions = {key: 0 for key in ("both_true", "both_false", "true_to_false", "false_to_true", "not_comparable")}
    for original, edited in values:
        for counts, value in zip(phases, (original, edited)):
            counts["unavailable" if value is None else "true" if value else "false"] += 1
        if original is None or edited is None:
            key = "not_comparable"
        elif original == edited:
            key = "both_true" if original else "both_false"
        else:
            key = "true_to_false" if original else "false_to_true"
        transitions[key] += 1
    return {"baseline": phases[0], "candidate": phases[1], "transitions": transitions}


def _recorded_health_flags(record: GenerationRecord) -> dict[str, bool | None]:
    health = record.health
    repetition = health.repetition if health is not None else None
    tail = health.token_tail if health is not None else None
    return {
        "cap_hit": record.finish_reason == "length",
        "literal_repetition": bool(repetition.spans) if repetition is not None and repetition.status == "complete" else None,
        "declared_token_tail": tail.meets_threshold if tail is not None and tail.status == "complete" else None,
        "thinking_closure_complete": health.thinking.closure_complete if health is not None else None,
        "thinking_malformed": health.thinking.malformed if health is not None else None,
        "reported_tail_degeneration": health.tail_degeneration_detected if health is not None else None,
    }


def _paired_outcome_counts(pairs: Sequence[tuple[GenerationRecord, GenerationRecord]]) -> dict:
    usability = [{key: 0 for key in ("usable", "empty", "invalid_format", "unavailable", "missing")} for _ in range(2)]
    finish = [{key: 0 for key in ("stop", "length", "cancelled", "error")} for _ in range(2)]
    usable_pairs: list[tuple[bool | None, bool | None]] = []
    for original, edited in pairs:
        for index, record in enumerate((original, edited)):
            usability[index][record.quality.usability if record.quality is not None else "missing"] += 1
            finish[index][record.finish_reason] += 1
        if (original.quality is None or edited.quality is None
                or original.quality.usability == "unavailable" or edited.quality.usability == "unavailable"
                or original.quality.extractor_id != edited.quality.extractor_id):
            usable_pairs.append((None, None))
        else:
            usable_pairs.append((original.quality.usability == "usable", edited.quality.usability == "usable"))
    flags = tuple((_recorded_health_flags(original), _recorded_health_flags(edited)) for original, edited in pairs)
    return {
        "quality": _paired_quality_counts(pairs),
        "usability": {"baseline": usability[0], "candidate": usability[1],
                      "transitions": _paired_boolean_counts(usable_pairs)["transitions"]},
        "finish": {"baseline": finish[0], "candidate": finish[1]},
        "health": {name: _paired_boolean_counts(tuple((original[name], edited[name]) for original, edited in flags))
                   for name in flags[0][0]},
    }


def _paired_outcome_summary(pairs: Sequence[tuple[GenerationRecord, GenerationRecord]], identity_sha256: str) -> dict:
    grouped = _pairs_by_item(pairs)
    return {"scope": "recorded_quality_usability_health_counts_only", "proposal_evaluation_sha256": identity_sha256,
            **_paired_outcome_counts(pairs),
            "by_item": tuple({"item_id": item_id, **_paired_outcome_counts(grouped[item_id])} for item_id in sorted(grouped)),
            "selection_decision": None, "repair_acceptance_validated": False}


def compare_recorded_generations(
    run_identity: EvaluationRunIdentity,
    baseline_generations: Sequence[GenerationRecord],
    candidate_generations: Sequence[GenerationRecord],
    *,
    baseline_candidate_id: str,
    candidate_id: str,
    registry: InstructionRegistry | None = None,
    expected_prompt_contexts: dict[str, tuple[tuple[int, ...], bool]] | None = None,
    limits: BatchLimits | None = None,
    allow_gsm8k_projection_bridge: bool = False,
) -> dict:
    """Regrade complete source-reproduction pairs without selecting a repair."""
    if limits is not None and type(limits) is not BatchLimits:
        raise ValueError("Recorded comparison limits must be a BatchLimits instance")
    if type(allow_gsm8k_projection_bridge) is not bool:
        raise ValueError("allow_gsm8k_projection_bridge must be a boolean")
    max_samples = 16 if limits is None else limits.max_samples
    if (type(run_identity) is not EvaluationRunIdentity
            or run_identity.profile.track != "source_reproduction"
            or any(item.role == "confirmation" for item in run_identity.dataset.items)
            or len(run_identity.expected_keys) > max_samples):
        raise ValueError(f"Recorded comparison requires a source-reproduction run with at most {max_samples} samples and no confirmation items")
    if baseline_candidate_id == candidate_id:
        raise ValueError("Recorded comparison requires distinct baseline and candidate IDs")
    contexts = run_identity.snapshot_prompt_contexts(expected_prompt_contexts, limits=limits)
    batches = tuple(
        _validate_grading_batch(
            run_identity,
            run_identity.validate_generations(records, candidate_id=identifier, expected_prompt_contexts=contexts, limits=limits),
            candidate_id=identifier, registry=registry, limits=limits,
            allow_gsm8k_projection_bridge=allow_gsm8k_projection_bridge,
        )
        for records, identifier in ((baseline_generations, baseline_candidate_id), (candidate_generations, candidate_id))
    )
    pair_generation_records(*batches, expected_keys=run_identity.expected_keys)
    baseline = evaluate_generation_batch(
        run_identity, batches[0], candidate_id=baseline_candidate_id, registry=registry,
        limits=limits, allow_gsm8k_projection_bridge=allow_gsm8k_projection_bridge,
    )
    candidate = evaluate_generation_batch(
        run_identity, batches[1], candidate_id=candidate_id, registry=registry,
        limits=limits, allow_gsm8k_projection_bridge=allow_gsm8k_projection_bridge,
    )
    pairs = pair_generation_records(baseline, candidate, expected_keys=run_identity.expected_keys)
    counts = _paired_outcome_counts(pairs)
    quality = counts["quality"]
    grouped = _pairs_by_item(pairs)
    report = {
        "schema_version": 1, "record_type": "recorded_comparison",
        "scope": "source_reproduction_recorded_comparison_only", "run_sha256": run_identity.sha256,
        "baseline_candidate_id": baseline_candidate_id, "candidate_id": candidate_id,
        "sample_keys": tuple(asdict(original.key) for original, _ in pairs),
        **counts,
        "mean_accuracy": {
            phase: quality[phase]["correct"] / len(pairs)
            if quality[phase]["correct"] + quality[phase]["wrong"] == len(pairs) else None
            for phase in ("baseline", "candidate")
        },
        "by_item": tuple({"item_id": item_id, **_paired_outcome_counts(grouped[item_id])} for item_id in sorted(grouped)),
        "selection_decision": None, "repair_acceptance_validated": False,
    }
    if allow_gsm8k_projection_bridge:
        report["gsm8k_projection_bridge_used"] = any(
            item.evaluator_id == "source-mathqa-is-correct" for item in run_identity.dataset.items
        )
    return report


@dataclass
class SweepCandidate:
    """Evaluation metrics for a single alpha value across the validation set."""

    alpha: float
    loop_rate: float
    cap_hit_rate: float
    whitespace_tail_count: int
    mean_loop_ratio: float
    perplexity: float
    rescued_count: int
    regressed_count: int
    net_rescued: int
    patch_result: PatchResult


@dataclass
class SweepResult:
    """Summary of an alpha sweep with the selected optimal configuration."""

    best_alpha: float
    baseline_loop_rate: float
    best_loop_rate: float
    baseline_perplexity: float
    best_perplexity: float
    best_rescued_count: int
    best_regressed_count: int
    candidates: List[SweepCandidate]


@torch.no_grad()
def compute_sequence_perplexity(
    model: nn.Module, reference_sequences: List[torch.Tensor]
) -> float:
    """Compute token-level perplexity across clean reference sequences."""
    if any(not isinstance(seq, torch.Tensor) or seq.ndim != 1 for seq in reference_sequences):
        raise ValueError("Perplexity reference sequences must be one-dimensional tensors")
    if any(seq.numel() >= 2 and (seq.dtype != torch.int64 or bool((seq < 0).any())) for seq in reference_sequences):
        raise ValueError("Eligible perplexity references require nonnegative int64 token IDs")
    if not any(seq.numel() >= 2 for seq in reference_sequences):
        raise ValueError("Perplexity requires an actual predicted reference token")
    model.eval()
    device = next(model.parameters()).device
    if device.type == "meta":
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    total_nll = 0.0
    total_tokens = 0

    for seq in reference_sequences:
        if seq.numel() < 2:
            continue
        inp = seq.unsqueeze(0).to(device)
        out = model(inp)
        logits = out.logits if hasattr(out, "logits") else out
        shift_logits = logits[0, :-1, :].float()
        shift_labels = inp[0, 1:].to(shift_logits.device)
        loss = F.cross_entropy(shift_logits, shift_labels, reduction="sum")
        measured_loss = float(loss.item())
        if not math.isfinite(measured_loss) or measured_loss < 0.0:
            raise ValueError("Perplexity requires finite nonnegative measured loss")
        total_nll += measured_loss
        total_tokens += shift_labels.numel()

    if total_tokens == 0:
        raise ValueError("Perplexity requires an actual predicted reference token")
    avg_nll = total_nll / total_tokens
    if not math.isfinite(avg_nll):
        raise ValueError("Perplexity requires finite mean measured loss")
    try:
        return math.exp(avg_nll)
    except OverflowError as error:
        raise ValueError("Measured perplexity is not representable as a finite float") from error


@dataclass(frozen=True)
class CleanPerplexityReceipt:
    """Canonical receipt for clean-reference perplexity measured on a frozen prompt bundle."""

    run_sha256: str
    prompts_sha256: str
    model_label: str
    dtype: str
    sequence_count: int
    total_predicted_tokens: int
    clean_perplexity: float
    schema_version: int = field(default=1, init=False)
    record_type: str = field(default="clean_perplexity_receipt", init=False)

    def __post_init__(self) -> None:
        for name in ("run_sha256", "prompts_sha256"):
            digest = getattr(self, name)
            if type(digest) is not str or len(digest) != 64 or any(ch not in "0123456789abcdef" for ch in digest):
                raise ValueError(f"{name} must be a 64-character lowercase SHA-256")
        if not isinstance(self.model_label, str) or not self.model_label.strip():
            raise ValueError("model_label must be a nonempty string")
        if not isinstance(self.dtype, str) or not self.dtype.strip():
            raise ValueError("dtype must be a nonempty string")
        if type(self.sequence_count) is not int or self.sequence_count < 1:
            raise ValueError("sequence_count must be a positive integer")
        if type(self.total_predicted_tokens) is not int or self.total_predicted_tokens < 1:
            raise ValueError("total_predicted_tokens must be a positive integer")
        if type(self.clean_perplexity) not in (int, float) or not math.isfinite(self.clean_perplexity) or self.clean_perplexity < 1.0:
            raise ValueError("clean_perplexity must be a finite float >= 1.0")

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)

    @property
    def sha256(self) -> str:
        encoded = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    def to_json(self) -> str:
        payload = dict(self.to_dict())
        payload["receipt_sha256"] = self.sha256
        return json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)


@torch.no_grad()
def measure_recorded_clean_perplexity(
    model: nn.Module,
    run_identity: EvaluationRunIdentity,
    prompt_contexts: Dict[str, tuple[tuple[int, ...], bool]],
    *,
    limits: BatchLimits | None = None,
    model_label: str = "in_memory",
    prompts_sha256: str | None = None,
) -> CleanPerplexityReceipt:
    """Measure deterministic clean-reference perplexity on a pinned clean_reference bundle."""
    if not isinstance(run_identity, EvaluationRunIdentity):
        raise ValueError("measure_recorded_clean_perplexity requires a frozen EvaluationRunIdentity")
    if run_identity.profile.track != "validated_repair":
        raise ValueError("Clean perplexity measurement requires a validated_repair run profile")
    if any(item.role != "clean_reference" for item in run_identity.dataset.items):
        raise ValueError("Clean perplexity measurement requires a pure clean_reference run manifest")
    validated = run_identity.snapshot_prompt_contexts(prompt_contexts, limits=limits)
    if validated is None:
        raise ValueError("Clean perplexity measurement requires complete pinned prompt contexts")

    ordered_ids = sorted(item.item_id for item in run_identity.dataset.items)
    sequences: List[torch.Tensor] = []
    total_predicted_tokens = 0
    for item_id in ordered_ids:
        token_ids, _thinking_open = validated[item_id]
        if len(token_ids) < 2:
            raise ValueError(f"Clean reference item {item_id} requires at least 2 prompt tokens for perplexity")
        sequences.append(torch.tensor(token_ids, dtype=torch.int64))
        total_predicted_tokens += len(token_ids) - 1

    perplexity = float(compute_sequence_perplexity(model, sequences))
    if not math.isfinite(perplexity) or perplexity < 1.0:
        raise ValueError("Measured clean perplexity must be finite and >= 1.0")

    if prompts_sha256 is None:
        serialized = {item_id: [list(validated[item_id][0]), validated[item_id][1]] for item_id in ordered_ids}
        prompts_sha256 = hashlib.sha256(
            json.dumps(serialized, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
        ).hexdigest()

    first_param = next(model.parameters(), None)
    dtype_name = str(first_param.dtype) if first_param is not None else "unknown"
    return CleanPerplexityReceipt(
        run_sha256=run_identity.sha256,
        prompts_sha256=prompts_sha256,
        model_label=model_label,
        dtype=dtype_name,
        sequence_count=len(sequences),
        total_predicted_tokens=total_predicted_tokens,
        clean_perplexity=perplexity,
    )


def _build_trial_restorer(model: nn.Module, backup: Dict[str, torch.Tensor]) -> Callable[[], None]:
    """Retain whole-model identity and return the common fatal cleanup guard."""
    original_modules = dict(model.named_modules(remove_duplicate=False))
    original_state = {}
    for kind, registry in (("parameter", model.named_parameters(remove_duplicate=False)), ("buffer", model.named_buffers(remove_duplicate=False))):
        for name, tensor in registry:
            identity = (tensor.shape, tensor.dtype, tensor.device, tensor.stride(), tensor.storage_offset(), tensor.untyped_storage().data_ptr())
            original_state[kind, name] = (tensor, tensor.detach(), identity, _tensor_sha256(tensor))
    original_targets = {}
    for name, (_layer_idx, module) in find_output_projections(model).items():
        parameter = module.weight
        identity = (parameter.shape, parameter.dtype, parameter.device, parameter.stride(), parameter.storage_offset(), parameter.untyped_storage().data_ptr())
        original_targets[name] = (module, parameter, parameter.detach(), identity, _tensor_sha256(parameter))

    def restore_trial_impl() -> None:
        current_modules = dict(model.named_modules(remove_duplicate=False))
        identity_changed = current_modules.keys() != original_modules.keys() or any(current_modules[name] is not module for name, module in original_modules.items() if name in current_modules)
        current_state = {(kind, name): tensor for kind, registry in (("parameter", model.named_parameters(remove_duplicate=False)), ("buffer", model.named_buffers(remove_duplicate=False))) for name, tensor in registry}
        if current_state.keys() != original_state.keys():
            identity_changed = True
        for key, (tensor, _view, identity, _digest) in original_state.items():
            if current_state.get(key) is not tensor:
                identity_changed = True
                continue
            current_identity = (tensor.shape, tensor.dtype, tensor.device, tensor.stride(), tensor.storage_offset(), tensor.untyped_storage().data_ptr())
            if current_identity != identity:
                identity_changed = True
        if set(find_output_projections(model)) != set(original_targets):
            identity_changed = True
        for name, (module, parameter, _view, identity, _digest) in original_targets.items():
            try:
                current_module = model.get_submodule(name)
            except AttributeError:
                identity_changed = True
                continue
            if current_module is not module or getattr(current_module, "weight", None) is not parameter:
                identity_changed = True
                continue
            current_identity = (parameter.shape, parameter.dtype, parameter.device, parameter.stride(), parameter.storage_offset(), parameter.untyped_storage().data_ptr())
            if current_identity != identity:
                identity_changed = True
        for name, baseline in backup.items():
            if name not in original_targets or _tensor_sha256(baseline) != original_targets[name][4]:
                raise RestorationError("Fatal trial baseline identity mismatch")
        if identity_changed:
            try:
                restore_weights(model, backup)
            finally:
                try:
                    for name, baseline in backup.items():
                        original_view = original_targets[name][2]
                        original_view.copy_(baseline.to(device=original_view.device))
                        if _tensor_sha256(original_view) != original_targets[name][4]:
                            raise RestorationError("Original trial storage did not recover its baseline")
                except BaseException as error:
                    raise RestorationError("Fatal trial identity and original-storage restoration failure") from error
            raise RestorationError("Fatal trial target identity change; model is not validated")
        restore_weights(model, backup)
        for name, (_module, _parameter, original_view, _identity, digest) in original_targets.items():
            if _tensor_sha256(original_view) != digest:
                raise RestorationError(f"Fatal trial baseline mismatch after cleanup: {name}")
        for (kind, name), (_tensor, original_view, _identity, digest) in original_state.items():
            if _tensor_sha256(original_view) != digest:
                raise RestorationError(f"Fatal model baseline mismatch after cleanup: {kind} {name}")

    def restore_trial() -> None:
        try:
            restore_trial_impl()
        except RestorationError:
            raise
        except BaseException as error:
            raise RestorationError("Fatal trial identity audit/restoration failure; model is not validated") from error

    return restore_trial


@contextmanager
def patch_trial(model: nn.Module, proposal: PatchProposal) -> Iterator[PatchResult]:
    """Temporarily apply a frozen proposal and verify full cleanup on every exit."""
    backup: Dict[str, torch.Tensor] = {}
    with torch.no_grad():
        restore_trial = _build_trial_restorer(model, backup)
        try:
            result = apply_patch_proposal(model, proposal, backup)
            yield result
        finally:
            with torch.no_grad():
                restore_trial()


def audit_control_perturbations(
    model: nn.Module,
    targeted: PatchProposal,
    controls: dict[str, PatchProposal],
    *,
    norm_rel_tol: float | None = None,
    require_per_matrix_match: bool = True,
) -> dict:
    """Measure stored numerical controls serially with guaranteed rollback; optionally verify post-cast norm matching."""
    if (not isinstance(model, nn.Module) or type(targeted) is not PatchProposal
            or type(controls) is not dict or not 0 < len(controls) <= 8):
        raise ValueError("Control comparison requires a model, target and 1 to 8 declared controls")
    if (any(type(label) is not str or not 0 < len(label) <= 64 or label != label.strip() for label in controls)
            or any(type(proposal) is not PatchProposal for proposal in controls.values())):
        raise ValueError("Control comparison requires bounded plain labels and frozen proposals")
    if norm_rel_tol is not None:
        if isinstance(norm_rel_tol, bool) or not isinstance(norm_rel_tol, (int, float)) or not math.isfinite(norm_rel_tol) or not 0.0 < norm_rel_tol <= 1.0:
            raise ValueError("Control norm_rel_tol must be finite and in (0, 1]")
    if type(require_per_matrix_match) is not bool:
        raise ValueError("require_per_matrix_match must be a boolean")
    declarations = dict(controls)
    proposals = (targeted, *declarations.values())
    if any(proposal.alpha == 0.0 or not proposal.targets for proposal in proposals):
        raise ValueError("Control comparison requires nonzero proposals with declared support")
    if any(proposal.baseline != targeted.baseline or proposal.budget != targeted.budget
           or proposal.working_dtype != targeted.working_dtype for proposal in proposals):
        raise ValueError("Control comparison requires one complete baseline and shared numerical constraints")
    if capture_model_baseline(model) != targeted.baseline:
        raise ValueError("Control comparison model does not match the registered baseline")

    def audit(proposal: PatchProposal) -> dict:
        with patch_trial(model, proposal) as result:
            if result.baseline_sha256 != proposal.baseline.sha256 or result.proposal_sha256 != proposal.sha256:
                raise ValueError("Control audit does not identify the baseline/numerical proposal")
            expected_modules = [target.parameter.name.removesuffix(".weight") for target in proposal.targets]
            if [metric.module_name for metric in result.matrix_metrics] != expected_modules:
                raise ValueError("Control audit does not cover the complete proposal")
            delta_squared = 0.0
            for metric in result.matrix_metrics:
                baseline_norm = metric.baseline_frobenius_norm
                delta_norm = metric.stored_delta_frobenius_norm
                if (type(baseline_norm) not in (int, float) or type(delta_norm) not in (int, float)
                        or not math.isfinite(baseline_norm) or not math.isfinite(delta_norm)
                        or baseline_norm < 0 or delta_norm < 0):
                    raise ValueError("Control comparison requires finite measured absolute norms")
                delta_squared += delta_norm ** 2
            stored_norm = math.sqrt(delta_squared)
            if not math.isfinite(stored_norm):
                raise ValueError("Control comparison has a nonfinite total stored norm")
            snapshot = {"proposal_sha256": proposal.sha256, "alpha": proposal.alpha,
                        "support_entries": result.modified_params_count,
                        "bitwise_changed_entries": result.bitwise_changed_params_count,
                        "stored_delta_frobenius_norm": stored_norm,
                        "matrix_metrics": tuple(asdict(metric) for metric in result.matrix_metrics)}
        return snapshot

    target_audit = audit(targeted)
    target_total = target_audit["stored_delta_frobenius_norm"]
    target_by_module = {
        metric["module_name"]: metric["stored_delta_frobenius_norm"]
        for metric in target_audit["matrix_metrics"]
    }
    rows = []
    all_within_tol = norm_rel_tol is not None and target_total > 0.0
    for label in sorted(declarations):
        control_audit = audit(declarations[label])
        ctrl_total = control_audit["stored_delta_frobenius_norm"]
        row = {
            "label": label, "audit": control_audit,
            "stored_norm_difference": ctrl_total - target_total,
            "support_entries_difference": control_audit["support_entries"] - target_audit["support_entries"],
            "bitwise_changed_entries_difference": control_audit["bitwise_changed_entries"] - target_audit["bitwise_changed_entries"],
        }
        if norm_rel_tol is not None:
            total_rel_err = (
                abs(ctrl_total - target_total) / target_total
                if target_total > 0.0
                else (0.0 if ctrl_total == 0.0 else math.inf)
            )
            ctrl_by_module = {
                metric["module_name"]: metric["stored_delta_frobenius_norm"]
                for metric in control_audit["matrix_metrics"]
            }
            same_modules = set(ctrl_by_module) == set(target_by_module)
            per_mat_errors: dict[str, float] = {}
            for mod_name in sorted(target_by_module):
                t_val = target_by_module[mod_name]
                if mod_name not in ctrl_by_module:
                    per_mat_errors[mod_name] = math.inf
                else:
                    c_val = ctrl_by_module[mod_name]
                    per_mat_errors[mod_name] = (
                        abs(c_val - t_val) / t_val
                        if t_val > 0.0
                        else (0.0 if c_val == 0.0 else math.inf)
                    )
            within_total = target_total > 0.0 and total_rel_err <= norm_rel_tol
            within_mats = same_modules and all(err <= norm_rel_tol for err in per_mat_errors.values())
            within = within_total and (within_mats if require_per_matrix_match else True)
            row["stored_norm_relative_error"] = total_rel_err
            row["per_matrix_relative_errors"] = per_mat_errors
            row["within_norm_tolerance"] = within
            if not within:
                all_within_tol = False
        rows.append(row)
    report = {
        "scope": "registered_stored_control_comparison_only",
        "baseline_sha256": targeted.baseline.sha256,
        "targeted": target_audit,
        "controls": tuple(rows),
        "norm_matching_validated": all_within_tol if norm_rel_tol is not None else False,
        "causal_utility_measured": False,
        "repair_acceptance_validated": False,
    }
    if norm_rel_tol is not None:
        report["norm_rel_tol"] = float(norm_rel_tol)
        report["require_per_matrix_match"] = require_per_matrix_match
    return report


def _freeze_record_prompt_contexts(
    identity: ProposalEvaluationIdentity, expected_prompt_contexts: dict[str, tuple[tuple[int, ...], bool]] | None,
) -> dict[str, tuple[tuple[int, ...], bool]] | None:
    if len(identity.run_identity.expected_keys) > 16:
        raise ValueError("Record trial requires at most 16 planned samples")
    return identity.run_identity.snapshot_prompt_contexts(expected_prompt_contexts)


def collect_proposal_record_pairs(
    model: nn.Module, identity: ProposalEvaluationIdentity,
    record_callback: Callable[[nn.Module, str], Sequence[GenerationRecord]], *,
    expected_prompt_contexts: dict[str, tuple[tuple[int, ...], bool]] | None = None,
) -> tuple[tuple[GenerationRecord, GenerationRecord], ...]:
    if not isinstance(model, nn.Module) or type(identity) is not ProposalEvaluationIdentity or not callable(record_callback):
        raise ValueError("Record trial requires a model, frozen declaration and callback")
    prompt_contexts = _freeze_record_prompt_contexts(identity, expected_prompt_contexts)
    if capture_model_baseline(model) != identity.proposal.baseline:
        raise ValueError("Record trial model does not match the complete registered baseline")

    def collect(candidate_id: str) -> tuple[GenerationRecord, ...]:
        return identity.run_identity.validate_generations(record_callback(model, candidate_id), candidate_id=candidate_id,
                                                          expected_prompt_contexts=prompt_contexts)

    with patch_trial(model, replace(identity.proposal, alpha=0.0)):
        baseline = collect(identity.baseline_candidate_id)
    with patch_trial(model, identity.proposal):
        candidate = collect(identity.proposal_candidate_id)
        pairs = identity.pair_records(baseline, candidate)
    return pairs


def evaluate_proposal_record_pairs(
    model: nn.Module, identity: ProposalEvaluationIdentity,
    record_callback: Callable[[nn.Module, str], Sequence[GenerationRecord]], *,
    registry: InstructionRegistry | None = None,
    expected_prompt_contexts: dict[str, tuple[tuple[int, ...], bool]] | None = None,
) -> tuple[tuple[GenerationRecord, GenerationRecord], ...]:
    if not callable(record_callback):
        raise ValueError("Graded record trial requires a callback")
    if type(identity) is not ProposalEvaluationIdentity:
        raise ValueError("Graded record trial requires a frozen declaration")
    prompt_contexts = _freeze_record_prompt_contexts(identity, expected_prompt_contexts)

    def graded_callback(active_model: nn.Module, candidate_id: str) -> tuple[GenerationRecord, ...]:
        records = record_callback(active_model, candidate_id)
        if prompt_contexts is not None:
            records = identity.run_identity.validate_generations(records, candidate_id=candidate_id,
                                                                 expected_prompt_contexts=prompt_contexts)
        return evaluate_generation_batch(identity.run_identity, records,
                                         candidate_id=candidate_id, registry=registry)

    return collect_proposal_record_pairs(model, identity, graded_callback, expected_prompt_contexts=prompt_contexts)


@dataclass(frozen=True)
class RecordedDiscoveryTrial:
    outcome: Literal["abstained", "trial_observed"]
    diagnosis: NoEditDiagnosis
    reason: str | None = None
    proposal: PatchProposal | None = None
    patch_result: PatchResult | None = None
    pairs: tuple[tuple[GenerationRecord, GenerationRecord], ...] = ()


def _run_recorded_discovery_candidates(
    model: nn.Module, run: EvaluationRunIdentity,
    record_callback: Callable[[nn.Module, str], Sequence[GenerationRecord]], *,
    expected_prompt_contexts: dict[str, tuple[tuple[int, ...], bool]],
    repetition_spec: RepetitionSpec, probe_budget: ProbeCaptureBudget,
    position_convention: Literal["observed_token", "predictive_next_token"],
    patch_config: PatchConfig, alphas: tuple[float, ...],
    registry: InstructionRegistry | None = None,
    tail_spec: TokenTailSpec | None = None,
    limits: BatchLimits | None = None,
    min_positive_columns: int | None = None,
    include_post_recovery_clean: bool = False,
    balance_by: Literal["item", "sample"] = "item",
    allow_gsm8k_projection_bridge: bool = False,
) -> tuple[RecordedDiscoveryTrial, ...]:
    if (type(run) is not EvaluationRunIdentity or run.profile.track != "validated_repair"
            or any(item.role not in ("diagnostic", "development") for item in run.dataset.items)):
        raise ValueError("Recorded discovery trial requires repair diagnostic/development roles")
    if not isinstance(model, nn.Module) or any(m.training for m in model.modules()) or not callable(record_callback):
        raise ValueError("Recorded discovery trial requires an eval-mode model and record callback")
    if (type(repetition_spec) is not RepetitionSpec or type(probe_budget) is not ProbeCaptureBudget
            or position_convention not in ("observed_token", "predictive_next_token")):
        raise ValueError("Recorded discovery trial requires bounded repetition and probe declarations")
    if tail_spec is not None and type(tail_spec) is not TokenTailSpec:
        raise ValueError("Recorded discovery trial requires a frozen TokenTailSpec or None")
    if limits is not None and type(limits) is not BatchLimits:
        raise ValueError("Recorded discovery trial requires a BatchLimits instance or None")
    if type(allow_gsm8k_projection_bridge) is not bool:
        raise ValueError("allow_gsm8k_projection_bridge must be a boolean")
    if type(patch_config) is not PatchConfig:
        raise ValueError("Recorded discovery trial requires a patch configuration")
    if not alphas or len(alphas) > 16:
        raise ValueError("Recorded discovery requires between 1 and 16 candidate alphas")
    if any(isinstance(a, bool) or not isinstance(a, (int, float)) or not math.isfinite(a) or a <= 0.0 for a in alphas):
        raise ValueError("Recorded discovery candidate alphas must be finite positive floats")
    if len(set(float(a) for a in alphas)) != len(alphas):
        raise ValueError("Recorded discovery candidate alphas must be unique")

    base_config = replace(patch_config, alpha=float(alphas[0]))
    for alpha in alphas:
        _validate_patch_config(replace(patch_config, alpha=float(alpha)))
    if (base_config.baseline is None or base_config.budget is None
            or not 0 < base_config.top_k_matrices <= base_config.budget.max_matrices
            or base_config.mode != "top_k_columns"):
        raise ValueError("Recorded discovery trial requires a nonzero, baseline-bound top-k writer configuration")
    resolved_min_pos = base_config.top_k_columns if min_positive_columns is None else min_positive_columns
    if type(resolved_min_pos) is not int or not 1 <= resolved_min_pos <= base_config.top_k_columns:
        raise ValueError("min_positive_columns must be an integer between 1 and top_k_columns")

    contexts = run.snapshot_prompt_contexts(expected_prompt_contexts, limits=limits)
    max_samples = 16 if limits is None else limits.max_samples
    if contexts is None or len(run.expected_keys) > min(max_samples, probe_budget.max_sequences):
        raise ValueError("Recorded discovery trial requires independent contexts and a bounded cohort")

    zero = ProposalEvaluationIdentity(run, PatchProposal(base_config.baseline, base_config.budget, 0.0, ()))

    def capture(candidate_id: str) -> tuple[GenerationRecord, ...]:
        records = run.validate_generations(
            record_callback(model, candidate_id), candidate_id=candidate_id,
            expected_prompt_contexts=contexts, limits=limits,
        )
        if any(record.health is not None or record.quality is not None for record in records):
            raise ValueError("Recorded discovery trial requires raw captures without health or grades")
        return tuple(replace(record, health=observe_generation_health(
            record, thinking_required=run.profile.thinking, profile=run.profile,
            repetition_spec=repetition_spec, tail_spec=tail_spec,
        )) for record in records)

    with patch_trial(model, zero.proposal):
        baseline = capture(zero.baseline_candidate_id)
        diagnosis = diagnose_generation_batch(
            run, baseline, candidate_id=zero.baseline_candidate_id,
            expected_prompt_contexts=contexts, limits=limits,
        )
        _validate_grading_batch(
            run, baseline, candidate_id=zero.baseline_candidate_id, registry=registry,
            limits=limits, allow_gsm8k_projection_bridge=allow_gsm8k_projection_bridge,
        )
        observations = tuple(record.health.repetition for record in baseline if record.health is not None)
        if (len(observations) != len(baseline) or any(obs is None or obs.status != "complete" for obs in observations)
                or any(not record.generated_token_ids for record in baseline)):
            return (RecordedDiscoveryTrial("abstained", diagnosis, "baseline_repetition_unavailable"),)
        if "literal_repetition_observed" not in diagnosis.reasons:
            return (RecordedDiscoveryTrial("abstained", diagnosis, "no_literal_repetition"),)
        if all(obs.spans for obs in observations if obs is not None):
            return (RecordedDiscoveryTrial("abstained", diagnosis, "no_nonrepetitive_trajectory"),)
        activations = collect_recorded_contrastive_activations(
            model, baseline, convention=position_convention, capture_budget=probe_budget,
            include_post_recovery_clean=include_post_recovery_clean, balance_by=balance_by,
        )
        localization = localize_loop_culprits(
            model, activations, top_columns_per_matrix=base_config.top_k_columns,
            min_positive_columns=resolved_min_pos,
        )
        if localization.abstained:
            return (RecordedDiscoveryTrial("abstained", diagnosis, localization.abstention_reason),)
        freeze_mode = "declared_columns" if min_positive_columns is not None else base_config.mode
        proposals = tuple(
            freeze_patch_proposal(localization, replace(base_config, alpha=float(alpha), mode=freeze_mode))
            for alpha in alphas
        )

    graded_baseline: tuple[GenerationRecord, ...] | None = None
    trials: list[RecordedDiscoveryTrial] = []
    for proposal in proposals:
        identity = ProposalEvaluationIdentity(run, proposal)
        with patch_trial(model, proposal) as patch_result:
            if patch_result.is_noop:
                trials.append(RecordedDiscoveryTrial("abstained", diagnosis, "no_stored_effect", proposal, patch_result))
                continue
            candidate = capture(identity.proposal_candidate_id)
        if graded_baseline is None:
            graded_baseline = evaluate_generation_batch(
                run, baseline, candidate_id=identity.baseline_candidate_id, registry=registry,
                limits=limits, allow_gsm8k_projection_bridge=allow_gsm8k_projection_bridge,
            )
        graded_candidate = evaluate_generation_batch(
            run, candidate, candidate_id=identity.proposal_candidate_id, registry=registry,
            limits=limits, allow_gsm8k_projection_bridge=allow_gsm8k_projection_bridge,
        )
        pairs = identity.pair_records(
            graded_baseline, graded_candidate, expected_prompt_contexts=contexts, limits=limits,
        )
        trials.append(RecordedDiscoveryTrial("trial_observed", diagnosis, proposal=proposal, patch_result=patch_result, pairs=pairs))
    return tuple(trials)


def run_recorded_discovery_trial(
    model: nn.Module, run: EvaluationRunIdentity,
    record_callback: Callable[[nn.Module, str], Sequence[GenerationRecord]], *,
    expected_prompt_contexts: dict[str, tuple[tuple[int, ...], bool]],
    repetition_spec: RepetitionSpec, probe_budget: ProbeCaptureBudget,
    position_convention: Literal["observed_token", "predictive_next_token"],
    patch_config: PatchConfig, registry: InstructionRegistry | None = None,
    tail_spec: TokenTailSpec | None = None,
    limits: BatchLimits | None = None,
    min_positive_columns: int | None = None,
    include_post_recovery_clean: bool = False,
    balance_by: Literal["item", "sample"] = "item",
    allow_gsm8k_projection_bridge: bool = False,
) -> RecordedDiscoveryTrial:
    """Localize and test one signed-writer proposal, without selecting or exporting it.

    The caller supplies raw captures from an already admitted runtime. Neither
    runtime/checkpoint admission nor matched-behavior or repair acceptance is
    established here. Only fresh token observations influence the proposal;
    task grading happens after both baseline and candidate transactions close.
    """
    if type(patch_config) is not PatchConfig:
        raise ValueError("Recorded discovery trial requires a patch configuration")
    if isinstance(patch_config.alpha, bool) or not isinstance(patch_config.alpha, (int, float)) or not math.isfinite(patch_config.alpha) or patch_config.alpha == 0:
        raise ValueError("Recorded discovery trial requires a nonzero, baseline-bound top-k writer configuration")
    return _run_recorded_discovery_candidates(
        model, run, record_callback,
        expected_prompt_contexts=expected_prompt_contexts,
        repetition_spec=repetition_spec, probe_budget=probe_budget,
        position_convention=position_convention,
        patch_config=patch_config, alphas=(float(patch_config.alpha),),
        registry=registry, tail_spec=tail_spec, limits=limits,
        min_positive_columns=min_positive_columns,
        include_post_recovery_clean=include_post_recovery_clean,
        balance_by=balance_by,
        allow_gsm8k_projection_bridge=allow_gsm8k_projection_bridge,
    )[0]


def run_recorded_alpha_sweep(
    model: nn.Module, run: EvaluationRunIdentity,
    record_callback: Callable[[nn.Module, str], Sequence[GenerationRecord]], *,
    expected_prompt_contexts: dict[str, tuple[tuple[int, ...], bool]],
    repetition_spec: RepetitionSpec, probe_budget: ProbeCaptureBudget,
    position_convention: Literal["observed_token", "predictive_next_token"],
    patch_config: PatchConfig, alphas: Sequence[float],
    registry: InstructionRegistry | None = None,
    tail_spec: TokenTailSpec | None = None,
    limits: BatchLimits | None = None,
    min_positive_columns: int | None = None,
    include_post_recovery_clean: bool = False,
    balance_by: Literal["item", "sample"] = "item",
    allow_gsm8k_projection_bridge: bool = False,
) -> tuple[RecordedDiscoveryTrial, ...]:
    """Evaluate a bounded sequence of candidate alphas from one frozen zero baseline without selecting or exporting."""
    if type(alphas) not in (tuple, list):
        raise ValueError("Recorded alpha sweep requires a tuple or list of candidate alphas")
    return _run_recorded_discovery_candidates(
        model, run, record_callback,
        expected_prompt_contexts=expected_prompt_contexts,
        repetition_spec=repetition_spec, probe_budget=probe_budget,
        position_convention=position_convention,
        patch_config=patch_config, alphas=tuple(alphas),
        registry=registry, tail_spec=tail_spec, limits=limits,
        min_positive_columns=min_positive_columns,
        include_post_recovery_clean=include_post_recovery_clean,
        balance_by=balance_by,
        allow_gsm8k_projection_bridge=allow_gsm8k_projection_bridge,
    )


@torch.no_grad()
def run_alpha_sweep(
    model: nn.Module,
    report: LocalizationReport,
    generate_fn: Callable[[nn.Module], List[Sequence[int]]],
    reference_sequences: List[torch.Tensor],
    alphas: Sequence[float] = (0.0, 0.5, 1.0, 2.0, 4.0, 6.0),
    top_k_matrices: int = 2,
    mode: str = "top_k_columns",
    top_k_columns: int = 64,
    sparse_column_fraction: float = 0.05,
    max_perplexity_ratio: float = 1.25,
    max_regressions_allowed: int = 0,
    min_ngram: int = 3,
    min_repeats: int = 3,
    max_new_tokens: Optional[int] = None,
    eos_token_ids: Optional[Set[int]] = None,
    whitespace_token_ids: Optional[Set[int]] = None,
) -> SweepResult:
    """Return legacy health-only candidate evidence, restoring every trial."""
    if (isinstance(max_perplexity_ratio, bool) or not isinstance(max_perplexity_ratio, (int, float))
            or not math.isfinite(max_perplexity_ratio) or max_perplexity_ratio < 0.0):
        raise ValueError("Alpha sweep requires a finite nonnegative perplexity-ratio guard")
    if type(max_regressions_allowed) is not int or max_regressions_allowed < 0:
        raise ValueError("Alpha sweep requires a plain nonnegative regression-count guard")
    configs = tuple(PatchConfig(
        alpha=alpha, top_k_matrices=top_k_matrices, mode=mode,
        top_k_columns=top_k_columns, sparse_column_fraction=sparse_column_fraction,
    ) for alpha in alphas)
    if not configs:
        raise ValueError("Alpha sweep requires a nonempty grid")
    for config in configs:
        _validate_patch_config(config)
    if len({config.alpha for config in configs}) != len(configs):
        raise ValueError("Alpha sweep requires unique alpha values")
    if not any(config.alpha == 0.0 for config in configs):
        configs += (replace(configs[0], alpha=0.0),)

    backup: Dict[str, torch.Tensor] = {}
    candidates: List[SweepCandidate] = []
    analyses_by_alpha: Dict[float, List[LoopAnalysis]] = {}
    restore_trial = _build_trial_restorer(model, backup)

    for cfg in configs:
        restore_trial()
        alpha = cfg.alpha
        if alpha == 0.0:
            patch_res = PatchResult(
                modified_modules=[],
                total_model_params=sum(p.numel() for p in model.parameters()),
                modified_params_count=0,
                bitwise_changed_params_count=0,
                modified_fraction=0.0,
                matrix_metrics=[],
            )
        else:
            patch_res = apply_surgical_patch(model, report, cfg, backup_store=backup)

        try:
            generated = generate_fn(model)
            analyses = [
                detect_loop_onset(
                    seq,
                    min_ngram=min_ngram,
                    min_repeats=min_repeats,
                    max_new_tokens=max_new_tokens,
                    eos_token_ids=eos_token_ids,
                    whitespace_token_ids=whitespace_token_ids,
                )
                for seq in generated
            ]
            if not analyses:
                raise ValueError("Alpha sweep requires nonempty generated cohorts")
            if analyses_by_alpha and len(analyses) != len(next(iter(analyses_by_alpha.values()))):
                raise ValueError("Alpha sweep cohorts must have the same number of positional samples")
            analyses_by_alpha[alpha] = analyses

            n_items = len(analyses)
            loop_rate = sum(1 for a in analyses if a.is_looping) / n_items
            cap_rate = sum(1 for a in analyses if a.hit_token_cap) / n_items
            ws_tails = sum(1 for a in analyses if a.has_whitespace_tail)
            mean_ratio = sum(a.loop_ratio for a in analyses) / n_items
            ppl = compute_sequence_perplexity(model, reference_sequences)
            if type(ppl) not in (int, float) or not math.isfinite(ppl) or ppl < 1.0:
                raise ValueError("Alpha sweep requires finite measured perplexity of at least one")

            candidates.append(
                SweepCandidate(
                    alpha=alpha,
                    loop_rate=loop_rate,
                    cap_hit_rate=cap_rate,
                    whitespace_tail_count=ws_tails,
                    mean_loop_ratio=mean_ratio,
                    perplexity=ppl,
                    rescued_count=0,
                    regressed_count=0,
                    net_rescued=0,
                    patch_result=patch_res,
                )
            )
        finally:
            restore_trial()

    baseline = next(candidate for candidate in candidates if candidate.alpha == 0.0)
    baseline_analyses = analyses_by_alpha[0.0]
    candidates = [baseline] + [candidate for candidate in candidates if candidate is not baseline]
    for candidate in candidates:
        pairs = list(zip(baseline_analyses, analyses_by_alpha[candidate.alpha]))
        candidate.rescued_count = sum(1 for before, after in pairs if before.is_looping and not after.is_looping)
        candidate.regressed_count = sum(1 for before, after in pairs if
                                        (not before.is_looping and after.is_looping)
                                        or (not before.has_whitespace_tail and after.has_whitespace_tail))
        candidate.net_rescued = candidate.rescued_count - candidate.regressed_count

    valid = [
        c
        for c in candidates
        if c.perplexity <= baseline.perplexity * max_perplexity_ratio
        and c.whitespace_tail_count <= baseline.whitespace_tail_count
        and c.regressed_count <= max_regressions_allowed
    ]
    if not valid:
        valid = [baseline]

    best = min(
        valid,
        key=lambda c: (
            c.loop_rate,
            -c.net_rescued,
            c.mean_loop_ratio,
            c.perplexity,
        ),
    )

    return SweepResult(
        best_alpha=best.alpha,
        baseline_loop_rate=baseline.loop_rate,
        best_loop_rate=best.loop_rate,
        baseline_perplexity=baseline.perplexity,
        best_perplexity=best.perplexity,
        best_rescued_count=best.rescued_count,
        best_regressed_count=best.regressed_count,
        candidates=candidates,
    )


def _alpha_slug(alpha: float) -> str:
    return f"{float(alpha):.6g}".replace("-", "m").replace(".", "p")


@torch.no_grad()
def build_trial_candidate_grid(
    model: nn.Module,
    *,
    base_checkpoint_dir: str | Path,
    diagnostic_run: EvaluationRunIdentity,
    diagnostic_records: Sequence[GenerationRecord],
    output_dir: str | Path,
    candidate_id: str,
    expected_prompt_contexts: Dict[str, tuple[tuple[int, ...], bool]],
    alphas: Sequence[float],
    top_k_matrices: int = 2,
    top_k_columns: int = 64,
    min_positive_columns: int | None = None,
    target_family: TargetFamily = "all",
    matrix_score_mode: MatrixScoreMode = "all_pos_sum",
    column_score_mode: ColumnScoreMode = "contrastive_delta",
    contrastive_mode: ContrastiveMode = "pooled",
    onset_window: int = 512,
    exclude_cap_hit_from_clean: bool = False,
    include_norm_matched_controls: bool = True,
    control_seed: int = 0,
    repetition_spec: RepetitionSpec | None = None,
    tail_spec: TokenTailSpec | None = None,
    probe_budget: ProbeCaptureBudget | None = None,
    patch_budget: PatchBudget | None = None,
    position_convention: Literal["observed_token", "predictive_next_token"] = "observed_token",
    include_post_recovery_clean: bool = True,
    balance_by: Literal["item", "sample"] = "item",
    limits: BatchLimits | None = None,
    dev_generations_dir: str = ".runs/wp07/dev",
    rematerialize_missing_shards: bool = False,
    prefill_chunk_size: int | None = None,
    column_block_size: int | None = None,
) -> Dict[str, object]:
    """Localize on diagnostic records and materialize unvalidated trial checkpoints for NGC evaluation."""
    if type(diagnostic_run) is not EvaluationRunIdentity or diagnostic_run.profile.track != "validated_repair":
        raise ValueError("Trial candidate grid requires a frozen validated_repair diagnostic run")
    if any(item.role != "diagnostic" for item in diagnostic_run.dataset.items):
        raise ValueError("Trial candidate grid requires a pure diagnostic run manifest (zero leakage)")
    if not isinstance(model, nn.Module) or any(m.training for m in model.modules()):
        raise ValueError("Trial candidate grid requires an eval-mode model")
    if type(target_family) is not str or target_family not in TARGET_FAMILIES:
        raise ValueError(f"target_family must be one of {TARGET_FAMILIES}")
    if type(matrix_score_mode) is not str or matrix_score_mode not in MATRIX_SCORE_MODES:
        raise ValueError(f"matrix_score_mode must be one of {MATRIX_SCORE_MODES}")
    if type(column_score_mode) is not str or column_score_mode not in COLUMN_SCORE_MODES:
        raise ValueError(f"column_score_mode must be one of {COLUMN_SCORE_MODES}")
    if type(contrastive_mode) is not str or contrastive_mode not in CONTRASTIVE_MODES:
        raise ValueError(f"contrastive_mode must be one of {CONTRASTIVE_MODES}")
    if type(onset_window) is not int or onset_window < 1:
        raise ValueError("onset_window must be a positive integer")
    if prefill_chunk_size is not None and (type(prefill_chunk_size) is not int or prefill_chunk_size < 1):
        raise ValueError("prefill_chunk_size must be a positive integer or None")
    if column_block_size is not None and (type(column_block_size) is not int or column_block_size < 1):
        raise ValueError("column_block_size must be a positive integer or None")
    if (
        type(include_norm_matched_controls) is not bool
        or type(include_post_recovery_clean) is not bool
        or type(exclude_cap_hit_from_clean) is not bool
        or type(rematerialize_missing_shards) is not bool
    ):
        raise ValueError(
            "include_norm_matched_controls, include_post_recovery_clean, exclude_cap_hit_from_clean, "
            "and rematerialize_missing_shards must be booleans"
        )
    if type(control_seed) is not int or control_seed < 0:
        raise ValueError("control_seed must be a nonnegative integer")
    if not alphas or len(alphas) > 16:
        raise ValueError("alphas must contain between 1 and 16 positive floats")
    if any(isinstance(a, bool) or not isinstance(a, (int, float)) or not math.isfinite(a) or not (0.0 < float(a) <= 6.0) for a in alphas):
        raise ValueError("All candidate alphas must be finite floats in (0, 6]")
    ordered_alphas = tuple(sorted(set(float(a) for a in alphas)))
    if len(ordered_alphas) != len(alphas):
        raise ValueError("Candidate alphas must be unique")

    effective_limits = BatchLimits.for_run(diagnostic_run) if limits is None else limits
    contexts = diagnostic_run.snapshot_prompt_contexts(expected_prompt_contexts, limits=effective_limits)
    if contexts is None:
        raise ValueError("Trial candidate grid requires complete pinned prompt contexts")

    validated = diagnostic_run.validate_generations(
        diagnostic_records,
        candidate_id=candidate_id,
        expected_prompt_contexts=contexts,
        limits=effective_limits,
    )
    profile = diagnostic_run.profile
    effective_rep_spec = (
        repetition_spec
        if repetition_spec is not None
        else RepetitionSpec(max_tokens=max(9, min(profile.max_new_tokens, 32768)))
    )
    observed_records: list[GenerationRecord] = []
    for rec in validated:
        if rec.health is None or rec.health.repetition is None or (tail_spec is not None and rec.health.token_tail is None):
            health = observe_generation_health(
                rec,
                thinking_required=profile.thinking,
                repetition_spec=effective_rep_spec,
                tail_spec=tail_spec,
                profile=profile,
            )
            observed_records.append(replace(rec, health=health))
        else:
            observed_records.append(rec)

    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    diagnosis = diagnose_generation_batch(
        diagnostic_run,
        tuple(observed_records),
        candidate_id=candidate_id,
        expected_prompt_contexts=contexts,
        limits=effective_limits,
    )
    observations = tuple(r.health.repetition for r in observed_records if r.health is not None)

    def _emit_abstained(reason: str) -> Dict[str, object]:
        receipt: Dict[str, object] = {
            "schema_version": 1,
            "record_type": "trial_candidate_grid_receipt",
            "repair_acceptance_validated": False,
            "outcome": "abstained",
            "abstention_reason": reason,
            "target_family": target_family,
            "matrix_score_mode": matrix_score_mode,
            "column_score_mode": column_score_mode,
            "contrastive_mode": contrastive_mode,
            "onset_window": onset_window,
            "exclude_cap_hit_from_clean": exclude_cap_hit_from_clean,
            "diagnostic_run_sha256": diagnostic_run.sha256,
            "diagnosis_reasons": list(diagnosis.reasons),
            "candidates": [],
        }
        (out_root / "trial_candidates_receipt.json").write_text(
            json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        return receipt

    if (
        len(observations) != len(observed_records)
        or any(obs is None or obs.status != "complete" for obs in observations)
        or any(not r.generated_token_ids for r in observed_records)
    ):
        return _emit_abstained("baseline_repetition_unavailable")
    if "literal_repetition_observed" not in diagnosis.reasons:
        return _emit_abstained("no_literal_repetition")
    if contrastive_mode == "pooled" and all(obs.spans for obs in observations if obs is not None):
        return _emit_abstained("no_nonrepetitive_trajectory")

    from .moe import (
        compute_default_probe_capture_limits,
        module_matches_target_family,
        target_family_includes_routed_experts,
    )
    from .probe import find_output_projections, find_transformer_layers

    include_routed = target_family_includes_routed_experts(target_family)
    matching_projections = tuple(
        name
        for name in find_output_projections(
            model, allow_fallback=False, include_routed_experts=include_routed
        )
        if module_matches_target_family(name, target_family)
    )
    if not matching_projections:
        return _emit_abstained("no_matching_target_family_modules")

    modules_by_name = dict(model.named_modules())
    proj_in_width = 0
    inferred_out_width = 0
    for proj_name in matching_projections:
        mod = modules_by_name.get(proj_name)
        if mod is None:
            continue
        in_feat = getattr(mod, "in_features", None)
        out_feat = getattr(mod, "out_features", None)
        if type(in_feat) is int and in_feat > 0:
            proj_in_width += in_feat
        else:
            w = getattr(mod, "weight", None)
            if w is not None and getattr(w, "ndim", 0) >= 2:
                proj_in_width += int(w.shape[1])
        if type(out_feat) is int and out_feat > inferred_out_width:
            inferred_out_width = out_feat

    cfg_obj = getattr(model, "config", None)
    text_cfg_obj = getattr(cfg_obj, "text_config", None) or cfg_obj
    hidden_size = getattr(text_cfg_obj, "hidden_size", None)
    if type(hidden_size) is not int or hidden_size <= 0:
        hidden_size = inferred_out_width if inferred_out_width > 0 else 4096
    num_layers = len(find_transformer_layers(model))

    max_seq_len = max(len(r.prompt_token_ids) + len(r.generated_token_ids) for r in observed_records)
    total_tokens = sum(len(r.prompt_token_ids) + len(r.generated_token_ids) for r in observed_records)
    effective_probe_budget = (
        probe_budget
        if probe_budget is not None
        else ProbeCaptureBudget(
            **compute_default_probe_capture_limits(
                sequence_count=len(observed_records),
                max_sequence_tokens=max_seq_len,
                total_tokens=total_tokens,
                num_layers=num_layers,
                hidden_size=hidden_size,
                proj_in_features_sum=proj_in_width,
            )
        )
    )
    from .probe import _supports_chunked_prefill

    effective_prefill_chunk = prefill_chunk_size
    if effective_prefill_chunk is None and max_seq_len > 36864 and _supports_chunked_prefill(model):
        effective_prefill_chunk = 4096

    activations = collect_recorded_contrastive_activations(
        model,
        tuple(observed_records),
        convention=position_convention,
        target_projections=matching_projections,
        capture_budget=effective_probe_budget,
        include_post_recovery_clean=include_post_recovery_clean,
        balance_by=balance_by,
        exclude_cap_hit_from_clean=exclude_cap_hit_from_clean,
        contrastive_mode=contrastive_mode,
        onset_window=onset_window,
        include_routed_experts=include_routed,
        prefill_chunk_size=effective_prefill_chunk,
    )
    if not activations.residual_clean_sum or not activations.residual_loop_sum:
        return _emit_abstained("insufficient_contrastive_spans")
    resolved_min_pos = top_k_columns if min_positive_columns is None else min_positive_columns
    localization = localize_loop_culprits(
        model,
        activations,
        top_columns_per_matrix=top_k_columns,
        min_positive_columns=resolved_min_pos,
        target_family=target_family,
        matrix_score_mode=matrix_score_mode,
        column_score_mode=column_score_mode,
        column_block_size=column_block_size,
    )
    if localization.abstained:
        return _emit_abstained(localization.abstention_reason or "localization_abstained")

    baseline = capture_model_baseline(model)
    max_entry_scale = max(16384, hidden_size)
    effective_cols_per_matrix = max(top_k_columns, column_block_size or 0)
    effective_patch_budget = (
        patch_budget
        if patch_budget is not None
        else PatchBudget(
            max_alpha=6.0,
            max_matrices=max(top_k_matrices, 4),
            max_distinct_layers=max(top_k_matrices, 4),
            max_touched_entries=max(1024 * 1024, top_k_matrices * effective_cols_per_matrix * max_entry_scale),
            max_bitwise_changed_entries=max(1024 * 1024, top_k_matrices * effective_cols_per_matrix * max_entry_scale),
            max_matrix_relative_frobenius_change=1.0,
            max_model_relative_frobenius_change=1.0,
        )
    )
    freeze_mode: Literal["top_k_columns", "declared_columns"] = (
        "declared_columns"
        if (min_positive_columns is not None or column_block_size is not None)
        else "top_k_columns"
    )

    from .manifest import materialize_trial_checkpoint

    base_shard_audits_cache: Dict[str, Dict[str, object]] = {}
    materialized: list[Dict[str, object]] = []
    dev_template: list[Dict[str, object]] = []
    trials_dir = out_root / "trials"
    for idx, alpha in enumerate(ordered_alphas):
        slug = _alpha_slug(alpha)
        cfg = PatchConfig(
            alpha=alpha,
            top_k_matrices=top_k_matrices,
            mode=freeze_mode,
            top_k_columns=top_k_columns,
            baseline=baseline,
            budget=effective_patch_budget,
        )
        targeted_proposal = freeze_patch_proposal(localization, cfg)
        arm_specs: list[tuple[str, Literal["targeted", "random_direction_control", "random_column_control"], PatchProposal, Dict[str, object]]] = [
            (f"targeted_a{slug}", "targeted", targeted_proposal, {}),
        ]
        if include_norm_matched_controls:
            dir_ctrl = build_norm_matched_random_direction_control(
                model, targeted_proposal, seed=control_seed + 2 * idx,
            )
            col_ctrl = build_norm_matched_random_column_control(
                model, targeted_proposal, seed=control_seed + 2 * idx + 1,
            )
            arm_specs.append((
                f"ctrl_dir_a{slug}",
                "random_direction_control",
                dir_ctrl.control_proposal,
                {
                    "control_seed": control_seed + 2 * idx,
                    "target_stored_frobenius_norm": dir_ctrl.target_stored_frobenius_norm,
                    "control_stored_frobenius_norm": dir_ctrl.control_stored_frobenius_norm,
                    "total_relative_error": dir_ctrl.total_relative_error,
                },
            ))
            arm_specs.append((
                f"ctrl_col_a{slug}",
                "random_column_control",
                col_ctrl.control_proposal,
                {
                    "control_seed": control_seed + 2 * idx + 1,
                    "target_stored_frobenius_norm": col_ctrl.target_stored_frobenius_norm,
                    "control_stored_frobenius_norm": col_ctrl.control_stored_frobenius_norm,
                    "total_relative_error": col_ctrl.total_relative_error,
                },
            ))

        for cand_id, arm_name, prop, extra_meta in arm_specs:
            ckpt_dir = trials_dir / cand_id
            trial_manifest = materialize_trial_checkpoint(
                base_checkpoint_dir=base_checkpoint_dir,
                proposal=prop,
                output_dir=ckpt_dir,
                candidate_id=cand_id,
                arm=arm_name,
                extra_metadata=extra_meta,
                rematerialize_missing_shards=rematerialize_missing_shards,
                base_shard_audits_cache=base_shard_audits_cache,
            )
            entry: Dict[str, object] = {
                "candidate_id": cand_id,
                "arm": arm_name,
                "alpha": float(prop.alpha),
                "proposal_sha256": prop.sha256,
                "stored_delta_frobenius_norm": trial_manifest["stored_delta_frobenius_norm"],
                "bitwise_changed_entries": trial_manifest["bitwise_changed_entries"],
                "checkpoint_dir": str(ckpt_dir),
                "trial_manifest_path": str(ckpt_dir / "trial_manifest.json"),
                "trial_manifest_sha256": trial_manifest["manifest_sha256"],
            }
            if extra_meta:
                entry["control_metrics"] = extra_meta
            materialized.append(entry)
            if arm_name == "targeted":
                dev_template.append({
                    "candidate_id": cand_id,
                    "alpha": float(prop.alpha),
                    "proposal_sha256": prop.sha256,
                    "stored_delta_frobenius_norm": trial_manifest["stored_delta_frobenius_norm"],
                    "generations_path": str(Path(dev_generations_dir) / f"{cand_id}.graded.jsonl"),
                })

    receipt: Dict[str, object] = {
        "schema_version": 1,
        "record_type": "trial_candidate_grid_receipt",
        "repair_acceptance_validated": False,
        "outcome": "materialized",
        "target_family": target_family,
        "matrix_score_mode": matrix_score_mode,
        "column_score_mode": column_score_mode,
        "contrastive_mode": contrastive_mode,
        "onset_window": onset_window,
        "exclude_cap_hit_from_clean": exclude_cap_hit_from_clean,
        "diagnostic_run_sha256": diagnostic_run.sha256,
        "baseline_sha256": baseline.sha256,
        "diagnosis_reasons": list(diagnosis.reasons),
        "localization_summary": localization.to_summary_dict(top_k=max(5, top_k_matrices)),
        "development_candidates_template_path": str(out_root / "development_candidates.template.json"),
        "candidates": materialized,
    }
    if column_block_size is not None:
        receipt["column_block_size"] = column_block_size
    (out_root / "development_candidates.template.json").write_text(
        json.dumps(dev_template, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    (out_root / "trial_candidates_receipt.json").write_text(
        json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return receipt

