"""llm-loop-fix: Surgical weight-space de-looping for small language models."""

from importlib import import_module as _import_module
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from . import detector as detector, evaluation as evaluation, localize as localize, manifest as manifest, patch as patch, prepare as prepare, probe as probe, records as records, runner as runner, selection as selection, verify as verify
    from .detector import LoopAnalysis, detect_loop_onset
    from .evaluation import grade_and_observe_batch, summarize_graded_batch
    from .localize import (
        CulpritMatrix,
        LocalizationReport,
        NormMatchedControlResult,
        build_norm_matched_random_column_control,
        build_norm_matched_random_direction_control,
        localize_loop_culprits,
    )
    from .manifest import (
        MANIFEST_SCHEMA,
        build_edit_manifest,
        load_and_validate_manifest,
        validate_edit_manifest,
        write_edit_manifest,
    )
    from .patch import (
        BaselineTensorIdentity,
        MatrixEditMetrics,
        ModelBaseline,
        PatchBudget,
        PatchConfig,
        PatchProposal,
        PatchResult,
        PatchTarget,
        apply_patch_proposal,
        apply_surgical_patch,
        capture_model_baseline,
        freeze_patch_proposal,
        restore_weights,
    )
    from .probe import TrajectoryActivations, collect_contrastive_activations
    from .records import BatchLimits, iter_generation_records_jsonl, load_generation_records_jsonl
    from .prepare import (
        BUILTIN_MIT_CLEAN_ITEMS,
        BUILTIN_MIT_CLEAN_REVISION,
        BUILTIN_MIT_CLEAN_SOURCE,
        CleanCorpusReceipt,
        PreparedPilotReceipt,
        PreparedRunArtifact,
        PreparedTrainSplitsReceipt,
        load_gsm8k_jsonl,
        prepare_clean_corpus,
        prepare_gsm8k_pilot,
        prepare_gsm8k_train_splits,
    )
    from .runner import (
        ResumableGenerationSummary,
        RuntimeAdmissionReceipt,
        admit_ngc_runtime,
        run_resumable_generation,
    )
    from .selection import (
        CandidateDecision,
        CandidateSelectionSpec,
        ConfirmationPolicy,
        ConfirmationReport,
        DevelopmentSelectionPolicy,
        FrozenSelectionArtifact,
        ProblemClusteredStats,
        compute_problem_clustered_stats,
        evaluate_confirmation_gate,
        select_development_candidate,
        student_t_cdf,
        student_t_quantile,
    )
    from .verify import (
        CleanPerplexityReceipt,
        SweepCandidate,
        SweepResult,
        measure_recorded_clean_perplexity,
        patch_trial,
        run_alpha_sweep,
        run_recorded_alpha_sweep,
    )

__all__ = [
    "LoopAnalysis",
    "detect_loop_onset",
    "TrajectoryActivations",
    "collect_contrastive_activations",
    "CulpritMatrix",
    "LocalizationReport",
    "NormMatchedControlResult",
    "build_norm_matched_random_direction_control",
    "build_norm_matched_random_column_control",
    "localize_loop_culprits",
    "BaselineTensorIdentity",
    "ModelBaseline",
    "capture_model_baseline",
    "MatrixEditMetrics",
    "PatchBudget",
    "PatchConfig",
    "PatchProposal",
    "PatchResult",
    "PatchTarget",
    "apply_patch_proposal",
    "apply_surgical_patch",
    "freeze_patch_proposal",
    "restore_weights",
    "SweepCandidate",
    "SweepResult",
    "patch_trial",
    "run_alpha_sweep",
    "MANIFEST_SCHEMA",
    "build_edit_manifest",
    "write_edit_manifest",
    "load_and_validate_manifest",
    "validate_edit_manifest",
    "BatchLimits",
    "iter_generation_records_jsonl",
    "load_generation_records_jsonl",
    "RuntimeAdmissionReceipt",
    "ResumableGenerationSummary",
    "admit_ngc_runtime",
    "run_resumable_generation",
    "PreparedRunArtifact",
    "PreparedPilotReceipt",
    "PreparedTrainSplitsReceipt",
    "BUILTIN_MIT_CLEAN_SOURCE",
    "BUILTIN_MIT_CLEAN_REVISION",
    "BUILTIN_MIT_CLEAN_ITEMS",
    "CleanCorpusReceipt",
    "load_gsm8k_jsonl",
    "prepare_clean_corpus",
    "prepare_gsm8k_pilot",
    "prepare_gsm8k_train_splits",
    "grade_and_observe_batch",
    "summarize_graded_batch",
    "CleanPerplexityReceipt",
    "measure_recorded_clean_perplexity",
    "run_recorded_alpha_sweep",
    "ProblemClusteredStats",
    "DevelopmentSelectionPolicy",
    "CandidateSelectionSpec",
    "CandidateDecision",
    "FrozenSelectionArtifact",
    "ConfirmationPolicy",
    "ConfirmationReport",
    "student_t_cdf",
    "student_t_quantile",
    "compute_problem_clustered_stats",
    "select_development_candidate",
    "evaluate_confirmation_gate",
]

_EXPORT_MODULES = {
    "LoopAnalysis": "detector",
    "detect_loop_onset": "detector",
    "TrajectoryActivations": "probe",
    "collect_contrastive_activations": "probe",
    "CulpritMatrix": "localize",
    "LocalizationReport": "localize",
    "NormMatchedControlResult": "localize",
    "build_norm_matched_random_direction_control": "localize",
    "build_norm_matched_random_column_control": "localize",
    "localize_loop_culprits": "localize",
    "BaselineTensorIdentity": "patch",
    "ModelBaseline": "patch",
    "capture_model_baseline": "patch",
    "MatrixEditMetrics": "patch",
    "PatchBudget": "patch",
    "PatchConfig": "patch",
    "PatchProposal": "patch",
    "PatchResult": "patch",
    "PatchTarget": "patch",
    "apply_patch_proposal": "patch",
    "apply_surgical_patch": "patch",
    "freeze_patch_proposal": "patch",
    "restore_weights": "patch",
    "SweepCandidate": "verify",
    "SweepResult": "verify",
    "patch_trial": "verify",
    "run_alpha_sweep": "verify",
    "MANIFEST_SCHEMA": "manifest",
    "build_edit_manifest": "manifest",
    "write_edit_manifest": "manifest",
    "load_and_validate_manifest": "manifest",
    "validate_edit_manifest": "manifest",
    "BatchLimits": "records",
    "iter_generation_records_jsonl": "records",
    "load_generation_records_jsonl": "records",
    "RuntimeAdmissionReceipt": "runner",
    "ResumableGenerationSummary": "runner",
    "admit_ngc_runtime": "runner",
    "run_resumable_generation": "runner",
    "PreparedRunArtifact": "prepare",
    "PreparedPilotReceipt": "prepare",
    "PreparedTrainSplitsReceipt": "prepare",
    "BUILTIN_MIT_CLEAN_SOURCE": "prepare",
    "BUILTIN_MIT_CLEAN_REVISION": "prepare",
    "BUILTIN_MIT_CLEAN_ITEMS": "prepare",
    "CleanCorpusReceipt": "prepare",
    "load_gsm8k_jsonl": "prepare",
    "prepare_clean_corpus": "prepare",
    "prepare_gsm8k_pilot": "prepare",
    "prepare_gsm8k_train_splits": "prepare",
    "grade_and_observe_batch": "evaluation",
    "summarize_graded_batch": "evaluation",
    "CleanPerplexityReceipt": "verify",
    "measure_recorded_clean_perplexity": "verify",
    "run_recorded_alpha_sweep": "verify",
    "ProblemClusteredStats": "selection",
    "DevelopmentSelectionPolicy": "selection",
    "CandidateSelectionSpec": "selection",
    "CandidateDecision": "selection",
    "FrozenSelectionArtifact": "selection",
    "ConfirmationPolicy": "selection",
    "ConfirmationReport": "selection",
    "student_t_cdf": "selection",
    "student_t_quantile": "selection",
    "compute_problem_clustered_stats": "selection",
    "select_development_candidate": "selection",
    "evaluate_confirmation_gate": "selection",
}
_SUBMODULES = frozenset(_EXPORT_MODULES.values())


def __getattr__(name: str):
    if name in _SUBMODULES:
        value = _import_module("." + name, __name__)
        globals()[name] = value
        return value
    owner = _EXPORT_MODULES.get(name)
    if owner is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(_import_module("." + owner, __name__), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__) | _SUBMODULES)
